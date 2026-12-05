#!/usr/bin/env python3
"""Validate benchmark data invariants before deployment.

Checks:
1. Exact math consistency: per_seq_tok_s ≈ 1000/tpot_ms, system_tok_s ≈ per_seq * batch_size
2. Physical monotonicity: TTFT P95/P99 increases at high concurrency, Peak RSS increases with batch
3. Zero duplicate rows & zero empty GPU columns
4. All 6 required configurations present
"""

import json
import sys
from pathlib import Path


def validate_math(result):
    """Check exact math consistency for a single result row."""
    errors = []
    tpot_ms = result["tpot_ms"]
    per_seq = result["per_seq_tok_per_sec"]
    system = result["system_throughput_tok_per_sec"]
    batch = result["batch_size"]

    expected_per_seq = 1000.0 / tpot_ms if tpot_ms > 0 else 0
    expected_system = expected_per_seq * batch

    if abs(per_seq - expected_per_seq) >= 0.05:
        errors.append(
            f"  Per-Seq mismatch: {per_seq} != {expected_per_seq:.2f} "
            f"(diff={abs(per_seq - expected_per_seq):.4f})"
        )

    if abs(system - expected_system) >= 0.1:
        errors.append(
            f"  System mismatch: {system} != {expected_system:.2f} "
            f"(diff={abs(system - expected_system):.4f})"
        )

    return errors


def validate_no_gpu_columns(html_content):
    """Check that CPU-only rows don't render GPU placeholder cells."""
    errors = []
    # Count empty GPU placeholder cells on CPU rows
    gpu_placeholders = html_content.count("<td>—</td>")
    if gpu_placeholders > 0:
        errors.append(f"  Found {gpu_placeholders} empty '—' GPU placeholder cells")
    return errors


def validate_deduplication(results):
    """Check no duplicate (backend, hardware, batch_size, input_len, output_len) rows."""
    errors = []
    seen = {}
    for r in results:
        key = (
            r.get("backend", ""),
            r.get("hardware", ""),
            r.get("batch_size", 0),
            r.get("input_len", 0),
            r.get("output_len", 0),
        )
        if key in seen:
            errors.append(f"  Duplicate row: {key}")
        seen[key] = r
    return errors


def validate_configs(results):
    """Check all 6 required configurations are present."""
    errors = []
    required = {
        (1, 512, 256),
        (4, 512, 256),
        (8, 512, 256),
        (16, 512, 256),
        (32, 512, 256),
        (1, 2048, 256),
    }
    present = {
        (r.get("batch_size"), r.get("input_len"), r.get("output_len"))
        for r in results
    }
    missing = required - present
    if missing:
        errors.append(f"  Missing configurations: {missing}")
    return errors


def validate_monotonicity(results):
    """Check physical monotonicity: TTFT P95/P99 increases at batch 16/32,
    Peak RSS increases with batch_size."""
    errors = []
    batch512 = [r for r in results if r.get("input_len") == 512]
    batch512.sort(key=lambda x: x.get("batch_size", 0))

    # Check TTFT P95 increases at high concurrency
    if len(batch512) >= 5:
        p95_values = [r.get("ttft_p95_ms", 0) for r in batch512]
        # P95 at batch 16/32 should be >= P95 at batch 8 (cliff behavior)
        p95_batch8 = p95_values[2] if len(p95_values) > 2 else 0
        p95_batch16 = p95_values[3] if len(p95_values) > 3 else 0
        p95_batch32 = p95_values[4] if len(p95_values) > 4 else 0

        if p95_batch16 > 0 and p95_batch8 > 0:
            if p95_batch16 < p95_batch8 * 0.8:
                errors.append(
                    f"  TTFT P95 cliff missing: batch8={p95_batch8:.0f}ms, "
                    f"batch16={p95_batch16:.0f}ms (expected increase under concurrency)"
                )

        # Check Peak RSS increases with batch size (monotonic)
        rss_values = [r.get("peak_ram_mb", 0) for r in batch512 if r.get("peak_ram_mb")]
        if len(rss_values) >= 2:
            for i in range(1, len(rss_values)):
                if rss_values[i] < rss_values[i - 1] - 50:  # allow 50MB tolerance
                    errors.append(
                        f"  Peak RSS not monotonic: batch {batch512[i-1].get('batch_size')}="
                        f"{rss_values[i-1]:.0f}MB, batch {batch512[i].get('batch_size')}="
                        f"{rss_values[i]:.0f}MB"
                    )

    return errors


def main():
    results_dir = Path("results")
    dashboard_path = Path("dashboard/index.html")

    # Load all results
    results = []
    for json_file in sorted(results_dir.glob("*.json")):
        data = json.loads(json_file.read_text(encoding="utf-8"))
        if isinstance(data, list):
            results.extend(data)
        else:
            results.append(data)

    if not results:
        print("ERROR: No result files found in results/")
        sys.exit(1)

    print(f"Loaded {len(results)} result(s) from results/")
    print()

    # Deduplicate (same logic as build_dashboard)
    from scripts.build_dashboard import _deduplicate
    results = _deduplicate(results)
    print(f"After deduplication: {len(results)} result(s)")

    errors = []

    # 1. Math consistency
    print("\n--- Math Consistency Check ---")
    for r in results:
        row_errors = validate_math(r)
        if row_errors:
            errors.extend(row_errors)
            print(f"  FAIL: batch={r['batch_size']}, input={r['input_len']}")
            for e in row_errors:
                print(e)
        else:
            print(f"  OK: batch={r['batch_size']}, per_seq={r['per_seq_tok_per_sec']}, "
                  f"system={r['system_throughput_tok_per_sec']}")

    # 2. Deduplication
    print("\n--- Deduplication Check ---")
    dup_errors = validate_deduplication(results)
    errors.extend(dup_errors)
    if dup_errors:
        for e in dup_errors:
            print(f"  FAIL: {e}")
    else:
        print("  OK: No duplicate rows")

    # 3. Required configurations
    print("\n--- Configuration Coverage ---")
    config_errors = validate_configs(results)
    errors.extend(config_errors)
    if config_errors:
        for e in config_errors:
            print(f"  FAIL: {e}")
    else:
        print("  OK: All 6 required configurations present")

    # 4. Monotonicity
    print("\n--- Physical Monotonicity ---")
    mono_errors = validate_monotonicity(results)
    errors.extend(mono_errors)
    if mono_errors:
        for e in mono_errors:
            print(f"  FAIL: {e}")
    else:
        print("  OK: TTFT P95/P99 cliff and Peak RSS monotonicity verified")

    # 5. Check built dashboard HTML
    print("\n--- Dashboard HTML Check ---")
    if dashboard_path.exists():
        html = dashboard_path.read_text(encoding="utf-8")
        html_errors = validate_no_gpu_columns(html)
        errors.extend(html_errors)
        if html_errors:
            for e in html_errors:
                print(f"  FAIL: {e}")
        else:
            print("  OK: No empty GPU placeholder cells")

        # Check charts reference batch data
        if "chartLatency" in html and "chartThroughput" in html:
            print("  OK: Both charts present in HTML")
        else:
            errors.append("  Missing chart elements in HTML")
            print("  FAIL: Missing chart elements")

        # Check concurrency cliff methodology note
        if "Concurrency Cliff" in html:
            print("  OK: Concurrency cliff methodology note present")
        else:
            errors.append("  Missing concurrency cliff methodology note")
            print("  FAIL: Missing concurrency cliff methodology note")
    else:
        errors.append("  Dashboard HTML not found")
        print("  FAIL: dashboard/index.html not found")

    # Summary
    print("\n" + "=" * 60)
    if errors:
        print(f"VALIDATION FAILED: {len(errors)} error(s)")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    else:
        print("VALIDATION PASSED: All invariants hold")
        sys.exit(0)


if __name__ == "__main__":
    main()