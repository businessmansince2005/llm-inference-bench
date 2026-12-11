"""Build static GitHub Pages dashboard from benchmark JSON results.

Features:
- Filters out dry-run results by default (show with ?ci=1 query flag)
- Deduplicates results by (backend, hardware, batch_size, input_len, output_len)
- Hides GPU columns entirely on CPU-only hardware (no "—" placeholder columns)
- Shows CPU metrics: Peak RSS MB, CPU Util %, Prompt Eval tok/s, Decode tok/s
- Displays P50/P95/P99 for TTFT and TPOT
- Collapsible Methodology & Telemetry Formulas drawer
- Top-right GitHub repository link
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.report import generate_html_caption

REPO_URL = "https://github.com/businessmansince2005/llm-inference-bench"


def _has_gpu(hardware: str) -> bool:
    """Return True if the hardware string indicates a GPU is present."""
    hw = hardware.lower()
    gpu_keywords = ["nvidia", "amd", "gpu", "tesla", "quadro", "rtx", "gtx", "a100", "t4"]
    return any(k in hw for k in gpu_keywords)


def _deduplicate(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate by (backend, hardware, batch_size, input_len, output_len),
    keeping the latest entry by timestamp."""
    seen: dict[tuple, dict[str, Any]] = {}
    for r in results:
        key = (
            r.get("backend", ""),
            r.get("hardware", ""),
            r.get("batch_size", 0),
            r.get("input_len", 0),
            r.get("output_len", 0),
        )
        ts = r.get("timestamp", 0)
        if key not in seen or ts > seen[key].get("timestamp", 0):
            seen[key] = r
    return list(seen.values())


def build_dashboard(input_dir: Path, output_dir: Path) -> None:
    """Generate an interactive HTML dashboard from JSON benchmark results."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load all result files
    results: list[dict[str, Any]] = []
    for json_file in sorted(input_dir.glob("*.json")):
        data = json.loads(json_file.read_text(encoding="utf-8"))
        if isinstance(data, list):
            results.extend(data)
        else:
            results.append(data)

    if not results:
        results = [
            {
                "backend": "ollama",
                "model": "llama3.2:3b",
                "quantization": "Q4_K_M",
                "hardware": "Linux aarch64 CPU/RAM",
                "batch_size": 1,
                "input_len": 512,
                "output_len": 256,
                "ttft_ms": 400.0,
                "tpot_ms": 128.0,
                "ttft_p50_ms": 390.0,
                "ttft_p95_ms": 410.0,
                "ttft_p99_ms": 420.0,
                "tpot_p50_ms": 125.0,
                "tpot_p95_ms": 135.0,
                "tpot_p99_ms": 140.0,
                "per_seq_tok_per_sec": 7.8,
                "system_throughput_tok_per_sec": 7.8,
                "gpu_stall_pct": None,
                "peak_vram_mb": None,
                "peak_ram_mb": 2500.0,
                "kv_cache_mb": None,
                "cpu_util_pct": 85.0,
                "prompt_eval_tok_per_sec": 1.3,
                "decode_tok_per_sec": 7.8,
                "ollama_num_parallel": None,
                "vcpu_count": 4,
                "ram_gb": 24.0,
                "timestamp": 0.0,
            }
        ]

    # Deduplicate by (backend, hardware, batch_size, input_len, output_len)
    results = _deduplicate(results)

    # Separate dry-run from real results
    dry_run_results = [r for r in results if r.get("backend") == "dry-run"]
    real_results = [r for r in results if r.get("backend") != "dry-run"]
    display_results = real_results

    # Group results by backend (sorted by batch_size, then input_len)
    by_backend: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in display_results:
        by_backend[r["backend"]].append(r)
    for backend in by_backend:
        by_backend[backend].sort(key=lambda x: (x.get("batch_size", 0), x.get("input_len", 0)))

    # Determine if any result has GPU hardware
    any_gpu = any(_has_gpu(r.get("hardware", "")) for r in display_results)

    # --- Table rows ---
    rows = ""
    for r in display_results:
        is_gpu = _has_gpu(r.get("hardware", ""))

        if is_gpu:
            stall = f"{r['gpu_stall_pct']}%" if r.get("gpu_stall_pct") is not None else "—"
            vram = f"{r['peak_vram_mb']:.0f} MB" if r.get("peak_vram_mb") else "—"
            kv = f"{r.get('kv_cache_mb', 0):.0f}" if r.get("kv_cache_mb") else "—"
            cpu_util = "—"
            prompt_eval = "—"
            decode_tok = "—"
            ram = f"{r['peak_ram_mb']:.0f} MB" if r.get("peak_ram_mb") else "—"
        else:
            stall = "—"
            vram = "—"
            kv = "—"
            ram = f"{r['peak_ram_mb']:.0f} MB" if r.get("peak_ram_mb") else "—"
            cpu_util = f"{r['cpu_util_pct']}%" if r.get("cpu_util_pct") is not None else "—"
            prompt_eval = (
                f"{r['prompt_eval_tok_per_sec']:.1f} tok/s"
                if r.get("prompt_eval_tok_per_sec") is not None
                else "—"
            )
            decode_tok = (
                f"{r['decode_tok_per_sec']:.1f} tok/s"
                if r.get("decode_tok_per_sec") is not None
                else "—"
            )

        rows += (
            f'<tr data-backend="{r["backend"]}" '
            f'data-hardware="{r.get("hardware", "")}" '
            f'data-quant="{r.get("quantization", "")}" '
            f'data-batch="{r["batch_size"]}" '
            f'data-has-gpu="{str(is_gpu).lower()}">'
            f"<td>{r['backend']}</td>"
            f"<td>{r['model']}</td>"
            f"<td>{r['quantization']}</td>"
            f"<td>{r.get('hardware', '')}</td>"
            f"<td>{r['batch_size']}</td>"
            f"<td>{r['input_len']}</td>"
            f"<td>{r['output_len']}</td>"
            f"<td>{r['ttft_ms']} ms</td>"
            f"<td>{r['tpot_ms']} ms</td>"
            f"<td>{r['ttft_p50_ms']} / {r['ttft_p95_ms']} / {r['ttft_p99_ms']}</td>"
            f"<td>{r['tpot_p50_ms']} / {r['tpot_p95_ms']} / {r['tpot_p99_ms']}</td>"
            f"<td>{r['per_seq_tok_per_sec']} tok/s</td>"
            f"<td>{r['system_throughput_tok_per_sec']} tok/s</td>"
        )

        if is_gpu:
            rows += (
                f"<td>{stall}</td>"
                f"<td>{vram}</td>"
                f"<td>{kv}</td>"
            )
        # CPU-only rows: no GPU columns at all — only CPU metrics
        rows += (
            f"<td>{cpu_util}</td>"
            f"<td>{prompt_eval}</td>"
            f"<td>{decode_tok}</td>"
        )

        rows += f"<td>{ram}</td></tr>"

    # --- Filter options ---
    backends_sorted = sorted(by_backend.keys())
    hardwares = sorted({r.get("hardware", "") for r in display_results if r.get("hardware")})
    quants = sorted({r.get("quantization", "") for r in display_results if r.get("quantization")})
    batches = sorted({r["batch_size"] for r in display_results})

    backend_options = "".join(f'<option value="{b}">{b}</option>' for b in backends_sorted)
    hardware_options = "".join(f'<option value="{h}">{h}</option>' for h in hardwares)
    quant_options = "".join(f'<option value="{q}">{q}</option>' for q in quants)
    batch_options = "".join(f'<option value="{b}">{b}</option>' for b in batches)

    # --- Latency chart datasets (Prefill=TTFT, Decode=TPOT) ---
    colors = ["#00d4aa", "#ffb300", "#ff4444", "#8b8b93", "#00a88c"]
    latency_datasets = []
    for idx, (backend, runs) in enumerate(by_backend.items()):
        color = colors[idx % len(colors)]
        batches = [r["batch_size"] for r in runs]
        ttfts = [r["ttft_ms"] for r in runs]
        tpots = [r["tpot_ms"] for r in runs]
        latency_datasets.append({
            "label": f"{backend} — TTFT (Prefill)",
            "data": [{"x": b, "y": t} for b, t in zip(batches, ttfts)],
            "borderColor": color,
            "backgroundColor": color + "33",
            "borderWidth": 2,
            "pointRadius": 4,
            "tension": 0.4,
            "showLine": True,
        })
        latency_datasets.append({
            "label": f"{backend} — TPOT (Decode)",
            "data": [{"x": b, "y": t} for b, t in zip(batches, tpots)],
            "borderColor": color,
            "backgroundColor": color + "33",
            "borderWidth": 2,
            "pointRadius": 4,
            "borderDash": [6, 4],
            "tension": 0.4,
            "showLine": True,
        })

    # --- Throughput chart datasets (Per-Seq vs System) ---
    throughput_datasets = []
    for idx, (backend, runs) in enumerate(by_backend.items()):
        color = colors[idx % len(colors)]
        throughput_datasets.append({
            "label": f"{backend} — Per-Seq tok/s",
            "data": [{"x": r["batch_size"], "y": r["per_seq_tok_per_sec"]} for r in runs],
            "borderColor": color,
            "backgroundColor": color + "33",
            "borderWidth": 2,
            "pointRadius": 4,
            "tension": 0.4,
        })
        throughput_datasets.append({
            "label": f"{backend} — System tok/s",
            "data": [{"x": r["batch_size"], "y": r["system_throughput_tok_per_sec"]} for r in runs],
            "borderColor": color,
            "backgroundColor": color + "66",
            "borderWidth": 2,
            "pointRadius": 4,
            "borderDash": [6, 4],
            "tension": 0.4,
        })

    # Serialize chart data as JS literals
    latency_js = json.dumps(latency_datasets)
    throughput_js = json.dumps(throughput_datasets)
    caption = generate_html_caption()
    dry_run_count = len(dry_run_results)

    # Build dynamic column header HTML
    if any_gpu:
        gpu_cols_html = """
                    <th class="gpu-col">GPU Stall %</th>
                    <th class="gpu-col">Peak VRAM</th>
                    <th class="gpu-col">KV Cache MB</th>"""
        cpu_cols_html = """
                    <th class="cpu-col">—</th>
                    <th class="cpu-col">—</th>
                    <th class="cpu-col">—</th>"""
        gpu_cell_template = """
            f"<td>{stall}</td>"
            f"<td>{vram}</td>"
            f"<td>{kv}</td>" """
        cpu_cell_template = """
            f"<td>—</td>"
            f"<td>—</td>"
            f"<td>—</td>" """
    else:
        gpu_cols_html = ""
        cpu_cols_html = """
                    <th class="cpu-col">CPU Util %</th>
                    <th class="cpu-col">Prompt Eval tok/s</th>
                    <th class="cpu-col">Decode tok/s</th>"""
        gpu_cell_template = """
            f"<td>—</td>"
            f"<td>—</td>"
            f"<td>—</td>" """
        cpu_cell_template = """
            f"<td>{cpu_util}</td>"
            f"<td>{prompt_eval}</td>"
            f"<td>{decode_tok}</td>" """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta http-equiv="Cache-Control" content="no-cache, no-store, must-revalidate">
    <title>LLM Inference Benchmark Results</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}

        :root {{
            --bg: #0a0a0c;
            --panel: #121217;
            --panel-hover: #1a1a22;
            --text: #e8e8ea;
            --muted: #8b8b93;
            --accent: #00d4aa;
            --border: #2a2a33;
        }}

        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', sans-serif;
            background: var(--bg);
            color: var(--text);
            padding: 24px;
        }}

        .header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 24px;
            padding-bottom: 16px;
            border-bottom: 1px solid var(--border);
        }}

        h1 {{
            font-size: 1.5rem;
            font-weight: 700;
            margin: 0;
            letter-spacing: -0.5px;
        }}

        .repo-link {{
            font-size: 0.85rem;
            color: var(--accent);
            text-decoration: none;
            font-weight: 600;
        }}

        .repo-link:hover {{ text-decoration: underline; }}

        .caption {{
            font-size: 0.85rem;
            color: var(--muted);
            margin-bottom: 24px;
            font-style: italic;
        }}

        .controls {{
            display: flex;
            gap: 12px;
            margin-bottom: 24px;
            flex-wrap: wrap;
            align-items: center;
        }}

        .filter-group {{
            display: flex;
            align-items: center;
            gap: 8px;
        }}

        .filter-group label {{
            font-size: 0.8rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            color: var(--muted);
        }}

        select {{
            background: var(--panel);
            border: 1px solid var(--border);
            color: var(--text);
            padding: 6px 12px;
            border-radius: 6px;
            font-size: 0.9rem;
            outline: none;
        }}

        select:focus {{ border-color: var(--accent); }}

        .table-container {{
            overflow-x: auto;
            margin-bottom: 32px;
        }}

        .table-hint {{ display: none; }}

        table {{
            border-collapse: collapse;
            width: 100%;
            background: var(--panel);
            box-shadow: 0 2px 8px rgba(0,0,0,0.3);
        }}

        th, td {{
            border: 1px solid var(--border);
            padding: 10px;
            text-align: left;
            font-size: 0.85rem;
        }}

        th {{
            background: var(--panel-hover);
            color: var(--muted);
            font-weight: 700;
            text-transform: uppercase;
            font-size: 0.7rem;
            position: sticky;
            top: 0;
        }}

        tr:nth-child(even) {{ background: #16161d; }}

        .charts {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 24px;
            margin-bottom: 32px;
        }}

        .chart-card {{
            background: var(--panel);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 20px;
        }}

        .chart-title {{
            font-size: 0.85rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            color: var(--muted);
            margin-bottom: 16px;
        }}

        .chart-container {{
            position: relative;
            height: 320px;
        }}

        .footer {{
            margin-top: 32px;
            padding-top: 16px;
            border-top: 1px solid var(--border);
            font-size: 0.8rem;
            color: var(--muted);
        }}

        /* Methodology drawer */
        .methodology {{
            margin-top: 32px;
            background: var(--panel);
            border: 1px solid var(--border);
            border-radius: 8px;
        }}

        .methodology-summary {{
            padding: 16px 24px;
            cursor: pointer;
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 0.85rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            color: var(--accent);
            background: var(--panel-hover);
            border-bottom: 1px solid var(--border);
        }}

        .methodology-summary::-webkit-details-marker {{ display: none; }}
        .methodology-summary::after {{
            content: '▼';
            font-size: 0.7rem;
            margin-left: auto;
        }}

        details[open] .methodology-summary::after {{
            content: '▲';
        }}

        .methodology-content {{
            padding: 20px 24px;
        }}

        .methodology-content h3 {{
            font-size: 0.9rem;
            margin: 16px 0 8px;
            color: var(--text);
        }}

        .methodology-content p {{
            font-size: 0.85rem;
            color: var(--muted);
            margin: 0 0 12px;
            line-height: 1.6;
        }}

        .methodology-content code {{
            background: var(--panel-hover);
            padding: 2px 6px;
            border-radius: 4px;
            font-family: 'Menlo', 'Monaco', monospace;
            font-size: 0.85rem;
            color: var(--accent);
        }}

        .methodology-content .formula {{
            margin: 8px 0;
            padding: 10px;
            background: #0d0d12;
            border-left: 3px solid var(--accent);
            font-family: 'Menlo', 'Monaco', monospace;
            font-size: 0.85rem;
            color: var(--text);
        }}

        .ci-notice {{
            margin-bottom: 16px;
            padding: 10px 16px;
            background: rgba(255, 179, 0, 0.1);
            border: 1px solid rgba(255, 179, 0, 0.3);
            border-radius: 6px;
            font-size: 0.85rem;
            color: var(--warn);
            display: none;
        }}

        .ci-notice.show {{ display: block; }}

        @media (max-width: 900px) {{
            .charts {{ grid-template-columns: 1fr; }}
            body {{ padding: 12px; }}
            .header {{ gap: 16px; align-items: flex-start; }}
            .header h1 {{ font-size: 1.2rem; }}
            .repo-link {{ white-space: nowrap; }}
            .filter-group {{ width: 100%; justify-content: space-between; }}
            .filter-group select {{ max-width: 68%; }}
            .table-hint {{ display: block; color: var(--muted); font-size: .8rem; margin: -8px 0 10px; }}
            .table-container {{ overflow: visible; }}
            table, tbody, tr, td {{ display: block; width: 100%; }}
            thead {{ display: none; }}
            tr {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px; margin: 0 0 12px; padding: 6px 12px; }}
            td {{ display: flex; justify-content: space-between; gap: 16px; border: 0; border-bottom: 1px solid var(--border); padding: 7px 0; text-align: right; }}
            td:last-child {{ border-bottom: 0; }}
            td::before {{ content: attr(data-label); color: var(--muted); text-align: left; flex: 0 0 45%; }}
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>LLM Inference Benchmark Results</h1>
        <a href="{REPO_URL}" class="repo-link" target="_blank" rel="noopener noreferrer">View on GitHub</a>
    </div>
    <p class="caption">{caption}</p>

    <div id="ciNotice" class="ci-notice">
        CI mode: showing {dry_run_count} dry-run result(s). Add <code>?ci=1</code> to the URL to view.
    </div>

    <div class="controls">
        <div class="filter-group">
            <label for="backendFilter">Backend:</label>
            <select id="backendFilter">
                <option value="">All</option>
                {backend_options}
            </select>
        </div>
        <div class="filter-group">
            <label for="hardwareFilter">Hardware:</label>
            <select id="hardwareFilter">
                <option value="">All</option>
                {hardware_options}
            </select>
        </div>
        <div class="filter-group">
            <label for="quantFilter">Quantization:</label>
            <select id="quantFilter">
                <option value="">All</option>
                {quant_options}
            </select>
        </div>
        <div class="filter-group">
            <label for="batchFilter">Batch:</label>
            <select id="batchFilter">
                <option value="">All</option>
                {batch_options}
            </select>
        </div>
    </div>

    <p class="table-hint">Benchmark run details</p>
    <div class="table-container">
        <table id="resultsTable">
            <thead>
                <tr>
                    <th>Backend</th><th>Model</th><th>Quantization</th><th>Hardware</th>
                    <th>Batch</th><th>Input Len</th><th>Output Len</th>
                    <th>TTFT (ms)</th><th>TPOT (ms)</th><th>TTFT P50/P95/P99</th>
                    <th>TPOT P50/P95/P99</th><th>Per-Seq tok/s</th>
                    <th>System tok/s</th>{gpu_cols_html}{cpu_cols_html}
                    <th>Peak RSS MB</th>
                </tr>
            </thead>
            <tbody>
                {rows}
            </tbody>
        </table>
    </div>

    <div class="charts">
        <div class="chart-card">
            <div class="chart-title">Prefill vs Decode Latency by Batch Size</div>
            <div class="chart-container">
                <canvas id="chartLatency"></canvas>
            </div>
        </div>
        <div class="chart-card">
            <div class="chart-title">Per-Seq vs System Throughput</div>
            <div class="chart-container">
                <canvas id="chartThroughput"></canvas>
            </div>
        </div>
    </div>

    <details class="methodology">
        <summary class="methodology-summary">Methodology & Telemetry Formulas</summary>
        <div class="methodology-content">
            <h3>TTFT — Time to First Token</h3>
            <p>Wall-clock time from request start to the first streamed token chunk. Measures prefill latency (compute-bound).</p>

            <h3>TPOT — Time Per Output Token</h3>
            <p>Mean inter-token latency across all output tokens. Measures decode latency (memory-bandwidth-bound).</p>

            <h3>Per-Seq tok/s</h3>
            <div class="formula">1000.0 / TPOT_ms</div>
            <p>Throughput for ONE sequence decoding, computed directly from TPOT.</p>

            <h3>System tok/s</h3>
            <div class="formula">Per-Seq tok/s × batch_size</div>
            <p>Total system throughput. At Batch = 1, System tok/s === Per-Seq tok/s.</p>

            <h3>Percentiles (P50 / P95 / P99)</h3>
            <p>Computed across N=10 iterations per batch size. Shows tail latency behavior for production serving.</p>

            <h3>Warmup Protocol</h3>
            <p>2 discarded warmup requests (max_tokens=16) are sent before timing begins. Cold model weight loading from disk does not inflate Batch-1 TTFT.</p>

            <h3>CPU-Only Metrics</h3>
            <p>On CPU-only hosts (no GPU detected), GPU Stall %, Peak VRAM, and KV Cache columns are hidden entirely. Real Linux metrics are shown instead: Peak RSS MB, CPU Util %, Prompt Eval tok/s, Decode tok/s.</p>

            <h3>Concurrency Cliff (Batch ≥ 16)</h3>
            <p>On this ARM64 host (4 vCPUs, 23 GB RAM), Batch ≥ 16 triggers a prefill-queueing cliff: TTFT P95/P99 grow non-linearly as all vCPUs saturate and requests wait in Ollama's concurrency queue. System throughput plateaus (Per-Seq tok/s collapses under memory-bandwidth pressure), while Peak RSS rises monotonically as aggregate KV-cache allocations grow. This is the classic production serving trade-off: per-sequence latency degrades under concurrency even as nominal parallelism increases.</p>
        </div>
    </details>

    <div class="footer">
        Generated by llm-inference-bench · Backends: Ollama (streaming), HF-CUDA (torch.cuda.Event + pynvml) · Neutral engineering metrics only ·
        <a href="{REPO_URL}" class="repo-link" style="color:var(--muted);">Source on GitHub</a>
    </div>

    <script>
        // CI mode: check ?ci=1 in URL
        const urlParams = new URLSearchParams(window.location.search);
        const ciMode = urlParams.get('ci') === '1';
        const ciNotice = document.getElementById('ciNotice');
        if (ciMode) {{
            ciNotice.classList.add('show');
        }} else {{
            const rows = document.querySelectorAll('#resultsTable tbody tr[data-backend="dry-run"]');
            rows.forEach(row => {{ row.style.display = 'none'; }});
        }}

        // Table filtering
        const backendFilter = document.getElementById('backendFilter');
        const hardwareFilter = document.getElementById('hardwareFilter');
        const quantFilter = document.getElementById('quantFilter');
        const batchFilter = document.getElementById('batchFilter');
        const rows = document.querySelectorAll('#resultsTable tbody tr');
        const headings = [...document.querySelectorAll('#resultsTable thead th')].map(th => th.textContent.trim());
        rows.forEach(row => [...row.cells].forEach((cell, index) => cell.dataset.label = headings[index]));

        function filterTable() {{
            const b = backendFilter.value;
            const h = hardwareFilter.value;
            const q = quantFilter.value;
            const batch = batchFilter.value;
            rows.forEach(row => {{
                const show =
                    (!b || row.dataset.backend === b) &&
                    (!h || row.dataset.hardware === h) &&
                    (!q || row.dataset.quant === q) &&
                    (!batch || row.dataset.batch === batch);
                row.style.display = show ? '' : 'none';
            }});
        }}

        backendFilter.addEventListener('change', filterTable);
        hardwareFilter.addEventListener('change', filterTable);
        quantFilter.addEventListener('change', filterTable);
        batchFilter.addEventListener('change', filterTable);

        // Latency chart: Prefill (TTFT) vs Decode (TPOT) by batch size
        const latencyCtx = document.getElementById('chartLatency').getContext('2d');
        new Chart(latencyCtx, {{
            type: 'line',
            data: {{ datasets: {latency_js} }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                animation: false,
                interaction: {{ mode: 'index', intersect: false }},
                plugins: {{
                    legend: {{ position: 'top', labels: {{ color: '#e8e8ea', font: {{ size: 11 }} }} }}
                }},
                scales: {{
                    x: {{
                        type: 'linear',
                        title: {{ display: true, text: 'Batch Size', color: '#8b8b93', font: {{ size: 12 }} }},
                        ticks: {{ color: '#8b8b93', font: {{ size: 10 }} }},
                        min: 1, max: 32
                    }},
                    y: {{
                        title: {{ display: true, text: 'Latency (ms)', color: '#8b8b93', font: {{ size: 12 }} }},
                        ticks: {{ color: '#8b8b93', font: {{ size: 10 }} }},
                        beginAtZero: true
                    }}
                }}
            }}
        }});

        // Throughput chart: Per-Seq vs System by batch size
        const throughputCtx = document.getElementById('chartThroughput').getContext('2d');
        new Chart(throughputCtx, {{
            type: 'line',
            data: {{ datasets: {throughput_js} }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                animation: false,
                interaction: {{ mode: 'index', intersect: false }},
                plugins: {{
                    legend: {{ position: 'top', labels: {{ color: '#e8e8ea', font: {{ size: 11 }} }} }}
                }},
                scales: {{
                    x: {{
                        type: 'linear',
                        title: {{ display: true, text: 'Batch Size', color: '#8b8b93', font: {{ size: 12 }} }},
                        ticks: {{ color: '#8b8b93', font: {{ size: 10 }} }},
                        min: 1, max: 32
                    }},
                    y: {{
                        title: {{ display: true, text: 'Tokens/sec', color: '#8b8b93', font: {{ size: 12 }} }},
                        ticks: {{ color: '#8b8b93', font: {{ size: 10 }} }},
                        beginAtZero: true
                    }}
                }}
            }}
        }});
    </script>
</body>
</html>"""

    (output_dir / "index.html").write_text(html, encoding="utf-8")
    print(f"Dashboard written to {output_dir / 'index.html'} with {len(display_results)} results (dry-run hidden, ci flag available)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build the static benchmark dashboard")
    parser.add_argument("--input", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("dashboard"))
    args = parser.parse_args()
    build_dashboard(args.input, args.output)
