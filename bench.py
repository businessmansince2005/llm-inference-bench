"""llm-inference-bench — main entry point.

Real hardware-backed LLM inference benchmarking.

Usage:
    # Ollama backend (local, works now)
    python bench.py --backend ollama --model llama3.2:3b --batches 1 4 8 --output results/ollama_llama32.json

    # Context-length sweep (512 vs 2048 input, output 256)
    python bench.py --backend ollama --model llama3.2:3b --batches 1 4 8 --input-len 2048 --output results/ollama_ctx2048.json

    # HF-CUDA backend (Colab T4 / GPU server)
    python bench.py --backend hf-cuda --model meta-llama/Llama-3.2-3B-Instruct --quantization FP16 --batches 1 4 8 --output results/hf_llama32.json

    # Dry-run (CI smoke test — hidden from default dashboard)
    python bench.py --dry-run --batches 1 4 8 --output results/dry_run.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from src.backends import BACKEND_REGISTRY, DryRunBackend
from src.backends.base import BenchmarkResult
from src.metrics import per_seq_tok_per_sec, system_throughput_tok_per_sec
from src.report import generate_html_caption, save_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Hardware-backed LLM inference benchmark suite"
    )
    parser.add_argument(
        "--backend",
        choices=list(BACKEND_REGISTRY.keys()) + ["dry-run"],
        default="ollama",
        help="Inference backend to use (default: ollama)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="CI smoke test flag — synthetic values, no model, no hardware",
    )
    parser.add_argument(
        "--model",
        default="llama3.2:3b",
        help="Model name (Ollama: llama3.2:3b; HF: meta-llama/Llama-3.2-3B-Instruct)",
    )
    parser.add_argument(
        "--quantization",
        default="Q4_K_M",
        help="Quantization (Ollama: Q4_K_M; HF: FP16, BF16, INT8)",
    )
    parser.add_argument(
        "--batches",
        nargs="+",
        type=int,
        default=[1, 4, 8],
        help="Batch sizes to benchmark (e.g., 1 4 8)",
    )
    parser.add_argument(
        "--input-len",
        type=int,
        default=512,
        help="Input prompt length in tokens",
    )
    parser.add_argument(
        "--output-len",
        type=int,
        default=256,
        help="Output tokens to generate",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=10,
        help="Number of iterations per batch size (default: 10)",
    )
    parser.add_argument(
        "--output",
        default="results/benchmark.json",
        help="Output JSON path",
    )
    parser.add_argument(
        "--warmup",
        action="store_true",
        default=True,
        help="Run 2 discarded warmup requests before timing",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    # Determine backend
    if args.dry_run:
        backend_name = "dry-run"
    else:
        backend_name = args.backend

    if backend_name not in BACKEND_REGISTRY:
        print(f"[error] Unknown backend: {backend_name}")
        print(f"Available: {list(BACKEND_REGISTRY.keys())}")
        return 1

    # Instantiate backend
    if backend_name == "dry-run":
        backend = DryRunBackend(model=args.model, quantization=args.quantization)
    else:
        backend_class = BACKEND_REGISTRY[backend_name]
        backend = backend_class(
            model=args.model, quantization=args.quantization
        )

    print(f"[info] Backend: {backend_name}")
    print(f"[info] Model: {args.model}")
    print(f"[info] Quantization: {args.quantization}")
    print(f"[info] Hardware: {backend.hardware}")
    print(f"[info] Batch sizes: {args.batches}")
    print(f"[info] Input len: {args.input_len}, Output len: {args.output_len}")
    print(f"[info] Iterations per batch: {args.iterations}")
    print(f"[info] Warmup: 2 discarded requests before timing")
    print()

    # Log metadata
    metadata: dict[str, Any] = {
        "backend": backend_name,
        "model": args.model,
        "quantization": args.quantization,
        "hardware": backend.hardware,
        "input_len": args.input_len,
        "output_len": args.output_len,
        "batches": args.batches,
        "iterations": args.iterations,
        "warmup_requests": 2 if args.warmup else 0,
        "timestamp": time.time(),
    }
    if hasattr(backend, "_ollama_num_parallel"):
        metadata["ollama_num_parallel"] = backend._ollama_num_parallel
    if hasattr(backend, "_vcpu_count"):
        metadata["vcpu_count"] = backend._vcpu_count
    if hasattr(backend, "_ram_gb"):
        metadata["ram_gb"] = round(backend._ram_gb, 2)

    print(f"[info] Metadata: {json.dumps(metadata, indent=2)}")
    print()

    if args.warmup and backend_name != "dry-run":
        print("[info] Running 2 discarded warmup requests (max_tokens=16)...")
        try:
            backend.warmup(input_len=args.input_len, output_len=16)
            print("[info] Warmup complete.")
        except Exception as exc:
            print(f"[warn] Warmup failed: {exc}")
        print()

    results: list[BenchmarkResult] = []

    for batch_size in args.batches:
        print(f"[bench] batch_size={batch_size} ... ", end="", flush=True)
        try:
            result = backend.benchmark(
                batch_size=batch_size,
                input_len=args.input_len,
                output_len=args.output_len,
                iterations=args.iterations,
            )
            results.append(result)
            print(
                f"TTFT={result.ttft_ms:.1f}ms (P50={result.ttft_p50_ms:.1f}, "
                f"P95={result.ttft_p95_ms:.1f}, P99={result.ttft_p99_ms:.1f}) "
                f"TPOT={result.tpot_ms:.1f}ms "
                f"PerSeq={result.per_seq_tok_per_sec:.1f}tok/s "
                f"System={result.system_throughput_tok_per_sec:.1f}tok/s "
                f"CPU={result.cpu_util_pct}% RSS={result.peak_ram_mb}MB"
            )
        except Exception as exc:
            print(f"FAILED: {exc}")

    # Save results
    save_json(results, Path(args.output))
    print()
    print(f"[info] Results saved to {args.output}")
    print(f"[info] Caption: {generate_html_caption()}")
    print()
    print("[info] To build the dashboard:")
    print(f"    python scripts/build_dashboard.py --input results/ --output dashboard/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
