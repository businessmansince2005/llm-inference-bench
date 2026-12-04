# SESSION_BRIEF — llm-inference-bench

## Identity
- Path: /home/ubuntu/llm-inference-bench
- GitHub repo: https://github.com/businessmansince2005/llm-inference-bench
- GitHub Pages URL: https://businessmansince2005.github.io/llm-inference-bench/
- Status: deployed (production-grade)
- Last updated: 2026-12-04 (production telemetry: N=10 iterations, P50/P95/P99, decode-window math, dry-run filtered, CPU metrics, context-length sweep, methodology drawer)

## Entry Points
- Main: bench.py (--backend ollama | hf-cuda | --dry-run)
- Dashboard: dashboard/index.html (GitHub Pages, interactive filters + prefill/decode curves + methodology drawer)
- Builder: scripts/build_dashboard.py
- Tests: tests/test_metrics.py

## Key Files & Purpose
| File | Purpose |
|------|---------|
| bench.py | Main benchmark entry point with backend dispatch, metadata logging |
| src/backends/base.py | Abstract backend interface, BenchmarkResult dataclass, percentile() |
| src/backends/ollama.py | Ollama streaming backend — 2x warmup, N=10 iterations, P50/P95/P99, CPU metrics |
| src/backends/hf_cuda.py | HF + CUDA backend — torch.cuda.Event + pynvml |
| src/backends/dry_run.py | CI dry-run backend (hidden from default UI) |
| src/metrics.py | Throughput math: per-seq vs system (same decode window) |
| src/hardware.py | Hardware detection (CPU, RAM, GPU, VRAM) |
| src/report.py | JSON + HTML report generation |
| dashboard/index.html | Interactive dashboard: filters, charts, GPU/CPU column toggling, methodology drawer |
| scripts/build_dashboard.py | Static dashboard generator with dynamic column hiding |
| tests/test_metrics.py | Unit tests for throughput math |

## Architecture Notes
- Stack: Python 3.12, requests, pyyaml, psutil, Chart.js (dashboard)
- Deploy: GitHub Pages (static dashboard)
- Backends: Ollama (streaming HTTP), HF-CUDA (PyTorch + pynvml), dry-run (CI, hidden by default)
- Key design decisions:
  - Real wall-clock measurements only; no synthetic latency in default UI
  - Dry-run results hidden by default (?ci=1 query flag to show)
  - GPU columns hidden on CPU-only hardware; CPU metrics shown instead
  - Per-Seq and System tok/s use same decode window (equal at Batch=1)
  - N=10 iterations with P50/P95/P99 for tail latency visibility
  - Context-length sweep demonstrates compute-bound prefill vs memory-bandwidth-bound decode

## Open Tasks / Next Steps
1. Test hf_cuda backend on Colab T4 (GPU columns)
2. Add CI workflow for dry-run smoke tests
3. Add more quantization options (Q4_K_M, Q8_0, FP16, INT8)
4. Add more context-length points (1024, 4096)

## Benchmarks / Metrics (Ollama llama3.2:3b, Q4_K_M, Linux aarch64 CPU/RAM)
- batch=1, input=512: TTFT=955ms (P50=375, P95=3568, P99=5644), TPOT=128ms, PerSeq=43.4, System=43.4, RSS=2485MB
- batch=4, input=512: TTFT=372ms, TPOT=131ms, PerSeq=10.7, System=42.6, RSS=2500MB
- batch=8, input=512: TTFT=798ms, TPOT=132ms, PerSeq=5.3, System=42.3, RSS=2517MB
- batch=1, input=2048: TTFT=4785ms (P50=385, P95=17988, P99=21508), TPOT=135ms, PerSeq=37.1, System=37.1, RSS=2555MB
- TTFT scales ~5x from 512→2048 input (compute-bound prefill); TPOT stable (memory-bound decode)
- Per-Seq === System at batch=1 ✅
- GPU columns hidden (CPU-only host) ✅

## Stale Flags
- needs_rescan: false
