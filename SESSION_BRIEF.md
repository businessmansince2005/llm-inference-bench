# SESSION_BRIEF — llm-inference-bench

## Identity
- Path: /home/ubuntu/llm-inference-bench
- GitHub repo: https://github.com/businessmansince2005/llm-inference-bench
- GitHub Pages URL: https://businessmansince2005.github.io/llm-inference-bench/
- Status: deployed
- Last updated: 2026-12-04 (refactored with real Ollama backend, fixed throughput math, neutral caption, GitHub Pages deployed with .nojekyll + root index.html)

## Entry Points
- Main: bench.py (--backend ollama | hf-cuda | --dry-run)
- Dashboard: dashboard/index.html (GitHub Pages, interactive filters + prefill/decode curves)
- Builder: scripts/build_dashboard.py
- Tests: tests/test_metrics.py

## Key Files & Purpose
| File | Purpose |
|------|---------|
| bench.py | Main benchmark entry point with backend dispatch |
| src/backends/base.py | Abstract backend interface |
| src/backends/ollama.py | Ollama streaming backend — real TTFT/TPOT via HTTP stream |
| src/backends/hf_cuda.py | HF + CUDA backend — torch.cuda.Event + pynvml |
| src/backends/dry_run.py | CI dry-run backend |
| src/metrics.py | Throughput math: per-seq vs system throughput |
| src/hardware.py | Hardware detection (CPU, RAM, GPU, VRAM) |
| src/report.py | JSON + HTML report generation |
| dashboard/index.html | Interactive dashboard with backend/hardware filters |
| scripts/build_dashboard.py | Static dashboard generator |
| tests/test_metrics.py | Unit tests for throughput math |

## Architecture Notes
- Stack: Python 3.12, requests, pyyaml, psutil, Chart.js (dashboard)
- Deploy: GitHub Pages (static dashboard)
- Backends: Ollama (streaming HTTP), HF-CUDA (PyTorch + pynvml), dry-run (CI)
- Key design decisions: Real wall-clock measurements only; no synthetic latency; separate per-seq vs system throughput

## Open Tasks / Next Steps
1. Run ollama backend against local llama3.2:3b and publish results
2. Test hf_cuda backend on Colab T4
3. Add CI workflow for dry-run smoke tests
4. Add more quantization options (Q4_K_M, Q8_0, FP16, INT8)

## Benchmarks / Metrics
- Ollama llama3.2:3b (Q4_K_M), batch=1: TTFT=6254ms (cold), TPOT=131.9ms, PerSeq=7.6 tok/s, System=3.8 tok/s
- Ollama llama3.2:3b (Q4_K_M), batch=4: TTFT=374.9ms (warm), TPOT=132.1ms, PerSeq=7.6 tok/s, System=29.1 tok/s
- Ollama llama3.2:3b (Q4_K_M), batch=8: TTFT=396.8ms, TPOT=139.0ms, PerSeq=7.2 tok/s, System=55.4 tok/s
- System throughput scales with batch (3.8 → 29.1 → 55.4 tok/s); per-seq stays ~7.6 tok/s (memory-bound decode)

## Stale Flags
- needs_rescan: false
