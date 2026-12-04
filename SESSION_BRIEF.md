# SESSION_BRIEF — llm-inference-bench

## Identity
- Path: /home/ubuntu/llm-inference-bench
- GitHub repo: https://github.com/businessmansince2005/llm-inference-bench
- GitHub Pages URL: https://businessmansince2005.github.io/llm-inference-bench/
- Status: active
- Last updated: 2026-12-04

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
- TTFT: measured per backend per batch size
- TPOT: measured per backend per batch size
- Per-Seq tok/s: 1000 / TPOT_ms
- System Throughput: (batch_size × output_tokens) / total_decode_time_s
- GPU Stall %: from pynvml or CPU idle proxy
- Peak VRAM / RAM: tracked per run

## Stale Flags
- needs_rescan: false
