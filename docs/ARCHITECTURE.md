# Architecture

## Backends

| Backend | File | What it measures |
|---------|------|------------------|
| Ollama | `src/backends/ollama.py` | Real streaming TTFT/TPOT via `http://localhost:11434/api/generate` with `stream=True` |
| HF-CUDA | `src/backends/hf_cuda.py` | PyTorch + Transformers + `torch.cuda.Event(enable_timing=True)` + pynvml for GPU util/VRAM |
| Dry-run | `src/backends/dry_run.py` | CI smoke test — synthetic values, no model, no hardware |

## Throughput Math

Two distinct metrics (see `src/metrics.py`):

- **Per-Seq tok/s** = `1000 / TPOT_ms` — throughput for ONE sequence decoding
- **System Throughput** = `(batch_size × output_tokens) / total_decode_time_s` — total tokens/sec across all sequences

As batch size grows: per-seq tok/s drops (KV-cache grows, memory-bandwidth-bound) while system throughput rises (parallel decode). This is the core prefill-vs-decode trade-off.

## Hardware Metrics

- **GPU Stall %** = `100 - GPU util` (from pynvml) — how often the GPU is idle/stalled
- **Peak VRAM / RAM** — max memory consumed during the benchmark
- **KV-Cache MB** — estimated from model config: `batch × seq × layers × heads × head_dim × 2 (k+v) × bytes`

## Dashboard

`dashboard/index.html` — static GitHub Pages site with:
- Interactive filters by Backend / Hardware / Quantization
- Prefill (TTFT) vs Decode (TPOT) latency curve across batch sizes 1→4→8
- Per-Seq vs System throughput comparison
- Data table with all metrics

## Data Flow

```
bench.py  -->  Backend.benchmark()  -->  BenchmarkResult  -->  save_json()
                                                      -->
                                               build_dashboard.py  -->  dashboard/index.html
```
