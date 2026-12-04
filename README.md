# llm-inference-bench

Hardware-backed LLM inference benchmarking suite. Measures real Prefill Latency (TTFT), Decode Latency (TPOT), per-sequence vs. system throughput, and hardware stall % across batch sizes and backends (Ollama streaming, HuggingFace + CUDA, dry-run CI).

## Why this exists

Most junior resumes show synthetic benchmarks, wrapper apps, or naive PyTorch scripts that fail in production. This suite measures **actual hardware behavior** — real wall-clock TTFT/TPOT from live model inference, real GPU utilization and VRAM growth, and accurate per-sequence vs. system throughput math. Built to match what AI Systems teams at Samsung Semiconductor, hyperscalers, and LLM inference infra teams actually pay for.

## What it measures

| Metric | Definition |
|--------|------------|
| TTFT (ms) | Time from request start to first streamed token chunk (prefill latency) |
| TPOT (ms/tok) | Mean inter-token latency across output tokens (decode latency) |
| Per-Seq tok/s | 1000 / TPOT_ms — throughput for a single sequence |
| System Throughput (tok/s) | (batch_size × output_tokens) / total_decode_time_s |
| GPU Stall % | % time GPU is idle/stalled during prefill vs decode |
| Peak VRAM / RAM | Maximum memory consumed during the benchmark |
| KV-Cache Growth | Memory growth across batch sizes 1 → 4 → 8 |

## Backends

| Backend | Flag | What it measures | Best for |
|---------|------|------------------|----------|
| Ollama | `--backend ollama` | Real streaming inference via `http://localhost:11434/api/generate` | Local quantized models (llama3.2:3b, qwen2.5:7b) |
| HF-CUDA | `--backend hf-cuda` | PyTorch + Transformers + `torch.cuda.Event` timing + pynvml | Google Colab T4, production GPU servers |
| Dry-run | `--dry-run` | Synthetic CI test flag — no model, no hardware | CI pipelines, smoke tests |

## Quick start

### Prerequisites

```bash
pip install -r requirements.txt
```

### Ollama backend (local, works now)

```bash
# Start Ollama and pull a model
ollama serve &
ollama pull llama3.2:3b

# Benchmark across batch sizes 1, 4, 8
python bench.py --backend ollama --model llama3.2:3b --batches 1 4 8 --output results/ollama_llama32.json

# Generate the GitHub Pages dashboard
python scripts/build_dashboard.py --input results/ --output dashboard/

# View locally
open dashboard/index.html
```

### HF-CUDA backend (Google Colab T4 / GPU server)

```bash
pip install torch transformers pynvml

python bench.py --backend hf-cuda --model meta-llama/Llama-3.2-3B-Instruct --batches 1 4 8 --quantization FP16 --output results/hf_llama32.json
```

### Dry-run (CI smoke test)

```bash
python bench.py --dry-run --batches 1 4 8 --output results/dry_run.json
```

## Reproduction commands (exact)

```bash
# Ollama — real quantized model, local
python bench.py --backend ollama --model llama3.2:3b --batches 1 4 8 --output results/ollama_llama32_3b.json

# Ollama — larger model
python bench.py --backend ollama --model qwen2.5:7b --batches 1 4 8 --output results/ollama_qwen25_7b.json

# HF-CUDA — Colab T4, FP16
python bench.py --backend hf-cuda --model meta-llama/Llama-3.2-3B-Instruct --quantization FP16 --batches 1 4 8 --output results/hf_llama32_fp16.json

# HF-CUDA — Colab T4, INT8
python bench.py --backend hf-cuda --model meta-llama/Llama-3.2-3B-Instruct --quantization INT8 --batches 1 4 8 --output results/hf_llama32_int8.json
```

## Engineering analysis: why TPOT degrades as KV-cache grows

During **prefill** (compute-bound), the GPU processes the entire input prompt in parallel across all layers. TTFT scales roughly linearly with input length but is bounded by TFLOPS.

During **decode** (memory-bandwidth-bound), each new token requires:
1. Reading the full KV-cache for all previous tokens across all layers
2. Computing attention over the full history
3. Appending the new key/value to the cache

As batch size grows from 1 → 4 → 8:
- KV-cache size grows linearly with `batch_size × seq_len × num_layers × head_dim`
- Memory bandwidth becomes the bottleneck, not compute
- TPOT increases because each token must read a larger cache from VRAM
- System throughput (total tok/s) still increases because multiple sequences decode in parallel, but per-sequence tok/s drops

This is the **prefill vs. decode trade-off** that production LLM serving systems (vLLM, SGLang, TGI) manage through continuous batching, PagedAttention, and KV-cache offloading.

## Project structure

```
llm-inference-bench/
├── bench.py                 # Main benchmark entry point (ollama / hf-cuda / dry-run)
├── requirements.txt
├── .gitignore
├── SESSION_BRIEF.md         # Project memory context
├── src/
│   ├── __init__.py
│   ├── backends/
│   │   ├── __init__.py
│   │   ├── base.py          # Abstract backend interface
│   │   ├── ollama.py        # Ollama streaming backend (real TTFT/TPOT)
│   │   ├── hf_cuda.py       # HF + CUDA backend (torch.cuda.Event + pynvml)
│   │   └── dry_run.py       # CI dry-run backend
│   ├── metrics.py           # Throughput math: per-seq vs system throughput
│   ├── hardware.py          # Hardware detection (CPU, RAM, GPU, VRAM)
│   └── report.py            # JSON + HTML report generation
├── dashboard/
│   └── index.html           # GitHub Pages dashboard (filters + prefill/decode curves)
├── scripts/
│   └── build_dashboard.py   # Static dashboard generator
├── tests/
│   └── test_metrics.py      # Unit tests for throughput math
├── docs/
│   └── ARCHITECTURE.md
└── examples/
    └── sample_results.json
```

## License

MIT
