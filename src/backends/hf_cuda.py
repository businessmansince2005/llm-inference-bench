"""HF-CUDA backend — PyTorch + HuggingFace Transformers on CUDA.

Designed for Google Colab T4 and production GPU servers. Measures:
- TTFT/TPOT via torch.cuda.Event(enable_timing=True) around prefill and decode
- GPU utilization, peak VRAM (MB) via pynvml
- KV-cache memory growth across batch sizes
- Real GPU stall percentage
"""

from __future__ import annotations

import time
from typing import Any

from src.backends.base import Backend, BenchmarkResult


class HFCUDABackend(Backend):
    """HuggingFace Transformers + CUDA backend for real GPU-backed benchmarks."""

    def __init__(
        self,
        model: str = "meta-llama/Llama-3.2-3B-Instruct",
        quantization: str = "FP16",
        device: str = "cuda",
    ) -> None:
        super().__init__(model=model, quantization=quantization)
        self.device = device
        self._model = None
        self._tokenizer = None

    def _detect_hardware(self) -> str:
        try:
            import torch

            if not torch.cuda.is_available():
                return "CPU (CUDA unavailable)"
            props = torch.cuda.get_device_properties(0)
            return f"NVIDIA {props.name} {props.total_memory // (1024**2)}GB"
        except ImportError:
            return "CPU (torch not installed)"

    def _load_model(self) -> None:
        """Lazy-load model and tokenizer."""
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = (
            torch.float16
            if self.quantization in ("FP16", "F16")
            else torch.bfloat16
            if self.quantization == "BF16"
            else torch.float32
        )

        self._tokenizer = AutoTokenizer.from_pretrained(self.model)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model,
            torch_dtype=dtype,
            device_map="auto",
        )
        self._model.eval()

    def warmup(self, input_len: int = 64, output_len: int = 32) -> None:
        """Warmup: run one prefill+decode to load model and allocate KV-cache."""
        self._load_model()
        inputs = self._tokenizer("Warmup: " + "x" * input_len, return_tensors="pt").to(
            self.device
        )
        with torch.no_grad():
            _ = self._model.generate(
                **inputs,
                max_new_tokens=output_len,
                do_sample=False,
                use_cache=True,
            )
        torch.cuda.synchronize()

    def benchmark(
        self,
        batch_size: int,
        input_len: int,
        output_len: int,
    ) -> BenchmarkResult:
        """Run a single HF-CUDA benchmark with real CUDA event timing."""

        import pynvml
        import torch

        self._load_model()

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)

        # Record initial VRAM
        info_before = pynvml.nvmlDeviceGetMemoryInfo(handle)
        peak_vram_mb = info_before.used / (1024 * 1024)

        prompts = ["Benchmark: " + "x" * input_len] * batch_size
        inputs = self._tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True
        ).to(self.device)

        # Prefill timing: encode the full prompt
        prefill_start = torch.cuda.Event(enable_timing=True)
        prefill_end = torch.cuda.Event(enable_timing=True)

        # Decode timing: per-token generation
        decode_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

        torch.cuda.synchronize()
        prefill_start.record()

        with torch.no_grad():
            # Prefill: forward pass on the full prompt
            outputs = self._model(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                use_cache=True,
            )
            past_key_values = outputs.past_key_values

            prefill_end.record()
            torch.cuda.synchronize()
            ttft_ms = prefill_start.elapsed_time(prefill_end)

            # Decode: generate tokens one at a time, timing each
            token_times_ms: list[float] = []
            current_input = outputs.logits[:, -1:, :].argmax(dim=-1)

            for _ in range(output_len - 1):
                tok_start = torch.cuda.Event(enable_timing=True)
                tok_end = torch.cuda.Event(enable_timing=True)
                tok_start.record()

                with torch.no_grad():
                    out = self._model(
                        input_ids=current_input,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                past_key_values = out.past_key_values
                current_input = out.logits[:, -1:, :].argmax(dim=-1)

                tok_end.record()
                torch.cuda.synchronize()
                token_times_ms.append(tok_start.elapsed_time(tok_end))

        # Track peak VRAM during/after
        info_after = pynvml.nvmlDeviceGetMemoryInfo(handle)
        peak_vram_mb = max(peak_vram_mb, info_after.used / (1024 * 1024))

        # GPU utilization sample
        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            gpu_util_pct = util.gpu
        except Exception:
            gpu_util_pct = 0.0

        pynvml.nvmlShutdown()

        # Compute metrics
        mean_tpot = sum(token_times_ms) / len(token_times_ms) if token_times_ms else 0.0

        # Per-seq throughput: 1000 / TPOT_ms
        per_seq_tok_per_sec = 1000.0 / mean_tpot if mean_tpot > 0 else 0.0

        # System throughput: (batch_size * output_tokens) / total_decode_time_s
        total_decode_s = sum(token_times_ms) / 1000.0 if token_times_ms else 0.0
        total_output_tokens = batch_size * output_len
        system_throughput = (
            total_output_tokens / total_decode_s if total_decode_s > 0 else 0.0
        )

        # GPU stall %: 100 - GPU util (when GPU not busy, it's stalled)
        gpu_stall_pct = max(0.0, 100.0 - gpu_util_pct)

        # KV-cache estimate (approximate)
        # Rough: batch_size * seq_len * num_layers * head_dim * num_heads * 2 (k+v) * 2 bytes (fp16)
        try:
            config = self._model.config
            num_layers = config.num_hidden_layers
            num_heads = config.num_attention_heads
            head_dim = config.hidden_size // num_heads
            seq_len = input_len + output_len
            kv_cache_mb = (
                batch_size
                * seq_len
                * num_layers
                * num_heads
                * head_dim
                * 2
                * 2
            ) / (1024 * 1024)
        except Exception:
            kv_cache_mb = None

        return BenchmarkResult(
            backend="hf-cuda",
            model=self.model,
            quantization=self.quantization,
            hardware=self.hardware,
            batch_size=batch_size,
            input_len=input_len,
            output_len=output_len,
            ttft_ms=ttft_ms,
            tpot_ms=mean_tpot,
            per_seq_tok_per_sec=per_seq_tok_per_sec,
            system_throughput_tok_per_sec=system_throughput,
            gpu_stall_pct=round(gpu_stall_pct, 2),
            peak_vram_mb=round(peak_vram_mb, 2),
            peak_ram_mb=None,
            kv_cache_mb=round(kv_cache_mb, 2) if kv_cache_mb else None,
            timestamp=time.time(),
        )
