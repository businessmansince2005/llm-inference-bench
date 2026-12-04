"""Ollama streaming backend — real wall-clock TTFT/TPOT via HTTP stream.

Hits http://localhost:11434/api/generate with stream=True and measures:
- TTFT: time from request start to first streamed token chunk
- TPOT: mean inter-token latency across output tokens
- Peak RAM (CPU) via psutil
"""

from __future__ import annotations

import time
from typing import Any

import requests

from src.backends.base import Backend, BenchmarkResult
from src.hardware import detect_ram_mb


class OllamaBackend(Backend):
    """Ollama backend for real quantized model inference (llama3.2:3b, qwen2.5:7b, etc.)."""

    BASE_URL = "http://localhost:11434/api/generate"

    def __init__(
        self,
        model: str = "llama3.2:3b",
        quantization: str = "Q4_K_M",
        base_url: str = BASE_URL,
    ) -> None:
        super().__init__(model=model, quantization=quantization)
        self.base_url = base_url

    def _detect_hardware(self) -> str:
        import platform

        return f"{platform.system()} {platform.machine()} CPU/RAM"

    def warmup(self, input_len: int = 64, output_len: int = 32) -> None:
        """Load model into Ollama memory with a small request."""
        try:
            payload = {
                "model": self.model,
                "prompt": "Warmup: " + "x" * input_len,
                "stream": True,
                "options": {"num_predict": output_len, "temperature": 0.0},
            }
            with requests.post(self.base_url, json=payload, stream=True, timeout=120) as r:
                r.raise_for_status()
                for _ in r.iter_lines():
                    pass
        except requests.RequestException as exc:
            print(f"[warn] Ollama warmup failed: {exc}")

    def benchmark(
        self,
        batch_size: int,
        input_len: int,
        output_len: int,
    ) -> BenchmarkResult:
        """Run a single Ollama benchmark.

        Note: Ollama processes one request at a time per model instance.
        For batch simulation, we run `batch_size` sequential requests and
        aggregate: TTFT = mean of individual TTFTs, TPOT = mean inter-token
        latency, system throughput = total tokens / total wall time.
        """

        import psutil

        process = psutil.Process()
        peak_ram = process.memory_info().rss / (1024 * 1024)

        prompt = "Benchmark: " + "x" * input_len

        total_wall_start = time.perf_counter()
        all_ttfts: list[float] = []
        all_tpots: list[float] = []
        total_output_tokens = 0

        for _ in range(batch_size):
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": True,
                "options": {
                    "num_predict": output_len,
                    "temperature": 0.0,
                    "seed": 42,
                },
            }

            req_start = time.perf_counter()
            first_token_time: float | None = None
            token_times: list[float] = []
            token_count = 0
            last_token_time = req_start

            try:
                with requests.post(
                    self.base_url, json=payload, stream=True, timeout=300
                ) as r:
                    r.raise_for_status()
                    for line in r.iter_lines():
                        if not line:
                            continue
                        now = time.perf_counter()
                        if first_token_time is None:
                            first_token_time = now
                        else:
                            token_times.append(now - last_token_time)
                        last_token_time = now
                        token_count += 1

                if first_token_time is not None:
                    ttft = (first_token_time - req_start) * 1000.0
                    all_ttfts.append(ttft)

                if token_times:
                    mean_tpot = (sum(token_times) / len(token_times)) * 1000.0
                    all_tpots.append(mean_tpot)

                total_output_tokens += token_count

            except requests.RequestException as exc:
                print(f"[warn] Ollama request failed: {exc}")
                total_output_tokens += token_count

            # Track peak RAM
            current_ram = process.memory_info().rss / (1024 * 1024)
            if current_ram > peak_ram:
                peak_ram = current_ram

        total_wall_s = time.perf_counter() - total_wall_start

        mean_ttft = sum(all_ttfts) / len(all_ttfts) if all_ttfts else 0.0
        mean_tpot = sum(all_tpots) / len(all_tpots) if all_tpots else 0.0

        # Per-seq throughput: 1000 / TPOT_ms
        per_seq_tok_per_sec = 1000.0 / mean_tpot if mean_tpot > 0 else 0.0

        # System throughput: (batch_size * output_tokens) / total_decode_time_s
        system_throughput = (
            (batch_size * total_output_tokens) / total_wall_s if total_wall_s > 0 else 0.0
        )

        # GPU stall % proxy: CPU idle during inference (no GPU on this backend)
        # Use CPU percent as a stall proxy — high CPU = GPU would be stalled waiting
        cpu_pct = psutil.cpu_percent(interval=0.1)
        gpu_stall_pct = min(cpu_pct, 100.0)

        return BenchmarkResult(
            backend="ollama",
            model=self.model,
            quantization=self.quantization,
            hardware=self.hardware,
            batch_size=batch_size,
            input_len=input_len,
            output_len=output_len,
            ttft_ms=mean_ttft,
            tpot_ms=mean_tpot,
            per_seq_tok_per_sec=per_seq_tok_per_sec,
            system_throughput_tok_per_sec=system_throughput,
            gpu_stall_pct=round(gpu_stall_pct, 2),
            peak_vram_mb=None,
            peak_ram_mb=round(peak_ram, 2),
            kv_cache_mb=None,
            timestamp=time.time(),
        )
