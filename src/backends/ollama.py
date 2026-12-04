"""Ollama streaming backend — real wall-clock TTFT/TPOT via HTTP stream.

Hits http://localhost:11434/api/generate with stream=True and measures:
- TTFT: time from request start to first streamed token chunk
- TPOT: mean inter-token latency across output tokens
- Peak RAM (CPU) via the running ollama/ollama_llama_server process RSS
"""

from __future__ import annotations

import time
from typing import Any

import psutil
import requests

from src.backends.base import Backend, BenchmarkResult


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

    def _find_ollama_process(self) -> psutil.Process | None:
        """Find the running ollama server/runner process for RAM tracking.

        Returns the ollama process with the highest RSS (typically the
        ollama runner that holds model weights in VRAM/RAM).
        """
        best_proc: psutil.Process | None = None
        best_rss = 0.0
        for proc in psutil.process_iter(["name", "cmdline"]):
            try:
                name = (proc.info.get("name") or "").lower()
                cmdline = " ".join(proc.info.get("cmdline") or []).lower()
                if "ollama" in name or "ollama" in cmdline:
                    rss = proc.memory_info().rss
                    if rss > best_rss:
                        best_rss = rss
                        best_proc = proc
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        return best_proc

    def warmup(self, input_len: int = 64, output_len: int = 16) -> None:
        """Mandatory warmup: send 1 unmeasured request (max_tokens=16) to load
        model weights from disk into RAM/VRAM before timing begins."""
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
        latency, system throughput over decode phase only.
        """

        ollama_proc = self._find_ollama_process()
        peak_ram = (
            ollama_proc.memory_info().rss / (1024 * 1024) if ollama_proc else 0.0
        )

        prompt = "Benchmark: " + "x" * input_len

        total_wall_start = time.perf_counter()
        all_ttfts: list[float] = []
        all_tpots: list[float] = []
        total_output_tokens = 0
        total_decode_time_s = 0.0  # Decode phase only (excludes TTFT/prefill)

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
                    # Decode time = sum of inter-token latencies (exclude TTFT)
                    total_decode_time_s += sum(token_times)

                total_output_tokens += token_count

            except requests.RequestException as exc:
                print(f"[warn] Ollama request failed: {exc}")
                total_output_tokens += token_count

            # Track peak RAM via ollama server process (not the Python client)
            if ollama_proc:
                try:
                    current_ram = ollama_proc.memory_info().rss / (1024 * 1024)
                    if current_ram > peak_ram:
                        peak_ram = current_ram
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass

        total_wall_s = time.perf_counter() - total_wall_start

        mean_ttft = sum(all_ttfts) / len(all_ttfts) if all_ttfts else 0.0
        mean_tpot = sum(all_tpots) / len(all_tpots) if all_tpots else 0.0

        # Per-seq throughput: 1000 / TPOT_ms
        per_seq_tok_per_sec = 1000.0 / mean_tpot if mean_tpot > 0 else 0.0

        # System throughput over decode phase only:
        # (batch_size * output_tokens) / decode_time_s
        # At batch=1: system == per-seq (physically accurate for sequential Ollama)
        system_throughput = (
            (batch_size * total_output_tokens) / total_decode_time_s
            if total_decode_time_s > 0
            else 0.0
        )

        # GPU Stall % is N/A on CPU-only Ollama hosts — no GPU to stall
        gpu_stall_pct: float | None = None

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
            gpu_stall_pct=gpu_stall_pct,
            peak_vram_mb=None,
            peak_ram_mb=round(peak_ram, 2) if peak_ram > 0 else None,
            kv_cache_mb=None,
            timestamp=time.time(),
        )
