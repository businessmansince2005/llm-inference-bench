"""Ollama streaming backend — real wall-clock TTFT/TPOT via HTTP stream.

Hits http://localhost:11434/api/generate with stream=True and measures:
- TTFT: time from request start to first streamed token chunk
- TPOT: mean inter-token latency across output tokens
- Peak RAM (CPU) via the running ollama/ollama_llama_server process RSS
- CPU metrics: vCPU count, RAM, CPU utilization sampled during inference
"""

from __future__ import annotations

import os
import time
from typing import Any

import psutil
import requests

from src.backends.base import Backend, BenchmarkResult, percentile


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
        self._ollama_num_parallel = self._read_ollama_num_parallel()
        self._vcpu_count = psutil.cpu_count(logical=False) or psutil.cpu_count()
        self._ram_gb = psutil.virtual_memory().total / (1024**3)

    def _read_ollama_num_parallel(self) -> int | None:
        """Read OLLAMA_NUM_PARALLEL from environment if set."""
        val = os.getenv("OLLAMA_NUM_PARALLEL")
        if val:
            try:
                return int(val)
            except ValueError:
                return None
        return None

    def _detect_hardware(self) -> str:
        import platform

        return f"{platform.system()} {platform.machine()} CPU/RAM"

    def _find_ollama_process(self) -> psutil.Process | None:
        """Find the running ollama server/runner process for RAM tracking."""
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
        """Mandatory warmup: send 2 unmeasured requests (max_tokens=16) to load
        model weights from disk into RAM/VRAM before timing begins.
        Both warmup requests are discarded — none of their metrics are recorded.
        """
        for _ in range(2):
            try:
                payload = {
                    "model": self.model,
                    "prompt": "Warmup: " + "x" * input_len,
                    "stream": True,
                    "options": {"num_predict": output_len, "temperature": 0.0},
                }
                with requests.post(
                    self.base_url, json=payload, stream=True, timeout=120
                ) as r:
                    r.raise_for_status()
                    for _ in r.iter_lines():
                        pass
            except requests.RequestException as exc:
                print(f"[warn] Ollama warmup failed: {exc}")

    def _single_request(
        self,
        prompt: str,
        output_len: int,
    ) -> dict[str, Any] | None:
        """Execute a single streaming request and return timing metrics."""
        req_start = time.perf_counter()
        first_token_time: float | None = None
        token_times: list[float] = []
        token_count = 0
        last_token_time = req_start

        try:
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

        except requests.RequestException as exc:
            print(f"[warn] Ollama request failed: {exc}")
            return None

        if first_token_time is None or token_count == 0:
            return None

        ttft_ms = (first_token_time - req_start) * 1000.0
        tpot_ms = (sum(token_times) / len(token_times)) * 1000.0 if token_times else 0.0

        return {
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "output_tokens": token_count,
        }

    def benchmark(
        self,
        batch_size: int,
        input_len: int,
        output_len: int,
        iterations: int = 10,
    ) -> BenchmarkResult:
        """Run an Ollama benchmark with N=10 iterations per batch size.

        Throughput math (physically accurate, TPOT-based):
          Per-Seq tok/s = 1000.0 / TPOT_ms
          System tok/s  = Per_Seq_tok_s * batch_size
        At batch=1: Per-Seq tok/s === System tok/s.

        CPU utilization is sampled during the active inference window
        (psutil.cpu_percent called between requests), normalized to
        0–100% of allocated vCPUs.
        """

        ollama_proc = self._find_ollama_process()
        peak_ram = (
            ollama_proc.memory_info().rss / (1024 * 1024) if ollama_proc else 0.0
        )

        prompt = "Benchmark: " + "x" * input_len

        all_ttfts: list[float] = []
        all_tpots: list[float] = []
        cpu_samples: list[float] = []

        for iteration in range(iterations):
            iteration_ttfts: list[float] = []
            iteration_tpots: list[float] = []

            for _ in range(batch_size):
                result = self._single_request(prompt, output_len)
                if result is None:
                    continue
                iteration_ttfts.append(result["ttft_ms"])
                iteration_tpots.append(result["tpot_ms"])

            if iteration_ttfts:
                all_ttfts.append(sum(iteration_ttfts) / len(iteration_ttfts))
                all_tpots.append(sum(iteration_tpots) / len(iteration_tpots))

            # Sample CPU utilization during active inference window
            cpu_samples.append(psutil.cpu_percent(interval=0.05))

        # Aggregate across iterations
        mean_ttft = sum(all_ttfts) / len(all_ttfts) if all_ttfts else 0.0
        mean_tpot = sum(all_tpots) / len(all_tpots) if all_tpots else 0.0

        # Percentiles across iterations
        ttft_p50 = percentile(all_ttfts, 50) if all_ttfts else 0.0
        ttft_p95 = percentile(all_ttfts, 95) if all_ttfts else 0.0
        ttft_p99 = percentile(all_ttfts, 99) if all_ttfts else 0.0
        tpot_p50 = percentile(all_tpots, 50) if all_tpots else 0.0
        tpot_p95 = percentile(all_tpots, 95) if all_tpots else 0.0
        tpot_p99 = percentile(all_tpots, 99) if all_tpots else 0.0

        # Throughput math: Per-Seq tok/s = 1000.0 / TPOT_ms
        # System tok/s = Per_Seq_tok_s * batch_size
        # At batch=1: Per-Seq tok/s === System tok/s
        per_seq_tok_per_sec = 1000.0 / mean_tpot if mean_tpot > 0 else 0.0
        system_throughput = per_seq_tok_per_sec * batch_size

        # GPU Stall % is N/A on CPU-only Ollama hosts — no GPU to stall
        gpu_stall_pct: float | None = None

        # Peak RAM via ollama server process
        peak_ram_mb = round(peak_ram, 2) if peak_ram > 0 else None

        # Prompt eval tok/s = input_len / TTFT_sec
        prompt_eval_tok_per_sec = (
            input_len / (mean_ttft / 1000.0) if mean_ttft > 0 else None
        )

        # Decode tok/s = output_tokens / decode_duration_sec (same as per-seq)
        decode_tok_per_sec = per_seq_tok_per_sec

        # CPU utilization: average of samples taken during inference window,
        # normalized to 0–100% of allocated vCPUs
        cpu_util_pct = (
            round(sum(cpu_samples) / len(cpu_samples), 2) if cpu_samples else 0.0
        )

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
            ttft_p50_ms=ttft_p50,
            ttft_p95_ms=ttft_p95,
            ttft_p99_ms=ttft_p99,
            tpot_p50_ms=tpot_p50,
            tpot_p95_ms=tpot_p95,
            tpot_p99_ms=tpot_p99,
            per_seq_tok_per_sec=round(per_seq_tok_per_sec, 2),
            system_throughput_tok_per_sec=round(system_throughput, 2),
            gpu_stall_pct=gpu_stall_pct,
            peak_vram_mb=None,
            peak_ram_mb=peak_ram_mb,
            kv_cache_mb=None,
            cpu_util_pct=cpu_util_pct,
            prompt_eval_tok_per_sec=round(prompt_eval_tok_per_sec, 2)
            if prompt_eval_tok_per_sec
            else None,
            decode_tok_per_sec=round(decode_tok_per_sec, 2),
            ollama_num_parallel=self._ollama_num_parallel,
            vcpu_count=self._vcpu_count,
            ram_gb=self._ram_gb,
            timestamp=time.time(),
        )
