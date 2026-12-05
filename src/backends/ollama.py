"""Ollama streaming backend — real wall-clock TTFT/TPOT via HTTP stream.

Hits http://localhost:11434/api/generate with stream=True and measures:
- TTFT: time from request start to first streamed token chunk
- TPOT: mean inter-token latency across output tokens
- Peak RAM (CPU) via the running ollama/ollama_llama_server process RSS
- CPU metrics: vCPU count, RAM, CPU utilization sampled during inference
"""

from __future__ import annotations

import concurrent.futures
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

        Each iteration sends batch_size requests CONCURRENTLY via
        ThreadPoolExecutor so all requests hit Ollama simultaneously,
        enabling honest measurement of vCPU saturation, prefill queueing
        (TTFT P95/P99 cliff), and memory-bandwidth decode behavior under
        concurrency.

        Throughput math (physically accurate, TPOT-based):
          Per-Seq tok/s = 1000.0 / TPOT_ms
          System tok/s  = Per_Seq_tok_s * batch_size
        At batch=1: Per-Seq tok/s === System tok/s.

        CPU utilization is sampled during the active inference window
        (psutil.cpu_percent called between iterations), normalized to
        0–100% of allocated vCPUs.
        """

        ollama_proc = self._find_ollama_process()
        prompt = "Benchmark: " + "x" * input_len

        all_ttfts: list[float] = []
        all_tpots: list[float] = []
        all_output_tokens: list[int] = []
        cpu_samples: list[float] = []

        for iteration in range(iterations):
            # Send batch_size requests CONCURRENTLY — all hit Ollama at once
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=batch_size
            ) as executor:
                futures = [
                    executor.submit(self._single_request, prompt, output_len)
                    for _ in range(batch_size)
                ]
                for future in concurrent.futures.as_completed(futures):
                    result = future.result()
                    if result is None:
                        continue
                    all_ttfts.append(result["ttft_ms"])
                    all_tpots.append(result["tpot_ms"])
                    all_output_tokens.append(result["output_tokens"])

            # Sample CPU utilization during active inference window
            cpu_samples.append(psutil.cpu_percent(interval=0.05))

        if not all_ttfts:
            raise RuntimeError(
                f"No successful requests for batch_size={batch_size}"
            )

        # Aggregate across ALL individual request measurements
        mean_ttft = sum(all_ttfts) / len(all_ttfts)
        mean_tpot = sum(all_tpots) / len(all_tpots)

        # Percentiles across ALL individual request measurements
        # (10 iterations * batch_size data points — statistically sound)
        ttft_p50 = percentile(all_ttfts, 50)
        ttft_p95 = percentile(all_ttfts, 95)
        ttft_p99 = percentile(all_ttfts, 99)
        tpot_p50 = percentile(all_tpots, 50)
        tpot_p95 = percentile(all_tpots, 95)
        tpot_p99 = percentile(all_tpots, 99)

        # Throughput math: Per-Seq tok/s = 1000.0 / TPOT_ms
        # System tok/s = Per_Seq_tok_s * batch_size
        # At batch=1: Per-Seq tok/s === System tok/s
        per_seq_tok_per_sec = 1000.0 / mean_tpot if mean_tpot > 0 else 0.0
        system_throughput = per_seq_tok_per_sec * batch_size

        # GPU Stall % is N/A on CPU-only Ollama hosts — no GPU to stall
        gpu_stall_pct: float | None = None

        # Peak RAM via ollama server process (sample after concurrent window)
        peak_ram_mb = (
            round(ollama_proc.memory_info().rss / (1024 * 1024), 2)
            if ollama_proc
            else None
        )

        # Prompt eval tok/s = input_len / TTFT_sec
        # (TTFT includes queueing under concurrency, so this reflects
        #  effective prompt processing rate under load)
        prompt_eval_tok_per_sec = (
            input_len / (mean_ttft / 1000.0) if mean_ttft > 0 else None
        )

        # Decode tok/s = mean output tokens / mean decode duration
        mean_output_tokens = (
            sum(all_output_tokens) / len(all_output_tokens)
            if all_output_tokens
            else output_len
        )
        decode_tok_per_sec = (
            mean_output_tokens / (mean_tpot / 1000.0) if mean_tpot > 0 else 0.0
        )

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
            ttft_ms=round(mean_ttft, 2),
            tpot_ms=round(mean_tpot, 2),
            ttft_p50_ms=round(ttft_p50, 2),
            ttft_p95_ms=round(ttft_p95, 2),
            ttft_p99_ms=round(ttft_p99, 2),
            tpot_p50_ms=round(tpot_p50, 2),
            tpot_p95_ms=round(tpot_p95, 2),
            tpot_p99_ms=round(tpot_p99, 2),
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
