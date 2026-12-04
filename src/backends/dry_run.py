"""Dry-run backend — CI smoke test flag only. No model, no hardware."""

from __future__ import annotations

import random
import time
from typing import Any

from src.backends.base import Backend, BenchmarkResult


class DryRunBackend(Backend):
    """Dry-run backend for CI pipelines. Returns plausible synthetic values."""

    def __init__(
        self, model: str = "dry-run-synthetic", quantization: str = "none"
    ) -> None:
        super().__init__(model=model, quantization=quantization)

    def _detect_hardware(self) -> str:
        return "CI / dry-run (no hardware)"

    def benchmark(
        self,
        batch_size: int,
        input_len: int,
        output_len: int,
    ) -> BenchmarkResult:
        """Return synthetic metrics for CI smoke testing."""

        base_ttft = 50.0 + 0.05 * input_len + 5.0 * batch_size
        base_tpot = 15.0 + 0.02 * output_len

        ttft_ms = base_ttft + random.uniform(-5, 5)
        tpot_ms = base_tpot + random.uniform(-2, 2)

        per_seq_tok_per_sec = 1000.0 / tpot_ms if tpot_ms > 0 else 0.0
        total_decode_s = (tpot_ms * output_len) / 1000.0
        system_throughput = (
            (batch_size * output_len) / total_decode_s if total_decode_s > 0 else 0.0
        )

        return BenchmarkResult(
            backend="dry-run",
            model=self.model,
            quantization=self.quantization,
            hardware=self.hardware,
            batch_size=batch_size,
            input_len=input_len,
            output_len=output_len,
            ttft_ms=round(ttft_ms, 2),
            tpot_ms=round(tpot_ms, 2),
            per_seq_tok_per_sec=round(per_seq_tok_per_sec, 2),
            system_throughput_tok_per_sec=round(system_throughput, 2),
            gpu_stall_pct=round(random.uniform(2, 60), 2),
            peak_vram_mb=None,
            peak_ram_mb=None,
            kv_cache_mb=None,
            timestamp=time.time(),
        )
