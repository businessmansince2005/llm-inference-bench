"""Abstract backend interface for LLM inference benchmarks."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class BenchmarkResult:
    """Single benchmark run result with hardware-backed metrics."""

    backend: str
    model: str
    quantization: str
    hardware: str
    batch_size: int
    input_len: int
    output_len: int
    ttft_ms: float
    tpot_ms: float
    per_seq_tok_per_sec: float
    system_throughput_tok_per_sec: float
    gpu_stall_pct: float | None
    peak_vram_mb: float | None
    peak_ram_mb: float | None
    kv_cache_mb: float | None
    timestamp: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "model": self.model,
            "quantization": self.quantization,
            "hardware": self.hardware,
            "batch_size": self.batch_size,
            "input_len": self.input_len,
            "output_len": self.output_len,
            "ttft_ms": round(self.ttft_ms, 2),
            "tpot_ms": round(self.tpot_ms, 2),
            "per_seq_tok_per_sec": round(self.per_seq_tok_per_sec, 2),
            "system_throughput_tok_per_sec": round(
                self.system_throughput_tok_per_sec, 2
            ),
            "gpu_stall_pct": round(self.gpu_stall_pct, 2)
            if self.gpu_stall_pct is not None
            else None,
            "peak_vram_mb": round(self.peak_vram_mb, 2)
            if self.peak_vram_mb is not None
            else None,
            "peak_ram_mb": round(self.peak_ram_mb, 2)
            if self.peak_ram_mb is not None
            else None,
            "kv_cache_mb": round(self.kv_cache_mb, 2)
            if self.kv_cache_mb is not None
            else None,
            "timestamp": self.timestamp,
        }


class Backend(ABC):
    """Abstract base for all inference backends."""

    def __init__(self, model: str, quantization: str = "unknown") -> None:
        self.model = model
        self.quantization = quantization
        self.hardware = self._detect_hardware()

    @abstractmethod
    def _detect_hardware(self) -> str:
        """Return a human-readable hardware string."""

    @abstractmethod
    def benchmark(
        self,
        batch_size: int,
        input_len: int,
        output_len: int,
    ) -> BenchmarkResult:
        """Run a single benchmark scenario and return results."""

    def warmup(self, input_len: int = 64, output_len: int = 32) -> None:
        """Optional warmup run to load model into memory."""
