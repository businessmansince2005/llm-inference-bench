"""Abstract backend interface for LLM inference benchmarks."""

from __future__ import annotations

import statistics
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


def percentile(sorted_values: list[float], p: float) -> float:
    """Compute the p-th percentile (0-100) from a sorted list of values."""
    if not sorted_values:
        return 0.0
    sv = sorted(sorted_values)
    k = (len(sv) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sv) - 1)
    if f == c:
        return sv[f]
    return sv[f] + (sv[c] - sv[f]) * (k - f)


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
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p95_ms: float
    tpot_p99_ms: float
    per_seq_tok_per_sec: float
    system_throughput_tok_per_sec: float
    gpu_stall_pct: float | None
    peak_vram_mb: float | None
    peak_ram_mb: float | None
    kv_cache_mb: float | None
    # CPU-only metrics
    cpu_util_pct: float | None
    prompt_eval_tok_per_sec: float | None
    decode_tok_per_sec: float | None
    # Metadata
    ollama_num_parallel: int | None
    vcpu_count: int | None
    ram_gb: float | None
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
            "ttft_p50_ms": round(self.ttft_p50_ms, 2),
            "ttft_p95_ms": round(self.ttft_p95_ms, 2),
            "ttft_p99_ms": round(self.ttft_p99_ms, 2),
            "tpot_p50_ms": round(self.tpot_p50_ms, 2),
            "tpot_p95_ms": round(self.tpot_p95_ms, 2),
            "tpot_p99_ms": round(self.tpot_p99_ms, 2),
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
            "cpu_util_pct": round(self.cpu_util_pct, 2)
            if self.cpu_util_pct is not None
            else None,
            "prompt_eval_tok_per_sec": round(self.prompt_eval_tok_per_sec, 2)
            if self.prompt_eval_tok_per_sec is not None
            else None,
            "decode_tok_per_sec": round(self.decode_tok_per_sec, 2)
            if self.decode_tok_per_sec is not None
            else None,
            "ollama_num_parallel": self.ollama_num_parallel,
            "vcpu_count": self.vcpu_count,
            "ram_gb": round(self.ram_gb, 2) if self.ram_gb is not None else None,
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
        iterations: int = 10,
    ) -> BenchmarkResult:
        """Run a benchmark scenario and return aggregated results."""

    def warmup(self, input_len: int = 64, output_len: int = 16) -> None:
        """Mandatory warmup run(s) to load model into memory before timing."""
