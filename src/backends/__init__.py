"""Inference backends for llm-inference-bench."""

from src.backends.base import Backend, BenchmarkResult
from src.backends.ollama import OllamaBackend
from src.backends.hf_cuda import HFCUDABackend
from src.backends.dry_run import DryRunBackend

__all__ = [
    "Backend",
    "BenchmarkResult",
    "OllamaBackend",
    "HFCUDABackend",
    "DryRunBackend",
]

BACKEND_REGISTRY = {
    "ollama": OllamaBackend,
    "hf-cuda": HFCUDABackend,
    "dry-run": DryRunBackend,
}
