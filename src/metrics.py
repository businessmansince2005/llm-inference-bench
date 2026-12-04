"""Throughput math: per-sequence vs system throughput.

Key distinction:
- Per-Seq tok/s = 1000 / TPOT_ms  (throughput for ONE sequence decoding)
- System Throughput (tok/s) = (batch_size * output_tokens) / total_decode_time_s

As batch size grows, per-seq tok/s drops (KV-cache grows, memory-bound) while
system throughput rises (more sequences in parallel). This is the core
trade-off production LLM serving systems manage.
"""

from __future__ import annotations


def per_seq_tok_per_sec(tpot_ms: float) -> float:
    """Throughput for a single sequence: 1000 / TPOT_ms."""
    if tpot_ms <= 0:
        return 0.0
    return 1000.0 / tpot_ms


def system_throughput_tok_per_sec(
    batch_size: int, output_tokens: int, total_decode_time_s: float
) -> float:
    """Total system throughput: (batch_size * output_tokens) / total_decode_time_s."""
    if total_decode_time_s <= 0:
        return 0.0
    return (batch_size * output_tokens) / total_decode_time_s


def kv_cache_estimate_mb(
    batch_size: int,
    seq_len: int,
    num_layers: int,
    num_heads: int,
    head_dim: int,
    bytes_per_element: int = 2,
) -> float:
    """Estimate KV-cache memory in MB.

    k + v tensors: 2 * batch_size * seq_len * num_layers * num_heads * head_dim * bytes
    """
    return (
        batch_size
        * seq_len
        * num_layers
        * num_heads
        * head_dim
        * 2
        * bytes_per_element
    ) / (1024 * 1024)
