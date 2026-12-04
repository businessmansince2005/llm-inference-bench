"""Throughput math: per-sequence vs system throughput.

Both metrics use the **same decode window** (decode_duration_sec) so that at
Batch = 1, Per-Seq tok/s === System tok/s.

- Per-Seq tok/s = output_tokens / decode_duration_sec
- System tok/s = (batch_size * output_tokens) / decode_duration_sec

As batch size grows, per-seq tok/s drops (KV-cache grows, memory-bound) while
system throughput rises (more sequences in parallel). This is the core
trade-off production LLM serving systems manage.
"""

from __future__ import annotations


def per_seq_tok_per_sec(output_tokens: int, decode_duration_sec: float) -> float:
    """Throughput for a single sequence: output_tokens / decode_duration_sec."""
    if decode_duration_sec <= 0:
        return 0.0
    return output_tokens / decode_duration_sec


def system_throughput_tok_per_sec(
    batch_size: int, output_tokens: int, decode_duration_sec: float
) -> float:
    """Total system throughput using the same decode window.

    (batch_size * output_tokens) / decode_duration_sec.
    At batch_size == 1, this equals per_seq_tok_per_sec.
    """
    if decode_duration_sec <= 0:
        return 0.0
    return (batch_size * output_tokens) / decode_duration_sec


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
