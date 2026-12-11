"""Unit tests for throughput math and metrics."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.metrics import per_seq_tok_per_sec, system_throughput_tok_per_sec, kv_cache_estimate_mb


def test_per_seq_tok_per_sec() -> None:
    """Per-seq throughput uses output tokens and the shared decode window."""
    assert per_seq_tok_per_sec(256, 5.12) == 50.0
    assert per_seq_tok_per_sec(256, 2.56) == 100.0
    assert per_seq_tok_per_sec(256, 0.0) == 0.0
    assert per_seq_tok_per_sec(256, -5.0) == 0.0


def test_system_throughput() -> None:
    """System throughput = (batch_size * output_tokens) / total_decode_time_s."""
    # batch=4, 256 output tokens, 1.0s decode => 1024 tok/s
    assert system_throughput_tok_per_sec(4, 256, 1.0) == 1024.0
    # batch=1, 256 tokens, 0.5s => 512 tok/s
    assert system_throughput_tok_per_sec(1, 256, 0.5) == 512.0
    # zero time => 0
    assert system_throughput_tok_per_sec(4, 256, 0.0) == 0.0


def test_system_throughput_scales_with_batch() -> None:
    """System throughput should increase with batch size (parallel decode)."""
    t1 = system_throughput_tok_per_sec(1, 256, 1.0)   # 256 tok/s
    t4 = system_throughput_tok_per_sec(4, 256, 1.0)   # 1024 tok/s
    assert t4 > t1, f"System throughput should scale with batch: {t4} > {t1}"


def test_per_seq_drops_with_higher_tpot() -> None:
    """Per-seq throughput drops as the decode window grows."""
    low_tpot = per_seq_tok_per_sec(100, 1.0)   # 100 tok/s
    high_tpot = per_seq_tok_per_sec(100, 4.0)  # 25 tok/s
    assert high_tpot < low_tpot, "Per-seq throughput should drop as TPOT rises"


def test_kv_cache_estimate() -> None:
    """KV-cache estimate should scale with batch size and seq length."""
    small = kv_cache_estimate_mb(batch_size=1, seq_len=512, num_layers=32, num_heads=32, head_dim=128)
    large = kv_cache_estimate_mb(batch_size=8, seq_len=512, num_layers=32, num_heads=32, head_dim=128)
    assert large == small * 8, "KV-cache should scale 8x with batch size"
    assert small > 0


if __name__ == "__main__":
    test_per_seq_tok_per_sec()
    test_system_throughput()
    test_system_throughput_scales_with_batch()
    test_per_seq_drops_with_higher_tpot()
    test_kv_cache_estimate()
    print("All metrics tests passed")
