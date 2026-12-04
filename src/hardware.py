"""Hardware detection: CPU, RAM, GPU, VRAM."""

from __future__ import annotations

import platform
from typing import Any

import psutil


def detect_ram_mb() -> float:
    """Return total system RAM in MB."""
    return psutil.virtual_memory().total / (1024 * 1024)


def detect_hardware_string() -> str:
    """Return a human-readable hardware string."""
    parts = [platform.system(), platform.machine()]
    ram_gb = psutil.virtual_memory().total / (1024**3)
    parts.append(f"{ram_gb:.1f}GB RAM")

    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            parts.insert(
                0, f"NVIDIA {props.name} {props.total_memory // (1024**2)}GB"
            )
    except ImportError:
        pass

    return " / ".join(parts)
