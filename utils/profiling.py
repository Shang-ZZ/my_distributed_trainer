import time
from contextlib import contextmanager
from typing import Dict, Optional

import torch


class MemoryTracker:
    """Track GPU memory usage across training steps."""

    def __init__(self, device: Optional[torch.device] = None):
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    def stats(self) -> Dict[str, float]:
        if self.device.type != "cuda":
            return {}
        alloc = torch.cuda.memory_allocated(self.device) / 1024 ** 3
        reserved = torch.cuda.memory_reserved(self.device) / 1024 ** 3
        return {"gpu_mem_alloc_gb": alloc, "gpu_mem_reserved_gb": reserved}

    def log(self, prefix: str = "") -> str:
        s = self.stats()
        if not s:
            return ""
        tag = f"{prefix} " if prefix else ""
        return (
            f"{tag}GPU mem: {s['gpu_mem_alloc_gb']:.2f}GB alloc "
            f"/ {s['gpu_mem_reserved_gb']:.2f}GB reserved"
        )


@contextmanager
def timer(label: str = ""):
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    print(f"[Timer] {label}: {elapsed:.3f}s")
