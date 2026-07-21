from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass(frozen=True)
class AcceleratorInfo:
    device: str
    backend: str
    available: bool
    name: str
    vram_gib: Optional[float]
    torch_version: str
    hip_version: Optional[str]
    cuda_version: Optional[str]
    device_count: int

    @property
    def label(self) -> str:
        if not self.available:
            return "CPU"
        if self.backend == "rocm":
            return "ROCm/HIP"
        if self.backend == "cuda":
            return "CUDA"
        return self.backend.upper()

    def as_status_line(self) -> str:
        vram = f"{self.vram_gib:.1f} GiB" if self.vram_gib is not None else "n/a"
        return (
            f"Device: {self.device}; Backend: {self.label}; GPU verfuegbar: {self.available}; "
            f"Name: {self.name}; VRAM: {vram}; torch={self.torch_version}; "
            f"hip={self.hip_version or 'n/a'}; cuda={self.cuda_version or 'n/a'}"
        )


def configure_torch_runtime(info: AcceleratorInfo) -> None:
    """Apply safe runtime defaults for the selected accelerator.

    PyTorch exposes ROCm devices through the CUDA API. The project keeps using
    the canonical device string ``cuda`` while this helper makes the intent
    explicit and enables small performance knobs that are harmless on CPU.
    """
    if not info.available or info.device != "cuda":
        return
    try:
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def get_accelerator_info(prefer_gpu: bool = True) -> AcceleratorInfo:
    torch_version = str(getattr(torch, "__version__", "unknown"))
    hip_version = getattr(torch.version, "hip", None)
    cuda_version = getattr(torch.version, "cuda", None)
    try:
        device_count = int(torch.cuda.device_count())
    except Exception:
        device_count = 0

    if prefer_gpu:
        try:
            if torch.cuda.is_available():
                backend = "rocm" if hip_version else "cuda"
                name = "GPU"
                vram_gib: Optional[float] = None
                try:
                    props = torch.cuda.get_device_properties(0)
                    name = str(getattr(props, "name", "GPU"))
                    total_memory = getattr(props, "total_memory", None)
                    if total_memory is not None:
                        vram_gib = float(total_memory) / (1024**3)
                except Exception:
                    name = "GPU"
                info = AcceleratorInfo("cuda", backend, True, name, vram_gib, torch_version, hip_version, cuda_version, device_count)
                configure_torch_runtime(info)
                return info
        except Exception:
            pass

    info = AcceleratorInfo("cpu", "cpu", False, "CPU", None, torch_version, hip_version, cuda_version, device_count)
    configure_torch_runtime(info)
    return info
