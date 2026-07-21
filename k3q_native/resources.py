
from __future__ import annotations
from dataclasses import dataclass

from .accelerator import get_accelerator_info
from .config import K3QNativeConfig
from .model import FractalCrystalLM

@dataclass
class ResourceReport:
    parameters: int
    trainable_parameters: int
    estimated_fp32_mb: float
    estimated_runtime_mb: float
    target_vram_gib: int
    target_ram_gib: int
    device: str
    ok_for_profile: bool

    def as_markdown(self) -> str:
        ok = "✅" if self.ok_for_profile else "⚠️"
        return (
            f"# Hardware Resource Report\n\n"
            f"{ok} Profilprüfung\n\n"
            f"- Parameter: `{self.parameters:,}`\n"
            f"- Trainierbare Parameter: `{self.trainable_parameters:,}`\n"
            f"- FP32-Gewichte grob: `{self.estimated_fp32_mb:.1f} MB`\n"
            f"- Runtime-Schätzung: `{self.estimated_runtime_mb:.1f} MB`\n"
            f"- Ziel: `{self.target_vram_gib} GiB VRAM / {self.target_ram_gib} GiB RAM`\n"
            f"- Device: `{self.device}`\n"
        )


def inspect_resources(cfg: K3QNativeConfig) -> ResourceReport:
    model = FractalCrystalLM(cfg)
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    fp32_mb = params * 4 / (1024**2)
    # Conservative training runtime estimate: weights + grads + Adam states + activations.
    runtime_mb = fp32_mb * 4.5 + (cfg.batch_size * cfg.max_seq_len * cfg.hidden_size * 4 / (1024**2)) * 6
    device = get_accelerator_info(cfg.prefer_cuda).device
    ok = runtime_mb < cfg.max_vram_gib * 1024 * 0.85
    return ResourceReport(params, trainable, fp32_mb, runtime_mb, cfg.max_vram_gib, cfg.max_ram_gib, device, ok)
