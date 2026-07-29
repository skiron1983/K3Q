from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from k3q_native.config import K3QNativeConfig
from k3q_native.model import FractalCrystalLM


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile synthetic K3Q model train steps.")
    parser.add_argument("--config", default="configs/k3q_prime_78_native.json")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seq", type=int, default=0)
    parser.add_argument("--prompt-frac", type=float, default=0.35)
    args = parser.parse_args()

    cfg = K3QNativeConfig.from_file(args.config)
    cfg.root_dir = str(ROOT)
    device = "cuda" if torch.cuda.is_available() and cfg.prefer_cuda else "cpu"
    model = FractalCrystalLM(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda" and bool(cfg.mixed_precision))

    batch = max(1, int(args.batch))
    seq = max(2, int(args.seq or cfg.training_max_seq_len or cfg.max_seq_len))
    input_ids = torch.randint(1, cfg.vocab_size, (batch, seq), device=device)
    targets = torch.randint(1, cfg.vocab_size, (batch, seq), device=device)
    target_weights = torch.ones((batch, seq), device=device)
    prompt_len = max(1, min(seq - 1, int(seq * max(0.05, min(0.95, float(args.prompt_frac))))))
    prompt_mask = torch.zeros((batch, seq), device=device)
    prompt_mask[:, :prompt_len] = 1.0
    targets[:, :prompt_len] = -100
    target_weights[:, :prompt_len] = 0.0
    global_vec = torch.randn((batch, cfg.crystal_dim), device=device)
    slots = torch.randn((batch, cfg.tensor_slots, cfg.slot_dim), device=device)
    mask = torch.ones((batch, cfg.tensor_slots), device=device)
    meta = torch.randn((batch, cfg.tensor_slots, 8), device=device)

    model.train()
    _sync(device)
    started = time.perf_counter()
    last_loss = 0.0
    for _ in range(max(1, int(args.steps))):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", enabled=scaler.is_enabled()):
            out = model(
                input_ids,
                global_vec,
                slots,
                mask,
                meta,
                targets=targets,
                target_weights=target_weights,
                prompt_mask=prompt_mask,
            )
        last_loss = float(out["loss"].detach().cpu())
        scaler.scale(out["loss"]).backward()
        scaler.step(optimizer)
        scaler.update()
    _sync(device)
    elapsed = time.perf_counter() - started
    steps = max(1, int(args.steps))
    print(f"device={device} batch={batch} seq={seq} prompt_len={prompt_len} steps={steps}")
    print(f"elapsed={elapsed:.3f}s steps_per_second={steps / max(elapsed, 1e-9):.3f} loss={last_loss:.4f}")


if __name__ == "__main__":
    main()
