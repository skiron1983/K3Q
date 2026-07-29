from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k3q_native.checkpoint_gate import archive_training_state, restore_training_state
from k3q_native.config import K3QNativeConfig
from k3q_native.training import train_native


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a short reversible K3Q training speed probe.")
    parser.add_argument("--config", default="configs/k3q_prime_78_native.json")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--mode", default="sft")
    parser.add_argument("--eval-samples", type=int, default=8)
    parser.add_argument("--workers", type=int, default=-1)
    parser.add_argument("--source", action="append", default=[])
    args = parser.parse_args()

    cfg = K3QNativeConfig.from_file(args.config)
    cfg.root_dir = str(ROOT)
    cfg.training_eval_samples = max(0, int(args.eval_samples))
    cfg.training_num_workers = int(args.workers)
    cfg.training_eval_num_workers = min(2, max(0, int(args.workers))) if int(args.workers) >= 0 else -1
    cfg.save_every_steps = max(1000000, int(args.steps) + 1)
    sources = [Path(p) for p in args.source]

    snap = archive_training_state(cfg, "speed_probe_script")
    try:
        result = train_native(
            cfg,
            extra_paths=sources,
            max_steps=max(1, int(args.steps)),
            epochs=1,
            batch_size=max(1, int(args.batch)),
            learning_rate=float(args.lr),
            mode=str(args.mode),
            resume=True,
            archive_replay=False,
        )
        print(result.message)
    finally:
        restored = restore_training_state(cfg, snap)
        print("RESTORED", restored)


if __name__ == "__main__":
    main()
