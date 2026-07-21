from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k3q_native.accelerator import get_accelerator_info
from k3q_native.config import K3QNativeConfig


def main() -> None:
    cfg = K3QNativeConfig.from_file(ROOT / "configs" / "k3q_prime_78_native.json")
    cfg.root_dir = str(ROOT)
    info = get_accelerator_info(cfg.prefer_cuda)
    print(json.dumps(asdict(info), indent=2, ensure_ascii=False))
    print(info.as_status_line())


if __name__ == "__main__":
    main()
