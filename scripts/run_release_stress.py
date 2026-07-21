from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k3q_native.config import K3QNativeConfig
from k3q_native.release_suite import run_and_write_default


def main() -> None:
    cfg = K3QNativeConfig.from_file(ROOT / "configs" / "k3q_prime_78_native.json")
    cfg.root_dir = str(ROOT)
    report = run_and_write_default(cfg)
    print(json.dumps({"score": report["score"], "good_ok": report["good_ok"], "bad_rejected": report["bad_rejected"], "artifacts": report["artifacts"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
