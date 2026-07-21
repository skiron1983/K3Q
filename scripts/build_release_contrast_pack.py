from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k3q_native.release_suite import contrast_rows, write_contrast_pack


def main() -> None:
    paths = write_contrast_pack(ROOT)
    print(json.dumps({"rows": len(contrast_rows()), "paths": {k: str(v) for k, v in paths.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
