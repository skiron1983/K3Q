from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from k3q_native.config import K3QNativeConfig
from k3q_native.training import prepare_files

if len(sys.argv) < 2:
    print("Usage: python scripts/prepare_data.py <file-or-folder> [...]")
    raise SystemExit(1)
cfg = K3QNativeConfig.from_file(ROOT / "configs" / "k3q_prime_78_native.json")
cfg.root_dir = str(ROOT)
print(prepare_files([Path(a) for a in sys.argv[1:]], cfg).message)
