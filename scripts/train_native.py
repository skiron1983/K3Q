from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from k3q_native.config import K3QNativeConfig
from k3q_native.training import export_training_pack, train_native

cfg = K3QNativeConfig.from_file(ROOT / "configs" / "k3q_prime_78_native.json")
cfg.root_dir = str(ROOT)
print(export_training_pack(cfg).message)
print(train_native(cfg).message)
