from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from k3q_native.config import K3QNativeConfig
from k3q_native.autoeval import run_auto_evaluation

cfg = K3QNativeConfig.from_file(ROOT / "configs" / "k3q_prime_78_native.json")
cfg.root_dir = str(ROOT)
report = run_auto_evaluation(cfg)
print(report.as_markdown())
