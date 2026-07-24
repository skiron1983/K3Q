__all__ = ["K3QNativeConfig", "K3QNativeEngine"]
__version__ = "1.7.0-compact-strong"

from .log import configure_logging

configure_logging()

from .config import K3QNativeConfig
from .engine import K3QNativeEngine
