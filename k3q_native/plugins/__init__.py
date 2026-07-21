"""Optional K3Q plugins.

Plugins must be safe to import and disabled by configuration unless explicitly
enabled. They may observe the native core, but should not mutate checkpoints or
training state without an explicit separate gate.
"""

__all__ = ["SelfImprovementPlugin", "SelfImprovementReport"]

from .self_improvement import SelfImprovementPlugin, SelfImprovementReport
