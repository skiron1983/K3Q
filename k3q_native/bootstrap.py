from __future__ import annotations

from typing import List, Optional

from .crystal import CrystalGraph
from .genome import CrystalGenome
from .memory import MemoryRecord
from .safety import SafetyReport
from .verifier import AntiphaseReport


def direct_simple_answer(user_text: str) -> Optional[str]:
    """No semantic runtime shortcuts.

    Earlier versions used this hook for fixed local answers. That made the chat
    look better on a few prompts, but it also hid whether the native model had
    actually learned the behavior. Runtime knowledge must now come from the
    model, prompt binding, memory evidence, or training data.
    """
    return None


def bootstrap_answer(
    user_text: str,
    crystal: CrystalGraph,
    memories: List[MemoryRecord],
    report: Optional[AntiphaseReport] = None,
    arena_notes: Optional[List[str]] = None,
    genome: Optional[CrystalGenome] = None,
    safety: Optional[SafetyReport] = None,
) -> str:
    """Generic visible renderer used only when native release is unavailable."""
    if safety and getattr(safety, "blocked", False):
        return safety.blocked_response(safety)
    return (
        "Ich kann dazu gerade keine freigegebene native Antwort erzeugen. "
        "Bitte trainiere oder evaluiere passende Beispiele und frage dann erneut."
    )
