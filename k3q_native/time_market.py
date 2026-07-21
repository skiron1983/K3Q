from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from .crystal import CrystalGraph, CrystalNode, split_terms, ABSOLUTES


@dataclass
class TimeBid:
    index: int
    score: float
    reason: str


class CognitiveTimeMarket:
    """Compute allocation for K3Q-Tachyon.

    Nodes bid for attention. Stable/boring nodes get frozen; uncertain, risky,
    high-impact and conflicting nodes get local delta work.
    """

    def __init__(self, stability_threshold: float = 0.82, max_active: int = 24) -> None:
        self.stability_threshold = float(stability_threshold)
        self.max_active = max(1, int(max_active))

    def stability(self, n: CrystalNode) -> float:
        # Stable means high confidence/trust, low conflict, not absolute, and not too novel.
        absol = 1.0 if set(split_terms(n.text)) & ABSOLUTES else 0.0
        stable = 0.38 * n.confidence + 0.34 * n.trust + 0.18 * (1.0 - n.conflict) + 0.10 * (1.0 - min(1.0, n.novelty)) - 0.18 * absol
        return max(0.0, min(1.0, stable))

    def expected_compute_value(self, n: CrystalNode) -> float:
        uncertainty = 1.0 - n.confidence
        risk = n.conflict + (0.25 if n.role in {"risiko", "prüfung"} else 0.0)
        impact = n.importance * (0.65 + 0.35 * n.trust)
        absol = 0.15 if set(split_terms(n.text)) & ABSOLUTES else 0.0
        # High confidence and low conflict are cheap to skip.
        return max(0.0, min(2.0, impact * (0.45 + uncertainty + risk + absol)))

    def bids(self, graph: CrystalGraph) -> List[TimeBid]:
        out: List[TimeBid] = []
        for i, n in enumerate(graph.nodes):
            st = self.stability(n)
            val = self.expected_compute_value(n)
            if st >= self.stability_threshold and n.role not in {"prüfung", "risiko"}:
                continue
            reason = []
            if n.conflict > 0.2:
                reason.append("Konflikt")
            if n.confidence < 0.55:
                reason.append("Unsicherheit")
            if n.importance > 0.7:
                reason.append("hohe Wirkung")
            if n.role in {"prüfung", "risiko"}:
                reason.append("Prüf-/Risikoknoten")
            out.append(TimeBid(i, val * (1.0 - 0.35 * st), ", ".join(reason) or "lokale Spannung"))
        out.sort(key=lambda b: b.score, reverse=True)
        return out[: self.max_active]

    def freeze_report(self, graph: CrystalGraph) -> Tuple[int, int]:
        frozen = 0
        active = 0
        for n in graph.nodes:
            if self.stability(n) >= self.stability_threshold and n.conflict < 0.15:
                frozen += 1
            else:
                active += 1
        return frozen, active
