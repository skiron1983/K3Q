from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .crystal import ABSOLUTES, CrystalGraph, split_terms


WITNESS_SOURCES = {"release_witness", "math_skill_witness", "memory_license"}
COURT_SOURCES = {"release", "skill_court", "memory_court", "anti_memory", "safety"}


@dataclass
class CrystalDelta:
    target: int
    kind: str
    score: float
    note: str


class SpeculativeDeltaEngine:
    """Evaluate tiny local thought mutations instead of whole alternative crystals."""

    def propose(self, graph: CrystalGraph, target_indices: List[int], max_deltas: int = 48) -> List[CrystalDelta]:
        deltas: List[CrystalDelta] = []
        for idx in target_indices:
            if idx < 0 or idx >= len(graph.nodes):
                continue
            n = graph.nodes[idx]
            terms = set(split_terms(n.text))
            source = str(n.source or "").lower()
            if source in WITNESS_SOURCES:
                deltas.append(CrystalDelta(idx, "protect_witness", 0.68 + 0.12 * n.trust, "Zeugen-Signal stabilisieren"))
                if n.trust < 0.72 or n.conflict > 0.10 or n.confidence < 0.68:
                    deltas.append(CrystalDelta(idx, "verify_witness", 0.72 + 0.16 * (1.0 - n.trust) + 0.12 * n.conflict, "Zeuge gegen Kontext prüfen"))
            if source in COURT_SOURCES:
                deltas.append(CrystalDelta(idx, "protect_constraint", 0.68 + 0.10 * n.importance, "Court-Signal stabilisieren"))
            if n.confidence < 0.58:
                deltas.append(CrystalDelta(idx, "add_proof_request", 0.64 + 0.2 * n.importance, "Proof-Contract für unsicheren Knoten"))
            if n.conflict > 0.18 or terms & ABSOLUTES:
                deltas.append(CrystalDelta(idx, "dampen_overclaim", 0.78 + 0.15 * n.conflict, "Overclaim/Absolutheit abschwächen"))
            if n.role in {"ziel", "constraint"} and n.importance > 0.65:
                deltas.append(CrystalDelta(idx, "protect_constraint", 0.70 + 0.10 * n.importance, "harten Constraint stabilisieren"))
            if n.role == "risiko":
                deltas.append(CrystalDelta(idx, "spawn_repair", 0.72 + 0.12 * n.conflict, "Risiko in Reparaturdruck verwandeln"))
            if n.trust < 0.38:
                deltas.append(CrystalDelta(idx, "lower_influence", 0.66, "geringes Vertrauen: Einfluss senken"))
        deltas.sort(key=lambda d: d.score, reverse=True)
        return deltas[: max(1, int(max_deltas))]

    def apply(self, graph: CrystalGraph, deltas: List[CrystalDelta], max_apply: int = 8) -> int:
        applied = 0
        for d in sorted(deltas, key=lambda x: x.score, reverse=True)[: max(1, int(max_apply))]:
            if d.target < 0 or d.target >= len(graph.nodes):
                continue
            n = graph.nodes[d.target]
            if d.kind == "add_proof_request":
                graph.add_node(f"Tachyon ProofRequest: '{n.short(72)}' braucht Beleg, Scope oder Unsicherheitsmarker.", "prüfung", 0.72, 0.66, "tachyon", trust=0.78)
            elif d.kind == "dampen_overclaim":
                n.confidence = max(0.05, n.confidence - 0.08)
                n.conflict = min(1.0, n.conflict + 0.07)
                graph.add_node(f"Tachyon Dämpfung: Absolutheit/Overclaim bei '{n.short(72)}' entschärfen.", "prüfung", 0.76, 0.72, "tachyon", trust=0.82)
            elif d.kind == "protect_constraint":
                n.importance = min(1.0, n.importance + 0.06)
                n.trust = min(1.0, n.trust + 0.03)
            elif d.kind == "protect_witness":
                n.importance = min(1.0, n.importance + 0.05)
                n.trust = min(1.0, n.trust + 0.04)
            elif d.kind == "verify_witness":
                graph.add_node(f"Tachyon WitnessCheck: Zeuge '{n.short(72)}' gegen Kontext, Memory und Release-Gate prüfen.", "prüfung", 0.73, 0.70, "tachyon", trust=0.80)
            elif d.kind == "spawn_repair":
                graph.add_node(f"Tachyon Repair: Risiko '{n.short(72)}' in konkrete Gegenmaßnahme übersetzen.", "prüfung", 0.70, 0.70, "tachyon", trust=0.76)
            elif d.kind == "lower_influence":
                n.importance = max(0.05, n.importance - 0.10)
            applied += 1
        if applied:
            graph.relax(cycles=1)
        return applied
