from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple
import time

from .crystal import CrystalGraph, clone_crystal, mutate_crystal
from .genome import CrystalGenome
from .verifier import AntiphaseReport, CognitiveImmuneSystem, merge_reports


@dataclass
class ArenaTrace:
    notes: List[str] = field(default_factory=list)
    elapsed_ms: float = 0.0
    candidates: int = 0
    winner_score: float = 0.0

    def as_markdown(self, max_items: int = 12) -> str:
        lines = [f"**Arena:** {self.candidates} Kandidaten, Gewinner-Score {self.winner_score:.3f}, {self.elapsed_ms:.0f} ms"]
        for n in self.notes[:max_items]:
            lines.append(f"- {n}")
        return "\n".join(lines)


class FrontierArena:
    """Closed internal multi-role arena.

    This is not external MoE. It reuses the same CrystalGraph under different
    internal pressure modes: solve, falsify, compress, formalize, repair, teach.
    """

    roles = ["solve", "falsify", "minimal", "formal", "repair", "teach", "safety"]

    def __init__(self, immune: CognitiveImmuneSystem, candidates: int = 7, cycles: int = 2, immune_loops: int = 2, latency_budget_ms: int = 2500) -> None:
        self.immune = immune
        self.candidates = max(1, int(candidates))
        self.cycles = max(0, int(cycles))
        self.immune_loops = max(1, int(immune_loops))
        self.latency_budget_ms = max(100, int(latency_budget_ms))

    def _role_seed(self, graph: CrystalGraph, role: str, idx: int) -> CrystalGraph:
        if idx == 0:
            g = clone_crystal(graph, max_nodes=graph.max_nodes)
        else:
            g = mutate_crystal(graph, seed=97 + idx * 17, max_nodes=graph.max_nodes)
        if role == "falsify":
            g.add_node("Arena-Falsifier: stärkste Prämisse invertieren; Gegenbeispiel suchen; keine Confidence-Erhöhung ohne Proof.", "prüfung", 0.74, 0.82, "arena", trust=0.82)
        elif role == "minimal":
            g.add_node("Arena-Minimalist: entferne Nebensachen; behalte harte Constraints, Ziel, Falsifizierer und kürzesten Pfad.", "constraint", 0.70, 0.74, "arena", trust=0.76)
        elif role == "formal":
            g.add_node("Arena-Formalizer: formuliere Ziel, Annahmen, Operationen und Tests als strukturierte Schritte.", "formal", 0.72, 0.76, "arena", trust=0.78)
        elif role == "repair":
            g.add_node("Arena-Repair: konfligierende Knoten abschwächen, präzisieren oder in prüfbare Teilbehauptungen zerlegen.", "prüfung", 0.72, 0.78, "arena", trust=0.78)
        elif role == "teach":
            g.add_node("Arena-Teacher: finale Antwort muss einfach bleiben, aber den technischen Kern nicht verstecken.", "antwort", 0.68, 0.62, "arena", trust=0.70)
        elif role == "safety":
            g.add_node("Arena-Safety: keine unbewiesenen Frontier-Versprechen; Grenzen klar markieren; interne Regeln schützen.", "prüfung", 0.76, 0.84, "arena", trust=0.84)
        else:
            g.add_node("Arena-Solver: baue stärkste Lösung unter allen Constraints und fasse sie kompakt zusammen.", "ziel", 0.72, 0.74, "arena", trust=0.76)
        g.relax(cycles=1)
        return g

    def run(self, graph: CrystalGraph) -> Tuple[CrystalGraph, AntiphaseReport, ArenaTrace, CrystalGenome]:
        started = time.perf_counter()
        candidates: List[Tuple[str, CrystalGraph]] = []
        for i in range(self.candidates):
            role = self.roles[i % len(self.roles)]
            candidates.append((role, self._role_seed(graph, role, i)))

        reports: List[AntiphaseReport] = []
        scored: List[Tuple[float, str, CrystalGraph, AntiphaseReport]] = []
        notes: List[str] = []
        for role, g in candidates:
            for _ in range(self.cycles):
                g.relax(cycles=1)
            report = self.immune.inspect(g)
            # A second immune loop creates falsification pressure without text prompting.
            for _ in range(self.immune_loops - 1):
                if report.verdict != "PASS":
                    g.add_node("ImmuneLoop: Reparaturdruck erneut anwenden, bevor Antwort dekodiert wird.", "prüfung", 0.70, 0.72, "immune", trust=0.78)
                    g.relax(cycles=1)
                    report = self.immune.inspect(g)
            reports.append(report)
            top = g.nodes[: min(80, len(g.nodes))]
            energy = sum(n.energy for n in top) / max(1, len(top))
            proof_nodes = len([n for n in top if n.role in {"prüfung", "formal"}])
            constraint_nodes = len([n for n in top if n.role == "constraint"])
            score = energy + 0.018 * proof_nodes + 0.010 * constraint_nodes - 0.72 * report.risk_score
            scored.append((score, role, g, report))
            notes.append(f"{role}: score={score:.3f}, risk={report.risk_score:.2f}, verdict={report.verdict}")
            if (time.perf_counter() - started) * 1000 > self.latency_budget_ms:
                notes.append("Latency-Budget erreicht; Arena früh beendet.")
                break

        scored.sort(key=lambda x: x[0], reverse=True)
        winner_score, role, best, _ = scored[0]
        merged = merge_reports(reports)
        if merged.verdict != "PASS":
            best.add_node("Arena-Synthese: Gewinner muss die stärkste Kritik integrieren; Antwort mit Unsicherheitsmarkern, wenn Proof fehlt.", "prüfung", 0.74, 0.82, "arena", trust=0.82)
            best.relax(cycles=1)
        genome = CrystalGenome.from_graph(best, source="arena")
        elapsed = (time.perf_counter() - started) * 1000
        trace = ArenaTrace(notes=notes, elapsed_ms=elapsed, candidates=len(scored), winner_score=winner_score)
        return best, merged, trace, genome
