from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

from .crystal import CrystalGraph, clone_crystal
from .delta_engine import SpeculativeDeltaEngine
from .latency import LatencyMeter, LatencyProfile
from .proof_cache import ProofCache
from .reflex import ReflexStore
from .time_market import CognitiveTimeMarket
from .verifier import AntiphaseReport, CognitiveImmuneSystem


@dataclass
class TachyonTrace:
    mode: str
    elapsed_ms: float = 0.0
    frozen: int = 0
    active: int = 0
    bids_seen: int = 0
    deltas_applied: int = 0
    reflex_hits: int = 0
    proof_hits: int = 0
    proof_stamps_added: int = 0
    stopped_by_budget: bool = False
    notes: List[str] = field(default_factory=list)

    def as_markdown(self) -> str:
        lines = [
            f"**Tachyon:** Modus `{self.mode}`, {self.elapsed_ms:.0f} ms, frozen={self.frozen}, active={self.active}",
            f"- Bids: {self.bids_seen}; Deltas angewandt: {self.deltas_applied}; Reflex-Hits: {self.reflex_hits}; Proof-Hits: {self.proof_hits}; neue Proof-Stamps: {self.proof_stamps_added}",
        ]
        if self.stopped_by_budget:
            lines.append("- Latency-Budget erreicht; Event-Loop früh beendet.")
        for n in self.notes[:14]:
            lines.append(f"- {n}")
        return "\n".join(lines)


class TachyonReflexEngine:
    """Event-driven K3Q inference optimizer.

    It does not remove deep reasoning. It spends it on hot tensions, freezes stable
    subgraphs, turns repeated proof pressure into stamps and repeated slow thoughts
    into reflexes.
    """

    def __init__(self, immune: CognitiveImmuneSystem, reflexes: ReflexStore, proof_cache: ProofCache) -> None:
        self.immune = immune
        self.reflexes = reflexes
        self.proof_cache = proof_cache
        self.market = CognitiveTimeMarket()
        self.delta_engine = SpeculativeDeltaEngine()

    def run(self, graph: CrystalGraph, profile: LatencyProfile) -> Tuple[CrystalGraph, AntiphaseReport, TachyonTrace]:
        meter = LatencyMeter(profile.budget_ms)
        g = clone_crystal(graph, max_nodes=graph.max_nodes)
        trace = TachyonTrace(mode=profile.mode)

        reflex_notes = self.reflexes.apply(g, limit=5 if profile.mode != "schnell" else 2)
        proof_notes = self.proof_cache.apply_to_graph(g, max_hits=8 if profile.mode != "schnell" else 3)
        trace.reflex_hits = len(reflex_notes)
        trace.proof_hits = len(proof_notes)
        trace.notes.extend(reflex_notes[:5])
        trace.notes.extend(proof_notes[:5])
        meter.mark("reflex/proof")

        rounds = max(1, profile.delta_rounds)
        report = self.immune.inspect(g)
        for r in range(rounds):
            frozen, active = self.market.freeze_report(g)
            trace.frozen, trace.active = frozen, active
            bids = self.market.bids(g)
            trace.bids_seen += len(bids)
            if not bids:
                trace.notes.append("Keine heißen Spannungen: Kristall stabil genug.")
                break
            if r == 0:
                for bid in bids[:3]:
                    node = g.nodes[bid.index]
                    trace.notes.append(f"HotNode {bid.index}: source={node.source}, role={node.role}, score={bid.score:.3f}, {bid.reason}")
            target_indices = [b.index for b in bids[: max(3, profile.max_deltas // 6)]]
            deltas = self.delta_engine.propose(g, target_indices, max_deltas=profile.max_deltas)
            applied = self.delta_engine.apply(g, deltas, max_apply=max(2, profile.max_deltas // 10))
            trace.deltas_applied += applied
            if applied:
                trace.notes.append(f"Runde {r + 1}: {applied} lokale Crystal-Deltas auf {len(target_indices)} Hot-Nodes angewandt.")
            report = self.immune.inspect(g)
            if report.verdict == "PASS" and r >= 1:
                trace.notes.append("Immunsystem PASS: weitere Tiefe nicht wertvoll genug.")
                break
            if meter.expired(reserve_ms=80):
                trace.stopped_by_budget = True
                break
        trace.proof_stamps_added = self.proof_cache.update_from_graph(g)
        self.reflexes.distill_from_graph(g, useful=(report.risk_score < 0.75))
        trace.elapsed_ms = meter.elapsed_ms()
        return g, report, trace
