from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Dict


@dataclass
class LatencyProfile:
    mode: str = "auto"
    budget_ms: int = 2500
    crystal_cycles: int = 8
    arena_candidates: int = 7
    arena_cycles: int = 2
    immune_loops: int = 2
    delta_rounds: int = 4
    max_deltas: int = 48
    memory_top_k: int = 5

    @classmethod
    def from_mode(cls, mode: str, base_budget_ms: int = 2500) -> "LatencyProfile":
        m = (mode or "auto").lower().strip()
        if m == "schnell":
            return cls(mode=m, budget_ms=min(base_budget_ms, 900), crystal_cycles=2, arena_candidates=2, arena_cycles=0, immune_loops=1, delta_rounds=1, max_deltas=12, memory_top_k=2)
        if m == "tief":
            return cls(mode=m, budget_ms=max(base_budget_ms, 6000), crystal_cycles=10, arena_candidates=9, arena_cycles=2, immune_loops=3, delta_rounds=7, max_deltas=96, memory_top_k=7)
        if m == "ausgewogen":
            return cls(mode=m, budget_ms=base_budget_ms, crystal_cycles=5, arena_candidates=5, arena_cycles=1, immune_loops=2, delta_rounds=4, max_deltas=48, memory_top_k=5)
        return cls(mode="auto", budget_ms=base_budget_ms, crystal_cycles=6, arena_candidates=5, arena_cycles=1, immune_loops=2, delta_rounds=4, max_deltas=48, memory_top_k=5)


@dataclass
class LatencyMeter:
    budget_ms: int
    started: float = field(default_factory=time.perf_counter)
    marks: Dict[str, float] = field(default_factory=dict)

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.started) * 1000.0

    def remaining_ms(self) -> float:
        return max(0.0, float(self.budget_ms) - self.elapsed_ms())

    def mark(self, name: str) -> None:
        self.marks[name] = self.elapsed_ms()

    def expired(self, reserve_ms: float = 0.0) -> bool:
        return self.remaining_ms() <= reserve_ms

    def as_markdown(self) -> str:
        lines = [f"**Latency:** {self.elapsed_ms():.0f} ms / {self.budget_ms} ms"]
        last = 0.0
        for k, v in self.marks.items():
            lines.append(f"- {k}: {v:.0f} ms (+{v-last:.0f})")
            last = v
        return "\n".join(lines)
