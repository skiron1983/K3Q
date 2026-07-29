from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import json
import time
from typing import List, Tuple

from .atomic_io import atomic_write_text
from .crystal import CrystalGraph, split_terms
from .crystal import stable_hash


@dataclass
class Reflex:
    key: str
    trigger_terms: List[str]
    operations: List[str]
    confidence: float
    uses: int = 0
    created_at: float = 0.0
    updated_at: float = 0.0


class ReflexStore:
    """Slow thought becomes a compact reflex for similar future crystals."""

    def __init__(self, path: Path, max_records: int = 2048) -> None:
        self.path = Path(path)
        self.max_records = max(16, int(max_records))
        self.reflexes: List[Reflex] = []
        self.load()

    def load(self) -> None:
        self.reflexes.clear()
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                self.reflexes.append(Reflex(**json.loads(line)))
            except Exception:
                pass

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        out = sorted(self.reflexes, key=lambda r: (r.uses, r.confidence, r.updated_at), reverse=True)[: self.max_records]
        content = "".join(json.dumps(asdict(r), ensure_ascii=False) + "\n" for r in out)
        atomic_write_text(self.path, content)
        self.reflexes = out

    def _graph_terms(self, graph: CrystalGraph) -> set[str]:
        terms: set[str] = set()
        for n in graph.nodes[:80]:
            terms.update(split_terms(n.text))
        return terms

    def find(self, graph: CrystalGraph, limit: int = 5) -> List[Tuple[float, Reflex]]:
        terms = self._graph_terms(graph)
        scored: List[Tuple[float, Reflex]] = []
        for r in self.reflexes:
            trig = set(r.trigger_terms)
            if not trig:
                continue
            overlap = len(terms & trig) / max(1, len(trig))
            score = overlap * (0.65 + 0.25 * r.confidence + 0.10 * min(1.0, r.uses / 10.0))
            if score > 0.18:
                scored.append((score, r))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:limit]

    def apply(self, graph: CrystalGraph, limit: int = 5) -> List[str]:
        notes: List[str] = []
        now = time.time()
        for score, r in self.find(graph, limit=limit):
            for op in r.operations[:4]:
                if op == "require_proof":
                    graph.add_node("Reflex: kritische Behauptungen brauchen Proof-Contract oder Unsicherheitsmarker.", "prüfung", 0.73, 0.66, "reflex", trust=0.78)
                elif op == "dampen_frontier_claims":
                    graph.add_node("Reflex: keine Frontier-/Unfehlbarkeitsbehauptung ohne harte Evaluation.", "prüfung", 0.76, 0.72, "reflex", trust=0.82)
                elif op == "prefer_current_context":
                    graph.add_node("Reflex: aktueller Nutzerkontext schlägt alte Memory-Assoziationen, sofern keine Lizenz vorliegt.", "constraint", 0.70, 0.66, "reflex", trust=0.76)
                elif op == "structure_answer":
                    graph.add_node("Reflex: Antwort in Status, Einschränkung und nächsten Schritt strukturieren.", "antwort", 0.70, 0.58, "reflex", trust=0.70)
            r.uses += 1
            r.updated_at = now
            notes.append(f"Reflex hit {score:.2f}: {', '.join(r.trigger_terms[:5])}")
        if notes:
            graph.relax(cycles=1)
            self.save()
        return notes

    def distill_from_graph(self, graph: CrystalGraph, useful: bool = True) -> int:
        if not useful or not graph.nodes:
            return 0
        terms: List[str] = []
        for n in graph.nodes[:32]:
            for t in split_terms(n.text):
                if t not in terms and len(t) > 2:
                    terms.append(t)
            if len(terms) >= 16:
                break
        if len(terms) < 3:
            return 0
        ops = ["structure_answer", "require_proof"]
        low = " ".join(terms)
        if any(t in low for t in ["frontier", "gpt", "gemini", "claude", "garantiert", "perfekt"]):
            ops.append("dampen_frontier_claims")
        if any(t in low for t in ["memory", "gedächtnis", "drift"]):
            ops.append("prefer_current_context")
        key_text = " ".join(n.text for n in graph.nodes[:16])[:1024]
        key = str(stable_hash(key_text, 2**31 - 1))
        now = time.time()
        for r in self.reflexes:
            if r.key == key:
                r.uses += 1
                r.confidence = min(1.0, r.confidence + 0.03)
                r.updated_at = now
                self.save()
                return 0
        self.reflexes.append(Reflex(key=key, trigger_terms=terms[:16], operations=ops, confidence=0.62, uses=1, created_at=now, updated_at=now))
        self.save()
        return 1

    def describe(self) -> str:
        return f"ReflexStore: {len(self.reflexes)} Reflexe in {self.path}"
