from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import json
import time
from typing import Dict, List

from .atomic_io import atomic_write_text
from .crystal import CrystalGraph, split_terms, stable_hash


@dataclass
class ProofStamp:
    key: str
    statement: str
    scope: str
    confidence: float
    risks: List[str]
    uses: int = 0
    created_at: float = 0.0
    updated_at: float = 0.0


class ProofCache:
    """Cache proof pressure, not final answers."""

    def __init__(self, path: Path, max_records: int = 4096) -> None:
        self.path = Path(path)
        self.max_records = max(32, int(max_records))
        self.stamps: Dict[str, ProofStamp] = {}
        self.load()

    def _key(self, text: str) -> str:
        terms = sorted(set(split_terms(text)))[0:12]
        raw = "|".join(terms) or text[:96]
        return str(stable_hash(raw, 2**31 - 1))

    def load(self) -> None:
        self.stamps.clear()
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                obj = json.loads(line)
                st = ProofStamp(**obj)
                self.stamps[st.key] = st
            except Exception:
                continue

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stamps = sorted(self.stamps.values(), key=lambda s: (s.uses, s.confidence, s.updated_at), reverse=True)[: self.max_records]
        content = "".join(json.dumps(asdict(st), ensure_ascii=False) + "\n" for st in stamps)
        atomic_write_text(self.path, content)

    def apply_to_graph(self, graph: CrystalGraph, max_hits: int = 8) -> List[str]:
        notes: List[str] = []
        for n in graph.nodes[:128]:
            k = self._key(n.text)
            st = self.stamps.get(k)
            if not st:
                continue
            n.trust = min(1.0, n.trust + 0.04 * min(4, st.uses + 1))
            n.confidence = min(1.0, n.confidence + 0.02 * st.confidence)
            st.uses += 1
            st.updated_at = time.time()
            notes.append(f"ProofStamp hit: {n.short(72)}")
            if len(notes) >= max_hits:
                break
        if notes:
            self.save()
        return notes

    def update_from_graph(self, graph: CrystalGraph) -> int:
        now = time.time()
        added = 0
        for n in graph.nodes[:96]:
            if n.role not in {"prüfung", "formal", "constraint"}:
                continue
            if n.confidence < 0.62 or n.trust < 0.55:
                continue
            k = self._key(n.text)
            risks = []
            if n.conflict > 0.2:
                risks.append("Konfliktlast")
            if "garant" in n.text.lower() or "immer" in n.text.lower():
                risks.append("Overclaim-Gefahr")
            st = self.stamps.get(k)
            if st:
                st.uses += 1
                st.confidence = max(st.confidence, n.confidence)
                st.updated_at = now
            else:
                self.stamps[k] = ProofStamp(key=k, statement=n.short(160), scope="lokaler K3Q-Prüfpfad", confidence=n.confidence, risks=risks, uses=1, created_at=now, updated_at=now)
                added += 1
        if added:
            self.save()
        return added

    def describe(self) -> str:
        return f"ProofCache: {len(self.stamps)} Proof-Stamps in {self.path}"
