from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import blake2b
from random import Random
from typing import Dict, List, Sequence, Tuple
import re

import numpy as np

PHASES = ["parse", "compress", "solve", "attack", "repair", "formalize", "teach", "emit", "falsify", "merge"]
ROLES = ["ziel", "constraint", "technik", "risiko", "prüfung", "daten", "antwort", "formal", "idee"]
NEGATORS = {"ohne", "nicht", "kein", "keine", "niemals", "verboten", "streichen"}
ABSOLUTES = {"immer", "nie", "niemals", "alles", "jeder", "keiner", "garantiert", "perfekt", "100%"}


def stable_hash(text: str, dim: int) -> int:
    h = blake2b(text.encode("utf-8", errors="ignore"), digest_size=8).digest()
    return int.from_bytes(h, "little") % max(1, dim)


def split_terms(text: str) -> List[str]:
    return [t.lower() for t in re.findall(r"[\wÄÖÜäöüß+#./-]{2,}", text, flags=re.UNICODE)]


def _byte_ids(text: str, max_bytes: int) -> Tuple[np.ndarray, np.ndarray]:
    max_bytes = max(1, int(max_bytes))
    data = list(str(text or "").encode("utf-8", errors="replace"))[:max_bytes]
    ids = np.zeros((max_bytes,), dtype=np.int64)
    mask = np.zeros((max_bytes,), dtype=np.float32)
    for i, value in enumerate(data):
        ids[i] = int(value) + 4
        mask[i] = 1.0
    return ids, mask


def _byte_feature_vector(text: str, dim: int, max_bytes: int = 384) -> np.ndarray:
    v = np.zeros(max(1, int(dim)), dtype=np.float32)
    data = list(str(text or "").encode("utf-8", errors="replace"))[:max_bytes]
    for pos, value in enumerate(data):
        v[value % len(v)] += 1.0
        v[(value + pos + 1) % len(v)] += 0.35
    norm = float(np.linalg.norm(v))
    if norm > 1e-6:
        v /= norm
    return v


@dataclass
class CrystalNode:
    text: str
    role: str
    confidence: float = 0.55
    importance: float = 0.5
    source: str = "input"
    conflict: float = 0.0
    novelty: float = 0.5
    trust: float = 0.5
    code: int = 0

    def short(self, n: int = 88) -> str:
        s = " ".join(self.text.strip().split())
        return s if len(s) <= n else s[: n - 1] + "…"

    @property
    def energy(self) -> float:
        # Higher energy means worth keeping. Conflict reduces confidence but can increase inspection value.
        return max(0.01, self.importance) * (0.35 + self.confidence) * (0.35 + self.trust) + 0.25 * self.conflict + 0.08 * self.novelty


@dataclass
class CrystalTensor:
    """Dense, prompt-free inner interface between crystal and model.

    global_vec: semantic sketch of the whole graph [crystal_dim]
    slots: fixed-size semantic slots [tensor_slots, slot_dim]
    mask: 1 for real slot, 0 for padding [tensor_slots]
    meta: compact role/confidence/importance/conflict/trust features [tensor_slots, 8]
    node_ids/node_text_mask: byte-level node text for learned model-side encoding
    """

    global_vec: np.ndarray
    slots: np.ndarray
    mask: np.ndarray
    meta: np.ndarray
    node_ids: np.ndarray
    node_text_mask: np.ndarray

    def as_torch(self, device: str):
        import torch

        return (
            torch.as_tensor(self.global_vec, dtype=torch.float32, device=device).unsqueeze(0),
            torch.as_tensor(self.slots, dtype=torch.float32, device=device).unsqueeze(0),
            torch.as_tensor(self.mask, dtype=torch.float32, device=device).unsqueeze(0),
            torch.as_tensor(self.meta, dtype=torch.float32, device=device).unsqueeze(0),
        )

    def node_text_as_torch(self, device: str):
        import torch

        return (
            torch.as_tensor(self.node_ids, dtype=torch.long, device=device).unsqueeze(0),
            torch.as_tensor(self.node_text_mask, dtype=torch.float32, device=device).unsqueeze(0),
        )


@dataclass
class CrystalGraph:
    max_nodes: int = 2048
    nodes: List[CrystalNode] = field(default_factory=list)
    edges: Dict[Tuple[int, int], int] = field(default_factory=dict)  # -1 conflict, +1 support

    def add_node(self, text: str, role: str = "idee", confidence: float = 0.55, importance: float = 0.5, source: str = "input", trust: float = 0.55) -> None:
        text = str(text).strip()
        if not text:
            return
        code = stable_hash(role + ":" + text[:256], 2**31 - 1)
        low = text.lower().strip()
        for n in self.nodes:
            if n.text.lower().strip() == low:
                n.importance = min(1.0, n.importance + 0.08)
                n.confidence = max(n.confidence, confidence)
                n.trust = max(n.trust, trust)
                return
        terms = set(split_terms(text))
        novelty = min(1.0, 0.25 + len(terms) / 30.0)
        self.nodes.append(CrystalNode(text=text, role=role if role in ROLES else "idee", confidence=confidence, importance=importance, source=source, novelty=novelty, trust=trust, code=code))
        if len(self.nodes) > self.max_nodes:
            self.prune(self.max_nodes)

    def prune(self, keep: int | None = None) -> None:
        keep = keep or self.max_nodes
        order = sorted(range(len(self.nodes)), key=lambda i: self.nodes[i].energy, reverse=True)[:keep]
        remap = {old: new for new, old in enumerate(order)}
        self.nodes = [self.nodes[i] for i in order]
        new_edges: Dict[Tuple[int, int], int] = {}
        for (i, j), v in self.edges.items():
            if i in remap and j in remap:
                a, b = remap[i], remap[j]
                if a != b:
                    new_edges[(min(a, b), max(a, b))] = v
        self.edges = new_edges

    def _term_buckets(self) -> Dict[str, List[int]]:
        buckets: Dict[str, List[int]] = {}
        for i, n in enumerate(self.nodes):
            for t in set(split_terms(n.text)):
                if len(t) < 2:
                    continue
                buckets.setdefault(t, []).append(i)
        return buckets

    def relax(self, cycles: int = 8, pair_cap_per_term: int = 24) -> None:
        """Sparse crystal relaxation.

        v0.2 compared all node pairs. v0.3 uses term buckets, limiting edge work to
        semantically plausible pairs. This avoids the worst O(n^2) behavior and keeps
        the latency wall farther away.
        """
        if not self.nodes:
            return
        for _ in range(max(1, cycles)):
            buckets = self._term_buckets()
            support: Dict[Tuple[int, int], int] = {}
            conflict: Dict[Tuple[int, int], int] = {}
            node_terms = [set(split_terms(n.text)) for n in self.nodes]
            node_has_neg = [bool(node_terms[i] & NEGATORS) for i in range(len(self.nodes))]

            for _term, idxs in buckets.items():
                if len(idxs) < 2:
                    continue
                idxs = sorted(idxs, key=lambda i: self.nodes[i].energy, reverse=True)[:pair_cap_per_term]
                for a_pos in range(len(idxs)):
                    i = idxs[a_pos]
                    for j in idxs[a_pos + 1 :]:
                        key = (min(i, j), max(i, j))
                        support[key] = support.get(key, 0) + 1
                        if node_has_neg[i] != node_has_neg[j]:
                            conflict[key] = conflict.get(key, 0) + 1

            for _i, n in enumerate(self.nodes):
                if n.role in {"ziel", "constraint"}:
                    n.importance = min(1.0, n.importance + 0.025)
                if n.role == "prüfung":
                    n.confidence = min(1.0, n.confidence + 0.018)
                    n.trust = min(1.0, n.trust + 0.014)
                if n.role == "risiko":
                    n.conflict = min(1.0, n.conflict + 0.018)
                if set(split_terms(n.text)) & ABSOLUTES:
                    n.conflict = min(1.0, n.conflict + 0.03)
                    n.confidence = max(0.05, n.confidence - 0.01)

            for key, cnt in support.items():
                i, j = key
                if conflict.get(key, 0) > 0:
                    self.edges[key] = -1
                    self.nodes[i].conflict = min(1.0, self.nodes[i].conflict + 0.02 * conflict[key])
                    self.nodes[j].conflict = min(1.0, self.nodes[j].conflict + 0.02 * conflict[key])
                    self.nodes[i].confidence = max(0.05, self.nodes[i].confidence - 0.006)
                    self.nodes[j].confidence = max(0.05, self.nodes[j].confidence - 0.006)
                elif cnt >= 2:
                    self.edges[key] = +1
                    bump = min(0.035, 0.004 * cnt)
                    self.nodes[i].importance = min(1.0, self.nodes[i].importance + bump)
                    self.nodes[j].importance = min(1.0, self.nodes[j].importance + bump)
            self.prune(self.max_nodes)

    def vector(self, dim: int = 192) -> np.ndarray:
        v = np.zeros(max(1, int(dim)), dtype=np.float32)
        for n in self.nodes:
            weight = max(0.01, n.importance) * (0.45 + n.confidence) * (0.4 + n.trust) * (1.0 - 0.3 * n.conflict)
            v += _byte_feature_vector(n.text, dim) * float(weight)
            if dim >= 8:
                role_id = ROLES.index(n.role) / max(1, len(ROLES) - 1) if n.role in ROLES else 1.0
                v[-1] += role_id * 0.05
                v[-2] += n.trust * 0.05
        norm = float(np.linalg.norm(v))
        if norm > 1e-6:
            v /= norm
        return v

    def slot_vector(self, node: CrystalNode, dim: int = 64) -> np.ndarray:
        v = _byte_feature_vector(node.text, dim)
        weight = max(0.01, node.importance) * (0.35 + node.confidence) * (0.25 + node.trust)
        v *= float(weight)
        # Put numerical signals into stable tail positions.
        if dim >= 8:
            v[-1] += node.confidence
            v[-2] += node.importance
            v[-3] -= node.conflict
            v[-4] += node.trust
        norm = float(np.linalg.norm(v))
        if norm > 1e-6:
            v /= norm
        return v

    def tensor(
        self,
        crystal_dim: int = 192,
        slot_dim: int = 64,
        tensor_slots: int = 128,
        text_bytes: int = 96,
    ) -> CrystalTensor:
        self.prune(min(len(self.nodes), self.max_nodes))
        selected = self.nodes[: max(0, tensor_slots)]
        slots = np.zeros((tensor_slots, slot_dim), dtype=np.float32)
        meta = np.zeros((tensor_slots, 8), dtype=np.float32)
        mask = np.zeros((tensor_slots,), dtype=np.float32)
        node_ids = np.zeros((tensor_slots, max(1, int(text_bytes))), dtype=np.int64)
        node_text_mask = np.zeros((tensor_slots, max(1, int(text_bytes))), dtype=np.float32)
        for i, n in enumerate(selected):
            slots[i] = self.slot_vector(n, slot_dim)
            mask[i] = 1.0
            ids, text_mask = _byte_ids(n.text, text_bytes)
            node_ids[i] = ids
            node_text_mask[i] = text_mask
            role_id = ROLES.index(n.role) / max(1, len(ROLES) - 1) if n.role in ROLES else 1.0
            meta[i] = np.array([
                role_id,
                n.confidence,
                n.importance,
                n.conflict,
                n.novelty,
                n.trust,
                1.0 if n.source in {"memory", "upload"} else 0.0,
                min(1.0, len(split_terms(n.text)) / 40.0),
            ], dtype=np.float32)
        return CrystalTensor(
            global_vec=self.vector(crystal_dim),
            slots=slots,
            mask=mask,
            meta=meta,
            node_ids=node_ids,
            node_text_mask=node_text_mask,
        )

    def summary(self, max_items: int = 24) -> str:
        if not self.nodes:
            return "- leerer Kristall"
        self.prune(min(len(self.nodes), self.max_nodes))
        lines = []
        for idx, n in enumerate(self.nodes[:max_items], start=1):
            flags = []
            if n.conflict > 0.25:
                flags.append("Konflikt")
            if n.confidence < 0.45:
                flags.append("unsicher")
            if n.trust < 0.35:
                flags.append("geringes Vertrauen")
            flag = f" [{' / '.join(flags)}]" if flags else ""
            lines.append(f"{idx:02d}. ({n.role}, c={n.confidence:.2f}, w={n.importance:.2f}, t={n.trust:.2f}) {n.short()}{flag}")
        if len(self.nodes) > max_items:
            lines.append(f"… {len(self.nodes) - max_items} weitere Kristallknoten")
        return "\n".join(lines)

    def to_record(self, source: str) -> Dict[str, object]:
        return {
            "source": source,
            "nodes": [n.__dict__ for n in self.nodes[: min(96, len(self.nodes))]],
            "summary": self.summary(32),
            "vector": self.vector().astype(float).tolist(),
        }


def classify_sentence(sentence: str) -> str:
    return "idee"


def build_crystal_from_texts(texts: Sequence[str], max_nodes: int = 2048, cycles: int = 8, source: str = "input") -> CrystalGraph:
    g = CrystalGraph(max_nodes=max_nodes)
    for text in texts:
        clean = " ".join(str(text).strip().split())
        if not clean:
            continue
        if len(clean) < 220:
            g.add_node(clean, classify_sentence(clean), confidence=0.62, importance=0.75, source=source, trust=0.58)
        parts = re.split(r"(?<=[.!?])\s+|\n+|(?<=;)\s+", clean)
        for p in parts:
            p = p.strip()
            if len(p) < 8:
                continue
            if len(p) > 360:
                words = p.split()
                for i in range(0, len(words), 42):
                    chunk = " ".join(words[i : i + 64])
                    if len(chunk) > 8:
                        g.add_node(chunk, classify_sentence(chunk), confidence=0.55, importance=0.45, source=source, trust=0.52)
            else:
                g.add_node(p, classify_sentence(p), confidence=0.57, importance=0.50, source=source, trust=0.55)
    g.relax(cycles=cycles)
    return g


def build_crystal_from_messages(messages: Sequence[Dict[str, str]], max_nodes: int = 2048, cycles: int = 8) -> CrystalGraph:
    texts = [f"{m.get('role', 'unknown')}: {m.get('content', '')}" for m in messages]
    return build_crystal_from_texts(texts, max_nodes=max_nodes, cycles=cycles, source="chat")


def clone_crystal(graph: CrystalGraph, max_nodes: int | None = None) -> CrystalGraph:
    new = CrystalGraph(max_nodes=max_nodes or graph.max_nodes)
    new.nodes = [CrystalNode(**n.__dict__) for n in graph.nodes[: new.max_nodes]]
    new.edges = dict(graph.edges)
    return new


def mutate_crystal(graph: CrystalGraph, seed: int, max_nodes: int | None = None) -> CrystalGraph:
    rng = Random(seed)
    new = CrystalGraph(max_nodes=max_nodes or graph.max_nodes)
    for n in graph.nodes:
        if rng.random() < 0.92:
            nn = CrystalNode(**n.__dict__)
            jitter = (rng.random() - 0.5) * 0.14
            nn.importance = min(1.0, max(0.01, nn.importance + jitter))
            nn.confidence = min(1.0, max(0.05, nn.confidence + (rng.random() - 0.5) * 0.08))
            if rng.random() < 0.18:
                nn.role = rng.choice([nn.role, "prüfung", "risiko", "formal", "constraint"])
            new.nodes.append(nn)
    if rng.random() < 0.75:
        new.add_node("Antiphase: stärkste Annahme invertieren, Gegenbeispiel suchen, Confidence nur nach Prüfung erhöhen.", "prüfung", 0.68, 0.76, "arena", trust=0.72)
    if rng.random() < 0.45:
        new.add_node("Repair: Antwort muss Unsicherheit behalten und harte Behauptungen abschwächen, wenn kein Proof-Contract existiert.", "prüfung", 0.67, 0.70, "arena", trust=0.70)
    new.relax(cycles=2)
    return new

