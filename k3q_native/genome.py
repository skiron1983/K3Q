from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List
import json
import time

import numpy as np

from .crystal import CrystalGraph, CrystalNode, stable_hash, build_crystal_from_texts

GENE_KINDS = [
    "GOAL", "CONSTRAINT", "CONCEPT", "ASSUMPTION", "EVIDENCE", "RISK",
    "FALSIFIER", "REPAIR", "FORMAL_STEP", "STYLE", "MEMORY", "SAFETY",
]

ROLE_TO_GENE = {
    "ziel": "GOAL",
    "constraint": "CONSTRAINT",
    "technik": "CONCEPT",
    "risiko": "RISK",
    "prüfung": "FALSIFIER",
    "daten": "MEMORY",
    "antwort": "STYLE",
    "formal": "FORMAL_STEP",
    "idee": "CONCEPT",
}


@dataclass
class CrystalGene:
    kind: str
    code: int
    phrase: str
    weight: float
    confidence: float
    trust: float
    conflict: float
    falsifier_hint: str = ""
    repair_hint: str = ""

    def compact(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class CrystalGenome:
    genes: List[CrystalGene] = field(default_factory=list)
    vector: List[float] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    source: str = "runtime"

    def to_json(self) -> str:
        return json.dumps({
            "source": self.source,
            "created_at": self.created_at,
            "genes": [g.compact() for g in self.genes],
            "vector": self.vector,
        }, ensure_ascii=False)

    @classmethod
    def from_graph(cls, graph: CrystalGraph, source: str = "runtime", max_genes: int = 96, dim: int = 192) -> "CrystalGenome":
        graph.prune(min(len(graph.nodes), graph.max_nodes))
        genes: List[CrystalGene] = []
        for n in sorted(graph.nodes, key=lambda x: x.energy, reverse=True)[:max_genes]:
            genes.append(_node_to_gene(n))
        vec = genome_vector(genes, dim=dim).astype(float).tolist()
        return cls(genes=genes, vector=vec, source=source)

    def summary(self, max_items: int = 12) -> str:
        if not self.genes:
            return "- leeres CrystalGenome"
        lines = []
        for i, g in enumerate(self.genes[:max_items], 1):
            lines.append(f"{i:02d}. {g.kind} w={g.weight:.2f} c={g.confidence:.2f} t={g.trust:.2f}: {g.phrase[:96]}")
        if len(self.genes) > max_items:
            lines.append(f"… {len(self.genes) - max_items} weitere Gene")
        return "\n".join(lines)


def _node_to_gene(n: CrystalNode) -> CrystalGene:
    kind = ROLE_TO_GENE.get(n.role, "CONCEPT")
    code = stable_hash(kind + ":" + n.text[:512], 2**31 - 1)
    falsifier = "Gegenbeispiel, widersprechender Constraint oder fehlender Beleg"
    repair = "abschwaechen, pruefen, in kleinere Behauptung zerlegen"
    if kind == "GOAL":
        repair = "Ziel in Teilziele zerlegen und Erfolgskriterium markieren"
    elif kind == "CONSTRAINT":
        falsifier = "verletzter Constraint"
        repair = "Constraint hoechste Prioritaet geben"
    elif kind == "RISK":
        repair = "Risiko in Proof-Contract und Testfall umwandeln"
    elif kind == "FORMAL_STEP":
        falsifier = "ungueltiger Schluss oder fehlende Praemisse"
    return CrystalGene(
        kind=kind,
        code=code,
        phrase=n.short(220),
        weight=float(n.energy),
        confidence=float(n.confidence),
        trust=float(n.trust),
        conflict=float(n.conflict),
        falsifier_hint=falsifier,
        repair_hint=repair,
    )


def genome_vector(genes: Iterable[CrystalGene], dim: int = 192) -> np.ndarray:
    v = np.zeros(max(1, int(dim)), dtype=np.float32)
    for g in genes:
        data = list(str(g.phrase or "").encode("utf-8", errors="replace"))[:512]
        weight = g.weight * (0.35 + g.trust) * (1.0 - 0.35 * g.conflict)
        for pos, value in enumerate(data):
            v[value % len(v)] += float(weight)
            v[(value + pos + 1) % len(v)] += float(0.25 * weight)
        if dim >= 8:
            kind_id = GENE_KINDS.index(g.kind) / max(1, len(GENE_KINDS) - 1) if g.kind in GENE_KINDS else 1.0
            v[-1] += kind_id * g.weight
            v[-2] += g.confidence
            v[-3] += g.trust
            v[-4] -= g.conflict
    norm = float(np.linalg.norm(v))
    if norm > 1e-8:
        v /= norm
    return v


def graph_from_genome(genome: CrystalGenome, max_nodes: int = 2048) -> CrystalGraph:
    g = CrystalGraph(max_nodes=max_nodes)
    gene_role = {v: k for k, v in ROLE_TO_GENE.items()}
    for ge in genome.genes:
        role = gene_role.get(ge.kind, "idee")
        g.add_node(ge.phrase, role, ge.confidence, max(0.05, min(1.0, ge.weight)), genome.source, trust=ge.trust)
    g.relax(cycles=1)
    return g


def build_genome_from_text(text: str, dim: int = 192, source: str = "upload") -> CrystalGenome:
    g = build_crystal_from_texts([text], max_nodes=160, cycles=3, source=source)
    return CrystalGenome.from_graph(g, source=source, dim=dim)


def export_genome_pack(texts: Iterable[str], out_path: Path, dim: int = 192, source: str = "upload") -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("a", encoding="utf-8") as f:
        for t in texts:
            t = str(t).strip()
            if len(t) < 20:
                continue
            genome = build_genome_from_text(t[:5000], dim=dim, source=source)
            f.write(genome.to_json() + "\n")
            count += 1
    return count
