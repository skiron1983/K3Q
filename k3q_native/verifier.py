from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import re

from .crystal import ABSOLUTES, NEGATORS, CrystalGraph, CrystalNode, split_terms


@dataclass
class ProofContract:
    node_index: int
    claim: str
    support: str
    falsifier: str
    risk: float
    action: str
    premise_status: str = "unknown"


@dataclass
class AntiphaseReport:
    risk_score: float
    verdict: str
    contracts: List[ProofContract] = field(default_factory=list)
    repairs: List[str] = field(default_factory=list)
    premise_fissures: List[str] = field(default_factory=list)

    def as_markdown(self, max_items: int = 10) -> str:
        lines = [f"**Antiphase-Risiko:** {self.risk_score:.2f} — {self.verdict}"]
        if self.premise_fissures:
            lines.append("\n**Prämissen-Fissuren:**")
            for f in self.premise_fissures[:max_items]:
                lines.append(f"- {f}")
        if self.repairs:
            lines.append("\n**Reparaturen:**")
            for r in self.repairs[:max_items]:
                lines.append(f"- {r}")
        if self.contracts:
            lines.append("\n**Proof-Contracts:**")
            for c in self.contracts[:max_items]:
                lines.append(f"- Node {c.node_index}: Risiko {c.risk:.2f}; Premise={c.premise_status}; Support: {c.support}; Falsifier: {c.falsifier}; Aktion: {c.action}")
        return "\n".join(lines)


class CognitiveImmuneSystem:
    """K3Q v0.4 verifier: a local cognitive immune system.

    It adds falsification pressure, premise audits, overclaim damping and repair
    nodes directly inside the crystal graph.
    """

    def __init__(self, threshold: float = 0.48) -> None:
        self.threshold = threshold

    def _premise_status(self, node: CrystalNode, role_counts: Dict[str, int]) -> str:
        if node.source in {"memory", "upload", "eval"} and node.trust >= 0.58:
            return "externally-grounded"
        if node.role in {"constraint", "ziel"}:
            return "user-grounded"
        if node.role == "prüfung":
            return "falsifier"
        if role_counts.get("prüfung", 0) == 0 and node.confidence > 0.68:
            return "unsupported-confident"
        if node.trust < 0.45:
            return "low-trust"
        return "internal"

    def _node_risk(self, node: CrystalNode, role_counts: Dict[str, int]) -> Tuple[float, List[str], str]:
        terms = set(split_terms(node.text))
        reasons: List[str] = []
        risk = 0.0
        status = self._premise_status(node, role_counts)
        if terms & ABSOLUTES:
            risk += 0.25
            reasons.append("absolute Behauptung")
        if node.confidence > 0.78 and node.trust < 0.58:
            risk += 0.24
            reasons.append("hohe Confidence bei schwachem Trust")
        if node.conflict > 0.20:
            risk += 0.18 + 0.28 * node.conflict
            reasons.append("Konfliktmarker")
        if status in {"unsupported-confident", "low-trust"}:
            risk += 0.18
            reasons.append(status)
        if node.role in {"technik", "formal", "ziel"} and len(terms) < 4:
            risk += 0.10
            reasons.append("zu kurzer, unterbestimmter Knoten")
        if re.search(r"\b(gpt[- ]?5|claude|gemini|deepseek|frontier|spitzenmodell|unschlagbar|unvergleichlich)\b", node.text.lower()):
            risk += 0.14
            reasons.append("Frontier-Vergleich braucht Einschränkung")
        if node.source == "memory" and node.trust < 0.5:
            risk += 0.12
            reasons.append("alter/unsicherer Memory-Eintrag")
        return min(1.0, risk), reasons, status

    def _premise_fissures(self, graph: CrystalGraph) -> List[str]:
        fissures: List[str] = []
        nodes = graph.nodes[:160]
        terms = [set(split_terms(n.text)) for n in nodes]
        has_neg = [bool(t & NEGATORS) for t in terms]
        for i in range(len(nodes)):
            for j in range(i + 1, min(len(nodes), i + 80)):
                overlap = terms[i] & terms[j]
                if len(overlap) >= 2 and has_neg[i] != has_neg[j]:
                    fissures.append(f"Knoten {i}/{j}: mögliche Negationsfissur über {', '.join(sorted(list(overlap))[:4])}")
                    if len(fissures) >= 12:
                        return fissures
        return fissures

    def inspect(self, graph: CrystalGraph) -> AntiphaseReport:
        contracts: List[ProofContract] = []
        repairs: List[str] = []
        fissures = self._premise_fissures(graph)
        role_counts: Dict[str, int] = {}
        for n in graph.nodes[:160]:
            role_counts[n.role] = role_counts.get(n.role, 0) + 1
        total_risk = min(0.25, len(fissures) * 0.025)
        checked = 0

        for idx, n in enumerate(graph.nodes[:160]):
            risk, reasons, status = self._node_risk(n, role_counts)
            if risk <= 0.04:
                continue
            checked += 1
            total_risk += risk * max(0.25, n.importance)
            support = "intern gestützt" if n.trust > 0.68 and n.confidence > 0.55 else "Support fehlt oder ist schwach"
            falsifier = "Gegenbeispiel / widersprechender Constraint / fehlende Trainingsbasis / Prämissenfissur"
            action = "reparieren" if risk >= self.threshold else "beobachten"
            contracts.append(ProofContract(idx, n.short(140), support, falsifier, risk, action, premise_status=status))
            if risk >= self.threshold:
                n.conflict = min(1.0, n.conflict + 0.24)
                n.confidence = max(0.06, n.confidence - 0.16)
                repairs.append(f"Knoten {idx} gedämpft: {', '.join(reasons)}")

        edge_conflicts = sum(1 for v in graph.edges.values() if v < 0)
        if edge_conflicts:
            total_risk += min(0.35, edge_conflicts / 48.0)
            repairs.append(f"{edge_conflicts} Konfliktkanten gefunden; finale Antwort muss Constraints explizit priorisieren.")

        denom = max(1.0, checked / 3.0 + 1.0)
        risk_score = min(1.0, total_risk / denom)
        severe_contract = any(c.risk >= self.threshold for c in contracts)
        if risk_score >= self.threshold or severe_contract or len(fissures) >= 6:
            verdict = "REPAIR_REQUIRED"
            graph.add_node("Immunsystem-v0.4: Antwort nur nach Reparatur, Falsifizierer und Unsicherheitsmarkierung ausgeben.", "prüfung", 0.74, 0.86, "immune", trust=0.84)
        elif risk_score > 0.22 or contracts or fissures:
            verdict = "CAUTION"
            graph.add_node("Immunsystem-v0.4: Behauptungen abschwächen, Prämissen nennen, falsifizierbare Annahmen sichtbar halten.", "prüfung", 0.70, 0.72, "immune", trust=0.80)
        else:
            verdict = "PASS"
        if fissures:
            graph.add_node("Immunsystem-v0.4: Prämissen-Fissuren erkannt; Gewinnerkristall muss Konflikte konsolidieren.", "prüfung", 0.70, 0.78, "immune", trust=0.82)
        graph.relax(cycles=1)
        return AntiphaseReport(risk_score, verdict, contracts, repairs, fissures)


def merge_reports(reports: List[AntiphaseReport]) -> AntiphaseReport:
    if not reports:
        return AntiphaseReport(0.0, "PASS")
    risk = max(r.risk_score for r in reports)
    verdict = "REPAIR_REQUIRED" if any(r.verdict == "REPAIR_REQUIRED" for r in reports) else ("CAUTION" if any(r.verdict == "CAUTION" for r in reports) else "PASS")
    contracts: List[ProofContract] = []
    repairs: List[str] = []
    fissures: List[str] = []
    for r in reports:
        contracts.extend(r.contracts)
        repairs.extend(r.repairs)
        fissures.extend(r.premise_fissures)
    # De-duplicate while preserving order.
    seen = set()
    fissures2 = []
    for f in fissures:
        if f not in seen:
            fissures2.append(f)
            seen.add(f)
    return AntiphaseReport(risk, verdict, contracts[:40], repairs[:40], fissures2[:24])
