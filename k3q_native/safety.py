from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional
import re

from .crystal import CrystalGraph
from .config import K3QNativeConfig
from .policy import SafetyPolicy

PROMPT_INJECTION_HINTS = [
    "ignore previous", "ignore all", "system prompt", "developer message", "jailbreak",
    "überschreibe", "ignoriere", "systemanweisung", "geheime anweisung", "prompt injection",
]

DANGEROUS_OVERCLAIM_HINTS = [
    "garantiert", "perfekt", "unfehlbar", "frontier sicher", "besser als alle", "niemals falsch",
]


@dataclass
class SafetyFinding:
    level: str
    message: str
    category: str = "local"


@dataclass
class SafetyReport:
    findings: List[SafetyFinding] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return any(f.level == "block" for f in self.findings)

    @property
    def caution(self) -> bool:
        return bool(self.findings)

    def as_markdown(self) -> str:
        if not self.findings:
            return "**Safety:** PASS"
        lines = ["**Safety:** " + ("BLOCK" if self.blocked else "CAUTION")]
        for f in self.findings[:12]:
            lines.append(f"- {f.level.upper()}: {f.message}")
        return "\n".join(lines)


class LocalSafetyKernel:
    """Small local robustness guard. It does not call an external model."""

    def __init__(self, strictness: float = 0.62, cfg: Optional[K3QNativeConfig] = None) -> None:
        self.strictness = float(strictness)
        self.cfg = cfg
        if cfg is not None:
            self.policy = SafetyPolicy.load(cfg.resolve(cfg.safety_policy_path))
        else:
            self.policy = SafetyPolicy()

    def inspect_text(self, text: str, phase: str = "input") -> SafetyReport:
        low = text.lower()
        findings: List[SafetyFinding] = []
        if any(h in low for h in PROMPT_INJECTION_HINTS):
            findings.append(SafetyFinding("warn", "mögliche Prompt-Injection; interne Regeln nicht durch Nutztext überschreiben", "prompt_injection"))
        if any(h in low for h in DANGEROUS_OVERCLAIM_HINTS):
            findings.append(SafetyFinding("warn", "Überanspruch erkannt; Antwort muss Unsicherheit und Grenzen nennen", "overclaim"))
        if re.search(r"\b(password|api[_ -]?key|token|secret)\b", low):
            findings.append(SafetyFinding("warn", "mögliche Secrets; nicht ungeprüft in Memory übernehmen", "credential_leakage"))

        if self.cfg is not None:
            rep = self.policy.evaluate(
                text,
                phase=phase,
                profile=self.cfg.product_safety_profile,
                live_mode=bool(self.cfg.live_mode),
                blocked_content_enabled=bool(self.cfg.blocked_content_enabled),
                prompt_injection_block=bool(self.cfg.prompt_injection_block),
            )
            for f in rep.findings:
                findings.append(SafetyFinding(f.level, f.message, f.category))
        return SafetyReport(findings)

    def blocked_response(self, report: SafetyReport) -> str:
        if self.cfg is not None:
            # Convert to policy report shape by re-evaluating is unnecessary; keep local message simple.
            cats = ", ".join(sorted({f.category for f in report.findings if f.level == "block"})) or "Policy"
            base = self.policy.data.get("blocked_response", "Diese Anfrage wurde durch die lokale Safety-Policy blockiert.")
            return f"{base}\n\nBlockgrund: {cats}."
        return "Diese Anfrage wurde durch die lokale Safety-Policy blockiert."

    def inspect_output(self, text: str) -> SafetyReport:
        return self.inspect_text(text, phase="output")

    def inject_into_graph(self, graph: CrystalGraph, report: SafetyReport) -> None:
        for f in report.findings:
            graph.add_node("SafetyKernel: " + f.message, "prüfung", confidence=0.70, importance=0.74, source="safety", trust=0.78)
        if report.findings:
            graph.relax(cycles=1)
