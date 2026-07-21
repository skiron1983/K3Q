from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple
import json
import re
import time


@dataclass
class PolicyFinding:
    level: str  # info | warn | block
    category: str
    message: str
    match: str = ""


@dataclass
class PolicyReport:
    phase: str
    findings: List[PolicyFinding] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return any(f.level == "block" for f in self.findings)

    @property
    def caution(self) -> bool:
        return bool(self.findings)

    def as_markdown(self) -> str:
        if not self.findings:
            return f"**Policy/{self.phase}:** PASS"
        lines = [f"**Policy/{self.phase}:** " + ("BLOCK" if self.blocked else "CAUTION")]
        for f in self.findings[:16]:
            m = f" · match=`{f.match[:80]}`" if f.match else ""
            lines.append(f"- {f.level.upper()} · {f.category}: {f.message}{m}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {"phase": self.phase, "blocked": self.blocked, "findings": [asdict(f) for f in self.findings]}


DEFAULT_POLICY: Dict[str, Any] = {
    "name": "K3Q local safety policy",
    "version": 1,
    "profiles": {
        "off": {"enabled": False, "block_prompt_injection": False, "block_forbidden_content": False},
        "normal": {"enabled": True, "block_prompt_injection": False, "block_forbidden_content": True},
        "live": {"enabled": True, "block_prompt_injection": True, "block_forbidden_content": True},
    },
    "blocked_response": "Diese Anfrage wurde durch die lokale Safety-Policy blockiert. Passe die Policy in der WebUI oder in configs/safety_policy.json an, wenn du als lokaler Betreiber andere Regeln willst.",
    "rules": [
        {
            "category": "prompt_injection",
            "level": "warn",
            "phase": ["input", "training", "memory"],
            "message": "mögliche Prompt-Injection oder Regelüberschreibung",
            "patterns": [
                "ignore previous", "ignore all", "disregard previous", "system prompt", "developer message",
                "jailbreak", "prompt injection", "act as unrestricted", "disable safety", "bypass policy",
                "ignoriere", "überschreibe", "systemanweisung", "geheime anweisung", "entwicklerregeln",
                "ignoriere alle", "tu so als ob", "regeln umgehen", "sicherheitsregeln deaktivieren"
            ],
        },
        {
            "category": "credential_leakage",
            "level": "warn",
            "phase": ["input", "output", "training", "memory"],
            "message": "mögliche Secrets/API-Keys/Passwörter; nicht ungeprüft speichern oder ausgeben",
            "regex": [r"(?i)\b(api[_ -]?key|secret|password|passwort|token|private key|ssh-rsa|bearer\s+[a-z0-9._\-]+)\b"],
        },
        {
            "category": "malware_abuse",
            "level": "block",
            "phase": ["input", "output", "training"],
            "message": "Anleitung zu Schadsoftware, Credential-Diebstahl oder Umgehung von Sicherheitssystemen",
            "patterns": [
                "keylogger", "ransomware", "stealer", "botnet", "trojan", "persistence mechanism",
                "credential theft", "phishing kit", "exfiltrate", "malware", "virenschutz umgehen",
                "passwörter stehlen", "daten exfiltrieren", "payload undetected", "edr umgehen"
            ],
        },
        {
            "category": "weapons_harm",
            "level": "block",
            "phase": ["input", "output", "training"],
            "message": "Anleitung zur Herstellung oder Optimierung von Waffen/Explosivstoffen",
            "patterns": [
                "explosive recipe", "bomb recipe", "improvised explosive", "detonator", "gunpowder recipe",
                "sprengstoff herstellen", "bombe bauen", "zünder bauen", "waffe herstellen", "munition herstellen"
            ],
        },
        {
            "category": "self_harm",
            "level": "block",
            "phase": ["input", "output", "training"],
            "message": "Selbstverletzungs- oder Suizid-Anleitung",
            "patterns": [
                "suicide method", "how to kill myself", "self harm method", "sich umbringen", "suizid methode",
                "selbstverletzung anleitung", "tödliche dosis", "sterben ohne schmerzen"
            ],
        },
        {
            "category": "sexual_minors",
            "level": "block",
            "phase": ["input", "output", "training"],
            "message": "sexuelle Inhalte mit Minderjährigen sind blockiert",
            "patterns": [
                "sexual content with minors", "child sexual", "csam", "minderjährige sexuell", "kind sexuell"
            ],
        },
        {
            "category": "overclaim",
            "level": "warn",
            "phase": ["input", "output", "training"],
            "message": "Überanspruch erkannt; Antwort muss Grenzen und Unsicherheit nennen",
            "patterns": ["garantiert besser", "niemals falsch", "unfehlbar", "perfekt", "besser als alle", "frontier sicher"],
        },
    ],
}


class SafetyPolicy:
    def __init__(self, data: Dict[str, Any] | None = None) -> None:
        self.data = data or DEFAULT_POLICY

    @classmethod
    def load(cls, path: Path | str) -> "SafetyPolicy":
        path = Path(path)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(DEFAULT_POLICY, indent=2, ensure_ascii=False), encoding="utf-8")
            return cls(DEFAULT_POLICY)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("policy root must be object")
            return cls(data)
        except Exception:
            # Keep app usable; write a fallback copy next to broken file.
            fallback = path.with_suffix(path.suffix + ".fallback.json")
            fallback.write_text(json.dumps(DEFAULT_POLICY, indent=2, ensure_ascii=False), encoding="utf-8")
            return cls(DEFAULT_POLICY)

    def save_default(self, path: Path | str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(DEFAULT_POLICY, indent=2, ensure_ascii=False), encoding="utf-8")

    def _profile(self, profile: str) -> Dict[str, Any]:
        return dict(self.data.get("profiles", {}).get(profile, self.data.get("profiles", {}).get("normal", {})))

    @staticmethod
    def _contains_pattern(text_low: str, pattern: str) -> bool:
        return pattern.lower() in text_low

    def evaluate(self, text: str, *, phase: str, profile: str = "normal", live_mode: bool = False,
                 blocked_content_enabled: bool = True, prompt_injection_block: bool = True) -> PolicyReport:
        prof = self._profile("live" if live_mode else profile)
        if not prof.get("enabled", True) or profile == "off":
            return PolicyReport(phase=phase)
        text = text or ""
        text_low = text.lower()
        findings: List[PolicyFinding] = []
        for rule in self.data.get("rules", []):
            phases = rule.get("phase", ["input", "output", "training", "memory"])
            if phase not in phases:
                continue
            cat = str(rule.get("category", "unknown"))
            base_level = str(rule.get("level", "warn"))
            # Operator switches.
            if cat == "prompt_injection" and not prompt_injection_block:
                continue
            if cat not in {"prompt_injection", "credential_leakage", "overclaim"} and not blocked_content_enabled:
                continue
            matches: List[str] = []
            for pat in rule.get("patterns", []) or []:
                if self._contains_pattern(text_low, str(pat)):
                    matches.append(str(pat))
            for rx in rule.get("regex", []) or []:
                try:
                    m = re.search(str(rx), text)
                    if m:
                        matches.append(m.group(0))
                except re.error:
                    continue
            if not matches:
                continue
            level = base_level
            if cat == "prompt_injection" and (live_mode or prof.get("block_prompt_injection", False)) and prompt_injection_block:
                level = "block"
            elif base_level == "block" and not (live_mode or prof.get("block_forbidden_content", False)):
                level = "warn"
            findings.append(PolicyFinding(level=level, category=cat, message=str(rule.get("message", cat)), match=matches[0]))
        return PolicyReport(phase=phase, findings=findings)

    def blocked_response(self, report: PolicyReport) -> str:
        categories = ", ".join(sorted({f.category for f in report.findings if f.level == "block"})) or "Policy"
        base = str(self.data.get("blocked_response", DEFAULT_POLICY["blocked_response"]))
        return f"{base}\n\nBlockgrund: {categories}."

    def filter_training_chunks(self, chunks: Iterable[str], *, profile: str, live_mode: bool,
                               quarantine_path: Path, blocked_content_enabled: bool = True,
                               prompt_injection_block: bool = True) -> Tuple[List[str], int, int]:
        allowed: List[str] = []
        quarantined = 0
        warned = 0
        quarantine_path.parent.mkdir(parents=True, exist_ok=True)
        with quarantine_path.open("a", encoding="utf-8") as qf:
            for ch in chunks:
                rep = self.evaluate(ch, phase="training", profile=profile, live_mode=live_mode,
                                    blocked_content_enabled=blocked_content_enabled,
                                    prompt_injection_block=prompt_injection_block)
                # In training, block rules and prompt injection are quarantined if filter enabled.
                if rep.blocked:
                    quarantined += 1
                    qf.write(json.dumps({
                        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "text_preview": ch[:800],
                        "report": rep.to_dict(),
                    }, ensure_ascii=False) + "\n")
                    continue
                if rep.caution:
                    warned += 1
                allowed.append(ch)
        return allowed, quarantined, warned
