from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata
from pathlib import Path
from typing import Any, Optional

from .config import load_config
from .log import logger


@dataclass(frozen=True)
class ChatControlCandidate:
    intent: str
    answer: str
    source: str = "chat_control"
    confidence: float = 0.0
    preemptive: bool = True
    notes: tuple[str, ...] = ()


def _fold(text: str) -> str:
    value = (text or "").casefold()
    value = (
        value.replace("\u00e4", "ae")
        .replace("\u00f6", "oe")
        .replace("\u00fc", "ue")
        .replace("\u00df", "ss")
    )
    return "".join(ch for ch in unicodedata.normalize("NFKD", value) if not unicodedata.combining(ch))


def _compact(text: object) -> str:
    return " ".join(str(text or "").split())


class ChatControl:
    """Data-driven control plane for generic chat intents.

    It is intentionally small: the neural/crystal stack remains the main answer
    path, while this component handles deterministic or broad control tasks that
    should not require memorising every possible phrasing.
    """

    def __init__(self, policy_path: str | Path | None = None) -> None:
        self.policy_path = Path(policy_path) if policy_path else None
        self.policy = self._load_policy(self.policy_path)

    @staticmethod
    def _load_policy(path: Path | None) -> dict[str, Any]:
        if path and path.exists():
            try:
                loaded = load_config(path)
                if isinstance(loaded, dict):
                    return loaded
            except RuntimeError:
                logger.exception("ChatControl: invalid policy file %s", path)
                raise
        return {}

    def reload(self) -> None:
        self.policy = self._load_policy(self.policy_path)

    def propose(self, user_text: str) -> Optional[ChatControlCandidate]:
        text = _compact(user_text)
        if not text:
            return None
        casual = self._casual_candidate(text)
        if casual:
            return casual
        correction = self._correction_candidate(text)
        if correction:
            return correction
        writing = self._writing_candidate(text)
        if writing:
            return writing
        intent = self._intent_candidate(text)
        if intent:
            return intent
        knowledge = self._knowledge_candidate(text)
        if knowledge:
            return knowledge
        unknown = self._unknown_definition_candidate(text)
        if unknown:
            return unknown
        return None

    def _casual_candidate(self, text: str) -> Optional[ChatControlCandidate]:
        candidate = self._intent_candidate(text, note="policy-casual-control")
        if candidate and candidate.intent in {"greeting", "thanks", "goodbye", "casual_status", "capability", "language_reply"}:
            return candidate
        return None

    def _matches_any(self, text: str, patterns: list[object]) -> bool:
        folded = _fold(text)
        for pattern in patterns:
            raw = str(pattern or "")
            if not raw:
                continue
            try:
                if re.search(raw, folded, flags=re.IGNORECASE | re.UNICODE):
                    return True
            except re.error:
                if raw in folded:
                    return True
        return False

    def _intent_candidate(self, text: str, *, note: str = "policy-intent") -> Optional[ChatControlCandidate]:
        intents = self.policy.get("intents")
        if not isinstance(intents, list):
            return None
        for item in intents:
            if not isinstance(item, dict):
                continue
            patterns = item.get("patterns")
            if not isinstance(patterns, list) or not self._matches_any(text, patterns):
                continue
            answer = _compact(item.get("answer"))
            if not answer:
                continue
            return ChatControlCandidate(
                intent=str(item.get("intent") or "intent"),
                answer=answer,
                confidence=float(item.get("confidence", 0.80) or 0.80),
                preemptive=bool(item.get("preemptive", True)),
                notes=(note,),
            )
        return None

    def _knowledge_candidate(self, text: str) -> Optional[ChatControlCandidate]:
        folded = _fold(text)
        entries = self.policy.get("knowledge")
        if not isinstance(entries, list):
            return None
        for item in entries:
            if not isinstance(item, dict):
                continue
            aliases = item.get("aliases")
            if not isinstance(aliases, list):
                continue
            alias_hit = any(self._definition_topic_matches(folded, str(alias or "")) for alias in aliases)
            if not alias_hit:
                continue
            answer = _compact(item.get("answer"))
            if answer:
                return ChatControlCandidate(
                    intent="knowledge",
                    answer=answer,
                    confidence=float(item.get("confidence", 0.78) or 0.78),
                    notes=("policy-knowledge",),
                )
        return None

    def _definition_topic_matches(self, folded_prompt: str, alias: str) -> bool:
        folded_alias = _fold(alias)
        if not folded_alias:
            return False
        definition_prefix = r"(?:was\s+ist|was\s+bedeutet|erklaere)\s+"
        article = r"(?:(?:ein|eine|einen|einem|der|die|das)\s+)?"
        if re.search(definition_prefix + article + re.escape(folded_alias) + r"\b", folded_prompt):
            return True
        return folded_prompt == folded_alias

    def _unknown_definition_candidate(self, text: str) -> Optional[ChatControlCandidate]:
        unknown = self.policy.get("unknown_definition")
        if not isinstance(unknown, dict) or not bool(unknown.get("enabled", True)):
            return None
        folded = _fold(text)
        if not re.match(r"^\s*(?:was\s+ist|was\s+bedeutet|erklaere)\s+\S+", folded):
            return None
        answer = _compact(unknown.get("answer"))
        if not answer:
            return None
        return ChatControlCandidate(
            intent="unknown_definition",
            answer=answer,
            confidence=float(unknown.get("confidence", 0.55) or 0.55),
            preemptive=bool(unknown.get("preemptive", False)),
            notes=("policy-unknown-definition",),
        )

    def _correction_candidate(self, text: str) -> Optional[ChatControlCandidate]:
        cfg = self.policy.get("correction")
        if not isinstance(cfg, dict) or not bool(cfg.get("enabled", True)):
            return None
        if ":" not in text and re.match(r"(?iu)^\s*(?:wie|was|warum|wann|wo|welche\w*)\b", text):
            return None
        patterns = cfg.get("patterns")
        if not isinstance(patterns, list) or not self._matches_any(text, patterns):
            return None
        payload = self._correction_payload(text)
        if not payload:
            return None
        corrected = self._apply_replacements(payload, cfg.get("replacements"))
        corrected = self._apply_regex_replacements(corrected, cfg.get("regex_replacements"))
        corrected = self._normalize_sentence(corrected)
        if not corrected or _fold(corrected) == _fold(payload):
            return None
        return ChatControlCandidate(
            "correction",
            corrected,
            confidence=float(cfg.get("confidence", 0.82) or 0.82),
            notes=("policy-correction",),
        )

    def _correction_payload(self, text: str) -> str:
        value = _compact(text)
        if ":" in value:
            value = value.rsplit(":", 1)[1].strip()
        value = re.sub(r"(?iu)\s*-\s*korrigier\w*\s*$", "", value).strip()
        value = re.sub(r"(?iu)^\s*(?:bitte\s+)?(?:korrigier\w*|verbesser\w*)\s+", "", value).strip()
        return value

    def _apply_replacements(self, text: str, replacements: object) -> str:
        result = text
        if isinstance(replacements, dict):
            for wrong, right in replacements.items():
                wrong_s = str(wrong or "")
                right_s = str(right or "")
                if not wrong_s or not right_s:
                    continue
                result = re.sub(rf"\b{re.escape(wrong_s)}\b", right_s, result, flags=re.IGNORECASE | re.UNICODE)
        return result

    def _apply_regex_replacements(self, text: str, replacements: object) -> str:
        result = text
        if not isinstance(replacements, list):
            return result
        for item in replacements:
            if not isinstance(item, dict):
                continue
            pattern = str(item.get("pattern") or "")
            replacement = str(item.get("replacement") or "")
            if not pattern:
                continue
            result = re.sub(pattern, replacement, result, flags=re.IGNORECASE | re.UNICODE)
        return result

    def _writing_candidate(self, text: str) -> Optional[ChatControlCandidate]:
        writing = self.policy.get("writing")
        if not isinstance(writing, dict) or not bool(writing.get("enabled", True)):
            return None
        rules = writing.get("rules")
        if not isinstance(rules, list):
            return None
        payload = text.split(":", 1)[1].strip() if ":" in text else ""
        for item in rules:
            if not isinstance(item, dict):
                continue
            patterns = item.get("patterns")
            if not isinstance(patterns, list) or not all(self._matches_any(text, [pattern]) for pattern in patterns):
                continue
            if bool(item.get("requires_payload", False)) and not payload:
                continue
            answer = _compact(item.get("answer"))
            template = _compact(item.get("template"))
            if template:
                answer = template.format(payload=payload)
            if not answer:
                continue
            return ChatControlCandidate(
                str(item.get("intent") or "writing"),
                answer,
                confidence=float(item.get("confidence", 0.82) or 0.82),
                notes=("policy-writing-control",),
            )
        return None

    def _normalize_sentence(self, text: str) -> str:
        value = _compact(text)
        if not value:
            return ""
        value = value[0].upper() + value[1:]
        if value[-1] not in ".!?":
            value += "."
        return value
