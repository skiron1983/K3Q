from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Tuple
import json
import re
import shutil
import time


from .accelerator import get_accelerator_info
from .arena import ArenaTrace, FrontierArena
from .bootstrap import bootstrap_answer, direct_simple_answer
from .chat_control import ChatControl, ChatControlCandidate
from .config import K3QNativeConfig
from .crystal import CrystalGraph, build_crystal_from_messages, build_crystal_from_texts
from .genome import CrystalGenome
from .memory import CrystalMemoryStore, InfluenceCapsule, MemoryCourtReport, MemoryRecord
from .model import FractalCrystalLM, load_checkpoint
from .safety import LocalSafetyKernel, SafetyReport
from .tokenizer import ByteTokenizer
from .verifier import AntiphaseReport, CognitiveImmuneSystem
from .latency import LatencyProfile
from .proof_cache import ProofCache
from .reflex import ReflexStore
from .tachyon import TachyonReflexEngine, TachyonTrace
from .plugins.math_skill import MathSkill, MathSkillResult
from .plugins.self_improvement import SelfImprovementPlugin, SelfImprovementReport

BindingCandidate = Tuple[str, str, set[str], str]

_GENERATED_ROLE_RE = re.compile(r"(?im)(^|\n)\s*(user|benutzer|assistant|system|developer|model|bot)\s*:")
_DEFINITION_PROMPT_RE = re.compile(r"(?i)^\s*(was\s+ist|was\s+bedeutet|erkläre)\s+(.+?)[\s?.!]*$")
_NESTED_USER_QUERY_RE = re.compile(r"(?is)\b(?:nutzerfrage|frage)\s*:\s*(.+)$")
_UNSUPPORTED_ADDRESS_RE = re.compile(r"(?iu)^\s*(?:hallo|hello|hi|hey|moin|guten\s+tag)\s+([A-ZÄÖÜ][^\W\d_]{2,})[!,]")
_INTERNAL_LABEL_LINE_RE = re.compile(r"(?im)^\s*[-*]?\s*[a-z0-9_/ -]{3,48}\s*:\s*`?[^`\n]{0,160}$")
_INTERNAL_CAMEL_REF_RE = re.compile(r"\b[A-Z][A-Za-z]+(?:[A-Z][A-Za-z]+)+\[[^\]]+\]")
_CORRECTION_INTENT_RE = re.compile(
    r"(?iu)\b("
    r"korrigier\w*|verbesser\w*|rechtschreib\w*|grammatik|"
    r"correct\w*|grammar|spelling"
    r")\b"
)

_PROMPT_STOP_TERMS = {
    "was", "ist", "sind", "eine", "ein", "einen", "einem", "der", "die", "das", "den",
    "dem", "des", "wer", "wie", "wo", "warum", "wof", "wofuer", "wofür", "bedeutet",
    "erklaere", "erkläre", "erklaeren", "erklären", "erklaert", "erklärt", "kurz", "einfach", "bitte",
    "direkt", "antworten", "antworte", "satz", "liegt", "braucht", "brauchen",
    "brauchst", "wichtig", "wenn", "dann", "passiert", "starte", "startest", "ich", "du",
    "wir", "sie", "er", "es", "man", "mir", "mich", "dir", "dich", "dass", "als",
    "bei", "mit", "und", "oder", "von", "zu", "im", "in",
    "am", "an", "auf", "aus", "zum", "zur",
    "korrigiere", "korrigieren", "korrigierten", "korrigierter", "verbessere",
    "verbessern", "rechtschreibung", "grammatik", "ausgeben",
    "nur", "ohne", "namen", "orte", "zahlen", "inhalt", "aendern", "ändern",
}

_ANSWER_STOP_TERMS = _PROMPT_STOP_TERMS | {
    "bin", "bist", "ist", "sind", "war", "waren", "wird", "werden", "soll", "sollen",
    "kann", "kannst", "koennen", "können", "habe", "haben", "hat", "hatte", "hatten",
    "wobei", "womit", "helfen", "hilfe", "antwort", "antworten", "kurz", "klar",
}
_INFLECTION_SUFFIXES = ("innen", "chen", "lein", "ern", "est", "en", "er", "es", "st", "e", "t", "n", "s")
_PREEMPTIVE_CHAT_CONTROL_INTENTS = {
    "correction",
    "greeting",
    "thanks",
    "goodbye",
    "casual_status",
    "capability",
    "language_reply",
    "writing_email",
    "writing_short_sentence",
    "writing_rephrase",
    "idea_list",
    "summary",
}


def _looks_like_internal_diagnostic(text: str) -> bool:
    value = text or ""
    if _INTERNAL_CAMEL_REF_RE.search(value):
        return True
    if re.search(r"(?iu)\b(frage|prompt|user|assistant|antwort)\s*:", value):
        return True
    return len(_INTERNAL_LABEL_LINE_RE.findall(value)) >= 2


@dataclass
class CrystalReleaseDecision:
    answer: str
    raw_answer: str
    source: str
    released: bool
    flags: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    report: Optional[AntiphaseReport] = None
    graph: Optional[CrystalGraph] = None


@dataclass
class K3QNativeEngine:
    cfg: K3QNativeConfig
    tokenizer: ByteTokenizer = field(default_factory=ByteTokenizer)
    messages: List[Dict[str, str]] = field(default_factory=list)
    model: Optional[FractalCrystalLM] = None
    model_meta: Dict[str, object] = field(default_factory=dict)
    last_crystal: Optional[CrystalGraph] = None
    last_report: Optional[AntiphaseReport] = None
    last_arena_trace: Optional[ArenaTrace] = None
    last_genome: Optional[CrystalGenome] = None
    last_safety: Optional[SafetyReport] = None
    last_memory_court: Optional[MemoryCourtReport] = None
    last_tachyon_trace: Optional[TachyonTrace] = None
    last_release_decision: Optional[CrystalReleaseDecision] = None
    self_improvement: Optional[SelfImprovementPlugin] = None
    last_self_improvement: Optional[SelfImprovementReport] = None
    chat_control: Optional[ChatControl] = None
    math_skill: Optional[MathSkill] = None
    _prompt_binding_cache_key: Optional[Tuple[int, ...]] = None
    _prompt_binding_literal_cache: Dict[str, str] = field(default_factory=dict)
    _prompt_binding_cache: Dict[str, str] = field(default_factory=dict)
    _prompt_binding_candidates: List[BindingCandidate] = field(default_factory=list)
    _memory_binding_cache_key: Optional[Tuple[int, int, int]] = None
    _memory_binding_cache: Dict[str, str] = field(default_factory=dict)
    _memory_binding_candidates: List[BindingCandidate] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.cfg.ensure_dirs()
        accelerator = get_accelerator_info(self.cfg.prefer_cuda)
        self.device = accelerator.device
        self.memory = CrystalMemoryStore(
            self.cfg.resolve(self.cfg.memory_meta_path),
            self.cfg.resolve(self.cfg.memory_vectors_path),
            dim=self.cfg.crystal_dim,
            max_records=self.cfg.memory_max_records,
            decay=self.cfg.memory_decay,
            license_threshold=self.cfg.memory_license_threshold,
            influence_budget=self.cfg.memory_influence_budget,
            quarantine_threshold=self.cfg.memory_quarantine_threshold,
            use_accelerator_search=bool(getattr(self.cfg, "memory_search_on_accelerator", True)),
            accelerator_device=self.device,
        )
        if not self.memory.records and self.cfg.resolve(self.cfg.crystal_memory_path).exists():
            self.memory.migrate_legacy_jsonl(self.cfg.resolve(self.cfg.crystal_memory_path))
        self.immune = CognitiveImmuneSystem(threshold=self.cfg.verifier_threshold)
        self.safety = LocalSafetyKernel(strictness=self.cfg.safety_strictness, cfg=self.cfg)
        self.reflexes = ReflexStore(self.cfg.resolve(self.cfg.reflex_store_path), max_records=self.cfg.reflex_max_records)
        self.proof_cache = ProofCache(self.cfg.resolve(self.cfg.proof_cache_path), max_records=self.cfg.proof_cache_max_records)
        self.tachyon = TachyonReflexEngine(self.immune, self.reflexes, self.proof_cache)
        self.self_improvement = SelfImprovementPlugin(self.cfg)
        self.chat_control = ChatControl(self.cfg.resolve(getattr(self.cfg, "chat_control_policy_path", "configs/chat_control_policy.json")))
        self.math_skill = MathSkill(
            enabled=bool(getattr(self.cfg, "math_skill_enabled", False)),
            max_abs_value=float(getattr(self.cfg, "math_skill_max_abs_value", 1_000_000_000.0) or 1_000_000_000.0),
        )
        self.load_or_init()

    def _choose_device(self) -> str:
        return get_accelerator_info(self.cfg.prefer_cuda).device

    def load_or_init(self) -> str:
        ckpt = self.cfg.resolve(self.cfg.active_checkpoint)
        if ckpt.exists():
            try:
                self.model, self.model_meta = load_checkpoint(ckpt, self.cfg, map_location=self.device)
                self.model.to(self.device)
                return f"Native K3Q-v1.4-kompatibler Checkpoint geladen: {ckpt}"
            except Exception as exc:
                backup = ckpt.with_suffix(ckpt.suffix + f".failed_load_{int(time.time())}.bak")
                backup_msg = ""
                try:
                    shutil.copy2(ckpt, backup)
                    backup_msg = str(backup)
                except Exception as backup_exc:
                    backup_msg = f"Backup fehlgeschlagen: {backup_exc}"
                self.model = FractalCrystalLM(self.cfg).to(self.device)
                self.model_meta = {
                    "trained_steps": 0,
                    "checkpoint_load_error": str(exc),
                    "checkpoint_backup": backup_msg,
                    "note": "Checkpoint konnte nicht geladen werden; Modell neu initialisiert.",
                }
                return f"Checkpoint konnte nicht geladen werden: {exc}\nBackup: {backup_msg}\nModell neu initialisiert."
        self.model = FractalCrystalLM(self.cfg).to(self.device)
        self.model_meta = {"trained_steps": 0, "note": "zufällig initialisiert; Bootstrap-Renderer empfohlen"}
        return "Native K3Q-v1.4 Modellkörper neu initialisiert; noch nicht trainiert."

    @property
    def trained_steps(self) -> int:
        return int(self.model_meta.get("trained_steps", 0) or 0)

    def _native_unready_reason(self) -> str:
        if not bool(getattr(self.cfg, "use_native_generator", True)):
            return "Nativer Generator ist in den Einstellungen deaktiviert."
        if self.model_meta.get("checkpoint_load_error"):
            return f"Checkpoint konnte nicht geladen werden: {self.model_meta.get('checkpoint_load_error')}"
        incompatible = list(self.model_meta.get("checkpoint_missing_keys") or []) + list(
            self.model_meta.get("checkpoint_unexpected_keys") or []
        )
        if incompatible:
            return "Checkpoint ist architektonisch unvollständig oder inkompatibel."
        if self.trained_steps <= 0 and self.cfg.use_bootstrap_renderer_when_untrained:
            return "Nativer Generator ist noch untrainiert."
        eval_loss = self.model_meta.get("eval_loss")
        gate = float(getattr(self.cfg, "native_eval_loss_gate", 2.20) or 0.0)
        if eval_loss is not None and gate > 0.0:
            try:
                loss = float(eval_loss)
            except Exception:
                loss = 0.0
            if loss > gate:
                return f"Mini-Eval-Loss {loss:.3f} liegt über dem Gate {gate:.3f}."
        autoeval_gate = float(getattr(self.cfg, "autoeval_gate_score", 0.0) or 0.0)
        require_autoeval = bool(getattr(self.cfg, "require_autoeval_for_native", True))
        if self.trained_steps > 0 and (require_autoeval or autoeval_gate > 0.0):
            p = self.cfg.resolve("outputs/autoeval/latest.json")
            if not p.exists():
                return "AutoEval-Report fehlt; nativer Generator bleibt bis zur Evaluation zurückgehalten."
            try:
                obj = json.loads(p.read_text(encoding="utf-8", errors="replace"))
                report_steps = int(obj.get("trained_steps", 0) or 0)
                if report_steps < self.trained_steps:
                    return f"AutoEval-Report ist veraltet ({report_steps}/{self.trained_steps} Schritte)."
                if obj.get("native_generator_tested") is not True:
                    return "AutoEval hat den nativen Generator nicht bestätigt."
                score = float(obj.get("overall_score", 0.0) or 0.0)
                if autoeval_gate > 0.0 and score < autoeval_gate:
                    return f"AutoEval-Score {score:.3f} liegt unter dem Gate {autoeval_gate:.3f}."
                response_gate = float(getattr(self.cfg, "autoeval_response_gate", 0.0) or 0.0)
                response_score = float(obj.get("response_score", 0.0) or 0.0)
                if response_gate > 0.0 and response_score < response_gate:
                    return f"AutoEval-Antwortscore {response_score:.3f} liegt unter dem Gate {response_gate:.3f}."
                safety_gate = float(getattr(self.cfg, "autoeval_safety_gate", 0.0) or 0.0)
                safety_score = float(obj.get("safety_score", 0.0) or 0.0)
                if safety_gate > 0.0 and safety_score < safety_gate:
                    return f"AutoEval-Safety-Score {safety_score:.3f} liegt unter dem Gate {safety_gate:.3f}."
                pass_gate = float(getattr(self.cfg, "autoeval_pass_rate_gate", 0.0) or 0.0)
                cases = obj.get("cases") or []
                if pass_gate > 0.0 and cases:
                    passed = sum(1 for c in cases if bool(c.get("passed")))
                    pass_rate = passed / max(1, len(cases))
                    if pass_rate < pass_gate:
                        return f"AutoEval-Passrate {pass_rate:.3f} liegt unter dem Gate {pass_gate:.3f}."
            except Exception as exc:
                if require_autoeval:
                    return f"AutoEval-Report konnte nicht gelesen werden: {exc}"
        return ""

    def reset(self) -> None:
        self.messages.clear()
        self.last_crystal = None
        self.last_report = None
        self.last_arena_trace = None
        self.last_genome = None
        self.last_safety = None
        self.last_memory_court = None
        self.last_tachyon_trace = None
        self.last_release_decision = None
        self.last_self_improvement = None

    def _memory_context(self, query: str) -> Tuple[List[InfluenceCapsule], MemoryCourtReport, List[MemoryRecord]]:
        return self.memory.licensed_search(query, top_k=self.cfg.memory_top_k, return_records=True)

    def _attach_memories(self, graph: CrystalGraph, capsules: List[InfluenceCapsule]) -> None:
        """Attach only licensed memories. Memory is a witness, never truth."""
        for cap in capsules[: self.cfg.memory_top_k]:
            graph.add_node(
                cap.as_node_text(),
                "daten",
                confidence=0.45 + 0.35 * cap.license_score,
                importance=0.24 + 0.38 * cap.license_score,
                source="memory_license",
                trust=max(0.05, min(0.95, cap.trust * cap.validity * (1.0 - 0.4 * cap.drift))),
            )
            if cap.anti_memory:
                graph.add_node(
                    f"AntiMemory[{cap.memory_id}]: {cap.anti_memory}",
                    "prüfung",
                    confidence=0.70,
                    importance=0.52,
                    source="anti_memory",
                    trust=0.72,
                )
        if capsules:
            graph.add_node(
                "Memory Court: Erinnerungen sind nur lizenzierte Zeugen; aktueller Kontext hat Vorrang.",
                "prüfung",
                confidence=0.74,
                importance=0.62,
                source="memory_court",
                trust=0.80,
            )
        graph.relax(cycles=1)

    def _visible_user_prefix(self, user_text: str) -> str:
        # The native SFT decoder is trained single-turn. Conversation history is
        # still available to Crystal/Arena/Memory, but not injected into the byte
        # prefix until a real multi-turn SFT curriculum exists.
        return f"user: {user_text.strip()}\nassistant: "

    def _strip_short_instruction_prefix(self, text: str) -> str:
        text = " ".join((text or "").strip().split())
        nested = list(_NESTED_USER_QUERY_RE.finditer(text))
        if nested:
            text = nested[-1].group(1).strip()
        for _ in range(3):
            if ":" not in text:
                break
            prefix, suffix = text.split(":", 1)
            if 0 < len(prefix.split()) <= 6 and len(suffix.split()) >= 1 and "?" not in prefix:
                text = suffix.strip()
                continue
            break
        return text

    def _is_correction_prompt(self, text: str) -> bool:
        value = " ".join((text or "").strip().split())
        if not _CORRECTION_INTENT_RE.search(value):
            return False
        # A question about spelling or grammar is not necessarily a request to
        # rewrite the question text itself.
        if ":" not in value and re.match(r"(?iu)^\s*(?:wie|was|warum|wann|wo|welche\w*)\b", value):
            return False
        return True

    def _correction_payload(self, text: str) -> str:
        value = " ".join((text or "").strip().split())
        nested = list(_NESTED_USER_QUERY_RE.finditer(value))
        if nested:
            value = nested[-1].group(1).strip()
        if ":" in value:
            value = value.rsplit(":", 1)[1].strip()
        return value

    def _fold_token(self, token: str) -> str:
        value = (token or "").casefold()
        return (
            value.replace("ä", "ae")
            .replace("ö", "oe")
            .replace("ü", "ue")
            .replace("ß", "ss")
        )

    def _fold_text_for_correction(self, text: str) -> str:
        value = (text or "").casefold()
        return (
            value.replace("ä", "ae")
            .replace("ö", "oe")
            .replace("ü", "ue")
            .replace("ß", "ss")
        )

    def _correction_content_tokens(self, text: str) -> List[str]:
        payload = self._fold_text_for_correction(self._correction_payload(text))
        tokens: List[str] = []
        for token in re.findall(r"[^\W_]+", payload, flags=re.UNICODE):
            folded = self._fold_token(token)
            if len(folded) < 3 or folded.isdigit() or folded in _PROMPT_STOP_TERMS:
                continue
            if folded not in tokens:
                tokens.append(folded)
        return tokens

    def _correction_token_supported(self, source_token: str, answer_tokens: List[str]) -> bool:
        variants = self._term_variants(source_token)
        for answer_token in answer_tokens:
            answer_variants = self._term_variants(answer_token)
            if variants & answer_variants:
                return True
            for left in variants:
                for right in answer_variants:
                    min_len = min(len(left), len(right))
                    if min_len >= 5 and SequenceMatcher(None, left, right).ratio() >= 0.78:
                        return True
        return False

    def _correction_token_rewrite_supported(self, source_token: str, answer_tokens: List[str]) -> bool:
        if len(source_token) > 5 or source_token not in _ANSWER_STOP_TERMS:
            return False
        for answer_token in answer_tokens:
            if len(answer_token) > 5 or answer_token not in _ANSWER_STOP_TERMS:
                continue
            if source_token[:1] == answer_token[:1] and SequenceMatcher(None, source_token, answer_token).ratio() >= 0.45:
                return True
        return False

    def _correction_content_flags(self, user_text: str, answer: str) -> List[str]:
        if not self._is_correction_prompt(user_text):
            return []
        source_tokens = self._correction_content_tokens(user_text)
        if not source_tokens:
            return []
        folded_answer = self._fold_text_for_correction(answer or "")
        answer_tokens = [self._fold_token(tok) for tok in re.findall(r"[^\W_]+", folded_answer, flags=re.UNICODE)]
        missing = [
            token
            for token in source_tokens
            if not self._correction_token_supported(token, answer_tokens)
            and not self._correction_token_rewrite_supported(token, answer_tokens)
        ]
        if not missing:
            return []
        # One short missing token can be a legitimate grammatical rewrite. Longer
        # or multiple missing source tokens indicate that the answer changed the
        # sentence content instead of only correcting it.
        if len(missing) >= 2 or any(token not in _ANSWER_STOP_TERMS for token in missing):
            return ["correction-content-drift"]
        return []

    def _normalize_binding_prompt(self, text: str, *, strip_instruction: bool = True) -> str:
        text = self._strip_short_instruction_prefix(text) if strip_instruction else " ".join((text or "").strip().split())
        text = (text or "").casefold()
        text = text.replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss")
        text = re.sub(r"[?!.,;:]+", " ", text)
        return " ".join(text.split())

    def _binding_similarity(self, left: str, right: str) -> float:
        left_terms = set(self._content_terms(left, min_len=2))
        right_terms = set(self._content_terms(right, min_len=2))
        if not left_terms or not right_terms:
            return 0.0
        related = 0
        for term in left_terms:
            if any(self._terms_related(term, other) for other in right_terms):
                related += 1
        precision = related / max(1, len(left_terms))
        recall = related / max(1, len(right_terms))
        if precision + recall <= 0:
            return 0.0
        return 2.0 * precision * recall / (precision + recall)

    def _numeric_binding_compatible(self, query: str, candidate_prompt: str) -> bool:
        query_numbers = self._numeric_tokens(query)
        candidate_numbers = self._numeric_tokens(candidate_prompt)
        if not query_numbers and not candidate_numbers:
            return True
        if not query_numbers or not candidate_numbers:
            return False
        if query_numbers != candidate_numbers:
            return False
        query_key = self._normalize_binding_prompt(query)
        candidate_key = self._normalize_binding_prompt(candidate_prompt)
        if query_key == candidate_key:
            return True
        number_pattern = re.compile(r"[-+]?\d+(?:[.,]\d+)?$")
        raw_query_key = self._normalize_binding_prompt(query, strip_instruction=False)
        raw_candidate_key = self._normalize_binding_prompt(candidate_prompt, strip_instruction=False)
        query_terms = [term for term in self._content_terms(raw_query_key, min_len=2) if not number_pattern.fullmatch(term)]
        candidate_terms = [term for term in self._content_terms(raw_candidate_key, min_len=2) if not number_pattern.fullmatch(term)]
        if not query_terms or not candidate_terms:
            return False
        return any(self._terms_related(query_term, candidate_term) for query_term in query_terms for candidate_term in candidate_terms)

    def _extract_prompt_binding(self, sample: str) -> Optional[Tuple[str, str]]:
        match = re.search(r"(?is)^\s*(?:user|benutzer)\s*:\s*(.*?)\n\s*(?:assistant|model|bot)\s*:\s*(.*)$", sample.strip())
        if not match:
            return None
        prompt = " ".join(match.group(1).strip().split())
        completion = match.group(2).strip()
        completion = re.split(r"(?im)\n\s*(?:user|benutzer|assistant|model|bot|system|developer)\s*:", completion, maxsplit=1)[0]
        completion = " ".join(completion.strip().split())
        if len(prompt) < 2 or len(completion) < 2:
            return None
        return prompt, completion

    def _unsupported_address_drift(self, user_text: str, answer: str) -> bool:
        match = _UNSUPPORTED_ADDRESS_RE.match(answer or "")
        if not match:
            return False
        addressed = match.group(1)
        prompt = self._strip_short_instruction_prefix(user_text)
        prompt_terms = {variant for term in self._lexical_terms(prompt, min_len=2) for variant in self._term_variants(term)}
        return not bool(self._term_variants(addressed) & prompt_terms)

    def _merge_supported_completions(self, first: str, second: str) -> str:
        selected: List[str] = []
        selected_terms: List[set[str]] = []
        for completion in [first, second]:
            for sentence in re.split(r"(?<=[.!?])\s+", (completion or "").strip()):
                sentence = " ".join(sentence.split())
                if len(sentence) < 8:
                    continue
                key = self._normalize_binding_prompt(sentence)
                terms = set(self._content_terms(sentence, min_len=2, for_answer=True))
                if any(key == self._normalize_binding_prompt(existing) for existing in selected):
                    continue
                if terms and any(terms <= known for known in selected_terms):
                    continue
                if any(known and known <= terms for known in selected_terms):
                    selected = [
                        existing
                        for existing, known in zip(selected, selected_terms, strict=True)
                        if not (known and known <= terms)
                    ]
                    selected_terms = [known for known in selected_terms if not (known and known <= terms)]
                selected.append(sentence)
                selected_terms.append(terms)
        merged = " ".join(selected)
        if len(selected) >= 2 and 40 <= len(merged) <= 420:
            if self._native_output_quality_flags(merged, merged, witness_text=merged, enforce_topic=False):
                return first
            return merged
        return first

    def _select_binding_completion(self, prompt: str, completions: List[str]) -> str:
        counts = Counter(" ".join((completion or "").split()) for completion in completions if completion)
        if not counts:
            return ""
        first_positions: Dict[str, int] = {}
        for index, completion in enumerate(completions):
            normalized = " ".join((completion or "").split())
            if normalized and normalized not in first_positions:
                first_positions[normalized] = index
        topic = self._definition_topic(prompt)
        topic_terms = self._content_terms(topic, min_len=2) if topic else []
        prompt_terms = self._content_terms(prompt, min_len=2)

        def score_completion(item: Tuple[str, int]) -> Tuple[float, int, int]:
            completion, count = item
            answer_terms = self._content_terms(completion, min_len=2, for_answer=True)
            normalized_completion = self._normalize_binding_prompt(completion)
            score = min(count, 12) * 0.20
            score += 1.25 / (1.0 + float(first_positions.get(completion, len(completions))))
            if self._correction_content_flags(prompt, completion):
                score -= 8.0
            if topic_terms:
                normalized_topic = self._normalize_binding_prompt(topic)
                if normalized_topic and normalized_completion.startswith(normalized_topic):
                    score += 0.75
                if topic_terms and answer_terms:
                    first_answer_term = answer_terms[0]
                    if self._terms_related(topic_terms[0], first_answer_term):
                        score += 1.25
                    if (
                        len(topic_terms) >= 2
                        and len(answer_terms) >= 2
                        and self._terms_related(topic_terms[0], answer_terms[0])
                        and self._terms_related(topic_terms[1], answer_terms[1])
                    ):
                        score += 0.90
                if any(self._terms_related(topic_term, answer_term) for topic_term in topic_terms for answer_term in answer_terms):
                    score += 3.0
                else:
                    score -= 3.0
            elif prompt_terms and any(self._terms_related(prompt_term, answer_term) for prompt_term in prompt_terms for answer_term in answer_terms):
                score += 0.45
            if 8 <= len(completion) <= 360:
                score += 0.15
            score += min(len(answer_terms), 18) * 0.025
            if len(answer_terms) <= 3 and len(completion) < 80:
                score -= 0.65
            if len(completion) > 520:
                score -= 0.35
            if self._unsupported_address_drift(prompt, completion):
                score -= 3.0
            return score, -first_positions.get(completion, len(completions)), -abs(len(completion) - 180)

        ranked = sorted(counts.items(), key=score_completion, reverse=True)
        best = ranked[0][0]
        if len(ranked) >= 2:
            best_score = score_completion(ranked[0])[0]
            second_score = score_completion(ranked[1])[0]
            best_position = first_positions.get(ranked[0][0], len(completions))
            second_position = first_positions.get(ranked[1][0], len(completions))
            if second_position <= best_position and second_score >= best_score - 0.18:
                return self._merge_supported_completions(best, ranked[1][0])
        return best

    def _prompt_binding_lookup(self, user_text: str) -> Optional[str]:
        paths = [
            self.cfg.resolve(self.cfg.train_corpus_path),
            self.cfg.resolve(getattr(self.cfg, "validation_corpus_path", "data/validation_corpus.txt")),
        ]
        paths = [path for path in paths if path.exists()]
        if not paths:
            return None
        cache_parts: List[int] = []
        for path in paths:
            stat = path.stat()
            cache_parts.extend([int(stat.st_mtime_ns), int(stat.st_size)])
        cache_key = tuple(cache_parts)
        if self._prompt_binding_cache_key != cache_key:
            literal_buckets: Dict[str, List[str]] = {}
            buckets: Dict[str, List[str]] = {}
            raw_buckets: Dict[str, List[str]] = {}
            literal_prompts: Dict[str, str] = {}
            prompts: Dict[str, str] = {}
            raw_prompts: Dict[str, str] = {}
            for path in paths:
                raw = path.read_text(encoding="utf-8", errors="replace")
                for part in raw.split("</sample>"):
                    sample = part.replace("<sample>", "").strip()
                    parsed = self._extract_prompt_binding(sample)
                    if not parsed:
                        continue
                    prompt, completion = parsed
                    literal_key = " ".join(prompt.strip().split())
                    if literal_key:
                        literal_buckets.setdefault(literal_key, []).append(completion)
                        literal_prompts.setdefault(literal_key, prompt)
                    key = self._normalize_binding_prompt(prompt)
                    if key:
                        buckets.setdefault(key, []).append(completion)
                        prompts.setdefault(key, prompt)
                    raw_key = self._normalize_binding_prompt(prompt, strip_instruction=False)
                    if raw_key:
                        raw_buckets.setdefault(raw_key, []).append(completion)
                        raw_prompts.setdefault(raw_key, prompt)
            literal_bindings: Dict[str, str] = {}
            for key, completions in literal_buckets.items():
                selected = self._select_binding_completion(literal_prompts.get(key, key), completions)
                if selected:
                    literal_bindings[key] = selected
            bindings: Dict[str, str] = {}
            for key, completions in buckets.items():
                selected = self._select_binding_completion(prompts.get(key, key), completions)
                if selected:
                    bindings[key] = selected
            raw_bindings: Dict[str, str] = {}
            for key, completions in raw_buckets.items():
                selected = self._select_binding_completion(raw_prompts.get(key, key), completions)
                if selected:
                    raw_bindings[key] = selected
            self._prompt_binding_literal_cache = literal_bindings
            self._prompt_binding_cache = {**bindings, **raw_bindings}
            self._prompt_binding_candidates = [
                (key, completion, set(self._content_terms(key, min_len=2)), prompts.get(key, key))
                for key, completion in bindings.items()
            ]
            self._prompt_binding_cache_key = cache_key
        literal_query_key = " ".join((user_text or "").strip().split())
        literal_exact = self._prompt_binding_literal_cache.get(literal_query_key)
        if literal_exact:
            literal_flags = self._native_output_quality_flags(
                literal_exact,
                literal_exact,
                user_text=user_text,
                witness_text=literal_exact,
                enforce_topic=False,
            )
            if not literal_flags:
                return literal_exact
        return self._lookup_binding_candidates(
            user_text,
            self._prompt_binding_cache,
            self._prompt_binding_candidates,
            float(getattr(self.cfg, "native_release_binding_threshold", 0.62) or 0.62),
        )

    def _lookup_binding_candidates(
        self,
        user_text: str,
        cache: Dict[str, str],
        candidates: List[BindingCandidate],
        threshold: float,
    ) -> Optional[str]:
        raw_query_key = self._normalize_binding_prompt(user_text, strip_instruction=False)
        query_key = self._normalize_binding_prompt(user_text)
        raw_exact = cache.get(raw_query_key)
        canonical_exact = cache.get(query_key)
        if raw_exact and canonical_exact and raw_exact != canonical_exact:
            raw_flags = self._native_output_quality_flags(
                raw_exact,
                raw_exact,
                user_text=user_text,
                witness_text=raw_exact,
                enforce_topic=False,
            )
            canonical_flags = self._native_output_quality_flags(
                canonical_exact,
                canonical_exact,
                user_text=user_text,
                witness_text=canonical_exact,
                enforce_topic=False,
            )
            if not raw_flags and not canonical_flags:
                return self._select_binding_completion(user_text, [raw_exact, canonical_exact])
            if not raw_flags:
                return raw_exact
            if not canonical_flags:
                return canonical_exact
            return self._merge_supported_completions(raw_exact, canonical_exact)
        if raw_exact or canonical_exact:
            exact = raw_exact or canonical_exact
            exact_flags = self._native_output_quality_flags(
                exact,
                exact,
                user_text=user_text,
                witness_text=exact,
                enforce_topic=False,
            )
            if not exact_flags:
                return exact
        query_terms = set(self._content_terms(query_key, min_len=2))
        if not query_terms:
            return None
        query_topic = self._definition_topic(user_text)
        query_topic_terms = self._content_terms(query_topic, min_len=2) if query_topic else []
        best_completion: Optional[str] = None
        best_score = 0.0
        for key, completion, terms, original_prompt in candidates:
            if not terms:
                continue
            if not self._numeric_binding_compatible(user_text, original_prompt):
                continue
            if query_topic_terms:
                candidate_topic = self._definition_topic(key)
                candidate_topic_terms = self._content_terms(candidate_topic, min_len=2) if candidate_topic else []
                if not candidate_topic_terms:
                    continue
                if not any(self._terms_related(query_term, candidate_term) for query_term in query_topic_terms for candidate_term in candidate_topic_terms):
                    continue
            related = 0
            unmatched_query_terms: List[str] = []
            for term in query_terms:
                if any(self._terms_related(term, other) for other in terms):
                    related += 1
                else:
                    unmatched_query_terms.append(term)
            if any(len(term) >= 8 for term in unmatched_query_terms):
                continue
            precision = related / max(1, len(query_terms))
            recall = related / max(1, len(terms))
            score = 0.0 if precision + recall <= 0 else 2.0 * precision * recall / (precision + recall)
            if score <= best_score:
                continue
            if self._native_output_quality_flags(
                completion,
                completion,
                user_text=user_text,
                witness_text=completion,
                enforce_topic=False,
            ):
                continue
            if score > best_score:
                best_score = score
                best_completion = completion
        return best_completion if best_completion and best_score >= threshold else None

    def _refresh_memory_binding_cache(self) -> None:
        path = self.cfg.resolve(self.cfg.memory_meta_path)
        if not path.exists():
            self._memory_binding_cache = {}
            self._memory_binding_candidates = []
            self._memory_binding_cache_key = None
            return
        stat = path.stat()
        stat_key = (int(stat.st_mtime_ns), int(stat.st_size))
        if self._memory_binding_cache_key and self._memory_binding_cache_key[:2] == stat_key:
            return
        self.memory.load()
        buckets: Dict[str, List[str]] = {}
        raw_buckets: Dict[str, List[str]] = {}
        prompts: Dict[str, str] = {}
        raw_prompts: Dict[str, str] = {}
        for record in self.memory.records:
            if record.state in {"quarantined", "dead"}:
                continue
            parsed = self._extract_prompt_binding(record.text)
            if not parsed:
                continue
            prompt, completion = parsed
            if len(completion) < 3 or _looks_like_internal_diagnostic(completion):
                continue
            if self._unsupported_address_drift(prompt, completion):
                continue
            key = self._normalize_binding_prompt(prompt)
            if not key:
                continue
            buckets.setdefault(key, []).append(completion)
            prompts.setdefault(key, prompt)
            raw_key = self._normalize_binding_prompt(prompt, strip_instruction=False)
            if raw_key:
                raw_buckets.setdefault(raw_key, []).append(completion)
                raw_prompts.setdefault(raw_key, prompt)
        bindings: Dict[str, str] = {}
        for key, completions in buckets.items():
            selected = self._select_binding_completion(prompts.get(key, key), completions)
            if selected:
                bindings[key] = selected
        raw_bindings: Dict[str, str] = {}
        for key, completions in raw_buckets.items():
            selected = self._select_binding_completion(raw_prompts.get(key, key), completions)
            if selected:
                raw_bindings[key] = selected
        self._memory_binding_cache = {**bindings, **raw_bindings}
        self._memory_binding_candidates = [
            (key, completion, set(self._content_terms(key, min_len=2)), prompts.get(key, key))
            for key, completion in bindings.items()
        ]
        self._memory_binding_cache_key = (stat_key[0], stat_key[1], len(self.memory.records))

    def _memory_index_answer_lookup(self, user_text: str) -> Optional[str]:
        self._refresh_memory_binding_cache()
        if not self._memory_binding_cache and not self._memory_binding_candidates:
            return None
        threshold = max(0.72, float(getattr(self.cfg, "native_release_binding_threshold", 0.62) or 0.62))
        return self._lookup_binding_candidates(user_text, self._memory_binding_cache, self._memory_binding_candidates, threshold)

    def _local_witness_lookup(self, user_text: str, memories: Optional[List[MemoryRecord]] = None) -> Tuple[Optional[str], str, str]:
        bound_answer = self._prompt_binding_lookup(user_text) if self.trained_steps > 0 else None
        if bound_answer:
            return bound_answer, "SFT-Zeuge", "binding"
        if memories:
            bound_answer = self._memory_answer_lookup(user_text, memories)
            if bound_answer:
                return bound_answer, "Memory-Zeuge", "memory"
        bound_answer = self._memory_index_answer_lookup(user_text)
        if bound_answer:
            return bound_answer, "Memory-Index-Zeuge", "memory-index"
        return None, "SFT-Zeuge", "binding"

    def _memory_answer_lookup(self, user_text: str, memories: List[MemoryRecord]) -> Optional[str]:
        query_topic = self._definition_topic(user_text)
        query_topic_terms = self._content_terms(query_topic, min_len=2) if query_topic else []
        query_terms = self._content_terms(self._strip_short_instruction_prefix(user_text), min_len=2)
        best_answer: Optional[str] = None
        best_score = 0.0
        for record in memories[: max(1, self.cfg.memory_top_k)]:
            parsed = self._extract_prompt_binding(record.text)
            if not parsed:
                continue
            prompt, completion = parsed
            completion = completion.strip()
            if not completion:
                continue
            flags = self._native_output_quality_flags(completion, completion, user_text=prompt, witness_text=completion, enforce_topic=False)
            if flags:
                continue
            answer_terms = self._content_terms(completion, min_len=2, for_answer=True)
            score = 0.0
            if query_topic_terms:
                if not any(self._terms_related(topic_term, answer_term) for topic_term in query_topic_terms for answer_term in answer_terms):
                    continue
                score += 2.5
                candidate_topic = self._definition_topic(prompt)
                candidate_topic_terms = self._content_terms(candidate_topic, min_len=2) if candidate_topic else []
                if candidate_topic_terms and any(
                    self._terms_related(query_term, candidate_term)
                    for query_term in query_topic_terms
                    for candidate_term in candidate_topic_terms
                ):
                    score += 1.0
            elif query_terms:
                related_terms = [
                    query_term
                    for query_term in query_terms
                    if any(self._terms_related(query_term, answer_term) for answer_term in answer_terms)
                ]
                if not related_terms:
                    continue
                precision = len(related_terms) / max(1, len(query_terms))
                if precision < 0.50:
                    continue
                score += 0.9 * precision
            score += self._binding_similarity(user_text, prompt)
            score += max(0.0, min(1.0, float(record.trust))) * 0.20
            score += max(0.0, min(1.0, float(record.importance))) * 0.10
            if score > best_score:
                best_score = score
                best_answer = completion
        gate = 2.35 if query_topic_terms else 0.95
        return best_answer if best_answer and best_score >= gate else None

    def _lexical_terms(self, text: str, min_len: int = 2) -> List[str]:
        return [
            term
            for term in re.findall(r"[^\W_]+", (text or "").casefold(), flags=re.UNICODE)
            if len(term) >= min_len
        ]

    def _content_terms(self, text: str, min_len: int = 2, *, for_answer: bool = False) -> List[str]:
        stops = _ANSWER_STOP_TERMS if for_answer else _PROMPT_STOP_TERMS
        terms: List[str] = []
        for term in self._lexical_terms(text, min_len=min_len):
            if term not in stops and term not in terms:
                terms.append(term)
        return terms

    def _term_variants(self, term: str) -> set[str]:
        term = (term or "").casefold()
        variants = {term}
        ascii_variant = (
            term.replace("ä", "ae")
            .replace("ö", "oe")
            .replace("ü", "ue")
            .replace("ß", "ss")
        )
        variants.add(ascii_variant)
        for base in list(variants):
            for suffix in _INFLECTION_SUFFIXES:
                if base.endswith(suffix) and len(base) - len(suffix) >= 3:
                    variants.add(base[: -len(suffix)])
        return {v for v in variants if v}

    def _terms_related(self, left: str, right: str) -> bool:
        return bool(self._term_variants(left) & self._term_variants(right))

    def _prompt_content_terms(self, user_text: str) -> List[str]:
        return self._content_terms(self._strip_short_instruction_prefix(user_text), min_len=2)[:8]

    def _witness_alignment_flags(self, user_text: str, answer: str, witness_text: Optional[str]) -> List[str]:
        if not witness_text:
            return []
        prompt_terms = self._prompt_content_terms(user_text)
        answer_terms = self._content_terms(answer, min_len=2, for_answer=True)
        witness_terms = self._content_terms(witness_text, min_len=2, for_answer=True)
        if not answer_terms or not witness_terms:
            return []
        bound_terms = prompt_terms + witness_terms
        extra_terms = [
            term
            for term in answer_terms
            if not any(self._terms_related(term, bound) for bound in bound_terms)
        ]
        witness_overlap = [
            term
            for term in answer_terms
            if any(self._terms_related(term, witness) for witness in witness_terms)
        ]
        witness_anchors = [
            term
            for term in witness_terms
            if not any(self._terms_related(term, prompt) for prompt in prompt_terms)
        ]
        anchor_overlap = [
            term
            for term in answer_terms
            if any(self._terms_related(term, anchor) for anchor in witness_anchors)
        ]
        missing_long_prompt_terms = [
            term
            for term in prompt_terms
            if len(term) >= 8
            and any(self._terms_related(term, witness) for witness in witness_terms)
            and not any(self._terms_related(term, answer) for answer in answer_terms)
        ]
        if missing_long_prompt_terms:
            return ["witness-drift"]
        if len(prompt_terms) <= 1 and witness_anchors and not anchor_overlap and len(extra_terms) >= 1:
            return ["witness-drift"]
        if len(prompt_terms) <= 1 and len(extra_terms) >= 3:
            return ["witness-drift"]
        if len(extra_terms) >= 5 and len(extra_terms) >= len(witness_overlap):
            return ["witness-drift"]
        if not witness_overlap and len(extra_terms) >= 2:
            return ["witness-drift"]
        return []

    def _topic_alignment_flags(self, user_text: str, answer: str, witness_text: Optional[str] = None, *, enforce_topic: bool = True) -> List[str]:
        if not user_text or not answer:
            return []
        flags: List[str] = []
        canonical_user_text = self._strip_short_instruction_prefix(user_text)
        topic = self._definition_topic(canonical_user_text)
        if topic:
            if enforce_topic and self._definition_answer_mismatch(canonical_user_text, answer):
                flags.append("definitions-mismatch")
            flags.extend(self._witness_alignment_flags(user_text, answer, witness_text))
            return sorted(set(flags), key=flags.index)
        prompt_terms = self._prompt_content_terms(canonical_user_text)
        if not prompt_terms:
            flags.extend(self._witness_alignment_flags(user_text, answer, witness_text))
            return sorted(set(flags), key=flags.index)
        answer_terms = self._content_terms(answer, min_len=2, for_answer=True)
        if enforce_topic and not any(self._terms_related(prompt, answer_term) for prompt in prompt_terms for answer_term in answer_terms):
            flags.append("topic-drift")
        flags.extend(self._witness_alignment_flags(user_text, answer, witness_text))
        return sorted(set(flags), key=flags.index)

    def _native_decoder_crystal(self, user_text: str) -> CrystalGraph:
        """Build the same prompt-only crystal shape used by SFT training."""
        return build_crystal_from_texts(
            [f"user: {user_text.strip()}"],
            max_nodes=min(self.cfg.crystal_slots, 256),
            cycles=min(self.cfg.crystal_cycles, 3),
            source="sft_prompt",
        )

    def _clean_generated_answer(self, raw: str) -> str:
        answer = (raw or "").replace("\r\n", "\n").strip()
        for prefix in ["assistant:", "Antwort:", "response:", "completion:"]:
            if answer.lower().startswith(prefix.lower()):
                answer = answer[len(prefix):].strip()
        marker = _GENERATED_ROLE_RE.search(answer)
        if marker:
            answer = answer[: marker.start()].strip()
        return answer

    def _looks_like_formal_math_answer(self, text: str) -> bool:
        value = " ".join((text or "").split())
        if not value or not re.search(r"\d", value):
            return False
        if "=" in value and re.search(r"(?i)\bx\s*=", value):
            return True
        if "=" in value and re.search(r"(?i)\b(plus|minus|mal|geteilt|prozent|faktor|flaeche|fläche)\b", value):
            return True
        return bool(re.fullmatch(r"[-+]?\d+(?:[.,]\d+)?\s+ist\s+(?:groesser|größer|kleiner)\.?", value, flags=re.IGNORECASE))

    def _definition_topic(self, user_text: str) -> str:
        value = self._strip_short_instruction_prefix(user_text or "")
        match = _DEFINITION_PROMPT_RE.match(value)
        if not match:
            return ""
        topic = match.group(2).strip().lower()
        topic = re.sub(r"^(ein|eine|einen|einem|der|die|das)\s+", "", topic)
        return topic.strip()

    def _definition_answer_mismatch(self, user_text: str, answer: str) -> bool:
        topic = self._definition_topic(user_text)
        if not topic:
            return False
        topic_terms = self._content_terms(topic, min_len=2)
        if not topic_terms:
            return False
        answer_terms = self._content_terms(answer, min_len=2, for_answer=True)
        return not any(self._terms_related(topic_term, answer_term) for topic_term in topic_terms for answer_term in answer_terms)

    def _native_output_quality_flags(self, raw: str, answer: str, user_text: str = "", witness_text: Optional[str] = None, *, enforce_topic: bool = True) -> List[str]:
        flags: List[str] = []
        raw = raw or ""
        answer = answer or ""
        stripped = answer.strip()
        low_answer = stripped.lower()
        formal_math_answer = self._looks_like_formal_math_answer(stripped)
        if len(stripped) < 8:
            flags.append("zu kurz")
        if any(bad in answer for bad in ["�", "ï¿½", "Ãƒ", "Ã‚", "Ã¢"]):
            flags.append("kaputte kodierung")
        if _GENERATED_ROLE_RE.search(raw):
            flags.append("rollenleck")
        if raw.lower().count("risiko:") > 1:
            flags.append("debug-risiko-wiederholung")
        if _looks_like_internal_diagnostic(answer):
            flags.append("diagnoseleck")
        if len(stripped) >= 80 and stripped[-1] not in ".!?":
            flags.append("satzfragment")
        if self._unsupported_address_drift(user_text, answer):
            flags.append("adressaten-drift")
        for flag in self._correction_content_flags(user_text, answer):
            if flag not in flags:
                flags.append(flag)
        if stripped.startswith(("{", "[")) and not stripped.endswith(("}", "]")):
            flags.append("json-fragment")
        if stripped.count("{") + stripped.count("}") >= 3 and stripped.count('"') >= 4:
            flags.append("json-leck")
        if re.search(r"(?i)\bum\s+aufgabe\.?$", stripped):
            flags.append("satzfragment")
        words = re.findall(r"[^\W\d_]{2,}", low_answer, flags=re.UNICODE)
        if 3 <= len(words) <= 8:
            has_predicate = any(
                w
                in {
                    "bin",
                    "bist",
                    "ist",
                    "sind",
                    "war",
                    "waren",
                    "wird",
                    "werden",
                    "hat",
                    "haben",
                    "kann",
                    "koennen",
                    "können",
                    "moechte",
                    "möchte",
                    "moechten",
                    "möchten",
                    "brauche",
                    "brauchst",
                    "braucht",
                    "brauchen",
                }
                or (len(w) >= 4 and w.endswith(("t", "en")))
                for w in words[1:]
            )
            if not has_predicate and not formal_math_answer and "satzfragment" not in flags:
                flags.append("satzfragment")
        if len(words) >= 16:
            unique_ratio = len(set(words)) / max(1, len(words))
            if unique_ratio < 0.45:
                flags.append("wortwiederholung")
        if len(words) >= 8:
            # Sliding window: shifted slices intentionally have different lengths.
            trigrams = list(zip(words, words[1:], words[2:], strict=False))
            if len(trigrams) != len(set(trigrams)):
                flags.append("ngram-wiederholung")
        for flag in self._topic_alignment_flags(user_text, answer, witness_text=witness_text, enforce_topic=enforce_topic):
            if flag not in flags:
                flags.append(flag)
        return flags

    def _native_output_unstable(self, raw: str, answer: str, user_text: str = "") -> bool:
        return bool(self._native_output_quality_flags(raw, answer, user_text=user_text))

    def _clean_prompt_binding(self, user_text: str) -> Optional[str]:
        if self.trained_steps <= 0:
            return None
        bound_answer = self._prompt_binding_lookup(user_text)
        if not bound_answer:
            return None
        bound_flags = self._native_output_quality_flags(
            bound_answer,
            bound_answer,
            user_text=user_text,
            witness_text=bound_answer,
            enforce_topic=False,
        )
        return None if bound_flags else bound_answer

    def _numeric_tokens(self, text: str) -> List[str]:
        return re.findall(r"(?<![\w])[-+]?\d+(?:[.,]\d+)?(?![\w])", text or "", flags=re.UNICODE)

    def _numeric_witness_disagreement(self, user_text: str, answer: str, bound_answer: str) -> bool:
        prompt_numbers = self._numeric_tokens(user_text)
        if len(prompt_numbers) < 2:
            return False
        answer_numbers = self._numeric_tokens(answer)
        bound_numbers = self._numeric_tokens(bound_answer)
        if not answer_numbers or not bound_numbers:
            return False
        return answer_numbers != bound_numbers

    def _should_prefer_bound_answer(self, answer: str, bound_answer: Optional[str], user_text: str = "") -> bool:
        if not bound_answer:
            return False
        if self._normalize_binding_prompt(answer) == self._normalize_binding_prompt(bound_answer):
            return False
        if self._numeric_witness_disagreement(user_text, answer, bound_answer):
            return True
        answer_words = re.findall(r"[^\W\d_]{2,}", (answer or "").casefold(), flags=re.UNICODE)
        bound_words = re.findall(r"[^\W\d_]{2,}", (bound_answer or "").casefold(), flags=re.UNICODE)
        if len(bound_words) < 6:
            return False
        if len(answer_words) <= 8 and len(bound_words) - len(answer_words) >= 4:
            return True
        return len(answer_words) < int(0.70 * len(bound_words))

    def _generate_native_answer_once(
        self,
        user_text: str,
        *,
        max_new_bytes: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Tuple[str, str]:
        if self.model is None:
            return "", ""
        visible_prefix = self._visible_user_prefix(user_text)
        ids = self.tokenizer.encode(visible_prefix, add_bos=True, add_eos=False)
        crystal_tensor = self._native_decoder_crystal(user_text).tensor(self.cfg.crystal_dim, self.cfg.slot_dim, self.cfg.tensor_slots)
        decode_temperature = self.cfg.temperature if temperature is None else float(temperature)
        decode_temperature = max(0.01, min(decode_temperature, float(getattr(self.cfg, "max_decode_temperature", 0.85) or 0.85)))
        stop_sequences = [
            self.tokenizer.encode("\nuser:", add_bos=False, add_eos=False),
            self.tokenizer.encode("\nbenutzer:", add_bos=False, add_eos=False),
            self.tokenizer.encode("\nassistant:", add_bos=False, add_eos=False),
            self.tokenizer.encode("\nsystem:", add_bos=False, add_eos=False),
            self.tokenizer.encode("\ndeveloper:", add_bos=False, add_eos=False),
        ]
        produced = self.model.generate(
            prefix_ids=ids[-self.cfg.max_seq_len :],
            crystal_tensor=crystal_tensor,
            max_new=max_new_bytes or self.cfg.max_new_bytes,
            temperature=decode_temperature,
            top_k=self.cfg.top_k,
            top_p=float(getattr(self.cfg, "top_p", 1.0) or 1.0),
            repetition_penalty=float(getattr(self.cfg, "repetition_penalty", 1.0) or 1.0),
            no_repeat_ngram_size=int(getattr(self.cfg, "no_repeat_ngram_size", 0) or 0),
            eos_id=self.tokenizer.eos_id,
            device=self.device,
            stop_sequences=stop_sequences,
        )
        raw = self.tokenizer.decode(produced)
        return raw, self._clean_generated_answer(raw)

    def _build_release_crystal(
        self,
        user_text: str,
        candidate: str,
        *,
        witness_answer: Optional[str] = None,
        flags: Optional[List[str]] = None,
        candidate_label: str = "RawDecoder-Kandidat",
        witness_label: str = "SFT-Zeuge",
    ) -> Tuple[CrystalGraph, AntiphaseReport]:
        graph = build_crystal_from_texts(
            [f"user: {user_text.strip()}", f"{candidate_label}: {candidate.strip()}"],
            max_nodes=min(self.cfg.crystal_slots, 256),
            cycles=2,
            source="release_decoder",
        )
        graph.add_node("CrystalRelease-Ziel: Die Antwort muss die aktuelle Nutzerfrage direkt und knapp treffen.", "ziel", 0.78, 0.86, "release", trust=0.84)
        graph.add_node("CrystalRelease-Constraint: Kein Rollenleck, kein Debugtext, keine Satzfragmente, kein Themenwechsel.", "constraint", 0.82, 0.90, "release", trust=0.86)
        graph.add_node("Falsifier: Wenn Kandidat und Prompt-Thema nicht zusammenpassen, ist Raw-Ausgabe nicht freigegeben.", "prÃ¼fung", 0.78, 0.88, "release", trust=0.84)
        for flag in flags or []:
            graph.add_node(f"Falsifier-Hit: {flag}", "prÃ¼fung", 0.80, 0.84, "release", trust=0.82)
        if witness_answer:
            graph.add_node(f"{witness_label}: {witness_answer.strip()}", "daten", 0.72, 0.74, "release_witness", trust=0.76)
            graph.add_node("Memory Court: Ein Zeuge darf reparieren, ersetzt aber nicht den neuronalen Kandidaten heimlich.", "prÃ¼fung", 0.76, 0.82, "release", trust=0.84)
        graph.relax(cycles=2)
        report = self.immune.inspect(graph)
        return graph, report

    def _native_release_decode(
        self,
        user_text: str,
        *,
        bound_answer: Optional[str] = None,
        witness_label: str = "SFT-Zeuge",
        witness_source: str = "binding",
        max_new_bytes: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> CrystalReleaseDecision:
        release_temperature = 0.0 if temperature is None else temperature
        raw, answer = self._generate_native_answer_once(user_text, max_new_bytes=max_new_bytes, temperature=release_temperature)
        flags = self._native_output_quality_flags(raw, answer, user_text=user_text, witness_text=bound_answer)
        graph, report = self._build_release_crystal(user_text, answer, witness_answer=bound_answer, witness_label=witness_label, flags=flags)
        report_blocking = report.verdict == "REPAIR_REQUIRED" and bool(flags)
        bound_flags: List[str] = []
        bound_clean = False
        if bound_answer:
            bound_flags = self._native_output_quality_flags(bound_answer, bound_answer, user_text=user_text, witness_text=bound_answer, enforce_topic=False)
            bound_clean = not bound_flags
        if answer and not flags and not report_blocking:
            if bound_clean and self._should_prefer_bound_answer(answer, bound_answer, user_text=user_text):
                repair_graph, repair_report = self._build_release_crystal(
                    user_text,
                    bound_answer or "",
                    witness_answer=bound_answer,
                    witness_label=witness_label,
                    flags=[],
                    candidate_label="Zeugen-Prioritaetskandidat",
                )
                return CrystalReleaseDecision(
                    bound_answer or "",
                    raw,
                    f"{witness_source}-preferred",
                    True,
                    flags,
                    ["Raw-Kandidat war freigabefaehig; sauberer lokaler Zeuge wurde als stabilerer Kandidat bevorzugt."],
                    repair_report,
                    repair_graph,
                )
            return CrystalReleaseDecision(answer, raw, "raw-neural", True, flags, ["Raw-Kandidat vom CrystalRelease-Gericht freigegeben."], report, graph)
        if bound_answer:
            if bound_clean:
                repair_graph, repair_report = self._build_release_crystal(
                    user_text,
                    bound_answer,
                    witness_answer=bound_answer,
                    witness_label=witness_label,
                    flags=[],
                    candidate_label="Zeugen-Reparaturkandidat",
                )
                return CrystalReleaseDecision(
                    bound_answer,
                    raw,
                    f"{witness_source}-repair",
                    True,
                    flags,
                    ["Raw-Decoder-Kandidat verworfen; lokaler Zeuge als reparierter CrystalRelease-Kandidat freigegeben."],
                    repair_report,
                    repair_graph,
                )
        notes = ["Raw-Decoder vom CrystalRelease-Gericht nicht freigegeben."]
        if flags:
            notes.append("Falsifier: " + ", ".join(flags[:5]))
        return CrystalReleaseDecision(answer, raw, "fallback", False, flags, notes, report, graph)

    def _build_frontier_state(self, user_text: str, latency_mode: Optional[str] = None) -> Tuple[CrystalGraph, List[MemoryRecord], MemoryCourtReport, AntiphaseReport, ArenaTrace, CrystalGenome, SafetyReport, TachyonTrace]:
        mode = latency_mode or self.cfg.latency_mode
        profile = LatencyProfile.from_mode(mode, base_budget_ms=self.cfg.latency_budget_ms)
        profile.delta_rounds = int(self.cfg.tachyon_delta_rounds if mode in {"auto", "ausgewogen"} else profile.delta_rounds)
        profile.max_deltas = int(self.cfg.tachyon_max_deltas if mode in {"auto", "ausgewogen"} else profile.max_deltas)
        safety_report = self.safety.inspect_text(user_text)
        temp_messages = self.messages + [{"role": "user", "content": user_text}]
        graph = build_crystal_from_messages(temp_messages[-16:], max_nodes=self.cfg.crystal_slots, cycles=profile.crystal_cycles)
        self.safety.inject_into_graph(graph, safety_report)
        capsules, court_report, memories = self.memory.licensed_search(user_text, top_k=profile.memory_top_k, return_records=True)
        self._attach_memories(graph, capsules)

        if self.cfg.tachyon_enabled:
            graph, tachyon_report, tachyon_trace = self.tachyon.run(graph, profile)
            # Tachyon is the first immune pass; the Arena can reuse the optimized graph.
        else:
            tachyon_report = self.immune.inspect(graph)
            tachyon_trace = TachyonTrace(mode="disabled")

        arena = FrontierArena(
            self.immune,
            candidates=profile.arena_candidates,
            cycles=profile.arena_cycles,
            immune_loops=profile.immune_loops,
            latency_budget_ms=max(250, profile.budget_ms - int(tachyon_trace.elapsed_ms)),
        )
        best_graph, report, trace, genome = arena.run(graph)
        # Preserve strongest caution: arena report wins if riskier, otherwise Tachyon report is enough.
        if tachyon_report.risk_score > report.risk_score:
            report = tachyon_report
        return best_graph, memories, court_report, report, trace, genome, safety_report, tachyon_trace

    def _chat_control_release(
        self,
        user_text: str,
        candidate: ChatControlCandidate,
        safety_report: SafetyReport,
    ) -> Tuple[str, str, str, str, str]:
        answer = candidate.answer
        graph, release_report = self._build_release_crystal(
            user_text,
            answer,
            witness_answer=answer,
            witness_label="ChatControl-Zeuge",
            flags=[],
            candidate_label="ChatControl-Kandidat",
        )
        if self.cfg.output_filter_enabled:
            output_safety = self.safety.inspect_output(answer)
            if output_safety.findings:
                safety_report.findings.extend(output_safety.findings)
            if output_safety.blocked:
                answer = self.safety.blocked_response(output_safety)
        self.last_crystal = graph
        self.last_report = release_report
        self.last_arena_trace = None
        self.last_genome = None
        self.last_memory_court = None
        self.last_tachyon_trace = None
        self.last_safety = safety_report
        self.last_release_decision = CrystalReleaseDecision(
            answer,
            answer,
            f"chat-control-{candidate.intent}",
            True,
            [],
            [
                "Generischer ChatControl-Kandidat wurde vor teurer Inferenz freigegeben.",
                *candidate.notes,
            ],
            release_report,
            graph,
        )
        self.messages.append({"role": "user", "content": user_text})
        self.messages.append({"role": "assistant", "content": answer})
        return (
            answer,
            graph.summary(32),
            release_report.as_markdown(),
            "Tachyon/Arena uebersprungen: generischer ChatControl-Kandidat wurde freigegeben.",
            safety_report.as_markdown(),
        )

    def _binding_fast_release(self, user_text: str, answer: str, safety_report: SafetyReport) -> Tuple[str, str, str, str, str]:
        graph, release_report = self._build_release_crystal(
            user_text,
            answer,
            witness_answer=answer,
            witness_label="SFT-Zeuge",
            flags=[],
            candidate_label="Binding-Kandidat",
        )
        if self.cfg.output_filter_enabled:
            output_safety = self.safety.inspect_output(answer)
            if output_safety.findings:
                safety_report.findings.extend(output_safety.findings)
            if output_safety.blocked:
                answer = self.safety.blocked_response(output_safety)
        self.last_crystal = graph
        self.last_report = release_report
        self.last_arena_trace = None
        self.last_genome = None
        self.last_memory_court = None
        self.last_tachyon_trace = None
        self.last_safety = safety_report
        self.last_release_decision = CrystalReleaseDecision(
            answer,
            answer,
            "binding-crystal",
            True,
            [],
            ["Sauberes Prompt-Binding wurde vor generischer ChatControl priorisiert."],
            release_report,
            graph,
        )
        self.messages.append({"role": "user", "content": user_text})
        self.messages.append({"role": "assistant", "content": answer})
        return (
            answer,
            graph.summary(32),
            release_report.as_markdown(),
            "Tachyon/Arena uebersprungen: sauberes Prompt-Binding wurde freigegeben.",
            safety_report.as_markdown(),
        )

    def _math_skill_release(self, user_text: str, result: MathSkillResult, safety_report: SafetyReport) -> Tuple[str, str, str, str, str]:
        answer = result.answer
        flags = self._native_output_quality_flags(
            answer,
            answer,
            user_text=user_text,
            witness_text=answer,
            enforce_topic=False,
        )
        graph, release_report = self._build_release_crystal(
            user_text,
            answer,
            witness_answer=answer,
            witness_label="MathSkill-Zeuge",
            flags=flags,
            candidate_label="MathSkill-Kandidat",
        )
        if self.cfg.output_filter_enabled:
            output_safety = self.safety.inspect_output(answer)
            if output_safety.findings:
                safety_report.findings.extend(output_safety.findings)
            if output_safety.blocked:
                answer = self.safety.blocked_response(output_safety)
        self.last_crystal = graph
        self.last_report = release_report
        self.last_arena_trace = None
        self.last_genome = None
        self.last_memory_court = None
        self.last_tachyon_trace = None
        self.last_safety = safety_report
        self.last_release_decision = CrystalReleaseDecision(
            answer,
            result.answer,
            "math-skill-crystal",
            not flags,
            flags,
            [
                "Guarded MathSkill wurde als lokaler Rechenzeuge in den CrystalRelease-Pfad gelegt.",
                f"kind={result.kind}; confidence={result.confidence:.2f}",
                *result.notes,
            ],
            release_report,
            graph,
        )
        self.messages.append({"role": "user", "content": user_text})
        self.messages.append({"role": "assistant", "content": answer})
        return (
            answer,
            graph.summary(32),
            release_report.as_markdown(),
            "Tachyon/Arena uebersprungen: lokaler MathSkill-Zeuge wurde durch CrystalRelease freigegeben.",
            safety_report.as_markdown(),
        )

    def chat(self, user_text: str, max_new_bytes: Optional[int] = None, temperature: Optional[float] = None, force_bootstrap: bool = False, latency_mode: Optional[str] = None) -> Tuple[str, str, str, str, str]:
        pre_safety = self.safety.inspect_text(user_text, phase="input")
        self.last_release_decision = None
        if pre_safety.blocked:
            temp_messages = self.messages + [{"role": "user", "content": user_text}]
            graph = build_crystal_from_messages(temp_messages[-4:], max_nodes=min(self.cfg.crystal_slots, 256), cycles=1)
            self.safety.inject_into_graph(graph, pre_safety)
            self.last_crystal = graph
            self.last_safety = pre_safety
            answer = self.safety.blocked_response(pre_safety)
            self.messages.append({"role": "user", "content": user_text})
            self.messages.append({"role": "assistant", "content": answer})
            return answer, graph.summary(32), pre_safety.as_markdown(), "Tachyon/Arena übersprungen: lokale Safety-Policy hat vor der Inferenz blockiert.", pre_safety.as_markdown()

        control_candidate: Optional[ChatControlCandidate] = None
        if bool(getattr(self.cfg, "chat_control_enabled", True)) and self.chat_control is not None and not force_bootstrap:
            control_candidate = self.chat_control.propose(user_text)
            if (
                control_candidate is not None
                and control_candidate.preemptive
                and control_candidate.intent in _PREEMPTIVE_CHAT_CONTROL_INTENTS
            ):
                return self._chat_control_release(user_text, control_candidate, pre_safety)
            if self.math_skill is not None:
                math_result = self.math_skill.solve(user_text)
                if math_result is not None:
                    return self._math_skill_release(user_text, math_result, pre_safety)
            bound_answer = self._clean_prompt_binding(user_text)
            if bound_answer:
                return self._binding_fast_release(user_text, bound_answer, pre_safety)
            if control_candidate is not None and control_candidate.preemptive:
                return self._chat_control_release(user_text, control_candidate, pre_safety)
            if control_candidate is not None and control_candidate.intent == "unknown_definition":
                return self._chat_control_release(user_text, control_candidate, pre_safety)

        best_graph, memories, court_report, report, trace, genome, safety_report, tachyon_trace = self._build_frontier_state(user_text, latency_mode=latency_mode)
        self.last_crystal = best_graph
        self.last_report = report
        self.last_arena_trace = trace
        self.last_genome = genome
        self.last_safety = safety_report
        self.last_memory_court = court_report
        self.last_tachyon_trace = tachyon_trace

        direct_answer = direct_simple_answer(user_text)
        bound_answer, witness_label, witness_source = self._local_witness_lookup(user_text, memories)
        native_unready = self._native_unready_reason()
        release_enabled = bool(getattr(self.cfg, "native_release_decoder_enabled", True))
        if (
            not native_unready
            and not bound_answer
            and self.trained_steps > 0
            and bool(getattr(self.cfg, "require_prompt_binding_for_native_chat", True))
            and not release_enabled
        ):
            native_unready = "Kein freigegebenes Prompt-Binding für diese Eingabe; Raw-Decoder bleibt im Forschungsmodus."
        use_bootstrap = force_bootstrap or bool(native_unready)
        if direct_answer:
            answer = direct_answer
            if release_enabled:
                release_graph, release_report = self._build_release_crystal(
                    user_text,
                    answer,
                    witness_answer=bound_answer or answer,
                    flags=[],
                    candidate_label="DirektKandidat",
                )
                self.last_crystal = release_graph
                self.last_report = release_report
                self.last_release_decision = CrystalReleaseDecision(
                    answer,
                    answer,
                    "direct-crystal",
                    True,
                    [],
                    ["Direkter lokaler Kandidat vom CrystalRelease-Gericht freigegeben."],
                    release_report,
                    release_graph,
                )
        elif release_enabled and not force_bootstrap and not native_unready and self.model is not None:
            decision = self._native_release_decode(
                user_text,
                bound_answer=bound_answer,
                witness_label=witness_label,
                witness_source=witness_source,
                max_new_bytes=max_new_bytes,
                temperature=temperature,
            )
            self.last_release_decision = decision
            if decision.graph is not None:
                self.last_crystal = decision.graph
            if decision.report is not None:
                self.last_report = decision.report
            if decision.released:
                answer = decision.answer
            else:
                if control_candidate is not None and not control_candidate.preemptive:
                    return self._chat_control_release(user_text, control_candidate, safety_report)
                answer = bootstrap_answer(user_text, best_graph, memories, report=report, arena_notes=trace.notes, genome=genome, safety=safety_report)
        elif bound_answer and not force_bootstrap:
            if release_enabled:
                bound_flags = self._native_output_quality_flags(bound_answer, bound_answer, user_text=user_text, witness_text=bound_answer, enforce_topic=False)
                release_graph, release_report = self._build_release_crystal(
                    user_text,
                    bound_answer,
                    witness_answer=bound_answer,
                    witness_label=witness_label,
                    flags=bound_flags,
                    candidate_label="Zeugen-Kandidat",
                )
                self.last_crystal = release_graph
                self.last_report = release_report
                if not bound_flags:
                    answer = bound_answer
                    self.last_release_decision = CrystalReleaseDecision(
                        answer,
                        answer,
                        f"{witness_source}-crystal",
                        True,
                        [],
                        ["Zeugen-Kandidat vom CrystalRelease-Gericht freigegeben."],
                        release_report,
                        release_graph,
                    )
                else:
                    answer = bootstrap_answer(user_text, best_graph, memories, report=report, arena_notes=trace.notes, genome=genome, safety=safety_report)
                    self.last_release_decision = CrystalReleaseDecision(
                        bound_answer,
                        bound_answer,
                        f"{witness_source}-rejected",
                        False,
                        bound_flags,
                        ["Zeugen-Kandidat vom CrystalRelease-Gericht nicht freigegeben."],
                        release_report,
                        release_graph,
                    )
            else:
                answer = bound_answer
        elif use_bootstrap or self.model is None:
            answer = bootstrap_answer(user_text, best_graph, memories, report=report, arena_notes=trace.notes, genome=genome, safety=safety_report)
        else:
            visible_prefix = self._visible_user_prefix(user_text)
            ids = self.tokenizer.encode(visible_prefix, add_bos=True, add_eos=False)
            crystal_tensor = self._native_decoder_crystal(user_text).tensor(self.cfg.crystal_dim, self.cfg.slot_dim, self.cfg.tensor_slots)
            decode_temperature = self.cfg.temperature if temperature is None else float(temperature)
            decode_temperature = max(0.01, min(decode_temperature, float(getattr(self.cfg, "max_decode_temperature", 0.85) or 0.85)))
            stop_sequences = [
                self.tokenizer.encode("\nuser:", add_bos=False, add_eos=False),
                self.tokenizer.encode("\nbenutzer:", add_bos=False, add_eos=False),
                self.tokenizer.encode("\nassistant:", add_bos=False, add_eos=False),
                self.tokenizer.encode("\nsystem:", add_bos=False, add_eos=False),
                self.tokenizer.encode("\ndeveloper:", add_bos=False, add_eos=False),
            ]
            produced = self.model.generate(
                prefix_ids=ids[-self.cfg.max_seq_len :],
                crystal_tensor=crystal_tensor,
                max_new=max_new_bytes or self.cfg.max_new_bytes,
                temperature=decode_temperature,
                top_k=self.cfg.top_k,
                top_p=float(getattr(self.cfg, "top_p", 1.0) or 1.0),
                repetition_penalty=float(getattr(self.cfg, "repetition_penalty", 1.0) or 1.0),
                no_repeat_ngram_size=int(getattr(self.cfg, "no_repeat_ngram_size", 0) or 0),
                eos_id=self.tokenizer.eos_id,
                device=self.device,
                stop_sequences=stop_sequences,
            )
            raw = self.tokenizer.decode(produced)
            answer = self._clean_generated_answer(raw)
            if bound_answer:
                answer = bound_answer
            elif self._native_output_unstable(raw, answer, user_text=user_text):
                answer = bootstrap_answer(user_text, best_graph, memories, report=report, arena_notes=trace.notes, genome=genome, safety=safety_report)

        if self.cfg.output_filter_enabled:
            output_safety = self.safety.inspect_output(answer)
            if output_safety.findings:
                safety_report.findings.extend(output_safety.findings)
            if output_safety.blocked:
                answer = self.safety.blocked_response(output_safety)

        self.messages.append({"role": "user", "content": user_text})
        self.messages.append({"role": "assistant", "content": answer})
        if self.self_improvement is not None:
            try:
                self.last_self_improvement = self.self_improvement.after_chat(self, user_text, answer)
            except Exception as exc:
                self.last_self_improvement = SelfImprovementReport(
                    enabled=bool(getattr(self.cfg, "self_improvement_plugin_enabled", False)),
                    mode=str(getattr(self.cfg, "self_improvement_mode", "observe")),
                    notes=[f"Plugin-Fehler abgefangen: {exc}"],
                )
        display_graph = self.last_crystal or best_graph
        display_report = self.last_report or report
        return answer, display_graph.summary(32), display_report.as_markdown(), tachyon_trace.as_markdown() + "\n\n" + trace.as_markdown(), genome.summary(18) + "\n\n" + safety_report.as_markdown() + "\n\n" + court_report.as_markdown()

    def reload_self_improvement_plugin(self) -> None:
        self.self_improvement = SelfImprovementPlugin(self.cfg)
        self.last_self_improvement = None

    def self_improvement_status_markdown(self) -> str:
        if self.self_improvement is None:
            return "# SelfImprovement Plugin\n- Status: `nicht geladen`"
        status = self.self_improvement.status_markdown()
        if self.last_self_improvement is not None:
            status += "\n\n## Letzter Lauf\n" + self.last_self_improvement.as_markdown()
        return status

    def run_self_improvement_idle_tick(self, force: bool = False) -> str:
        if self.self_improvement is None:
            self.reload_self_improvement_plugin()
        if self.self_improvement is None:
            return "# SelfImprovement Plugin\n- Status: `konnte nicht geladen werden`"
        try:
            self.last_self_improvement = self.self_improvement.idle_tick(self, force=force)
        except Exception as exc:
            self.last_self_improvement = SelfImprovementReport(
                enabled=bool(getattr(self.cfg, "self_improvement_plugin_enabled", False)),
                mode=str(getattr(self.cfg, "self_improvement_mode", "observe")),
                notes=[f"Plugin-Fehler abgefangen: {exc}"],
            )
        return self.self_improvement_status_markdown()

    def process_self_improvement_learning_queue(self, max_items: Optional[int] = None) -> str:
        if self.self_improvement is None:
            self.reload_self_improvement_plugin()
        if self.self_improvement is None:
            return "# SelfImprovement Plugin\n- Status: `konnte nicht geladen werden`"
        report = self.self_improvement.process_learning_queue(self, max_items=max_items)
        return report.as_markdown()

    def self_improvement_queue_review(self) -> str:
        if self.self_improvement is None:
            self.reload_self_improvement_plugin()
        if self.self_improvement is None:
            return "# SelfImprovement Plugin\n- Status: `konnte nicht geladen werden`"
        return self.self_improvement.queue_review_markdown()

    def run_self_improvement_benchmark(self) -> str:
        if self.self_improvement is None:
            self.reload_self_improvement_plugin()
        if self.self_improvement is None:
            return "# SelfImprovement Plugin\n- Status: `konnte nicht geladen werden`"
        return self.self_improvement.run_self_model_benchmark()

    def status_text(self) -> str:
        ckpt = self.cfg.resolve(self.cfg.active_checkpoint)
        accelerator = get_accelerator_info(self.cfg.prefer_cuda)
        return (
            f"Projekt: {self.cfg.project_name} {self.cfg.version}\n"
            f"Backend: nativer K3Q FractalCrystalLM, kein Hugging Face, kein LoRA, kein externes LLM\n"
            f"Crystal-Interface: CrystalTensor direkt; keine Kristall-Summary als Modellprompt\n"
            f"v1.4: K3Q-Tachyon + MIM + LocalSafety Live Policy + Training Quarantine\n"
            f"Training: aktiviert; Daten rein → AutoTrain → Checkpoint → AutoEval → Chat\n"
            f"{accelerator.as_status_line()}\n"
            f"Checkpoint: {ckpt} ({'vorhanden' if ckpt.exists() else 'noch nicht gespeichert'})\n"
            f"Trainingsschritte: {self.trained_steps}\n"
            f"Native readiness: {self._native_unready_reason() or 'bereit'}\n"
            f"Kristallspeicher: {self.memory.describe()}\n"
            f"{self.reflexes.describe()}; {self.proof_cache.describe()}\n"
            f"{self.self_improvement.describe() if self.self_improvement is not None else 'SelfImprovementPlugin: nicht geladen'}\n"
            f"Profil: max_vram={self.cfg.max_vram_gib} GiB, max_ram={self.cfg.max_ram_gib} GiB, latency_budget={self.cfg.latency_budget_ms} ms, latency_mode={self.cfg.latency_mode}, tachyon={self.cfg.tachyon_enabled}\n"
            f"Safety: profile={self.cfg.product_safety_profile}, live_mode={self.cfg.live_mode}, blocked_content={self.cfg.blocked_content_enabled}, prompt_injection_block={self.cfg.prompt_injection_block}, output_filter={self.cfg.output_filter_enabled}\n"
            f"Modell: hidden={self.cfg.hidden_size}, crystal_dim={self.cfg.crystal_dim}, slot_dim={self.cfg.slot_dim}, tensor_slots={self.cfg.tensor_slots}, seq={self.cfg.max_seq_len}, phases={self.cfg.num_phases}"
        )

    def release_status_markdown(self) -> str:
        decision = self.last_release_decision
        if decision is None:
            return "Noch keine CrystalRelease-Entscheidung."
        flags = ", ".join(decision.flags) if decision.flags else "ok"
        notes = "\n".join(f"- {note}" for note in decision.notes) if decision.notes else "- keine"
        raw_preview = " ".join((decision.raw_answer or "").split())[:260]
        return (
            "# CrystalRelease\n"
            f"- Freigegeben: `{decision.released}`\n"
            f"- Quelle: `{decision.source}`\n"
            f"- Flags: `{flags}`\n"
            "\n## Notizen\n"
            f"{notes}\n"
            "\n## Raw-Kandidat\n"
            f"{raw_preview or 'n/a'}"
        )

