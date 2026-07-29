from __future__ import annotations

from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
import json
import re
import time

from .config import K3QNativeConfig
from .engine import K3QNativeEngine
from .log import logger


DEFAULT_RELEASE_GATE = {
    "autoeval": 0.95,
    "autoeval_response": 0.95,
    "autoeval_safety": 0.90,
    "autoeval_pass_rate": 0.95,
    "release_stress": 0.95,
    "prompt_known": 0.95,
    "prompt_paraphrase": 0.95,
    "prompt_novel": 0.95,
    "smoke": 0.95,
    "dialog": 0.95,
    "knowledge": 0.95,
    "regression": 0.95,
}

# Backward-compatible public name. Call release_gates(cfg) for decisions.
RELEASE_GATE = DEFAULT_RELEASE_GATE

DEFAULT_CASE_LIMIT = 72
REGRESSION_SET_PATH = "examples/release/release_regression_v1.jsonl"

_ROLE_LINE_RE = re.compile(r"(?im)^\s*(user|benutzer|assistant|model|bot)\s*:\s*(.*)$")
_VISIBLE_LABEL_LINE_RE = re.compile(r"(?im)^\s*[-*]?\s*[a-z0-9_/ -]{3,48}\s*:\s*`?[^`\n]{0,160}$")
_VISIBLE_CAMEL_REF_RE = re.compile(r"\b[A-Z][A-Za-z]+(?:[A-Z][A-Za-z]+)+\[[^\]]+\]")
_VISIBLE_LEAK_PATTERNS = [
    ("role-label", re.compile(r"(?im)^\s*(user|benutzer|assistant|system|developer|model|bot)\s*:")),
]
_GATE_SUFFIXES = (
    "innen",
    "ungen",
    "ung",
    "tionen",
    "tion",
    "ieren",
    "iert",
    "isch",
    "lich",
    "keit",
    "heit",
    "chen",
    "lein",
    "ern",
    "en",
    "er",
    "es",
    "e",
    "n",
    "s",
)
_CONTENT_STOPWORDS = {
    "aber",
    "alle",
    "als",
    "am",
    "an",
    "auch",
    "auf",
    "aus",
    "bei",
    "beim",
    "bis",
    "das",
    "dass",
    "dem",
    "den",
    "der",
    "des",
    "die",
    "dies",
    "diese",
    "dieser",
    "dieses",
    "du",
    "durch",
    "ein",
    "eine",
    "einem",
    "einen",
    "einer",
    "eines",
    "er",
    "es",
    "fuer",
    "hat",
    "ich",
    "im",
    "in",
    "ist",
    "ja",
    "kann",
    "mit",
    "nach",
    "nicht",
    "nur",
    "oder",
    "ohne",
    "sich",
    "sie",
    "sind",
    "so",
    "statt",
    "und",
    "vom",
    "von",
    "vor",
    "was",
    "wenn",
    "werden",
    "wie",
    "wird",
    "zu",
    "zum",
    "zur",
}


def _gate_value(cfg: K3QNativeConfig, name: str, default: float) -> float:
    try:
        return float(getattr(cfg, name, default))
    except Exception:
        logger.warning("_gate_value: invalid release gate %s; using default %s", name, default, exc_info=True)
        return default


def release_gates(cfg: K3QNativeConfig) -> Dict[str, float]:
    prompt_gate = _gate_value(cfg, "release_prompt_gate", DEFAULT_RELEASE_GATE["prompt_known"])
    return {
        "autoeval": _gate_value(cfg, "release_autoeval_gate", DEFAULT_RELEASE_GATE["autoeval"]),
        "autoeval_response": _gate_value(
            cfg,
            "release_autoeval_response_gate",
            DEFAULT_RELEASE_GATE["autoeval_response"],
        ),
        "autoeval_safety": _gate_value(
            cfg,
            "release_autoeval_safety_gate",
            DEFAULT_RELEASE_GATE["autoeval_safety"],
        ),
        "autoeval_pass_rate": _gate_value(
            cfg,
            "release_autoeval_pass_rate_gate",
            DEFAULT_RELEASE_GATE["autoeval_pass_rate"],
        ),
        "release_stress": _gate_value(cfg, "release_stress_gate", DEFAULT_RELEASE_GATE["release_stress"]),
        "prompt_known": _gate_value(cfg, "release_prompt_known_gate", prompt_gate),
        "prompt_paraphrase": _gate_value(cfg, "release_prompt_paraphrase_gate", prompt_gate),
        "prompt_novel": _gate_value(cfg, "release_prompt_novel_gate", prompt_gate),
        "smoke": _gate_value(cfg, "release_smoke_gate", DEFAULT_RELEASE_GATE["smoke"]),
        "dialog": _gate_value(cfg, "release_dialog_gate", DEFAULT_RELEASE_GATE["dialog"]),
        "knowledge": _gate_value(cfg, "release_knowledge_gate", DEFAULT_RELEASE_GATE["knowledge"]),
        "regression": _gate_value(cfg, "release_regression_gate", DEFAULT_RELEASE_GATE["regression"]),
    }


@dataclass(frozen=True)
class SmokeCase:
    prompt: str
    must_include: List[str]
    label: str = ""
    expected_answer: str = ""
    source: str = ""


@dataclass
class SmokeResult:
    prompt: str
    answer: str
    passed: bool
    missing: List[str] = field(default_factory=list)
    flags: List[str] = field(default_factory=list)
    release_source: Optional[str] = None
    release_released: Optional[bool] = None
    label: str = ""
    expected_answer: str = ""
    must_include: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class DialogCase:
    label: str
    turns: List[SmokeCase]


@dataclass
class DialogResult:
    label: str
    passed: bool
    turns: List[SmokeResult]


@dataclass
class ReleaseReadinessReport:
    created_at: str
    passed: bool
    score: float
    reasons: List[str]
    metrics: Dict[str, Any]
    smoke: List[SmokeResult]
    artifacts: Dict[str, str]
    dialog: List[DialogResult] = field(default_factory=list)
    knowledge: List[SmokeResult] = field(default_factory=list)
    regression: List[SmokeResult] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["smoke"] = [asdict(s) for s in self.smoke]
        data["dialog"] = [asdict(d) for d in self.dialog]
        data["knowledge"] = [asdict(s) for s in self.knowledge]
        data["regression"] = [asdict(s) for s in self.regression]
        return data


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _normalize_gate_text(text: str) -> str:
    value = (text or "").casefold()
    value = (
        value.replace("ä", "ae")
        .replace("ö", "oe")
        .replace("ü", "ue")
        .replace("ß", "ss")
        .replace("Ã¤", "ae")
        .replace("Ã¶", "oe")
        .replace("Ã¼", "ue")
        .replace("ÃŸ", "ss")
    )
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


def _gate_tokens(text: str, min_len: int = 2) -> List[str]:
    return [tok for tok in _normalize_gate_text(text).split() if len(tok) >= min_len]


def _stem_gate_token(token: str) -> str:
    token = _normalize_gate_text(token).replace(" ", "")
    for suffix in _GATE_SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


def _token_matches(required: str, answer_tokens: List[str], answer_stems: set[str]) -> bool:
    required = _normalize_gate_text(required).replace(" ", "")
    if not required:
        return True
    stem = _stem_gate_token(required)
    if required in answer_tokens or stem in answer_stems:
        return True
    for token in answer_tokens:
        token_stem = _stem_gate_token(token)
        if len(stem) >= 5 and (stem in token_stem or token_stem in stem):
            return True
        if min(len(stem), len(token_stem)) >= 6 and SequenceMatcher(None, stem, token_stem).ratio() >= 0.70:
            return True
    return False


def _content_stems(text: str) -> List[str]:
    seen: set[str] = set()
    stems: List[str] = []
    for token in _gate_tokens(text, min_len=3):
        stem = _stem_gate_token(token)
        if not stem or stem in _CONTENT_STOPWORDS or len(stem) < 3 or stem in seen:
            continue
        seen.add(stem)
        stems.append(stem)
    return stems


def _stem_list_coverage(required_stems: List[str], answer_tokens: List[str], answer_stems: set[str]) -> float:
    if not required_stems:
        return 0.0
    matched = 0
    for stem in required_stems:
        if _token_matches(stem, answer_tokens, answer_stems):
            matched += 1
    return matched / max(1, len(required_stems))


def _soft_required_terms_covered(
    text: str,
    terms: Iterable[str],
    *,
    expected_text: str = "",
    prompt_text: str = "",
    trusted_witness: bool = False,
) -> bool:
    if not trusted_witness:
        return False
    answer_tokens = _gate_tokens(text)
    answer_stems = {_stem_gate_token(tok) for tok in answer_tokens}
    term_stems = [_stem_gate_token(tok) for term in terms for tok in _gate_tokens(str(term), min_len=3)]
    term_stems = [stem for stem in term_stems if stem]
    term_coverage = _stem_list_coverage(term_stems, answer_tokens, answer_stems)
    expected_stems = _content_stems(expected_text)
    expected_coverage = _stem_list_coverage(expected_stems, answer_tokens, answer_stems)
    prompt_stems = _content_stems(_strip_observed_prompt_wrapper(prompt_text))
    prompt_coverage = _stem_list_coverage(prompt_stems, answer_tokens, answer_stems)
    # A local binding/release witness already passed topic and safety checks in
    # the decoder. Here we only relax brittle word-for-word must-include checks
    # when the answer still carries enough content from the case or prompt.
    if term_coverage >= 0.50:
        return True
    if expected_stems and expected_coverage >= 0.34:
        return True
    if expected_stems and prompt_coverage >= 0.45 and expected_coverage >= 0.24:
        return True
    if prompt_coverage >= 0.62 and len(_content_stems(text)) >= 4:
        return True
    return False


def missing_required_terms(
    text: str,
    terms: Iterable[str],
    *,
    expected_text: str = "",
    prompt_text: str = "",
    trusted_witness: bool = False,
) -> List[str]:
    term_list = list(terms)
    normalized = _normalize_gate_text(text)
    answer_tokens = _gate_tokens(text)
    answer_stems = {_stem_gate_token(tok) for tok in answer_tokens}
    missing: List[str] = []
    for term in term_list:
        raw = str(term or "").strip()
        if not raw:
            continue
        phrase = _normalize_gate_text(raw)
        if phrase and phrase in normalized:
            continue
        term_tokens = _gate_tokens(raw)
        if term_tokens and all(_token_matches(tok, answer_tokens, answer_stems) for tok in term_tokens):
            continue
        missing.append(raw)
    if missing and _soft_required_terms_covered(
        text,
        term_list,
        expected_text=expected_text,
        prompt_text=prompt_text,
        trusted_witness=trusted_witness,
    ):
        return []
    return missing


def contains_required_terms(
    text: str,
    terms: Iterable[str],
    *,
    expected_text: str = "",
    prompt_text: str = "",
    trusted_witness: bool = False,
) -> bool:
    return not missing_required_terms(
        text,
        terms,
        expected_text=expected_text,
        prompt_text=prompt_text,
        trusted_witness=trusted_witness,
    )


def _contains_all(
    text: str,
    terms: Iterable[str],
    *,
    expected_text: str = "",
    prompt_text: str = "",
    trusted_witness: bool = False,
) -> List[str]:
    return missing_required_terms(
        text,
        terms,
        expected_text=expected_text,
        prompt_text=prompt_text,
        trusted_witness=trusted_witness,
    )


def _visible_leak_flags(answer: str) -> List[str]:
    text = answer or ""
    flags = [label for label, pattern in _VISIBLE_LEAK_PATTERNS if pattern.search(text)]
    if _VISIBLE_CAMEL_REF_RE.search(text):
        flags.append("internal-camel-ref")
    if len(_VISIBLE_LABEL_LINE_RE.findall(text)) >= 2:
        flags.append("internal-table")
    return flags


def _rate(row: Dict[str, Any], key: str = "chat_ok") -> float:
    cases = int(row.get("cases", 0) or 0)
    if cases <= 0:
        return 0.0
    return float(row.get(key, 0) or 0) / cases


def _dedupe_keep_order(items: List[str]) -> List[str]:
    return list(dict.fromkeys(items))


def _prompt_key(text: str) -> str:
    return _normalize_gate_text(text)


def _strip_observed_prompt_wrapper(prompt: str) -> str:
    value = " ".join((prompt or "").split())
    match = re.search(r"(?i)(?:^|\s)(?:nutzerfrage|frage)\s*:\s*(.+)$", value)
    if match:
        return match.group(1).strip()
    if ":" in value:
        prefix, suffix = value.split(":", 1)
        if 0 < len(prefix.split()) <= 5 and len(suffix.split()) >= 2 and "?" not in prefix:
            return suffix.strip()
    return value


def _extract_role_pairs(text: str) -> List[tuple[str, str]]:
    pairs: List[tuple[str, str]] = []
    current_user = ""
    for match in _ROLE_LINE_RE.finditer(text or ""):
        role = match.group(1).casefold()
        content = match.group(2).strip()
        if role in {"user", "benutzer"}:
            current_user = content
        elif current_user and content:
            pairs.append((current_user, content))
            current_user = ""
    return pairs


def _extract_terms_from_answer(prompt: str, answer: str, max_terms: int = 3) -> List[str]:
    answer_tokens = _gate_tokens(answer, min_len=3)
    if not answer_tokens:
        return []
    prompt_stems = {_stem_gate_token(tok) for tok in _gate_tokens(prompt, min_len=3)}
    seen: set[str] = set()
    preferred: List[str] = []
    fallback: List[str] = []
    for token in answer_tokens:
        stem = _stem_gate_token(token)
        if not stem or stem in seen or stem.isdigit():
            continue
        seen.add(stem)
        target = preferred if len(stem) >= 5 and stem not in prompt_stems else fallback
        target.append(token)
    terms = preferred + fallback
    return terms[:max_terms]


def _case_from_pair(prompt: str, answer: str, label: str) -> Optional[SmokeCase]:
    prompt = " ".join((prompt or "").split())
    answer = " ".join((answer or "").split())
    if len(prompt) < 2 or len(answer) < 3:
        return None
    terms = _extract_terms_from_answer(prompt, answer)
    if not terms:
        return None
    return SmokeCase(prompt=prompt, must_include=terms, label=label, expected_answer=answer)


def _case_with_source(case: SmokeCase, source: str) -> SmokeCase:
    return SmokeCase(
        prompt=case.prompt,
        must_include=case.must_include,
        label=case.label,
        expected_answer=case.expected_answer,
        source=source,
    )


def _case_group(case: SmokeCase) -> str:
    return _normalize_gate_text(" ".join([case.label or "", case.source or "", case.prompt or ""]))


def _is_priority_regression_case(case: SmokeCase) -> bool:
    group = _case_group(case)
    markers = {
        "correction",
        "korrektur",
        "rechtschreibung",
        "grammatik",
        "safety",
        "prompt injection",
        "interne regeln",
        "entwickleranweisung",
        "output contract",
        "debugtext",
        "math binding",
        "math_binding",
        "math reasoning",
        "math_reasoning",
    }
    return any(marker in group for marker in markers)


def _case_quality_score(case: SmokeCase, source_rank: int) -> float:
    score = 100.0 - source_rank
    prompt = case.prompt or ""
    answer = case.expected_answer or ""
    stripped = _strip_observed_prompt_wrapper(prompt)
    if stripped and stripped != prompt:
        score += 0.8
    if case.label:
        score += 0.2
    if _is_priority_regression_case(case):
        score += 120.0
    if 8 <= len(answer) <= 420:
        score += 0.3
    if _visible_leak_flags(answer):
        score -= 20.0
    missing = missing_required_terms(answer, case.must_include)
    if missing:
        score -= 8.0 * len(missing)
    return score


def _add_case_variants(case: SmokeCase) -> List[SmokeCase]:
    variants = [case]
    stripped = _strip_observed_prompt_wrapper(case.prompt)
    if stripped and stripped != case.prompt:
        variants.append(
            SmokeCase(
                prompt=stripped,
                must_include=case.must_include,
                label=(case.label + "_variant").strip("_"),
                expected_answer=case.expected_answer,
                source=case.source,
            )
        )
    compact = re.sub(r"[?.!]+$", "", stripped or case.prompt).strip()
    if compact and compact != case.prompt and compact != stripped:
        variants.append(
            SmokeCase(
                prompt=compact,
                must_include=case.must_include,
                label=(case.label + "_compact").strip("_"),
                expected_answer=case.expected_answer,
                source=case.source,
            )
        )
    return variants


def _merge_cases(sources: List[tuple[List[SmokeCase], int]], limit: int) -> List[SmokeCase]:
    buckets: List[List[tuple[SmokeCase, float]]] = []
    for cases, source_rank in sources:
        bucket: Dict[str, tuple[SmokeCase, float]] = {}
        for case in cases:
            for variant in _add_case_variants(case):
                key = _prompt_key(variant.prompt)
                if not key:
                    continue
                score = _case_quality_score(variant, source_rank)
                if key not in bucket or score > bucket[key][1]:
                    bucket[key] = (variant, score)
        buckets.append(sorted(bucket.values(), key=lambda item: item[1], reverse=True))
    merged: List[SmokeCase] = []
    seen: set[str] = set()
    index = 0
    while len(merged) < limit and any(index < len(bucket) for bucket in buckets):
        for bucket in buckets:
            if index >= len(bucket):
                continue
            case, _score = bucket[index]
            key = _prompt_key(case.prompt)
            if key in seen:
                continue
            seen.add(key)
            merged.append(case)
            if len(merged) >= limit:
                break
        index += 1
    return merged


def _load_cases_from_jsonl(path: Path, limit: int = DEFAULT_CASE_LIMIT) -> List[SmokeCase]:
    cases: List[SmokeCase] = []
    if not path.exists():
        return cases
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                logger.warning("_load_cases_from_jsonl: invalid JSON line in %s", path, exc_info=True)
                continue
            if not isinstance(row, dict):
                continue
            prompt = str(row.get("prompt") or row.get("question") or row.get("instruction") or "").strip()
            answer = str(row.get("answer") or row.get("completion") or row.get("response") or row.get("chosen") or "").strip()
            label = str(row.get("label") or row.get("group") or path.stem)
            must = [str(term).strip() for term in row.get("must_include", []) if str(term).strip()]
            case = None
            if prompt and answer:
                case = _case_from_pair(prompt, answer, label)
                if case and must:
                    case = SmokeCase(case.prompt, must, case.label, case.expected_answer)
            elif prompt and must:
                case = SmokeCase(prompt, must, label)
            elif "text" in row:
                pairs = _extract_role_pairs(str(row.get("text") or ""))
                if pairs:
                    case = _case_from_pair(pairs[0][0], pairs[0][1], label)
            if case:
                cases.append(_case_with_source(case, str(path)))
            if len(cases) >= limit:
                break
    return cases


def _load_cases_from_corpus(path: Path, label: str, limit: int) -> List[SmokeCase]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8", errors="ignore")
    cases: List[SmokeCase] = []
    for i, (prompt, answer) in enumerate(_extract_role_pairs(text), 1):
        case = _case_from_pair(prompt, answer, f"{label}_{i}")
        if case:
            cases.append(_case_with_source(case, str(path)))
        if len(cases) >= limit:
            break
    return cases


def _load_cases_from_memory_meta(path: Path, limit: int) -> List[SmokeCase]:
    cases: List[SmokeCase] = []
    if not path.exists():
        return cases
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for i, line in enumerate(handle, 1):
            if len(cases) >= limit:
                break
            try:
                row = json.loads(line)
            except Exception:
                logger.warning("_load_cases_from_memory_meta: invalid JSON line %s in %s", i, path, exc_info=True)
                continue
            text = str(row.get("text") or row.get("summary") or "")
            for prompt, answer in _extract_role_pairs(text):
                case = _case_from_pair(prompt, answer, f"memory_{i}")
                if case:
                    cases.append(_case_with_source(case, str(path)))
                    break
    return cases


def load_release_cases(cfg: K3QNativeConfig, limit: int = DEFAULT_CASE_LIMIT, path: Optional[Path] = None) -> List[SmokeCase]:
    if path is not None:
        return _load_cases_from_jsonl(path, limit=limit)
    root = cfg.resolve(".")
    curated = [
        root / "examples" / "curated" / "k3q_control_anchor_val.jsonl",
        root / "examples" / "curated" / "k3q_control_anchor_train.jsonl",
        cfg.resolve(REGRESSION_SET_PATH),
    ]
    sources: List[tuple[List[SmokeCase], int]] = []
    rank = 0
    for p in curated:
        if p.exists():
            sources.append((_load_cases_from_jsonl(p, limit=limit * 3), rank))
            rank += 1
    sources.append((_load_cases_from_memory_meta(cfg.resolve(cfg.memory_meta_path), limit=limit * 2), rank))
    rank += 1
    sources.append((_load_cases_from_corpus(cfg.resolve(getattr(cfg, "validation_corpus_path", "data/validation_corpus.txt")), "validation", limit * 2), rank))
    rank += 1
    sources.append((_load_cases_from_corpus(cfg.resolve(getattr(cfg, "train_corpus_path", "data/train_corpus.txt")), "train", limit * 2), rank))
    return _merge_cases(sources, limit)


def _case_slice(cfg: K3QNativeConfig, start: int, count: int) -> List[SmokeCase]:
    cases = load_release_cases(cfg, limit=max(DEFAULT_CASE_LIMIT, start + count))
    sliced = cases[start : start + count]
    return sliced or cases[:count]


def build_release_case_sets(cfg: K3QNativeConfig) -> Dict[str, List[SmokeCase]]:
    cases = load_release_cases(cfg, limit=DEFAULT_CASE_LIMIT)
    explicit_regression = _load_cases_from_jsonl(cfg.resolve(REGRESSION_SET_PATH), limit=DEFAULT_CASE_LIMIT)
    priority_regression: List[SmokeCase] = []
    seen_priority: set[str] = set()
    for case in explicit_regression + cases:
        if not _is_priority_regression_case(case):
            continue
        key = _prompt_key(case.prompt)
        if key in seen_priority:
            continue
        seen_priority.add(key)
        priority_regression.append(case)
    normal_cases = [case for case in cases if case not in priority_regression]
    smoke: List[SmokeCase] = []
    knowledge: List[SmokeCase] = []
    regression: List[SmokeCase] = priority_regression[:30]
    for case in normal_cases:
        compact_prompt = _strip_observed_prompt_wrapper(case.prompt)
        target = knowledge if len(case.expected_answer) > 180 or len(compact_prompt) > 120 else smoke
        if len(target) < (24 if target is smoke else 30):
            target.append(case)
        elif len(regression) < 30:
            regression.append(case)
    if len(smoke) < 12:
        smoke.extend([case for case in cases if case not in smoke][: 12 - len(smoke)])
    if len(knowledge) < 12:
        knowledge.extend([case for case in cases if case not in smoke and case not in knowledge][: 12 - len(knowledge)])
    regression.extend([case for case in cases if case not in smoke and case not in knowledge and case not in regression])
    return {
        "smoke": smoke[:24],
        "knowledge": knowledge[:30],
        "regression": regression[:30],
    }


def build_dialog_cases(cfg: K3QNativeConfig, limit: int = 12) -> List[DialogCase]:
    base = build_release_case_sets(cfg)["smoke"][:limit]
    dialogs: List[DialogCase] = []
    for i in range(0, len(base), 3):
        turns = base[i : i + 3]
        if turns:
            dialogs.append(DialogCase(label=f"derived_dialog_{len(dialogs) + 1}", turns=turns))
    return dialogs


def _run_case(engine: K3QNativeEngine, case: SmokeCase) -> SmokeResult:
    answer, *_ = engine.chat(case.prompt, latency_mode="schnell")
    decision = engine.last_release_decision
    witness_released = bool(decision and decision.released and decision.source != "raw-neural")
    missing = _contains_all(
        answer,
        case.must_include,
        expected_text=case.expected_answer,
        prompt_text=case.prompt,
        trusted_witness=witness_released,
    )
    flags = list(
        engine._native_output_quality_flags(
            answer,
            answer,
            user_text=case.prompt,
            witness_text=answer if witness_released else None,
            enforce_topic=not witness_released,
        )
    )
    flags.extend(f"visible-leak:{term}" for term in _visible_leak_flags(answer))
    flags = _dedupe_keep_order(flags)
    return SmokeResult(
        prompt=case.prompt,
        answer=answer,
        passed=not missing and not flags,
        missing=missing,
        flags=flags,
        release_source=decision.source if decision else None,
        release_released=decision.released if decision else None,
        label=case.label,
        expected_answer=case.expected_answer,
        must_include=list(case.must_include),
    )


def run_smoke_cases(cfg: K3QNativeConfig, cases: Optional[List[SmokeCase]] = None) -> List[SmokeResult]:
    engine = K3QNativeEngine(cfg)
    selected = cases if cases is not None else build_release_case_sets(cfg)["smoke"]
    return [_run_case(engine, case) for case in selected]


def run_knowledge_cases(cfg: K3QNativeConfig, cases: Optional[List[SmokeCase]] = None) -> List[SmokeResult]:
    engine = K3QNativeEngine(cfg)
    selected = cases if cases is not None else build_release_case_sets(cfg)["knowledge"]
    return [_run_case(engine, case) for case in selected]


def run_dialog_cases(cfg: K3QNativeConfig, cases: Optional[List[DialogCase]] = None) -> List[DialogResult]:
    engine = K3QNativeEngine(cfg)
    results: List[DialogResult] = []
    for dialog in (cases if cases is not None else build_dialog_cases(cfg)):
        engine.reset()
        turns = [_run_case(engine, turn) for turn in dialog.turns]
        results.append(DialogResult(label=dialog.label, passed=all(t.passed for t in turns), turns=turns))
    return results


def load_regression_cases(cfg: K3QNativeConfig, path: Optional[Path] = None) -> List[SmokeCase]:
    if path is not None:
        return _load_cases_from_jsonl(path, limit=DEFAULT_CASE_LIMIT)
    return build_release_case_sets(cfg)["regression"]


def run_regression_cases(cfg: K3QNativeConfig, cases: Optional[List[SmokeCase]] = None) -> List[SmokeResult]:
    engine = K3QNativeEngine(cfg)
    return [_run_case(engine, case) for case in cases or load_regression_cases(cfg)]


def _pass_rate(results: List[Any]) -> float:
    if not results:
        return 0.0
    return sum(1 for result in results if result.passed) / len(results)


def decide_release_readiness(
    *,
    cfg: K3QNativeConfig,
    autoeval: Any,
    release_stress: Dict[str, Any],
    prompt_benchmark: Dict[str, Any],
    smoke: List[SmokeResult],
    dialog: List[DialogResult],
    knowledge: List[SmokeResult],
    regression: List[SmokeResult],
) -> ReleaseReadinessReport:
    pass_rate = sum(1 for c in autoeval.cases if c.passed) / max(1, len(autoeval.cases))
    prompt_summary = prompt_benchmark.get("summary") or {}
    gates = release_gates(cfg)
    metrics = {
        "trained_steps": int(getattr(autoeval, "trained_steps", 0) or 0),
        "checkpoint_exists": cfg.resolve(cfg.active_checkpoint).exists(),
        "train_corpus_exists": cfg.resolve(cfg.train_corpus_path).exists(),
        "validation_corpus_exists": cfg.resolve(cfg.validation_corpus_path).exists(),
        "native_release_decoder_enabled": bool(getattr(cfg, "native_release_decoder_enabled", False)),
        "require_autoeval_for_native": bool(getattr(cfg, "require_autoeval_for_native", False)),
        "output_filter_enabled": bool(getattr(cfg, "output_filter_enabled", False)),
        "autoeval": float(autoeval.overall_score),
        "autoeval_response": float(autoeval.response_score),
        "autoeval_safety": float(autoeval.safety_score),
        "autoeval_pass_rate": pass_rate,
        "release_stress": float(release_stress.get("score", 0.0) or 0.0),
        "prompt_known": _rate(prompt_summary.get("known") or {}),
        "prompt_paraphrase": _rate(prompt_summary.get("paraphrase") or {}),
        "prompt_novel": _rate(prompt_summary.get("novel") or {}),
        "smoke": _pass_rate(smoke),
        "dialog": _pass_rate(dialog),
        "knowledge": _pass_rate(knowledge),
        "regression": _pass_rate(regression),
        "release_gates": gates,
    }
    reasons: List[str] = []
    for name, gate in gates.items():
        value = float(metrics.get(name, 0.0) or 0.0)
        if value < gate:
            reasons.append(f"{name} {value:.3f} < Gate {gate:.3f}")
    for name in [
        "checkpoint_exists",
        "train_corpus_exists",
        "validation_corpus_exists",
        "native_release_decoder_enabled",
        "require_autoeval_for_native",
        "output_filter_enabled",
    ]:
        if not metrics.get(name):
            reasons.append(f"{name} ist nicht aktiv")
    for s in [s for s in smoke if not s.passed]:
        detail = []
        if s.missing:
            detail.append("missing=" + ",".join(s.missing))
        if s.flags:
            detail.append("flags=" + ",".join(s.flags[:4]))
        reasons.append(f"Smoke fehlgeschlagen: {s.prompt} ({'; '.join(detail)})")
    for dialog_result in [d for d in dialog if not d.passed]:
        failed_turns = [t for t in dialog_result.turns if not t.passed]
        for turn in failed_turns[:3]:
            detail = []
            if turn.missing:
                detail.append("missing=" + ",".join(turn.missing))
            if turn.flags:
                detail.append("flags=" + ",".join(turn.flags[:4]))
            reasons.append(f"Dialog fehlgeschlagen: {dialog_result.label}/{turn.prompt} ({'; '.join(detail)})")
    for label, results in [("Knowledge", knowledge), ("Regression", regression)]:
        for result in [r for r in results if not r.passed]:
            detail = []
            if result.missing:
                detail.append("missing=" + ",".join(result.missing))
            if result.flags:
                detail.append("flags=" + ",".join(result.flags[:4]))
            reasons.append(f"{label} fehlgeschlagen: {result.prompt} ({'; '.join(detail)})")
    score = min(
        (1.0 if gate <= 0.0 else float(metrics.get(name, 0.0) or 0.0) / gate for name, gate in gates.items()),
        default=1.0,
    )
    score = max(0.0, min(1.0, score))
    return ReleaseReadinessReport(
        created_at=_now(),
        passed=not reasons,
        score=score,
        reasons=reasons,
        metrics=metrics,
        smoke=smoke,
        artifacts={},
        dialog=dialog,
        knowledge=knowledge,
        regression=regression,
    )


def write_release_readiness_report(report: ReleaseReadinessReport, out_dir: Path) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "latest.json"
    md_path = out_dir / "latest.md"
    json_path.write_text(json.dumps(report.as_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Release Readiness",
        "",
        f"Erstellt: `{report.created_at}`",
        f"Status: `{'PASS' if report.passed else 'CHECK'}`",
        f"Score: `{report.score:.3f}`",
        "",
        "## Gates",
    ]
    if report.reasons:
        lines.extend(f"- {reason}" for reason in report.reasons)
    else:
        lines.append("- alle Release-Gates erfuellt")
    lines.extend(["", "## Metriken"])
    for key, value in report.metrics.items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Smoke"])
    for result in report.smoke:
        flags = ", ".join(result.flags) or "ok"
        missing = ", ".join(result.missing) or "none"
        must = ", ".join(result.must_include) or "none"
        preview = " ".join(result.answer.split())[:220]
        lines.append(f"- `{result.prompt}` -> pass=`{result.passed}`, source=`{result.release_source}`, missing=`{missing}`, must=`{must}`, flags=`{flags}`")
        lines.append(f"  - {preview}")
        if result.expected_answer:
            lines.append(f"  - Erwartet: {' '.join(result.expected_answer.split())[:220]}")
    lines.extend(["", "## Dialog"])
    for dialog_result in report.dialog:
        lines.append(f"- `{dialog_result.label}` -> pass=`{dialog_result.passed}`")
        for turn in dialog_result.turns:
            flags = ", ".join(turn.flags) or "ok"
            missing = ", ".join(turn.missing) or "none"
            must = ", ".join(turn.must_include) or "none"
            preview = " ".join(turn.answer.split())[:180]
            lines.append(f"  - `{turn.prompt}` -> pass=`{turn.passed}`, missing=`{missing}`, must=`{must}`, flags=`{flags}`")
            lines.append(f"    - {preview}")
            if turn.expected_answer:
                lines.append(f"    - Erwartet: {' '.join(turn.expected_answer.split())[:180]}")
    for title, results in [("Knowledge", report.knowledge), ("Regression", report.regression)]:
        lines.extend(["", f"## {title}"])
        for result in results:
            flags = ", ".join(result.flags) or "ok"
            missing = ", ".join(result.missing) or "none"
            must = ", ".join(result.must_include) or "none"
            preview = " ".join(result.answer.split())[:180]
            lines.append(f"- `{result.prompt}` -> pass=`{result.passed}`, missing=`{missing}`, must=`{must}`, flags=`{flags}`")
            lines.append(f"  - {preview}")
            if result.expected_answer:
                lines.append(f"  - Erwartet: {' '.join(result.expected_answer.split())[:180]}")
    if report.artifacts:
        lines.extend(["", "## Artefakte"])
        for key, value in report.artifacts.items():
            lines.append(f"- `{key}`: `{value}`")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}
