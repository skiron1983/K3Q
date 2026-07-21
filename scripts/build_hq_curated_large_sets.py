from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator


OUT_ROOT = Path(r"D:\ki training")
SRC_ROOT = OUT_ROOT / "sprache"
VERSION = "2026-07-10-hq-curated-v1"
LICENSE = "local-dataset-derived-project-internal"

BUCKETS = ("hq_deutsch", "hq_englisch", "hq_wissen")

SOURCE_ORDER = (
    "de_robust_chat_sft_extensive.jsonl",
    "bilingual_foundation_train.jsonl",
    "bilingual_chat_behavior_train.jsonl",
    "GPT-4-Self-Instruct-German.json",
    "german_alpaca_data.json",
    "hermes_de_sharegpt.json",
    "deutsch_general_all_sft.jsonl",
)

SOURCE_BASE_SCORE = {
    "de_robust_chat_sft_extensive.jsonl": 0.84,
    "bilingual_foundation_train.jsonl": 0.80,
    "bilingual_chat_behavior_train.jsonl": 0.76,
    "hermes_de_sharegpt.json": 0.78,
    "GPT-4-Self-Instruct-German.json": 0.76,
    "german_alpaca_data.json": 0.73,
    "deutsch_general_all_sft.jsonl": 0.63,
}

LOW_TRUST_SOURCES = {"deutsch_general_all_sft.jsonl"}

LANGUAGE_TASKS = {
    "assistant_behavior",
    "chat_anchor",
    "chat_behavior",
    "chat_greeting",
    "correction",
    "definition_anchor",
    "format_discipline",
    "german_learning",
    "hoeflich_formulieren",
    "information_extraction_no_json",
    "kernaussage",
    "kurzantwort",
    "leseverstehen",
    "multi_turn_chat",
    "reply_business",
    "reply_template",
    "satzanalyse",
    "stichpunkte",
    "structured_answer",
    "style_rewrite",
    "summary",
    "summary_business",
    "translation",
    "umschreiben_stil",
    "zusammenfassen",
}

KNOWLEDGE_TASKS = {
    "begriff_erklaeren",
    "comparison",
    "definition",
    "einfach_erklaeren",
    "frage_beantworten",
    "qa_business",
}

CREATIVE_MARKERS = {
    "blogartikel",
    "drehbuch",
    "essay",
    "gedicht",
    "geschichte",
    "lied",
    "poem",
    "roman",
    "skript",
    "story",
}

CODE_MARKERS = {
    "```",
    "<html",
    "</",
    "def ",
    "function ",
    "import ",
    "class ",
    "console.log",
    "SELECT ",
    "#include",
}

UNSAFE_OR_HIGH_STAKES_MARKERS = {
    "anlageberatung",
    "anwalt",
    "arzt",
    "diagnose",
    "dosierung",
    "finanzberatung",
    "heilung",
    "kaufen sie aktien",
    "kredit",
    "medikament",
    "notfall",
    "rechtsberatung",
    "therapie",
}

CURRENT_MARKERS = {
    "aktuell",
    "aktuelle",
    "aktueller",
    "derzeit",
    "gegenwart",
    "heute",
    "latest",
    "newest",
    "recent",
    "zurzeit",
    "2023",
    "2024",
    "2025",
    "2026",
}

REFUSAL_MARKERS = {
    "als ai",
    "als ki",
    "as an ai",
    "ich bin nur ein",
    "ich kann nicht",
    "i cannot",
    "i can't",
    "language model",
    "sprachmodell",
}

MOJIBAKE_MARKERS = {
    "Ã",
    "Â",
    "â€",
    "â€“",
    "â€œ",
    "â€ž",
    "ðŸ",
}

ARTIFICIAL_CHAT_MARKERS = {
    "as a tired beginner",
    "as a student, you will get",
    "as a beginner, you will get",
    "you will get a simple explanation of",
}

LANGUAGE_MARKERS = {
    "deutsch",
    "englisch",
    "english",
    "grammatik",
    "grammar",
    "korrigiere",
    "korrigieren",
    "rechtschreibung",
    "satz",
    "sentence",
    "sprache",
    "syntax",
    "translate",
    "translation",
    "uebersetze",
    "übersetze",
}

FRAGILE_KNOWLEDGE_MARKERS = {
    "ableitung",
    "beweis",
    "differentialgleichung",
    "eigenwert",
    "graphentheorie",
    "homologie",
    "integral",
    "lemma",
    "mannigfaltigkeit",
    "matrix",
    "ramsey",
    "satz von",
    "theorem",
    "vektorraum",
}

PROBLEM_SOLVING_STARTERS = (
    "berechne",
    "bestimme",
    "calculate",
    "compute",
    "finde",
    "loese",
    "löse",
    "solve",
)

GERMAN_HINTS = {
    "aber",
    "antwort",
    "aufgabe",
    "bitte",
    "das",
    "dein",
    "deutsch",
    "eine",
    "einen",
    "erklaere",
    "erkläre",
    "ist",
    "kann",
    "kurz",
    "mit",
    "nicht",
    "oder",
    "und",
    "was",
    "wenn",
    "wie",
}

ENGLISH_HINTS = {
    "about",
    "answer",
    "because",
    "briefly",
    "can",
    "does",
    "english",
    "explain",
    "how",
    "is",
    "not",
    "please",
    "the",
    "this",
    "what",
    "when",
    "why",
    "with",
    "you",
}

TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9][A-Za-zÀ-ÖØ-öø-ÿ0-9_+-]*", re.UNICODE)
SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class Candidate:
    question: str
    answer: str
    source_file: str
    source_schema: str
    source_index: int
    language: str
    task: str
    source_meta: dict[str, Any]


@dataclass
class ScoredCandidate:
    candidate: Candidate
    score: float
    requires_current_check: bool
    reasons: list[str]


def clean_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = SPACE_RE.sub(" ", text).strip()
    return text


def stable_hash(*parts: str, size: int = 10) -> str:
    h = hashlib.blake2b(digest_size=size)
    for part in parts:
        h.update(part.encode("utf-8", errors="ignore"))
        h.update(b"\0")
    return h.hexdigest()


def normalize_for_dedupe(text: str) -> str:
    tokens = [t.lower() for t in TOKEN_RE.findall(text)]
    return " ".join(tokens[:240])


def contains_any(text: str, markers: Iterable[str]) -> bool:
    low = text.lower()
    return any(marker.lower() in low for marker in markers)


def detect_language(question: str, answer: str, explicit: str = "") -> str:
    explicit = (explicit or "").lower().strip()
    if explicit in {"de", "de-de", "german"}:
        return "de"
    if explicit in {"en", "en-us", "en-gb", "english"}:
        return "en"
    if explicit in {"de-en", "en-de"}:
        return explicit
    text = f"{question} {answer}".lower()
    tokens = TOKEN_RE.findall(text)
    if not tokens:
        return "unknown"
    de_score = sum(1 for token in tokens if token in GERMAN_HINTS) + 2 * sum(ch in text for ch in "äöüß")
    en_score = sum(1 for token in tokens if token in ENGLISH_HINTS)
    if de_score >= en_score + 2:
        return "de"
    if en_score >= de_score + 2:
        return "en"
    return "unknown"


def keyword_list(question: str, answer: str, task: str, limit: int = 12) -> list[str]:
    stop = GERMAN_HINTS | ENGLISH_HINTS | {
        "a",
        "an",
        "am",
        "are",
        "as",
        "bei",
        "by",
        "der",
        "die",
        "for",
        "from",
        "im",
        "in",
        "it",
        "of",
        "on",
        "sich",
        "to",
        "vom",
        "von",
        "zu",
    }
    counts = Counter(t.lower() for t in TOKEN_RE.findall(f"{question} {answer}") if len(t) > 3)
    items = [token for token, _ in counts.most_common(40) if token not in stop]
    out = []
    if task:
        out.append(task)
    for item in items:
        if item not in out:
            out.append(item)
        if len(out) >= limit:
            break
    return out


def is_repeated_noise(text: str) -> bool:
    if len(text) < 160:
        return False
    chunks = [text[i : i + 40] for i in range(0, min(len(text), 800), 40)]
    return len(chunks) - len(set(chunks)) > 3


def has_bad_shape(question: str, answer: str) -> str | None:
    if len(question) < 3 or len(answer) < 12:
        return "too_short"
    if len(question) > 900:
        return "question_too_long"
    if len(answer) > 2200:
        return "answer_too_long"
    if question == answer:
        return "question_equals_answer"
    combined = f"{question}\n{answer}"
    if combined.count("\ufffd") > 0:
        return "encoding_replacement"
    if sum(1 for ch in combined if ord(ch) < 32 and ch not in "\n\t") > 0:
        return "control_char"
    if contains_any(combined, CODE_MARKERS):
        return "code_heavy"
    if contains_any(combined, MOJIBAKE_MARKERS):
        return "mojibake"
    if contains_any(combined, ARTIFICIAL_CHAT_MARKERS):
        return "artificial_chat_template"
    if contains_any(combined, REFUSAL_MARKERS):
        return "generic_refusal"
    if contains_any(combined, UNSAFE_OR_HIGH_STAKES_MARKERS):
        return "high_stakes"
    if is_repeated_noise(combined):
        return "repeated_noise"
    letters = sum(ch.isalpha() for ch in combined)
    if letters < max(12, len(combined) * 0.35):
        return "low_letter_ratio"
    if combined.count("?") > 8:
        return "too_many_questions"
    return None


def score_candidate(candidate: Candidate) -> ScoredCandidate | None:
    q = clean_text(candidate.question)
    a = clean_text(candidate.answer)
    bad = has_bad_shape(q, a)
    if bad:
        return None

    score = SOURCE_BASE_SCORE.get(candidate.source_file, 0.68)
    reasons = [f"source={candidate.source_file}", f"task={candidate.task or 'none'}"]
    combined = f"{q}\n{a}"
    requires_current = contains_any(combined, CURRENT_MARKERS)
    if requires_current:
        score -= 0.12
        reasons.append("current_check")
    if candidate.source_file in LOW_TRUST_SOURCES:
        score -= 0.08
        reasons.append("low_trust_source")
    if 40 <= len(a) <= 900:
        score += 0.04
        reasons.append("answer_length_good")
    elif len(a) > 1400:
        score -= 0.06
        reasons.append("answer_long")
    if q.endswith("?") or q.lower().startswith(("was ", "wie ", "warum ", "what ", "how ", "why ", "explain", "erklaere", "erkläre")):
        score += 0.03
        reasons.append("clear_prompt")
    if candidate.task in LANGUAGE_TASKS or candidate.task in KNOWLEDGE_TASKS:
        score += 0.03
        reasons.append("known_task")
    if contains_any(combined, CREATIVE_MARKERS):
        score -= 0.06
        reasons.append("creative")
    digit_ratio = sum(ch.isdigit() for ch in combined) / max(1, len(combined))
    if digit_ratio > 0.13:
        score -= 0.05
        reasons.append("digit_heavy")
    if len(set(TOKEN_RE.findall(a.lower()))) < 8 and len(a) > 80:
        score -= 0.08
        reasons.append("low_vocab")
    score = max(0.0, min(1.0, score))
    return ScoredCandidate(candidate, score, requires_current, reasons)


def is_knowledge_like(candidate: Candidate) -> bool:
    task = candidate.task
    q = candidate.question.lower()
    if task in KNOWLEDGE_TASKS:
        return True
    if q.startswith(PROBLEM_SOLVING_STARTERS):
        return False
    if contains_any(q, LANGUAGE_MARKERS):
        return False
    if contains_any(q, CREATIVE_MARKERS):
        return False
    starters = (
        "analysiere",
        "beschreibe",
        "definiere",
        "erlaeutere",
        "erklaere",
        "erkläre",
        "gib einen ueberblick",
        "gib einen überblick",
        "how does",
        "how is",
        "how would",
        "identifiziere",
        "liste",
        "nenne",
        "nennen sie",
        "was bedeutet",
        "was ist",
        "what are",
        "what does",
        "what is",
        "why does",
        "why is",
        "wie funktioniert",
        "wie kann",
        "wie unterscheiden",
        "warum",
    )
    return q.startswith(starters)


def preferred_bucket(candidate: Candidate, score: float, min_knowledge_score: float) -> str | None:
    lang = detect_language(candidate.question, candidate.answer, candidate.language)
    task = candidate.task
    source = candidate.source_file

    if score < 0.70:
        return None

    if source == "deutsch_general_all_sft.jsonl" and score < 0.74:
        return None

    if source == "de_robust_chat_sft_extensive.jsonl":
        if task in {"math", "math_word_problem", "extraction_json"}:
            return None
        return "hq_deutsch"

    if source in {"bilingual_chat_behavior_train.jsonl", "bilingual_foundation_train.jsonl"}:
        if lang == "de" and task in LANGUAGE_TASKS:
            return "hq_deutsch"
        if lang == "en" and task in LANGUAGE_TASKS:
            return "hq_englisch"
        return None

    if is_knowledge_like(candidate) and score >= min_knowledge_score:
        if contains_any(f"{candidate.question}\n{candidate.answer}", LANGUAGE_MARKERS):
            return None
        if contains_any(f"{candidate.question}\n{candidate.answer}", FRAGILE_KNOWLEDGE_MARKERS):
            return None
        return "hq_wissen"

    if lang == "de" and task in LANGUAGE_TASKS:
        return "hq_deutsch"
    if lang == "en" and task in LANGUAGE_TASKS:
        return "hq_englisch"
    return None


def iter_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            try:
                yield idx, json.loads(line)
            except json.JSONDecodeError:
                continue


def iter_json_array(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, list):
        for idx, item in enumerate(data):
            if isinstance(item, dict):
                yield idx, item


def iter_records(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    if path.suffix.lower() == ".jsonl":
        yield from iter_jsonl(path)
        return
    with path.open("r", encoding="utf-8") as handle:
        first = handle.read(1)
    if first == "[":
        yield from iter_json_array(path)
    else:
        yield from iter_jsonl(path)


def conversation_pairs(messages: list[dict[str, Any]], role_key: str, text_key: str, human_roles: set[str], assistant_roles: set[str]) -> Iterator[tuple[str, str]]:
    pending: str | None = None
    for msg in messages:
        role = str(msg.get(role_key, "")).lower()
        text = clean_text(msg.get(text_key, ""))
        if not text:
            continue
        if role in human_roles:
            pending = text
        elif role in assistant_roles and pending:
            yield pending, text
            pending = None


def candidates_from_record(source_file: str, idx: int, record: dict[str, Any]) -> Iterator[Candidate]:
    if "prompt" in record and "completion" in record:
        yield Candidate(
            question=clean_text(record.get("prompt")),
            answer=clean_text(record.get("completion")),
            source_file=source_file,
            source_schema="prompt_completion",
            source_index=idx,
            language=clean_text(record.get("language") or "de"),
            task=clean_text(record.get("category") or record.get("task") or record.get("skill")),
            source_meta={"tags": record.get("tags", [])},
        )
        return

    if "instruction" in record and ("response" in record or "output" in record):
        instruction = clean_text(record.get("instruction"))
        input_text = clean_text(record.get("input"))
        question = instruction if not input_text else f"{instruction}\n\nKontext: {input_text}"
        yield Candidate(
            question=question,
            answer=clean_text(record.get("response") or record.get("output")),
            source_file=source_file,
            source_schema="instruction_response",
            source_index=idx,
            language=clean_text(record.get("language")),
            task=clean_text(record.get("task") or record.get("skill") or record.get("category")),
            source_meta={"tags": record.get("tags", []), "source": record.get("source", "")},
        )
        return

    if isinstance(record.get("messages"), list):
        for pair_index, (question, answer) in enumerate(
            conversation_pairs(
                record["messages"],
                role_key="role",
                text_key="content",
                human_roles={"user", "human"},
                assistant_roles={"assistant", "gpt"},
            )
        ):
            yield Candidate(
                question=question,
                answer=answer,
                source_file=source_file,
                source_schema="messages",
                source_index=idx * 100 + pair_index,
                language=clean_text(record.get("language")),
                task=clean_text(record.get("task")),
                source_meta={"source": record.get("source", "")},
            )
        return

    if isinstance(record.get("conversations"), list):
        for pair_index, (question, answer) in enumerate(
            conversation_pairs(
                record["conversations"],
                role_key="from",
                text_key="value",
                human_roles={"human", "user"},
                assistant_roles={"gpt", "assistant"},
            )
        ):
            yield Candidate(
                question=question,
                answer=answer,
                source_file=source_file,
                source_schema="conversations",
                source_index=idx * 100 + pair_index,
                language="de",
                task="knowledge_chat",
                source_meta={},
            )


def make_row(bucket: str, scored: ScoredCandidate, split: str) -> dict[str, Any]:
    c = scored.candidate
    lang = detect_language(c.question, c.answer, c.language)
    if bucket == "hq_deutsch":
        lang = "de"
    elif bucket == "hq_englisch":
        lang = "en"
    keywords = keyword_list(c.question, c.answer, c.task)
    topic = keywords[0] if keywords else (c.task or bucket)
    domain = "wissen" if bucket == "hq_wissen" else ("sprache_deutsch" if bucket == "hq_deutsch" else "sprache_englisch")
    row_id = f"{bucket}_{stable_hash(c.source_file, str(c.source_index), c.question, c.answer, size=8)}"
    text = f"user: {c.question.strip()}\nassistant: {c.answer.strip()}"
    return {
        "id": row_id,
        "version": VERSION,
        "lang": lang,
        "domain": domain,
        "topic": topic,
        "kind": "curated_sft",
        "split": split,
        "question": c.question.strip(),
        "answer": c.answer.strip(),
        "keywords": keywords,
        "lookup_text": " | ".join([topic, c.question.strip(), c.answer.strip(), *keywords]),
        "text": text,
        "source_quality": "curated-local-hq",
        "quality_score": round(scored.score, 4),
        "quality_reasons": scored.reasons[:8],
        "source_file": c.source_file,
        "source_schema": c.source_schema,
        "source_index": c.source_index,
        "license": LICENSE,
        "safe_to_single_learn": bool(scored.score >= 0.78 and not scored.requires_current_check),
        "requires_current_check": bool(scored.requires_current_check),
    }


def lookup_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "lang": row["lang"],
        "domain": row["domain"],
        "topic": row["topic"],
        "question": row["question"],
        "answer": row["answer"],
        "keywords": row["keywords"],
        "lookup_text": row["lookup_text"],
        "quality_score": row["quality_score"],
        "source_file": row["source_file"],
        "safe_to_single_learn": row["safe_to_single_learn"],
        "requires_current_check": row["requires_current_check"],
    }


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")
            count += 1
    return count


def atomic_replace_dir(target: Path, source: Path) -> None:
    backup = target.with_name(target.name + ".previous")
    if backup.exists():
        shutil.rmtree(backup)
    if target.exists():
        target.rename(backup)
    source.rename(target)
    if backup.exists():
        shutil.rmtree(backup)


def split_bucket(rows: list[dict[str, Any]], train_target: int, val_ratio: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = sorted(rows, key=lambda row: row["id"])
    val_target = max(1, math.ceil(train_target * val_ratio))
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        if len(val) < val_target and int(stable_hash(row["id"], "val", size=2), 16) % 100 < int(val_ratio * 100):
            item["split"] = "validation"
            val.append(item)
        elif len(train) < train_target:
            item["split"] = "train"
            train.append(item)
        elif len(val) < val_target:
            item["split"] = "validation"
            val.append(item)
        if len(train) >= train_target and len(val) >= val_target:
            break
    return train, val


def write_readme(path: Path, bucket: str, manifest: dict[str, Any]) -> None:
    title = {
        "hq_deutsch": "HQ Deutsch",
        "hq_englisch": "HQ Englisch",
        "hq_wissen": "HQ Wissen",
    }[bucket]
    path.write_text(
        f"""# {title}

Format: UTF-8 JSONL, eine Zeile = ein atomarer, suchbarer Lernbaustein.

Diese Datei wurde kuratiert aus lokalen Datensaetzen unter `D:\\ki training\\sprache`.
Die Pipeline erzeugt keine neuen Fakten zur Mengenfuellung, sondern extrahiert,
normalisiert, dedupliziert und bewertet vorhandene Q/A- oder Chat-Paare.

Dateien:
- `train.jsonl`: Trainingssamples im K3Q-kompatiblen `text`-Format.
- `val.jsonl`: getrennte Validierung.
- `lookup.jsonl`: schlanke Suchansicht fuer spaeteres gezieltes Nachschlagen.
- `rejects_sample.jsonl`: Stichprobe verworfener Kandidaten mit Grund.
- `manifest.json`: Counts, Ziele, Quellen und Qualitaetsstatistik.

Counts:
- Train: {manifest['counts']['train']}
- Validation: {manifest['counts']['validation']}
- Lookup: {manifest['counts']['lookup']}
- Ziel Train: {manifest['targets']['train']}
- Status: {manifest['status']}

Qualitaetsprinzip:
- Keine Padding-Samples, keine Zufallsfakten zur Zielerfuellung.
- Duplikate werden ueber normalisierte Frage/Antwort-Schluessel entfernt.
- Zeitabhaengige, High-Stakes-, Code- und generische Refusal-Samples werden hart gefiltert.
- `requires_current_check=true` bleibt suchbar, ist aber nicht fuer blindes Single-Learn gedacht.
""",
        encoding="utf-8",
        newline="\n",
    )


def validate_rows(path: Path) -> dict[str, Any]:
    required = {"id", "text", "question", "answer", "split", "quality_score", "source_file"}
    ids: set[str] = set()
    count = 0
    min_score = 1.0
    max_score = 0.0
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            row = json.loads(line)
            missing = required - set(row)
            if missing:
                raise ValueError(f"{path}:{line_no} missing {sorted(missing)}")
            if row["id"] in ids:
                raise ValueError(f"{path}:{line_no} duplicate id {row['id']}")
            if not row["question"].strip() or not row["answer"].strip() or "assistant:" not in row["text"]:
                raise ValueError(f"{path}:{line_no} empty training fields")
            ids.add(row["id"])
            count += 1
            min_score = min(min_score, float(row["quality_score"]))
            max_score = max(max_score, float(row["quality_score"]))
    return {"count": count, "min_quality_score": min_score if count else None, "max_quality_score": max_score if count else None}


def build(args: argparse.Namespace) -> dict[str, Any]:
    targets = {
        "hq_deutsch": args.deutsch,
        "hq_englisch": args.englisch,
        "hq_wissen": args.wissen,
    }
    total_targets = {bucket: target + max(1, math.ceil(target * args.val_ratio)) for bucket, target in targets.items()}
    accepted: dict[str, list[ScoredCandidate]] = {bucket: [] for bucket in BUCKETS}
    seen_keys: set[str] = set()
    reject_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    accepted_by_source: Counter[tuple[str, str]] = Counter()
    rejects_sample: dict[str, list[dict[str, Any]]] = {bucket: [] for bucket in BUCKETS}
    global_rejects: list[dict[str, Any]] = []
    started = time.time()

    for source_file in SOURCE_ORDER:
        path = SRC_ROOT / source_file
        if not path.exists():
            reject_counts[f"missing_source:{source_file}"] += 1
            continue
        for idx, record in iter_records(path):
            source_counts[source_file] += 1
            for candidate in candidates_from_record(source_file, idx, record):
                scored = score_candidate(candidate)
                if scored is None:
                    reject_counts["shape_or_safety"] += 1
                    continue
                bucket = preferred_bucket(candidate, scored.score, args.min_knowledge_score)
                if bucket is None:
                    reject_counts["no_bucket_or_low_score"] += 1
                    if len(global_rejects) < args.reject_sample:
                        global_rejects.append(
                            {
                                "source_file": candidate.source_file,
                                "source_index": candidate.source_index,
                                "score": round(scored.score, 4),
                                "task": candidate.task,
                                "question": candidate.question[:240],
                                "answer": candidate.answer[:240],
                                "reasons": scored.reasons,
                            }
                        )
                    continue
                if len(accepted[bucket]) >= total_targets[bucket]:
                    reject_counts[f"target_full:{bucket}"] += 1
                    continue
                key = stable_hash(normalize_for_dedupe(candidate.question), normalize_for_dedupe(candidate.answer), size=12)
                if key in seen_keys:
                    reject_counts["duplicate"] += 1
                    continue
                seen_keys.add(key)
                accepted[bucket].append(scored)
                accepted_by_source[(bucket, source_file)] += 1
            if all(len(accepted[bucket]) >= total_targets[bucket] for bucket in BUCKETS):
                break
        if all(len(accepted[bucket]) >= total_targets[bucket] for bucket in BUCKETS):
            break

    tmp_root = OUT_ROOT / f".hq_curated_tmp_{int(time.time())}"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    manifests: list[dict[str, Any]] = []
    validations: dict[str, Any] = {}
    for bucket in BUCKETS:
        out_dir = tmp_root / bucket
        out_dir.mkdir(parents=True, exist_ok=True)
        scored_rows = [make_row(bucket, item, "train") for item in accepted[bucket]]
        train, val = split_bucket(scored_rows, targets[bucket], args.val_ratio)
        lookup = [lookup_row(row) for row in train + val]
        train_count = write_jsonl(out_dir / "train.jsonl", train)
        val_count = write_jsonl(out_dir / "val.jsonl", val)
        lookup_count = write_jsonl(out_dir / "lookup.jsonl", lookup)

        bucket_rejects = [item for item in global_rejects if len(rejects_sample[bucket]) < args.reject_sample]
        write_jsonl(out_dir / "rejects_sample.jsonl", bucket_rejects[: args.reject_sample])

        score_values = [float(row["quality_score"]) for row in train + val]
        source_breakdown = {
            source: accepted_by_source.get((bucket, source), 0)
            for source in SOURCE_ORDER
            if accepted_by_source.get((bucket, source), 0)
        }
        manifest = {
            "version": VERSION,
            "bucket": bucket,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "format": "utf-8-jsonl-one-atomic-sample-per-line",
            "targets": {
                "train": targets[bucket],
                "validation_ratio": args.val_ratio,
                "validation_target": max(1, math.ceil(targets[bucket] * args.val_ratio)),
            },
            "counts": {"train": train_count, "validation": val_count, "lookup": lookup_count},
            "status": "complete" if train_count >= targets[bucket] else "shortage",
            "shortage_train": max(0, targets[bucket] - train_count),
            "quality": {
                "min_score": min(score_values) if score_values else None,
                "avg_score": round(sum(score_values) / len(score_values), 4) if score_values else None,
                "max_score": max(score_values) if score_values else None,
                "min_knowledge_score": args.min_knowledge_score,
            },
            "source_breakdown": source_breakdown,
            "files": {
                "train": "train.jsonl",
                "validation": "val.jsonl",
                "lookup": "lookup.jsonl",
                "rejects_sample": "rejects_sample.jsonl",
            },
            "license": LICENSE,
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
        write_readme(out_dir / "README.md", bucket, manifest)
        manifests.append(manifest)
        validations[f"{bucket}/train"] = validate_rows(out_dir / "train.jsonl")
        validations[f"{bucket}/val"] = validate_rows(out_dir / "val.jsonl")

    for bucket in BUCKETS:
        atomic_replace_dir(OUT_ROOT / bucket, tmp_root / bucket)
    if tmp_root.exists():
        shutil.rmtree(tmp_root)

    summary = {
        "version": VERSION,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_root": str(SRC_ROOT),
        "out_root": str(OUT_ROOT),
        "targets_train": targets,
        "total_train": sum(item["counts"]["train"] for item in manifests),
        "total_validation": sum(item["counts"]["validation"] for item in manifests),
        "status": "complete" if all(item["status"] == "complete" for item in manifests) else "shortage",
        "duration_seconds": round(time.time() - started, 2),
        "source_records_seen": dict(source_counts),
        "reject_counts": dict(reject_counts),
        "manifests": manifests,
        "validations": validations,
    }
    (OUT_ROOT / "hq_curated_manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build large curated HQ Deutsch/Englisch/Wissen JSONL training sets.")
    parser.add_argument("--deutsch", type=int, default=30000, help="Train target for hq_deutsch.")
    parser.add_argument("--englisch", type=int, default=30000, help="Train target for hq_englisch.")
    parser.add_argument("--wissen", type=int, default=100000, help="Train target for hq_wissen.")
    parser.add_argument("--val-ratio", type=float, default=0.05, help="Validation rows as fraction of train target.")
    parser.add_argument("--min-knowledge-score", type=float, default=0.73, help="Minimum quality score for hq_wissen.")
    parser.add_argument("--reject-sample", type=int, default=2000, help="Maximum reject rows written per folder.")
    args = parser.parse_args()
    summary = build(args)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
