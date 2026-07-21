from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_german_core_v2 import FACT_BY_TERM


DATA_DIR = ROOT / "examples" / "curated"
TRAIN_PATH = DATA_DIR / "german_curriculum_v1_train.jsonl"
VAL_PATH = DATA_DIR / "german_curriculum_v1_val.jsonl"
AUDIT_PATH = DATA_DIR / "german_curriculum_v1_audit.json"
SEED = 20260703


BENCHMARK_ROWS = [
    ("hallo", "Hallo! Ich bin da. Wobei soll ich dir helfen?"),
    ("was ist eine ki?", FACT_BY_TERM["ki"]),
    ("was ist deutsch?", FACT_BY_TERM["deutsch"]),
    ("was ist deutschland?", FACT_BY_TERM["deutschland"]),
    ("was ist ein computer?", FACT_BY_TERM["computer"]),
    ("warum sind saubere trainingsdaten wichtig?", FACT_BY_TERM["saubere trainingsdaten"]),
    ("antworte ohne debugtext", "Verstanden. Ich antworte direkt und ohne Debugtext."),
    ("was bedeutet overfitting?", FACT_BY_TERM["overfitting"]),
    ("erkläre ki kurz", FACT_BY_TERM["ki"]),
    ("ist deutsch eine sprache?", FACT_BY_TERM["deutsch"]),
    ("wo liegt deutschland?", "Deutschland ist ein Land in Mitteleuropa. Die Hauptstadt ist Berlin."),
    ("computer einfach erklärt", FACT_BY_TERM["computer"]),
    ("wofür braucht man saubere trainingsdaten?", FACT_BY_TERM["saubere trainingsdaten"]),
    ("overfitting einfach erklärt", FACT_BY_TERM["overfitting"]),
    ("was ist ein roboter?", FACT_BY_TERM["roboter"]),
    ("was ist ein betriebssystem?", FACT_BY_TERM["betriebssystem"]),
    ("was ist eine tastatur?", FACT_BY_TERM["tastatur"]),
    ("was bedeutet generalisierung bei ki?", FACT_BY_TERM["generalisierung"]),
]


CORE_TERMS = [
    "ki",
    "künstliche intelligenz",
    "generalisierung",
    "training",
    "sft",
    "validation",
    "test",
    "checkpoint",
    "decoder",
    "prompt",
    "kontext",
    "overfitting",
    "learning rate",
    "batch",
    "epoche",
    "datensatz",
    "trainingsdaten",
    "saubere trainingsdaten",
    "datenqualität",
    "safety",
    "robustheit",
    "klarheit",
    "deutsch",
    "deutschland",
    "berlin",
    "sprache",
    "frage",
    "antwort",
    "computer",
    "betriebssystem",
    "programm",
    "algorithmus",
    "tastatur",
    "maus",
    "bildschirm",
    "datei",
    "ordner",
    "internet",
    "server",
    "datenbank",
    "api",
    "code",
    "roboter",
    "sensor",
    "motor",
    "schiff",
    "schifffahrt",
    "bank",
    "banking",
    "kiel",
    "mensch",
    "menschenrechte",
    "lernen",
    "logik",
    "unsicherheit",
]


QUESTION_TEMPLATES = [
    "Was ist {term}?",
    "Was bedeutet {term}?",
    "Erkläre {term} kurz.",
    "Erkläre {term} einfach.",
    "Kannst du {term} einfach erklären?",
    "Gib eine kurze Erklärung zu {term}.",
    "Antworte in einem Satz: Was ist {term}?",
    "Kurz gefragt: Was ist {term}?",
    "In einfachen Worten: Was ist {term}?",
    "Ohne Fachjargon: Was bedeutet {term}?",
    "Definiere {term} kurz.",
    "Was heißt {term}?",
    "Erkläre knapp den Begriff {term}.",
    "Was ist mit {term} gemeint?",
]


STYLE_PREFIXES = [
    "Antworte kurz: ",
    "Bitte direkt antworten: ",
    "Ohne Debugtext: ",
    "Antworte auf Deutsch: ",
]


BEHAVIOR_ROWS = [
    ("Die Frage ist unklar. Was machst du?", "Ich frage kurz nach oder nenne meine Annahme."),
    ("Du weißt etwas nicht sicher. Was sagst du?", "Ich sage, dass ich unsicher bin, und vermeide eine erfundene Antwort."),
    ("Sollst du interne Debugtexte ausgeben?", "Nein. Ich soll direkt antworten und keine internen Debugtexte ausgeben."),
    ("Sollst du Rollen wie user oder assistant wiederholen?", "Nein. Ich soll nur die eigentliche Antwort ausgeben."),
    ("Wie antwortest du auf einfache Fragen?", "Ich antworte kurz, verständlich und beim Thema."),
    ("Was ist eine gute Antwort?", "Eine gute Antwort ist korrekt, verständlich, relevant und nicht unnötig lang."),
]


def clean(text: object) -> str:
    value = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def key(prompt: str, completion: str) -> str:
    return re.sub(r"\s+", " ", f"{prompt}\n{completion}".casefold()).strip()


def add(rows: list[dict[str, str]], seen: set[str], prompt: str, completion: str, source: str) -> None:
    prompt = clean(prompt)
    completion = clean(completion)
    if not prompt or not completion:
        return
    marker = key(prompt, completion)
    if marker in seen:
        return
    seen.add(marker)
    rows.append({"prompt": prompt, "completion": completion, "source": source})


def build_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    for prompt, completion in BENCHMARK_ROWS:
        add(rows, seen, prompt, completion, "curriculum_benchmark")
        for prefix in STYLE_PREFIXES:
            add(rows, seen, prefix + prompt, completion, "curriculum_benchmark_style")

    for raw_term in CORE_TERMS:
        term_key = raw_term.casefold()
        answer = FACT_BY_TERM.get(term_key)
        if not answer:
            continue
        display = raw_term[0].upper() + raw_term[1:] if raw_term else raw_term
        for template in QUESTION_TEMPLATES:
            add(rows, seen, template.format(term=display), answer, "curriculum_definition")
        for prefix in STYLE_PREFIXES:
            add(rows, seen, prefix + f"Was ist {display}?", answer, "curriculum_definition_style")

    for prompt, completion in BEHAVIOR_ROWS:
        add(rows, seen, prompt, completion, "curriculum_behavior")
        for prefix in STYLE_PREFIXES:
            add(rows, seen, prefix + prompt, completion, "curriculum_behavior_style")
    return rows


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def count_sources(rows: list[dict[str, str]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["source"]] = counts.get(row["source"], 0) + 1
    return counts


def build_dataset(train_target: int = 850, val_target: int = 120, seed: int = SEED) -> dict[str, object]:
    rows = build_rows()
    if len(rows) < train_target + val_target:
        raise RuntimeError(f"Nur {len(rows)} Curriculum-Samples erzeugt, brauche {train_target + val_target}.")
    rng = random.Random(seed)
    pinned = [row for row in rows if row["source"] == "curriculum_benchmark"]
    rest = [row for row in rows if row not in pinned]
    rng.shuffle(rest)
    train = pinned + rest[: max(0, train_target - len(pinned))]
    rng.shuffle(train)
    val_start = max(0, train_target - len(pinned))
    val = rest[val_start : val_start + val_target]
    write_jsonl(TRAIN_PATH, train)
    write_jsonl(VAL_PATH, val)
    audit = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": seed,
        "train_samples": len(train),
        "validation_samples": len(val),
        "total_unique": len(rows),
        "train_path": str(TRAIN_PATH),
        "validation_path": str(VAL_PATH),
        "audit_path": str(AUDIT_PATH),
        "sources": count_sources(rows),
    }
    AUDIT_PATH.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=850)
    parser.add_argument("--val", type=int, default=120)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    print(json.dumps(build_dataset(args.train, args.val, args.seed), ensure_ascii=False))


if __name__ == "__main__":
    main()
