from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

from huggingface_hub import HfApi, hf_hub_download, list_repo_files
import pyarrow.parquet as pq


OUT_ROOT = Path(r"D:\ki training")
HF_CACHE = OUT_ROOT / "hf_cache"
REPO_ID = "wikimedia/wikipedia"
REPO_TYPE = "dataset"
VERSION = "2026-07-10-wikimedia-wikipedia-augment-v1"
LICENSE = "cc-by-sa-3.0-or-gfdl-source-wikimedia-wikipedia"

TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9][A-Za-zÀ-ÖØ-öø-ÿ0-9_+-]*", re.UNICODE)
SPACE_RE = re.compile(r"\s+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

SKIP_TITLE_MARKERS = {
    "(begriffsklärung)",
    "(disambiguation)",
    "begriffsklärung",
    "category:",
    "datei:",
    "file:",
    "hilfe:",
    "kategorie:",
    "list of ",
    "liste ",
    "portal:",
    "template:",
    "vorlage:",
    "wikipedia:",
}

SKIP_TEXT_MARKERS = {
    "(from )",
    "(of )",
    "(vom )",
    "(von )",
    "abbreviated",
    "abbreviation",
    "abbreviatur",
    "abkürzung",
    "abkuerzung",
    "begriffsklärung",
    "can refer to",
    "disambiguation",
    "from its french name )",
    "from its german name )",
    "from its latin name )",
    "may refer to",
    "may stand for",
    "redirect",
    "stands for",
    "steht als abkürzung",
    "steht als abkuerzung",
    "steht für",
    "steht fuer",
    "weiterleitung",
    "wikimedia",
}

CURRENT_OR_BIO_MARKERS = {
    " actor ",
    "aktuell",
    "author",
    "born",
    "currently",
    "derzeit",
    "died",
    "footballer",
    "geboren",
    "gestorben",
    "heute",
    "is a politician",
    "is an actor",
    "is an actress",
    "ist ein politiker",
    "ist ein schauspieler",
    "ist eine politikerin",
    "ist eine schauspielerin",
    "lebt ",
    "living",
    "musician",
    "politician",
    "singer",
    "was a politician",
    "was an actor",
    "war ein politiker",
    "war ein schauspieler",
    "war eine politikerin",
    "war eine schauspielerin",
    "writer",
    "zurzeit",
    "2023",
    "2024",
    "2025",
    "2026",
}

HIGH_STAKES_MARKERS = {
    "diagnose",
    "dosierung",
    "medikament",
    "therapy",
    "treatment",
    "behandlung",
}

MOJIBAKE_MARKERS = {"Ã", "Â", "â€", "â€“", "â€œ", "â€ž", "ðŸ", "\ufffd"}

STOPWORDS = {
    "a",
    "about",
    "als",
    "am",
    "an",
    "and",
    "are",
    "auf",
    "aus",
    "bei",
    "by",
    "das",
    "der",
    "die",
    "ein",
    "eine",
    "einer",
    "for",
    "from",
    "im",
    "in",
    "is",
    "ist",
    "mit",
    "of",
    "on",
    "the",
    "to",
    "und",
    "von",
    "zu",
}


def clean_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return SPACE_RE.sub(" ", text).strip()


def stable_hash(*parts: str, size: int = 10) -> str:
    import hashlib

    h = hashlib.blake2b(digest_size=size)
    for part in parts:
        h.update(part.encode("utf-8", errors="ignore"))
        h.update(b"\0")
    return h.hexdigest()


def normalize_for_dedupe(text: str) -> str:
    return " ".join(t.lower() for t in TOKEN_RE.findall(text)[:260])


def contains_any(text: str, markers: set[str]) -> bool:
    low = text.lower()
    return any(marker.lower() in low for marker in markers)


def first_lead(text: str, *, lang: str) -> str:
    text = clean_text(text)
    if not text:
        return ""
    parts = [part.strip() for part in re.split(r"\n{2,}|(?<=\.)\s+(?=[A-ZÄÖÜ])", text) if part.strip()]
    lead = parts[0] if parts else text
    sentences = [s.strip() for s in SENTENCE_RE.split(lead) if s.strip()]
    if len(sentences) >= 2:
        lead = " ".join(sentences[:2])
    else:
        lead = lead[:900].rsplit(" ", 1)[0]
    lead = re.sub(r"\(\s*\)", "", lead)
    lead = re.sub(r"\s+([,.;:!?])", r"\1", lead)
    lead = re.sub(r"\s{2,}", " ", lead)
    return clean_text(lead)


def good_article(title: str, lead: str) -> bool:
    if len(title) < 3 or len(title) > 90:
        return False
    if ":" in title or "/" in title:
        return False
    if title.isupper() and len(title) <= 8:
        return False
    if re.fullmatch(r"[A-Z0-9.-]{2,8}", title):
        return False
    if len(lead) < 120 or len(lead) > 950:
        return False
    combined = f"{title}\n{lead}"
    if contains_any(title, SKIP_TITLE_MARKERS):
        return False
    if contains_any(combined, SKIP_TEXT_MARKERS):
        return False
    if contains_any(combined, CURRENT_OR_BIO_MARKERS):
        return False
    low = lead.lower()
    if re.search(r"\((?:\*|geboren|born)\s*\d{3,4}", low):
        return False
    if re.search(r"\b(?:ist|war)\s+(?:ein|eine)\s+.*\b(?:schauspieler|politiker|musiker|saenger|sänger|schriftsteller|spieler|autor|autorin)\b", low):
        return False
    if re.search(r"\b(?:is|was)\s+(?:a|an)\s+.*\b(?:actor|actress|politician|musician|singer|writer|author|player|footballer)\b", low):
        return False
    if contains_any(combined, HIGH_STAKES_MARKERS):
        return False
    if contains_any(combined, MOJIBAKE_MARKERS):
        return False
    if lead.count("(") != lead.count(")"):
        return False
    for inner in re.findall(r"\(([^)]*)\)", lead):
        inner_norm = clean_text(inner).lower()
        if inner_norm in {"", "de", "des", "du", "from", "of", "or", "und", "von", "vom"}:
            return False
    if lead.count("(") > 8 or lead.count("[") > 0 or lead.count("{") > 0:
        return False
    letters = sum(ch.isalpha() for ch in combined)
    if letters < len(combined) * 0.55:
        return False
    return True


def keywords(title: str, lead: str, limit: int = 12) -> list[str]:
    counts = Counter(t.lower() for t in TOKEN_RE.findall(f"{title} {lead}") if len(t) > 3)
    out = []
    for token, _ in counts.most_common(40):
        if token in STOPWORDS:
            continue
        out.append(token)
        if len(out) >= limit:
            break
    return out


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
        "source_url": row.get("source_url", ""),
        "safe_to_single_learn": row["safe_to_single_learn"],
        "requires_current_check": row["requires_current_check"],
    }


def make_row(bucket: str, lang: str, title: str, lead: str, url: str, source_file: str, source_index: int, split: str) -> dict[str, Any]:
    if lang == "de":
        question = f"Was ist {title}?"
    else:
        question = f"What is {title}?"
    answer = lead
    domain = "wissen" if bucket == "hq_wissen" else ("sprache_deutsch" if bucket == "hq_deutsch" else "sprache_englisch")
    row_id = f"{bucket}_wiki_{stable_hash(lang, title, answer, size=8)}"
    kw = keywords(title, lead)
    topic = title
    text = f"user: {question}\nassistant: {answer}"
    return {
        "id": row_id,
        "version": VERSION,
        "lang": lang,
        "domain": domain,
        "topic": topic,
        "kind": "wikimedia_wikipedia_lead",
        "split": split,
        "question": question,
        "answer": answer,
        "keywords": kw,
        "lookup_text": " | ".join([topic, question, answer, *kw]),
        "text": text,
        "source_quality": "wikimedia-wikipedia-lead-filtered",
        "quality_score": 0.92,
        "quality_reasons": ["source=wikimedia/wikipedia", "lead_paragraph", "filtered_stable_non_bio"],
        "source_file": source_file,
        "source_schema": "parquet:title_text_url",
        "source_index": source_index,
        "source_url": url,
        "license": LICENSE,
        "safe_to_single_learn": True,
        "requires_current_check": False,
    }


def read_existing(bucket: str) -> tuple[set[str], set[str], dict[str, int]]:
    out_dir = OUT_ROOT / bucket
    ids: set[str] = set()
    keys: set[str] = set()
    counts = {"train": 0, "validation": 0}
    for name, split in (("train.jsonl", "train"), ("val.jsonl", "validation")):
        path = out_dir / name
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                ids.add(row["id"])
                keys.add(stable_hash(normalize_for_dedupe(row["question"]), normalize_for_dedupe(row["answer"]), size=12))
                counts[split] += 1
    return ids, keys, counts


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def iter_wiki_rows(lang: str, max_shards: int, revision: str) -> Iterator[tuple[str, str, str, str, int]]:
    files = [f for f in list_repo_files(REPO_ID, repo_type=REPO_TYPE, revision=revision) if f.startswith(f"20231101.{lang}/") and f.endswith(".parquet")]
    files = sorted(files)[:max_shards]
    HF_CACHE.mkdir(parents=True, exist_ok=True)
    for file_name in files:
        # `revision` is resolved to an immutable repository SHA in main().
        local = hf_hub_download(  # nosec B615
            repo_id=REPO_ID,
            repo_type=REPO_TYPE,
            filename=file_name,
            revision=revision,
            cache_dir=str(HF_CACHE),
            local_dir_use_symlinks=False,
        )
        parquet = pq.ParquetFile(local)
        source_index = 0
        for batch in parquet.iter_batches(batch_size=4096, columns=["title", "text", "url"]):
            table = batch.to_pydict()
            for title, text, url in zip(table["title"], table["text"], table["url"], strict=True):
                yield file_name, clean_text(title), clean_text(text), clean_text(url), source_index
                source_index += 1


def fill_bucket(bucket: str, lang: str, train_target: int, val_target: int, max_shards: int, revision: str) -> dict[str, Any]:
    ids, keys, counts = read_existing(bucket)
    need_train = max(0, train_target - counts["train"])
    need_val = max(0, val_target - counts["validation"])
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    seen = 0
    rejected = Counter()
    source_files = Counter()
    started = time.time()

    for source_file, title, text, url, source_index in iter_wiki_rows(lang, max_shards, revision):
        if need_train <= 0 and need_val <= 0:
            break
        seen += 1
        lead = first_lead(text, lang=lang)
        if not good_article(title, lead):
            rejected["quality_filter"] += 1
            continue
        key = stable_hash(normalize_for_dedupe(title), normalize_for_dedupe(lead), size=12)
        if key in keys:
            rejected["duplicate"] += 1
            continue
        keys.add(key)
        split = "train" if need_train > 0 else "validation"
        row = make_row(bucket, lang, title, lead, url, source_file, source_index, split)
        if row["id"] in ids:
            rejected["duplicate_id"] += 1
            continue
        ids.add(row["id"])
        source_files[source_file] += 1
        if split == "train":
            train_rows.append(row)
            need_train -= 1
        else:
            val_rows.append(row)
            need_val -= 1

    out_dir = OUT_ROOT / bucket
    append_jsonl(out_dir / "train.jsonl", train_rows)
    append_jsonl(out_dir / "val.jsonl", val_rows)
    append_jsonl(out_dir / "lookup.jsonl", [lookup_row(row) for row in train_rows + val_rows])

    return {
        "bucket": bucket,
        "lang": lang,
        "source_revision": revision,
        "target_train": train_target,
        "target_validation": val_target,
        "existing_before": counts,
        "added_train": len(train_rows),
        "added_validation": len(val_rows),
        "shortage_train": need_train,
        "shortage_validation": need_val,
        "seen_articles": seen,
        "rejected": dict(rejected),
        "source_files": dict(source_files),
        "duration_seconds": round(time.time() - started, 2),
    }


def update_manifest(bucket: str, target_train: int, target_val: int, augmentation: dict[str, Any]) -> None:
    out_dir = OUT_ROOT / bucket
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    train_count = sum(1 for _ in (out_dir / "train.jsonl").open("r", encoding="utf-8"))
    val_count = sum(1 for _ in (out_dir / "val.jsonl").open("r", encoding="utf-8"))
    lookup_count = sum(1 for _ in (out_dir / "lookup.jsonl").open("r", encoding="utf-8"))
    manifest.update(
        {
            "bucket": bucket,
            "targets": {"train": target_train, "validation_target": target_val, "validation_ratio": round(target_val / max(1, target_train), 4)},
            "counts": {"train": train_count, "validation": val_count, "lookup": lookup_count},
            "status": "complete" if train_count >= target_train and val_count >= target_val else "shortage",
            "shortage_train": max(0, target_train - train_count),
            "wikipedia_augmentation": augmentation,
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fill HQ buckets with filtered Wikimedia/Wikipedia lead paragraph samples.")
    parser.add_argument("--wissen-train", type=int, default=100000)
    parser.add_argument("--wissen-val", type=int, default=5000)
    parser.add_argument("--englisch-train", type=int, default=30000)
    parser.add_argument("--englisch-val", type=int, default=1500)
    parser.add_argument("--de-shards", type=int, default=2)
    parser.add_argument("--en-shards", type=int, default=1)
    parser.add_argument("--revision", default="", help="Optionaler Hugging-Face Commit/Tag; leer löst einmalig den aktuellen Commit auf.")
    args = parser.parse_args()

    started = time.time()
    revision = str(HfApi().dataset_info(REPO_ID, revision=args.revision or None).sha or "").strip()
    if not revision:
        raise RuntimeError("Dataset-Revision konnte nicht aufgelöst werden.")
    results = []
    results.append(fill_bucket("hq_wissen", "de", args.wissen_train, args.wissen_val, args.de_shards, revision))
    results.append(fill_bucket("hq_englisch", "en", args.englisch_train, args.englisch_val, args.en_shards, revision))
    update_manifest("hq_wissen", args.wissen_train, args.wissen_val, results[0])
    update_manifest("hq_englisch", args.englisch_train, args.englisch_val, results[1])

    summary = {
        "version": VERSION,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "repo_id": REPO_ID,
        "repo_revision": revision,
        "license": LICENSE,
        "results": results,
        "duration_seconds": round(time.time() - started, 2),
    }
    (OUT_ROOT / "hq_wikipedia_augmentation_manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
