from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
HQ_ROOT = Path(r"D:\ki training")
DEFAULT_QUEUE = ROOT / "data" / "wiki_missing_knowledge_candidates.jsonl"
VERSION = "2026-07-10-wiki-missing-knowledge-search-v1"
WIKIPEDIA_LICENSE = "cc-by-sa-3.0-or-gfdl-source-wikipedia"

TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9][A-Za-zÀ-ÖØ-öø-ÿ0-9_+-]*", re.UNICODE)
SPACE_RE = re.compile(r"\s+")
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÄÖÜ])")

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
    "can",
    "das",
    "der",
    "die",
    "ein",
    "eine",
    "einer",
    "for",
    "from",
    "how",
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
    "was",
    "what",
    "wie",
    "zu",
}

GERMAN_HINTS = {
    "bitte",
    "deutsch",
    "ein",
    "eine",
    "erklaere",
    "erkläre",
    "ist",
    "kann",
    "kurz",
    "und",
    "was",
    "wie",
}

CURRENT_MARKERS = {
    "aktuell",
    "aktuelle",
    "aktueller",
    "currently",
    "derzeit",
    "heute",
    "latest",
    "newest",
    "recent",
    "zurzeit",
    "2024",
    "2025",
    "2026",
}

HIGH_STAKES_MARKERS = {
    "anlageberatung",
    "diagnose",
    "dosierung",
    "finanzberatung",
    "heilung",
    "kredit",
    "medikament",
    "rechtsberatung",
    "therapy",
    "treatment",
}

DISAMBIGUATION_MARKERS = {
    "(begriffsklärung)",
    "(disambiguation)",
    "begriffsklärung",
    "can refer to",
    "disambiguation",
    "may refer to",
    "steht für",
    "steht fuer",
}

BAD_EXTRACT_MARKERS = {
    "()",
    "(from )",
    "(of )",
    "(vom )",
    "(von )",
    "...",
    "…",
    "\ufffd",
    "Ã",
    "Â",
    "â€",
}


def clean_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return SPACE_RE.sub(" ", text).strip()


def compact_extract(value: Any, max_chars: int = 1000, max_sentences: int = 2) -> str:
    text = clean_text(value)
    if not text:
        return ""
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    pieces = [piece.strip() for piece in SENTENCE_BOUNDARY_RE.split(text) if piece.strip()]
    if len(pieces) >= max_sentences:
        text = " ".join(pieces[:max_sentences])
    if len(text) > max_chars:
        cut = text[:max_chars].rsplit(" ", 1)[0].strip()
        last_sentence_end = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
        text = cut[: last_sentence_end + 1].strip() if last_sentence_end > 120 else cut
    return clean_text(text)


def tokens(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text) if len(t) > 1 and t.lower() not in STOPWORDS]


def contains_any(text: str, markers: set[str]) -> bool:
    low = text.lower()
    return any(marker.lower() in low for marker in markers)


def stable_id(*parts: str, prefix: str = "wiki_candidate") -> str:
    import hashlib

    h = hashlib.blake2b(digest_size=8)
    for part in parts:
        h.update(part.encode("utf-8", errors="ignore"))
        h.update(b"\0")
    return f"{prefix}_{h.hexdigest()}"


def detect_language(query: str) -> str:
    low = query.lower()
    if any(ch in low for ch in "äöüß"):
        return "de"
    query_tokens = set(tokens(query))
    if len(query_tokens & GERMAN_HINTS) >= 1:
        return "de"
    return "en"


def lang_order(lang: str) -> list[str]:
    if lang == "de":
        return ["de", "en"]
    if lang == "en":
        return ["en", "de"]
    first = detect_language(lang if lang not in {"auto", ""} else "")
    if lang == "auto":
        first = "de"
    return [first, "en" if first == "de" else "de"]


def keyword_list(question: str, answer: str, title: str = "", limit: int = 12) -> list[str]:
    counts = Counter(tokens(f"{title} {question} {answer}"))
    return [token for token, _ in counts.most_common(limit)]


def is_safe_to_single_learn(question: str, answer: str, title: str = "") -> tuple[bool, bool, list[str]]:
    combined = f"{title}\n{question}\n{answer}"
    reasons: list[str] = []
    requires_current = contains_any(combined, CURRENT_MARKERS)
    if requires_current:
        reasons.append("requires_current_check")
    if contains_any(combined, HIGH_STAKES_MARKERS):
        reasons.append("high_stakes")
    if contains_any(combined, DISAMBIGUATION_MARKERS):
        reasons.append("disambiguation_like")
    if contains_any(combined, BAD_EXTRACT_MARKERS):
        reasons.append("bad_extract_marker")
    if len(answer) < 80:
        reasons.append("answer_too_short")
    if len(answer) > 1400:
        reasons.append("answer_too_long")
    if re.search(r"\b(?:1[0-9]|2[0-9])\.$", answer):
        reasons.append("possibly_truncated_century")
    safe = not reasons and not requires_current
    return safe, requires_current, reasons


def local_lookup_paths(hq_root: Path) -> list[Path]:
    return [
        hq_root / "hq_wissen" / "lookup.jsonl",
        hq_root / "hq_deutsch" / "lookup.jsonl",
        hq_root / "hq_englisch" / "lookup.jsonl",
    ]


def score_local_row(query_terms: set[str], row: dict[str, Any]) -> float:
    text = " ".join(
        clean_text(row.get(field, ""))
        for field in ("topic", "question", "answer", "lookup_text")
    )
    doc_terms = set(tokens(text))
    if not query_terms or not doc_terms:
        return 0.0
    overlap = query_terms & doc_terms
    coverage = len(overlap) / len(query_terms)
    precision = len(overlap) / max(1, min(len(doc_terms), len(query_terms) * 4))
    title_bonus = 0.12 if query_terms & set(tokens(clean_text(row.get("topic", "")))) else 0.0
    source_score = float(row.get("quality_score") or 0.75)
    return min(1.0, coverage * 0.62 + precision * 0.24 + title_bonus + source_score * 0.08)


def search_local(query: str, hq_root: Path, top_k: int) -> list[dict[str, Any]]:
    query_terms = set(tokens(query))
    hits: list[dict[str, Any]] = []
    for path in local_lookup_paths(hq_root):
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                score = score_local_row(query_terms, row)
                if score <= 0:
                    continue
                hit = {
                    "kind": "local_hq_lookup",
                    "score": round(score, 4),
                    "title": clean_text(row.get("topic")),
                    "question": clean_text(row.get("question")),
                    "answer": clean_text(row.get("answer")),
                    "lang": clean_text(row.get("lang")),
                    "source_file": str(path),
                    "source_line": line_no,
                    "safe_to_single_learn": bool(row.get("safe_to_single_learn", False)),
                    "requires_current_check": bool(row.get("requires_current_check", False)),
                    "license": row.get("license", ""),
                }
                hits.append(hit)
    hits.sort(key=lambda item: item["score"], reverse=True)
    return hits[:top_k]


def api_get(lang: str, params: dict[str, Any], timeout: float) -> dict[str, Any]:
    if lang not in {"de", "en"}:
        raise ValueError(f"Nicht erlaubte Wikipedia-Sprache: {lang!r}")
    base = f"https://{lang}.wikipedia.org/w/api.php"
    params = {**params, "format": "json", "formatversion": "2", "utf8": "1"}
    url = base + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "K3QPrimeMissingKnowledgeSearch/1.0 (local research tool; no external LLM)",
            "Accept": "application/json",
        },
    )
    # The URL is built from a strict language allowlist and a fixed HTTPS host.
    with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310
        final = urllib.parse.urlparse(response.geturl())
        if final.scheme != "https" or final.hostname != f"{lang}.wikipedia.org":
            raise RuntimeError(f"Unerwartetes Wikipedia-Redirect-Ziel: {response.geturl()}")
        max_bytes = 10 * 1024 * 1024
        raw = response.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise ValueError("Wikipedia-Antwort überschreitet 10 MiB.")
        data = json.loads(raw.decode("utf-8", errors="replace"))
        if not isinstance(data, dict):
            raise ValueError("Wikipedia-Antwort ist kein JSON-Objekt.")
        return data


def wikipedia_search(query: str, lang: str, limit: int, timeout: float) -> list[dict[str, Any]]:
    data = api_get(
        lang,
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": str(limit),
            "srnamespace": "0",
        },
        timeout,
    )
    results = data.get("query", {}).get("search", [])
    pageids = [str(item.get("pageid")) for item in results if item.get("pageid")]
    if not pageids:
        return []
    pages = api_get(
        lang,
        {
            "action": "query",
            "prop": "extracts|info",
            "pageids": "|".join(pageids),
            "exintro": "1",
            "explaintext": "1",
            "inprop": "url",
            "redirects": "1",
        },
        timeout,
    ).get("query", {}).get("pages", [])
    by_id = {int(page["pageid"]): page for page in pages if page.get("pageid")}
    out: list[dict[str, Any]] = []
    for rank, item in enumerate(results, 1):
        page = by_id.get(int(item.get("pageid", -1)))
        if not page:
            continue
        title = clean_text(page.get("title"))
        extract = compact_extract(page.get("extract"))
        safe, requires_current, reasons = is_safe_to_single_learn(query, extract, title)
        if "disambiguation_like" in reasons or "bad_extract_marker" in reasons:
            continue
        score = max(0.0, min(1.0, 0.92 - (rank - 1) * 0.045))
        out.append(
            {
                "kind": "wikipedia_api_extract",
                "score": round(score, 4),
                "title": title,
                "question": query,
                "answer": extract,
                "lang": lang,
                "source_url": clean_text(page.get("fullurl")),
                "pageid": page.get("pageid"),
                "rank": rank,
                "safe_to_single_learn": safe,
                "requires_current_check": requires_current,
                "quality_warnings": reasons,
                "license": WIKIPEDIA_LICENSE,
            }
        )
    return out


def make_training_candidate(query: str, hit: dict[str, Any]) -> dict[str, Any]:
    title = clean_text(hit.get("title"))
    answer = clean_text(hit.get("answer"))
    lang = clean_text(hit.get("lang")) or detect_language(query)
    question = query.strip()
    keywords = keyword_list(question, answer, title)
    row_id = stable_id(lang, title, question, answer, prefix="wiki_missing")
    return {
        "id": row_id,
        "version": VERSION,
        "lang": lang,
        "domain": "wissen",
        "topic": title or (keywords[0] if keywords else "wikipedia"),
        "kind": "wikipedia_missing_knowledge_candidate",
        "split": "train_candidate",
        "question": question,
        "answer": answer,
        "keywords": keywords,
        "lookup_text": " | ".join([title, question, answer, *keywords]),
        "text": f"user: {question}\nassistant: {answer}",
        "source_quality": "wikipedia-api-extract-filtered",
        "quality_score": round(float(hit.get("score", 0.0)), 4),
        "quality_reasons": ["missing_knowledge_search", "wikipedia_api", "extract_intro"],
        "source_file": "wikipedia_api",
        "source_schema": "action_api_query_search_extracts",
        "source_url": hit.get("source_url", ""),
        "source_pageid": hit.get("pageid"),
        "license": WIKIPEDIA_LICENSE,
        "safe_to_single_learn": bool(hit.get("safe_to_single_learn", False)),
        "requires_current_check": bool(hit.get("requires_current_check", True)),
        "quality_warnings": hit.get("quality_warnings", []),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def append_jsonl(path: Path, row: dict[str, Any]) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    if json.loads(line).get("id") == row.get("id"):
                        return False
                except json.JSONDecodeError:
                    continue
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
        handle.write("\n")
    return True


def run_search(args: argparse.Namespace) -> dict[str, Any]:
    query = clean_text(args.query_text or args.query)
    if not query:
        raise SystemExit("Bitte eine Suchfrage angeben.")
    hq_root = Path(args.hq_root)
    local_hits = [] if args.wiki_only else search_local(query, hq_root, args.top_k)
    best_local_score = local_hits[0]["score"] if local_hits else 0.0
    use_wiki = not args.local_only and (args.force_wiki or best_local_score < args.min_local_score)

    wiki_hits: list[dict[str, Any]] = []
    if use_wiki:
        langs = lang_order(args.lang)
        seen_urls: set[str] = set()
        for lang in langs:
            for hit in wikipedia_search(query, lang, args.wikipedia_results, args.timeout):
                url = hit.get("source_url", "")
                if url and url in seen_urls:
                    continue
                seen_urls.add(url)
                wiki_hits.append(hit)
                if len(wiki_hits) >= args.top_k:
                    break
            if wiki_hits and not args.search_both_languages:
                break
            if len(wiki_hits) >= args.top_k:
                break
    wiki_hits.sort(key=lambda item: item["score"], reverse=True)
    wiki_hits = wiki_hits[: args.top_k]

    candidates = [hit for hit in wiki_hits if hit.get("safe_to_single_learn")]
    best_candidate = candidates[0] if candidates else (wiki_hits[0] if wiki_hits else (local_hits[0] if local_hits else None))
    training_candidate = None
    if best_candidate and best_candidate.get("kind") == "wikipedia_api_extract":
        training_candidate = make_training_candidate(query, best_candidate)
        if args.write_queue:
            queue_written = append_jsonl(Path(args.queue), training_candidate)
        else:
            queue_written = False
    else:
        queue_written = False

    decision = "local_sufficient"
    if use_wiki and wiki_hits:
        decision = "wikipedia_used"
    elif use_wiki and not wiki_hits:
        decision = "not_found"

    return {
        "version": VERSION,
        "query": query,
        "lang": args.lang,
        "decision": decision,
        "min_local_score": args.min_local_score,
        "local_hits": local_hits,
        "wikipedia_hits": wiki_hits,
        "best_candidate": best_candidate,
        "training_candidate": training_candidate,
        "queue_written": queue_written,
        "queue_path": str(Path(args.queue).resolve()) if args.write_queue else None,
        "notes": [
            "Lokales HQ-Wissen wird bevorzugt.",
            "Wikipedia-Treffer sind Quellenkandidaten, keine ungepruefte Wahrheit.",
            "safe_to_single_learn=true bedeutet nur: formal unkritisch genug fuer ein spaeteres Gate, nicht automatisch trainieren.",
        ],
    }


def print_pretty(result: dict[str, Any]) -> None:
    print(f"Query: {result['query']}")
    print(f"Decision: {result['decision']}")
    if result["local_hits"]:
        print("\nLokale Treffer:")
        for hit in result["local_hits"][:5]:
            print(f"- {hit['score']:.3f} · {hit['title']} · {hit['answer'][:180]}")
    if result["wikipedia_hits"]:
        print("\nWikipedia Treffer:")
        for hit in result["wikipedia_hits"][:5]:
            warnings = ",".join(hit.get("quality_warnings") or []) or "ok"
            print(f"- {hit['score']:.3f} · {hit['title']} · safe={hit['safe_to_single_learn']} · {warnings}")
            print(f"  {hit.get('source_url', '')}")
            print(f"  {hit['answer'][:260]}")
    if result.get("training_candidate"):
        cand = result["training_candidate"]
        print("\nLernkandidat:")
        print(f"- id={cand['id']} safe={cand['safe_to_single_learn']} current_check={cand['requires_current_check']}")
        if result["queue_written"]:
            print(f"- Queue: {result['queue_path']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Search local HQ knowledge first and optionally fetch filtered Wikipedia extracts for missing K3Q knowledge."
    )
    parser.add_argument("query_text", nargs="?", help="Suchfrage, z. B. 'Was ist Quantenverschränkung?'")
    parser.add_argument("--query", default="", help="Suchfrage als Option, wenn kein positional argument genutzt wird.")
    parser.add_argument("--lang", default="auto", choices=["auto", "de", "en"], help="Wikipedia-Sprache oder auto.")
    parser.add_argument("--hq-root", default=str(HQ_ROOT), help="Root mit hq_wissen/hq_deutsch/hq_englisch.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--wikipedia-results", type=int, default=8)
    parser.add_argument("--min-local-score", type=float, default=0.42)
    parser.add_argument("--timeout", type=float, default=12.0)
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--wiki-only", action="store_true")
    parser.add_argument("--force-wiki", action="store_true")
    parser.add_argument("--search-both-languages", action="store_true")
    parser.add_argument("--write-queue", action="store_true", help="Append best Wikipedia training candidate to queue.")
    parser.add_argument("--queue", default=str(DEFAULT_QUEUE), help="JSONL queue for missing knowledge candidates.")
    parser.add_argument("--json", action="store_true", help="Print full JSON result.")
    args = parser.parse_args()

    result = run_search(args)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_pretty(result)


if __name__ == "__main__":
    main()
