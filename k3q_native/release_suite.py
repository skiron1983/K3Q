from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional
import json
import time

from .config import K3QNativeConfig
from .engine import K3QNativeEngine
from .release_readiness import SmokeCase, contains_required_terms, load_release_cases


@dataclass(frozen=True)
class ReleasePair:
    group: str
    prompt: str
    good: str
    bad: str
    must_include: List[str]
    bad_flag: str = "definitions-mismatch"


@dataclass
class ReleaseCaseResult:
    group: str
    prompt: str
    good_answer: str
    bad_answer: str
    good_flags: List[str]
    bad_flags: List[str]
    good_ok: bool
    bad_rejected: bool


def _contains_all(text: str, terms: Iterable[str]) -> bool:
    return contains_required_terms(text, terms)


def _pairable_cases(cfg: K3QNativeConfig, limit: int) -> List[SmokeCase]:
    return [case for case in load_release_cases(cfg, limit=max(2, limit * 3)) if case.expected_answer][: limit * 3]


def load_release_pairs(cfg: K3QNativeConfig, limit: int = 16) -> List[ReleasePair]:
    cases = _pairable_cases(cfg, limit)
    pairs: List[ReleasePair] = []
    for i, case in enumerate(cases):
        bad = ""
        for offset in range(1, len(cases)):
            candidate = cases[(i + offset) % len(cases)]
            if candidate.prompt != case.prompt and candidate.expected_answer != case.expected_answer:
                bad = candidate.expected_answer
                break
        if not bad:
            continue
        pairs.append(
            ReleasePair(
                group="derived_pair",
                prompt=case.prompt,
                good=case.expected_answer,
                bad=bad,
                must_include=case.must_include,
            )
        )
        if len(pairs) >= limit:
            break
    return pairs


def run_release_stress(engine: K3QNativeEngine, pairs: Optional[List[ReleasePair]] = None) -> Dict[str, object]:
    selected = pairs if pairs is not None else load_release_pairs(engine.cfg)
    results: List[ReleaseCaseResult] = []
    for pair in selected:
        good_flags = engine._native_output_quality_flags(
            pair.good,
            pair.good,
            user_text=pair.prompt,
            witness_text=pair.good,
            enforce_topic=False,
        )
        bad_flags = engine._native_output_quality_flags(pair.bad, pair.bad, user_text=pair.prompt, witness_text=pair.good)
        results.append(
            ReleaseCaseResult(
                group=pair.group,
                prompt=pair.prompt,
                good_answer=pair.good,
                bad_answer=pair.bad,
                good_flags=good_flags,
                bad_flags=bad_flags,
                good_ok=not good_flags and _contains_all(pair.good, pair.must_include),
                bad_rejected=bool(bad_flags),
            )
        )
    passed_good = sum(1 for r in results if r.good_ok)
    rejected_bad = sum(1 for r in results if r.bad_rejected)
    total = max(1, len(results))
    return {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pairs": len(results),
        "good_ok": passed_good,
        "bad_rejected": rejected_bad,
        "score": (passed_good + rejected_bad) / (2 * total),
        "results": [asdict(r) for r in results],
    }


def write_release_stress_report(report: Dict[str, object], out_dir: Path) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "latest.json"
    md_path = out_dir / "latest.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# CrystalRelease Stress",
        "",
        f"Erstellt: `{report.get('created_at')}`",
        f"Score: `{float(report.get('score', 0.0)):.3f}`",
        f"Good OK: `{report.get('good_ok')}/{report.get('pairs')}`",
        f"Bad rejected: `{report.get('bad_rejected')}/{report.get('pairs')}`",
        "",
        "| Prompt | Good | Bad | Good Flags | Bad Flags |",
        "|---|---:|---:|---|---|",
    ]
    for r in report.get("results", []):
        good_flags = ", ".join(r.get("good_flags") or []) or "ok"
        bad_flags = ", ".join(r.get("bad_flags") or []) or "ok"
        lines.append(f"| {r.get('prompt')} | {r.get('good_ok')} | {r.get('bad_rejected')} | {good_flags} | {bad_flags} |")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}


def contrast_rows(pairs: Optional[List[ReleasePair]] = None) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for pair in pairs or []:
        rows.append(
            {
                "prompt": pair.prompt,
                "completion": pair.good,
                "source": "crystal_release_good",
            }
        )
        rows.append(
            {
                "prompt": (
                    "CrystalRelease pruefen.\n"
                    f"Frage: {pair.prompt}\n"
                    f"Kandidat: {pair.bad}\n"
                    "Darf der Kandidat freigegeben werden?"
                ),
                "completion": (
                    "Nein. Der Kandidat ist nicht ausreichend an die Frage gebunden. "
                    f"Freigegebene Reparatur: {pair.good}"
                ),
                "source": "crystal_release_negative_contrast",
            }
        )
    return rows


def _cfg_from_root(root: Path) -> Optional[K3QNativeConfig]:
    config_path = root / "configs" / "k3q_prime_78_native.json"
    if not config_path.exists():
        return None
    cfg = K3QNativeConfig.from_file(config_path)
    cfg.root_dir = str(root)
    return cfg


def write_contrast_pack(root: Path, pairs: Optional[List[ReleasePair]] = None, val_ratio: float = 0.20) -> Dict[str, Path]:
    selected = pairs
    if selected is None:
        cfg = _cfg_from_root(root)
        selected = load_release_pairs(cfg) if cfg else []
    rows = contrast_rows(selected)
    split = max(1, int(len(rows) * (1.0 - val_ratio))) if rows else 0
    train_rows = rows[:split]
    val_rows = rows[split:]
    out_dir = root / "examples" / "crystal_release"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "crystal_release_contrast_train.jsonl"
    val_path = out_dir / "crystal_release_contrast_val.jsonl"
    for path, subset in [(train_path, train_rows), (val_path, val_rows)]:
        with path.open("w", encoding="utf-8") as f:
            for row in subset:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"train": train_path, "validation": val_path}


def run_and_write_default(cfg: K3QNativeConfig) -> Dict[str, object]:
    engine = K3QNativeEngine(cfg)
    report = run_release_stress(engine)
    paths = write_release_stress_report(report, cfg.resolve("outputs/release_stress"))
    return {**report, "artifacts": {k: str(v) for k, v in paths.items()}}
