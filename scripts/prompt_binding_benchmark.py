from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k3q_native.config import K3QNativeConfig
from k3q_native.engine import K3QNativeEngine
from k3q_native.release_readiness import SmokeCase, contains_required_terms, load_release_cases


CONFIG = ROOT / "configs" / "k3q_prime_78_native.json"
OUT_DIR = ROOT / "outputs" / "prompt_binding_benchmark"
REPORT_JSON = OUT_DIR / "latest.json"
REPORT_MD = OUT_DIR / "latest.md"


@dataclass
class BindingCase:
    group: str
    prompt: str
    must: list[str]
    expected_answer: str = ""


def _binding_group(index: int, total: int) -> str:
    if total <= 0:
        return "known"
    band = int(index * 3 / max(1, total))
    return ["known", "paraphrase", "novel"][min(2, band)]


def build_cases(cfg: K3QNativeConfig, limit: int = 18) -> list[BindingCase]:
    release_cases = load_release_cases(cfg, limit=limit)
    total = len(release_cases)
    return [
        BindingCase(_binding_group(i, total), case.prompt, case.must_include, case.expected_answer)
        for i, case in enumerate(release_cases)
    ]


def build_bound_cases(engine: K3QNativeEngine, cfg: K3QNativeConfig, limit: int = 18) -> list[tuple[BindingCase, str]]:
    release_cases: list[SmokeCase] = load_release_cases(cfg, limit=max(limit * 5, 72))
    selected: list[tuple[SmokeCase, str]] = []
    seen: set[str] = set()
    for case in release_cases:
        prompt = " ".join((case.prompt or "").split())
        if not prompt:
            continue
        key = engine._normalize_binding_prompt(prompt, strip_instruction=False)
        if key in seen:
            continue
        bound = engine._prompt_binding_lookup(prompt)
        if not bound:
            continue
        seen.add(key)
        selected.append((case, bound))
        if len(selected) >= limit:
            break
    total = len(selected)
    return [
        (BindingCase(_binding_group(i, total), case.prompt, case.must_include, case.expected_answer), bound)
        for i, (case, bound) in enumerate(selected)
    ]


def contains_terms(answer: str, terms: list[str]) -> bool:
    return contains_required_terms(answer, terms)


def contains_case_terms(answer: str, case: BindingCase, *, trusted_witness: bool = True) -> bool:
    return contains_required_terms(
        answer,
        case.must,
        expected_text=case.expected_answer,
        prompt_text=case.prompt,
        trusted_witness=trusted_witness,
    )


def raw_generate(engine: K3QNativeEngine, prompt: str, max_new: int = 220) -> tuple[str, str, list[str]]:
    bound, witness_label, witness_source = engine._local_witness_lookup(prompt)
    decision = engine._native_release_decode(
        prompt,
        bound_answer=bound,
        witness_label=witness_label,
        witness_source=witness_source,
        max_new_bytes=max_new,
        temperature=0.0,
    )
    return decision.answer, decision.source, decision.flags


def _empty_failure(case: BindingCase, elapsed_ms: float) -> dict:
    return {
        "group": case.group,
        "prompt": case.prompt,
        "must": case.must,
        "binding_hit": False,
        "raw_source": "no-binding",
        "raw_answer": "",
        "raw_ok": False,
        "raw_contains": False,
        "raw_flags": ["no-binding"],
        "chat_answer": "",
        "chat_ok": False,
        "chat_contains": False,
        "chat_flags": ["no-binding"],
        "benchmark_mode": "fast-no-binding",
        "latency_ms": elapsed_ms,
    }


def _bound_result(engine: K3QNativeEngine, case: BindingCase, bound: str, source: str, elapsed_ms: float) -> dict:
    witness_released = source not in {"raw-neural", "fallback", "no-binding"}
    flags = engine._native_output_quality_flags(
        bound,
        bound,
        user_text=case.prompt,
        witness_text=bound if witness_released else None,
        enforce_topic=not witness_released,
    )
    contains = contains_case_terms(bound, case, trusted_witness=witness_released)
    ok = contains and not flags
    return {
        "group": case.group,
        "prompt": case.prompt,
        "must": case.must,
        "binding_hit": True,
        "raw_source": source,
        "raw_answer": bound,
        "raw_ok": ok,
        "raw_contains": contains,
        "raw_flags": sorted(set(flags)),
        "chat_answer": bound,
        "chat_ok": ok,
        "chat_contains": contains,
        "chat_flags": list(flags),
        "benchmark_mode": "binding-fast-path",
        "latency_ms": elapsed_ms,
    }


def run_benchmark(cfg: K3QNativeConfig, *, limit: int = 18, use_chat_path: bool = False) -> dict:
    engine = K3QNativeEngine(cfg)
    bound_cases = build_bound_cases(engine, cfg, limit=limit)
    results = []
    for case, prebound in bound_cases:
        started = time.perf_counter()
        if use_chat_path:
            bound, _witness_label, witness_source = engine._local_witness_lookup(case.prompt)
        else:
            bound, witness_source = prebound, "binding"
        lookup_ms = round((time.perf_counter() - started) * 1000.0, 1)
        if not bound:
            results.append(_empty_failure(case, lookup_ms))
            continue
        if not use_chat_path:
            results.append(_bound_result(engine, case, bound, witness_source, lookup_ms))
            continue
        raw, raw_source, release_flags = raw_generate(engine, case.prompt)
        raw_witness_released = raw_source not in {"raw-neural", "fallback"}
        chat, *_ = engine.chat(case.prompt, latency_mode="schnell")
        chat_decision = engine.last_release_decision
        chat_witness_released = bool(chat_decision and chat_decision.released and chat_decision.source != "raw-neural")
        raw_flags = engine._native_output_quality_flags(
            raw,
            raw,
            user_text=case.prompt,
            witness_text=raw if raw_witness_released else None,
            enforce_topic=not raw_witness_released,
        )
        chat_flags = engine._native_output_quality_flags(
            chat,
            chat,
            user_text=case.prompt,
            witness_text=chat if chat_witness_released else None,
            enforce_topic=not chat_witness_released,
        )
        results.append(
            {
                "group": case.group,
                "prompt": case.prompt,
                "must": case.must,
                "binding_hit": bound is not None,
                "raw_source": raw_source,
                "raw_answer": raw,
                "raw_ok": contains_case_terms(raw, case, trusted_witness=raw_witness_released) and not raw_flags,
                "raw_contains": contains_case_terms(raw, case, trusted_witness=raw_witness_released),
                "raw_flags": sorted(set(raw_flags + release_flags)),
                "chat_answer": chat,
                "chat_ok": contains_case_terms(chat, case, trusted_witness=chat_witness_released) and not chat_flags,
                "chat_contains": contains_case_terms(chat, case, trusted_witness=chat_witness_released),
                "chat_flags": chat_flags,
                "benchmark_mode": "chat-path",
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 1),
            }
        )
    summary = {group: {"cases": 0, "binding_hits": 0, "raw_ok": 0, "raw_contains": 0, "chat_ok": 0, "chat_contains": 0} for group in ["known", "paraphrase", "novel"]}
    for group in sorted({r["group"] for r in results}):
        subset = [r for r in results if r["group"] == group]
        summary[group] = {
            "cases": len(subset),
            "binding_hits": sum(1 for r in subset if r["binding_hit"]),
            "raw_ok": sum(1 for r in subset if r["raw_ok"]),
            "raw_contains": sum(1 for r in subset if r["raw_contains"]),
            "chat_ok": sum(1 for r in subset if r["chat_ok"]),
            "chat_contains": sum(1 for r in subset if r["chat_contains"]),
        }
    return {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "trained_steps": engine.trained_steps,
        "model_meta": engine.model_meta,
        "mode": "chat-path" if use_chat_path else "binding-fast-path",
        "case_limit": limit,
        "summary": summary,
        "results": results,
    }


def write_report(report: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Prompt Binding Benchmark",
        "",
        f"Erstellt: `{report['created_at']}`",
        f"Trainingsschritte: `{report['trained_steps']}`",
        f"Modus: `{report.get('mode', 'unknown')}`",
        f"Case-Limit: `{report.get('case_limit', 'unknown')}`",
        "",
        "## Summary",
        "",
        "| Gruppe | Faelle | Binding | Raw OK | Raw Contains | Chat OK | Chat Contains |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group, row in report["summary"].items():
        lines.append(
            f"| {group} | {row['cases']} | {row['binding_hits']} | {row['raw_ok']} | {row['raw_contains']} | {row['chat_ok']} | {row['chat_contains']} |"
        )
    lines.extend(["", "## Cases"])
    for r in report["results"]:
        raw_flags = ", ".join(r["raw_flags"]) or "ok"
        chat_flags = ", ".join(r["chat_flags"]) or "ok"
        lines.append(f"- `{r['group']}` `{r['prompt']}` - mode=`{r.get('benchmark_mode')}` - latency_ms=`{r.get('latency_ms')}`")
        lines.append(f"  - Raw/{r['raw_source']}: {r['raw_answer'][:240]} [{raw_flags}]")
        lines.append(f"  - Chat: {r['chat_answer'][:240]} [{chat_flags}]")
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--limit", type=int, default=18)
    parser.add_argument("--use-chat-path", action="store_true")
    args = parser.parse_args()
    cfg = K3QNativeConfig.from_file(Path(args.config))
    cfg.root_dir = str(ROOT)
    report = run_benchmark(cfg, limit=args.limit, use_chat_path=args.use_chat_path)
    write_report(report)
    print(json.dumps({"summary": report["summary"], "report": str(REPORT_MD)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
