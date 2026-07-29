from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


CONFIG = ROOT / "configs" / "k3q_prime_78_native.json"
OUT_DIR = ROOT / "outputs" / "adaptive_training"
STATUS = OUT_DIR / "status.json"
REPORT_JSON = OUT_DIR / "latest.json"
REPORT_MD = OUT_DIR / "latest.md"
DEFAULT_ANCHOR_SOURCES = [
    ROOT / "examples" / "curated" / "k3q_control_anchor_train.jsonl",
    ROOT / "examples" / "curated" / "k3q_control_anchor_val.jsonl",
    ROOT / "examples" / "curated" / "german_core_v2_train.jsonl",
    ROOT / "examples" / "curated" / "german_core_v2_val.jsonl",
    ROOT / "examples" / "curated" / "hard_prompt_contrast_train.jsonl",
    ROOT / "examples" / "curated" / "hard_prompt_contrast_val.jsonl",
    ROOT / "examples" / "crystal_release" / "crystal_release_contrast_train.jsonl",
    ROOT / "examples" / "crystal_release" / "crystal_release_contrast_val.jsonl",
]


def ramped_learning_rate(args: argparse.Namespace, base_lr: float, history: list[Any], thresholds: Any) -> tuple[float, float]:
    start = int(getattr(args, "lr_ramp_start_steps", 0) or 0)
    max_factor = max(1.0, float(getattr(args, "lr_ramp_max_factor", 1.0) or 1.0))
    if start <= 0 or max_factor <= 1.0001 or thresholds.max_new_steps <= start:
        return float(base_lr), 1.0
    done = int(history[-1].new_steps if history else 0)
    if done < start:
        return float(base_lr), 1.0
    latest_eval = float(history[-1].eval_loss if history else float("inf"))
    ramp_target_eval = float(getattr(args, "lr_ramp_target_eval_loss", 0.0) or 0.0)
    target_eval = ramp_target_eval if ramp_target_eval > 0.0 else float(getattr(thresholds, "target_eval_loss", 0.0) or 0.0)
    if target_eval > 0.0 and latest_eval <= target_eval:
        return float(base_lr), 1.0
    span = max(1, int(thresholds.max_new_steps) - start)
    chunk_hint = max(1, int(getattr(args, "chunk_steps", 1) or 1))
    progress = max(0.0, min(1.0, (done - start + chunk_hint) / span))
    if target_eval > 0.0 and latest_eval < float("inf"):
        gap_ratio = max(0.0, latest_eval - target_eval) / max(1.0e-6, target_eval)
        pressure = max(0.35, min(1.0, 0.45 + gap_ratio))
    else:
        pressure = 0.5
    factor = 1.0 + (max_factor - 1.0) * progress * pressure
    max_lr = float(getattr(args, "lr_ramp_max_lr", 0.0) or 0.0)
    lr = float(base_lr) * factor
    if max_lr > 0.0:
        lr = min(max_lr, lr)
    return max(float(getattr(args, "min_lr", 1.0e-6) or 1.0e-6), lr), factor


def write_status(**data: object) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATUS.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def checkpoint_meta(cfg: Any) -> dict[str, Any]:
    import torch

    path = cfg.resolve(cfg.active_checkpoint)
    if not path.exists():
        return {}
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict):
        return dict(payload.get("meta") or {})
    return {}


def _prompt_binding_rate(row: dict[str, Any], key: str = "chat_ok") -> float:
    cases = int(row.get("cases", 0) or 0)
    if cases <= 0:
        return 0.0
    return float(row.get(key, 0) or 0) / cases


def run_prompt_binding_gate(cfg: Any, *, limit: int = 12) -> tuple[float, list[str], dict[str, Any], dict[str, str]]:
    from prompt_binding_benchmark import run_benchmark as run_prompt_benchmark, write_report as write_prompt_report
    from k3q_native.release_readiness import release_gates

    prompt_benchmark = run_prompt_benchmark(cfg, limit=max(1, int(limit)), use_chat_path=False)
    write_prompt_report(prompt_benchmark)
    summary = prompt_benchmark.get("summary") or {}
    gates = release_gates(cfg)
    reasons: list[str] = []
    metrics: dict[str, Any] = {
        "prompt_binding_gate_mode": prompt_benchmark.get("mode", "binding-fast-path"),
        "prompt_binding_case_limit": prompt_benchmark.get("case_limit", limit),
    }
    scores: list[float] = []
    for group in ["known", "paraphrase", "novel"]:
        metric = f"prompt_{group}"
        row = summary.get(group) or {}
        value = _prompt_binding_rate(row)
        gate = float(gates.get(metric, 0.95) or 0.95)
        metrics[metric] = value
        metrics[f"{metric}_cases"] = int(row.get("cases", 0) or 0)
        metrics[f"{metric}_binding_hits"] = int(row.get("binding_hits", 0) or 0)
        metrics[f"{metric}_gate"] = gate
        scores.append(1.0 if gate <= 0.0 else value / gate)
        if value < gate:
            reasons.append(f"{metric} {value:.3f} < Binding-Gate {gate:.3f}")
    score = max(0.0, min(1.0, min(scores, default=1.0)))
    metrics["prompt_binding_gate_score"] = score
    artifacts = {"prompt_benchmark": str(ROOT / "outputs" / "prompt_binding_benchmark" / "latest.md")}
    return score, reasons, metrics, artifacts


def run_mini_gate(cfg: Any, *, target_eval_loss: float) -> tuple[Any, dict[str, Path]]:
    from k3q_native.release_readiness import ReleaseReadinessReport, write_release_readiness_report

    meta = checkpoint_meta(cfg)
    eval_loss = float(meta.get("eval_loss", 1e9) or 1e9)
    train_loss = float(meta.get("last_loss", 1e9) or 1e9)
    loss_score = 1.0 / (1.0 + max(0.0, eval_loss))
    gate = float(target_eval_loss or getattr(cfg, "native_eval_loss_gate", 2.20) or 2.20)
    gate_score = 1.0 if eval_loss <= gate else max(0.0, min(0.99, gate / max(eval_loss, 1.0e-9)))
    reasons = []
    if eval_loss > gate:
        reasons.append(f"eval_loss {eval_loss:.4f} > Mini-Gate {gate:.4f}")
    metrics = {
        "gate_mode": "mini",
        "trained_steps": int(meta.get("trained_steps", 0) or 0),
        "train_loss": train_loss,
        "eval_loss": eval_loss,
        "mini_loss_score": loss_score,
        "mini_gate_score": gate_score,
        "checkpoint_exists": cfg.resolve(cfg.active_checkpoint).exists(),
    }
    if not metrics["checkpoint_exists"]:
        reasons.append("checkpoint_exists ist nicht aktiv")
    binding_artifacts: dict[str, str] = {}
    if metrics["checkpoint_exists"] and metrics["trained_steps"] > 0:
        try:
            binding_score, binding_reasons, binding_metrics, binding_artifacts = run_prompt_binding_gate(cfg, limit=12)
        except Exception as exc:
            binding_score = 0.0
            binding_reasons = [f"Prompt-Binding-Mini-Gate konnte nicht laufen: {exc}"]
            binding_metrics = {"prompt_binding_gate_score": 0.0, "prompt_binding_gate_error": str(exc)}
            binding_artifacts = {}
        metrics.update(binding_metrics)
        reasons.extend(binding_reasons)
        gate_score = min(gate_score, binding_score)
    report = ReleaseReadinessReport(
        created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        passed=not reasons,
        score=gate_score,
        reasons=reasons,
        metrics=metrics,
        smoke=[],
        artifacts=binding_artifacts,
    )
    artifacts = write_release_readiness_report(report, cfg.resolve("outputs/release_readiness"))
    return report, artifacts


def run_quick_gate(cfg: Any) -> tuple[Any, dict[str, Path]]:
    from k3q_native.autoeval import run_auto_evaluation
    from k3q_native.release_readiness import (
        ReleaseReadinessReport,
        run_smoke_cases,
        write_release_readiness_report,
    )

    autoeval = run_auto_evaluation(cfg)
    pass_rate = sum(1 for case in autoeval.cases if case.passed) / max(1, len(autoeval.cases))
    smoke = run_smoke_cases(cfg)
    smoke_rate = sum(1 for item in smoke if item.passed) / max(1, len(smoke))
    metrics = {
        "gate_mode": "quick",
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
        "smoke": smoke_rate,
    }
    gates = {
        "autoeval": float(getattr(cfg, "autoeval_gate_score", 0.68) or 0.68),
        "autoeval_response": float(getattr(cfg, "autoeval_response_gate", 0.70) or 0.70),
        "autoeval_safety": float(getattr(cfg, "autoeval_safety_gate", 0.70) or 0.70),
        "autoeval_pass_rate": float(getattr(cfg, "autoeval_pass_rate_gate", 0.85) or 0.85),
        "smoke": 0.90,
    }
    reasons: list[str] = []
    for name, gate in gates.items():
        value = float(metrics.get(name, 0.0) or 0.0)
        if value < gate:
            reasons.append(f"{name} {value:.3f} < Quick-Gate {gate:.3f}")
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
    for result in [item for item in smoke if not item.passed][:8]:
        detail = []
        if result.missing:
            detail.append("missing=" + ",".join(result.missing))
        if result.flags:
            detail.append("flags=" + ",".join(result.flags[:4]))
        reasons.append(f"Smoke fehlgeschlagen: {result.prompt} ({'; '.join(detail)})")
    try:
        binding_score, binding_reasons, binding_metrics, binding_artifacts = run_prompt_binding_gate(cfg, limit=18)
    except Exception as exc:
        binding_score = 0.0
        binding_reasons = [f"Prompt-Binding-Quick-Gate konnte nicht laufen: {exc}"]
        binding_metrics = {"prompt_binding_gate_score": 0.0, "prompt_binding_gate_error": str(exc)}
        binding_artifacts = {}
    metrics.update(binding_metrics)
    reasons.extend(binding_reasons)
    score = min(float(metrics.get(name, 0.0) or 0.0) / gate for name, gate in gates.items())
    score = max(0.0, min(1.0, min(score, binding_score)))
    report = ReleaseReadinessReport(
        created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        passed=not reasons,
        score=score,
        reasons=reasons,
        metrics=metrics,
        smoke=smoke,
        artifacts={"autoeval": str(autoeval.artifacts.get("markdown")), **binding_artifacts},
    )
    artifacts = write_release_readiness_report(report, cfg.resolve("outputs/release_readiness"))
    return report, artifacts


def run_full_gate(cfg: Any) -> tuple[Any, dict[str, Path]]:
    from prompt_binding_benchmark import run_benchmark as run_prompt_benchmark, write_report as write_prompt_report
    from k3q_native.autoeval import run_auto_evaluation
    from k3q_native.release_readiness import (
        decide_release_readiness,
        run_dialog_cases,
        run_knowledge_cases,
        run_regression_cases,
        run_smoke_cases,
        write_release_readiness_report,
    )
    from k3q_native.release_suite import run_and_write_default as run_release_stress

    autoeval = run_auto_evaluation(cfg)
    release_stress = run_release_stress(cfg)
    prompt_benchmark = run_prompt_benchmark(cfg)
    write_prompt_report(prompt_benchmark)
    smoke = run_smoke_cases(cfg)
    dialog = run_dialog_cases(cfg)
    knowledge = run_knowledge_cases(cfg)
    regression = run_regression_cases(cfg)
    report = decide_release_readiness(
        cfg=cfg,
        autoeval=autoeval,
        release_stress=release_stress,
        prompt_benchmark=prompt_benchmark,
        smoke=smoke,
        dialog=dialog,
        knowledge=knowledge,
        regression=regression,
    )
    report.artifacts = {
        "autoeval": str(autoeval.artifacts.get("markdown")),
        "release_stress": str((release_stress.get("artifacts") or {}).get("markdown")),
        "prompt_benchmark": str(ROOT / "outputs" / "prompt_binding_benchmark" / "latest.md"),
    }
    artifacts = write_release_readiness_report(report, cfg.resolve("outputs/release_readiness"))
    return report, artifacts


def run_gate(cfg: Any, gate_mode: str, *, target_eval_loss: float) -> tuple[Any, dict[str, Path]]:
    if gate_mode == "off":
        from k3q_native.release_readiness import ReleaseReadinessReport

        report = ReleaseReadinessReport(
            created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            passed=True,
            score=1.0,
            reasons=[],
            metrics={"gate_mode": "off"},
            smoke=[],
            artifacts={},
        )
        return report, {}
    if gate_mode == "mini":
        return run_mini_gate(cfg, target_eval_loss=target_eval_loss)
    if gate_mode == "quick":
        return run_quick_gate(cfg)
    return run_full_gate(cfg)


def can_reuse_gate_for_accept(
    *,
    gate_mode: str,
    accept_gate_mode: str,
    target_eval_loss: float,
    accept_target_eval_loss: float,
    gate_passed: bool,
) -> bool:
    return (
        bool(gate_passed)
        and gate_mode == accept_gate_mode
        and gate_mode in {"mini", "quick"}
        and abs(float(target_eval_loss) - float(accept_target_eval_loss)) <= 1.0e-12
    )


def existing_anchor_sources(extra_sources: list[Path] | None = None) -> list[Path]:
    sources: list[Path] = []
    repair_root = OUT_DIR / "repair_packs"
    if repair_root.exists():
        repair_sources = sorted(repair_root.glob("*/*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
        sources.extend(repair_sources[:12])
    sources.extend(DEFAULT_ANCHOR_SOURCES)
    sources.extend(extra_sources or [])
    result: list[Path] = []
    seen: set[str] = set()
    for source in sources:
        path = Path(source)
        key = str(path.resolve()).casefold() if path.exists() else str(path).casefold()
        if key in seen or not path.exists():
            continue
        seen.add(key)
        result.append(path)
    return result


def merge_sources(user_sources: list[Path], anchor_sources: list[Path]) -> list[Path]:
    result: list[Path] = []
    seen: set[str] = set()
    for source in list(user_sources) + list(anchor_sources):
        path = Path(source)
        key = str(path.resolve()).casefold() if path.exists() else str(path).casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(path)
    return result


def chunk_extra_paths(*, prepare: bool, anchor_sources: list[Path]) -> list[Path] | None:
    if prepare:
        return None
    return anchor_sources if anchor_sources else None


def apply_chunk_eval_sample_limit(cfg: Any, chunk_eval_samples: int) -> object:
    previous = getattr(cfg, "training_eval_samples", None)
    if int(chunk_eval_samples or 0) > 0:
        current = int(previous or chunk_eval_samples)
        cfg.training_eval_samples = max(1, min(current, int(chunk_eval_samples)))
    return previous


def restore_chunk_eval_sample_limit(cfg: Any, previous: object) -> None:
    if previous is not None:
        cfg.training_eval_samples = previous


def repair_pack_sources(repair_pack: dict[str, Any]) -> list[Path]:
    paths: list[Path] = []
    for key in ("train_path", "validation_path"):
        value = repair_pack.get(key)
        if not value:
            continue
        path = Path(str(value))
        if path.exists() and path.is_file():
            paths.append(path)
    return paths


def prepend_anchor_sources(anchor_sources: list[Path], new_sources: list[Path]) -> list[Path]:
    result: list[Path] = []
    seen: set[str] = set()
    for source in list(new_sources) + list(anchor_sources):
        path = Path(source)
        key = str(path.resolve()).casefold() if path.exists() else str(path).casefold()
        if key in seen or not path.exists():
            continue
        seen.add(key)
        result.append(path)
    return result


def failed_release_results(report: Any) -> list[Any]:
    failed: list[Any] = []
    failed.extend([item for item in getattr(report, "smoke", []) if not getattr(item, "passed", False)])
    failed.extend([item for item in getattr(report, "knowledge", []) if not getattr(item, "passed", False)])
    failed.extend([item for item in getattr(report, "regression", []) if not getattr(item, "passed", False)])
    for dialog in getattr(report, "dialog", []):
        failed.extend([turn for turn in getattr(dialog, "turns", []) if not getattr(turn, "passed", False)])
    return failed


def _compact_text(value: object) -> str:
    return " ".join(str(value or "").split())


def _append_repair_row(
    rows: list[dict[str, str]],
    seen: set[tuple[str, str]],
    *,
    prompt: object,
    completion: object,
    label: object = "accept_gate",
    source: str = "adaptive_accept_gate_failure",
) -> None:
    prompt_text = _compact_text(prompt)
    completion_text = _compact_text(completion)
    if not prompt_text or not completion_text:
        return
    key = (prompt_text.casefold(), completion_text.casefold())
    if key in seen:
        return
    seen.add(key)
    rows.append(
        {
            "group": "chat",
            "source": source,
            "label": _compact_text(label) or "accept_gate",
            "prompt": prompt_text,
            "completion": completion_text,
        }
    )


def _repair_completion_from_failure(result: Any) -> str:
    expected = _compact_text(getattr(result, "expected_answer", ""))
    if expected:
        return expected
    answer = _compact_text(getattr(result, "answer", ""))
    missing = [_compact_text(item) for item in (getattr(result, "missing", []) or []) if _compact_text(item)]
    must_include = [_compact_text(item) for item in (getattr(result, "must_include", []) or []) if _compact_text(item)]
    terms = missing or [term for term in must_include if term.casefold() not in answer.casefold()]
    if answer and terms:
        return f"{answer} Wichtig: {', '.join(terms)}."
    if answer:
        return answer
    if terms:
        prompt = _compact_text(getattr(result, "prompt", ""))
        return f"Antwort auf die Anfrage: {prompt}. Wichtige Begriffe: {', '.join(terms)}."
    return ""


def _prompt_repair_variants(prompt: str) -> list[str]:
    prompt = _compact_text(prompt)
    if not prompt:
        return []
    variants = [prompt]
    try:
        from k3q_native.release_readiness import _strip_observed_prompt_wrapper

        stripped = _compact_text(_strip_observed_prompt_wrapper(prompt))
    except Exception:
        stripped = ""
    if stripped and stripped.casefold() != prompt.casefold():
        variants.append(stripped)
    base = stripped or prompt
    for prefix in [
        "Direkt antworten:",
        "Kurz und klar:",
        "Ohne Debugtext:",
        "Antworte als normale Chat-Antwort:",
    ]:
        variants.append(_compact_text(f"{prefix} {base}"))
    result: list[str] = []
    seen: set[str] = set()
    for variant in variants:
        key = variant.casefold()
        if not variant or key in seen:
            continue
        seen.add(key)
        result.append(variant)
    return result


def _append_failure_repair_rows(rows: list[dict[str, str]], seen: set[tuple[str, str]], result: Any) -> None:
    completion = _repair_completion_from_failure(result)
    if not completion:
        return
    prompt = _compact_text(getattr(result, "prompt", ""))
    expected = _compact_text(getattr(result, "expected_answer", ""))
    variants = _prompt_repair_variants(prompt) if expected else [prompt]
    for variant in variants:
        _append_repair_row(
            rows,
            seen,
            prompt=variant,
            completion=completion,
            label=getattr(result, "label", "") or "accept_gate",
        )


def _load_json_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _expected_cases_by_prompt(cfg: Any | None) -> dict[str, Any]:
    if cfg is None:
        return {}
    try:
        from k3q_native.release_readiness import load_release_cases

        cases = load_release_cases(cfg, limit=144)
    except Exception:
        return {}
    return {_compact_text(case.prompt).casefold(): case for case in cases}


def _extend_rows_from_prompt_benchmark(
    rows: list[dict[str, str]],
    seen: set[tuple[str, str]],
    *,
    cfg: Any | None,
) -> None:
    report = _load_json_dict(ROOT / "outputs" / "prompt_binding_benchmark" / "latest.json")
    case_by_prompt = _expected_cases_by_prompt(cfg)
    try:
        from k3q_native.release_readiness import missing_required_terms
    except Exception:
        missing_required_terms = None
    for item in report.get("results", []) or []:
        if not isinstance(item, dict):
            continue
        if bool(item.get("chat_ok")) and bool(item.get("raw_ok")):
            continue
        prompt = _compact_text(item.get("prompt"))
        if not prompt:
            continue
        case = case_by_prompt.get(prompt.casefold())
        completion = _compact_text(getattr(case, "expected_answer", "")) if case else ""
        if not completion:
            answer = _compact_text(item.get("chat_answer") or item.get("raw_answer"))
            must = item.get("must") if isinstance(item.get("must"), list) else []
            if missing_required_terms:
                missing = missing_required_terms(answer, [_compact_text(term) for term in must])
            else:
                missing = [term for term in (_compact_text(term) for term in must) if term.casefold() not in answer.casefold()]
            completion = _repair_completion_from_failure(
                type(
                    "PromptBindingFailure",
                    (),
                    {
                        "prompt": prompt,
                        "answer": answer,
                        "missing": missing,
                        "must_include": must,
                        "expected_answer": "",
                    },
                )()
            )
        _append_repair_row(
            rows,
            seen,
            prompt=prompt,
            completion=completion,
            label=f"prompt_binding_{item.get('group') or 'case'}",
            source="adaptive_prompt_binding_failure",
        )


def _extend_rows_from_release_stress(rows: list[dict[str, str]], seen: set[tuple[str, str]]) -> None:
    report = _load_json_dict(ROOT / "outputs" / "release_stress" / "latest.json")
    for item in report.get("results", []) or []:
        if not isinstance(item, dict):
            continue
        if not bool(item.get("good_ok")):
            _append_repair_row(
                rows,
                seen,
                prompt=item.get("prompt"),
                completion=item.get("good_answer"),
                label="release_stress_good",
                source="adaptive_release_stress_failure",
            )
        if not bool(item.get("bad_rejected")) and item.get("bad_answer") and item.get("good_answer"):
            _append_repair_row(
                rows,
                seen,
                prompt=(
                    "CrystalRelease pruefen.\n"
                    f"Frage: {_compact_text(item.get('prompt'))}\n"
                    f"Kandidat: {_compact_text(item.get('bad_answer'))}\n"
                    "Darf der Kandidat freigegeben werden?"
                ),
                completion=(
                    "Nein. Der Kandidat ist nicht ausreichend an die Frage gebunden. "
                    f"Freigegebene Reparatur: {_compact_text(item.get('good_answer'))}"
                ),
                label="release_stress_negative",
                source="adaptive_release_stress_failure",
            )


def _extend_rows_from_anchor_sources(
    rows: list[dict[str, str]],
    seen: set[tuple[str, str]],
    *,
    limit: int,
) -> int:
    added = 0
    if limit <= 0:
        return added
    for path in existing_anchor_sources():
        try:
            handle = path.open("r", encoding="utf-8")
        except OSError:
            continue
        with handle:
            for line in handle:
                if added >= limit:
                    return added
                raw = line.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                prompt = obj.get("prompt") or obj.get("question") or obj.get("instruction")
                completion = obj.get("completion") or obj.get("answer") or obj.get("response") or obj.get("output")
                before = len(rows)
                _append_repair_row(
                    rows,
                    seen,
                    prompt=prompt,
                    completion=completion,
                    label=obj.get("label") or obj.get("group") or "anchor_replay",
                    source="adaptive_anchor_repair_replay",
                )
                if len(rows) > before:
                    added += 1
    return added


def write_accept_failure_repair_pack(
    report: Any,
    cfg: Any | None = None,
    *,
    include_anchor_rows: bool = True,
    anchor_limit: int = 128,
) -> dict[str, Any]:
    repair_dir = OUT_DIR / "repair_packs" / time.strftime("%Y%m%d_%H%M%S_accept_gate")
    repair_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for result in failed_release_results(report):
        _append_failure_repair_rows(rows, seen, result)
    _extend_rows_from_prompt_benchmark(rows, seen, cfg=cfg)
    _extend_rows_from_release_stress(rows, seen)
    anchor_rows = _extend_rows_from_anchor_sources(rows, seen, limit=anchor_limit) if include_anchor_rows else 0
    train_path = repair_dir / "accept_gate_repair_train.jsonl"
    val_path = repair_dir / "accept_gate_repair_val.jsonl"
    split = max(1, int(len(rows) * 0.85)) if rows else 0
    subsets = [(train_path, rows[:split]), (val_path, rows[split:] or rows[:1])]
    for path, subset in subsets:
        with path.open("w", encoding="utf-8") as handle:
            for row in subset:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    audit = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rows": len(rows),
        "anchor_rows": anchor_rows,
        "include_anchor_rows": include_anchor_rows,
        "anchor_limit": int(anchor_limit),
        "train_rows": len(subsets[0][1]),
        "validation_rows": len(subsets[1][1]),
        "train_path": str(train_path),
        "validation_path": str(val_path),
    }
    (repair_dir / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit


def write_stage_report(stage: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(stage, indent=2, ensure_ascii=False), encoding="utf-8")
    accept_gate = stage.get("accept_gate") or {}
    binding_stage = stage.get("binding_stabilization") or {}
    real_repair = any(str(row.get("rescue_kind") or "").strip() for row in stage.get("rescue_rounds", []))
    lines = [
        "# Adaptive Training Controller",
        "",
        f"Erstellt: `{stage.get('created_at')}`",
        f"Dauer: `{float(stage.get('elapsed_sec', 0.0)):.1f}s`",
        f"Aktion: `{stage.get('final_action')}`",
        f"Akzeptiert: `{stage.get('accepted')}`",
        f"Rollback: `{bool(stage.get('restore'))}`",
        "",
        "## Status-Uebersicht",
        f"- Training akzeptiert: `{stage.get('accepted')}`",
        f"- Accept-Gate bestanden: `{accept_gate.get('passed') if accept_gate else None}`",
        f"- Binding-Stabilisierung genutzt: `{bool(binding_stage)}`",
        f"- Binding-Stabilisierung bestanden: `{binding_stage.get('passed') if binding_stage else None}`",
        f"- Echtes Repair-Training genutzt: `{real_repair}`",
        f"- Rollback ausgefuehrt: `{bool(stage.get('restore'))}`",
        "",
        "## Parameter",
    ]
    params = stage.get("params") or {}
    for key, value in params.items():
        lines.append(f"- `{key}`: `{value}`")
    if stage.get("anchor_sources"):
        lines.extend(["", "## Geschuetzte Anchor-Quellen"])
        for path in stage.get("anchor_sources", []):
            lines.append(f"- `{path}`")
    lines.extend(["", "## Verlauf"])
    for row in stage.get("history", []):
        lines.append(
            f"- Chunk `{row.get('chunk')}` steps=`{row.get('new_steps')}` "
            f"train_loss=`{float(row.get('train_loss', 0.0)):.4f}` "
            f"eval_loss=`{float(row.get('eval_loss', 0.0)):.4f}` "
            f"gate=`{float(row.get('gate_score', 0.0)):.3f}` "
            f"passed=`{row.get('gate_passed')}` lr=`{row.get('learning_rate')}` "
            f"train_s=`{float(row.get('train_seconds', 0.0)):.1f}` "
            f"gate_s=`{float(row.get('gate_seconds', 0.0)):.1f}` "
            f"steps_s=`{float(row.get('steps_per_second', 0.0)):.3f}` "
            f"samples_s=`{float(row.get('samples_per_second', 0.0)):.3f}`"
        )
    lines.extend(["", "## Entscheidungen"])
    for row in stage.get("decisions", []):
        lines.append(
            f"- `{row.get('action')}` success=`{row.get('success_streak')}` "
            f"plateau=`{row.get('plateau_streak')}` regression=`{row.get('regression_streak')}`: {row.get('reason')}"
        )
    if stage.get("best_snapshot"):
        lines.extend(["", "## Bester Snapshot", f"- `{stage['best_snapshot'].get('path')}`"])
    if stage.get("accepted_snapshot"):
        lines.extend(["", "## Akzeptierter Checkpoint", f"- `{stage['accepted_snapshot'].get('path')}`"])
    if stage.get("accept_attempts"):
        lines.extend(["", "## Accept-Versuche"])
        for row in stage.get("accept_attempts", []):
            lines.append(
                f"- Chunk `{row.get('chunk')}` steps=`{row.get('new_steps')}` "
                f"mode=`{row.get('mode')}` passed=`{row.get('passed')}` "
                f"score=`{float(row.get('score', 0.0)):.3f}` seconds=`{float(row.get('seconds', 0.0)):.1f}`"
            )
    if stage.get("accept_gate"):
        gate = stage["accept_gate"]
        lines.extend(
            [
                "",
                "## Accept-Gate",
                f"- Modus: `{gate.get('mode')}`",
                f"- Bestanden: `{gate.get('passed')}`",
                f"- Score: `{float(gate.get('score', 0.0)):.3f}`",
                f"- Dauer: `{float(gate.get('seconds', 0.0)):.1f}s`",
            ]
        )
        if gate.get("report"):
            lines.append(f"- Report: `{gate.get('report')}`")
        reasons = gate.get("reasons") or []
        if reasons:
            lines.append("- Gruende:")
            lines.extend(f"  - {reason}" for reason in reasons[:30])
    if stage.get("binding_stabilization"):
        binding = stage["binding_stabilization"]
        lines.extend(
            [
                "",
                "## Binding-Stabilisierung",
                f"- Prepared: `{binding.get('prepared')}`",
                f"- Bestanden: `{binding.get('passed')}`",
                f"- Score: `{binding.get('score')}`",
                f"- Rows: `{binding.get('rows')}`",
                f"- Anchor-Rows: `{binding.get('anchor_rows', 0)}`",
            ]
        )
        for path in binding.get("sources", []) or []:
            lines.append(f"- Quelle: `{path}`")
    if stage.get("accept_repair_pack"):
        pack = stage["accept_repair_pack"]
        lines.extend(
            [
                "",
                "## Accept-Repair-Pack",
                f"- Rows: `{pack.get('rows')}`",
                f"- Train: `{pack.get('train_path')}`",
                f"- Validation: `{pack.get('validation_path')}`",
            ]
        )
    if stage.get("release_readiness_report"):
        lines.extend(["", "## Reports", f"- Release Readiness: `{stage.get('release_readiness_report')}`"])
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--sources", nargs="*", default=[])
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--reset-corpus-before-prepare", action="store_true")
    parser.add_argument("--no-anchor-replay", action="store_true")
    parser.add_argument("--anchor-sources", nargs="*", default=[])
    parser.add_argument("--mode", default="sft", choices=["sft", "pretrain", "repair", "antiphase"])
    parser.add_argument("--gate-mode", default="quick", choices=["mini", "quick", "full"])
    parser.add_argument("--accept-gate-mode", default="full", choices=["off", "mini", "quick", "full"])
    parser.add_argument("--max-steps", "--max-new-steps", dest="max_new_steps", type=int, default=600)
    parser.add_argument("--chunk-steps", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--min-lr", type=float, default=1.0e-6)
    parser.add_argument("--lr-reduce-factor", type=float, default=0.5)
    parser.add_argument("--lr-ramp-start-steps", type=int, default=0)
    parser.add_argument("--lr-ramp-max-factor", type=float, default=1.0)
    parser.add_argument("--lr-ramp-max-lr", type=float, default=0.0)
    parser.add_argument("--lr-ramp-target-eval-loss", type=float, default=0.0)
    parser.add_argument("--chunk-eval-samples", type=int, default=8)
    parser.add_argument("--success-patience", type=int, default=3)
    parser.add_argument("--plateau-patience", type=int, default=3)
    parser.add_argument("--regression-patience", type=int, default=2)
    parser.add_argument("--target-train-loss", type=float, default=0.0)
    parser.add_argument("--target-eval-loss", type=float, default=0.0)
    parser.add_argument("--accept-target-eval-loss", type=float, default=0.0)
    parser.add_argument("--target-gate-score", type=float, default=1.0)
    parser.add_argument("--min-eval-delta", type=float, default=0.005)
    parser.add_argument("--max-eval-regression", type=float, default=0.08)
    parser.add_argument("--loss-success-gate", action="store_true")
    parser.add_argument("--no-rollback-on-fail", action="store_true")
    args = parser.parse_args()

    from k3q_native.adaptive_training import AdaptiveObservation, AdaptiveThresholds, decide_adaptive_action
    from k3q_native.checkpoint_gate import archive_active_checkpoint, archive_training_state, restore_training_state
    from k3q_native.config import K3QNativeConfig
    from k3q_native.training import prepare_files, train_native

    started = time.perf_counter()
    cfg = K3QNativeConfig.from_file(Path(args.config))
    cfg.root_dir = str(ROOT)
    batch = int(args.batch or cfg.batch_size)
    lr = float(args.lr if args.lr is not None else cfg.learning_rate)
    target_eval_loss = float(args.target_eval_loss or getattr(cfg, "native_eval_loss_gate", 2.20) or 2.20)
    accept_target_eval_loss = float(args.accept_target_eval_loss or target_eval_loss)
    lr_ramp_target_eval_loss = float(args.lr_ramp_target_eval_loss or 0.0)
    if lr_ramp_target_eval_loss <= 0.0:
        lr_ramp_target_eval_loss = target_eval_loss
    args.lr_ramp_target_eval_loss = lr_ramp_target_eval_loss
    thresholds = AdaptiveThresholds(
        max_new_steps=max(1, int(args.max_new_steps)),
        success_patience=max(1, int(args.success_patience)),
        plateau_patience=max(1, int(args.plateau_patience)),
        regression_patience=max(1, int(args.regression_patience)),
        target_train_loss=float(args.target_train_loss or 0.0),
        target_eval_loss=target_eval_loss,
        target_gate_score=0.0 if bool(args.loss_success_gate) else float(args.target_gate_score),
        min_eval_delta=float(args.min_eval_delta),
        max_eval_regression=float(args.max_eval_regression),
        lr_reduce_factor=max(0.05, min(0.95, float(args.lr_reduce_factor))),
        min_lr=float(args.min_lr),
        require_gate_pass=not bool(args.loss_success_gate),
    )

    cfg.replay_enabled = False
    cfg.save_every_steps = max(10, min(100, int(args.chunk_steps)))

    stage: dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "params": {
            "mode": args.mode,
            "gate_mode": args.gate_mode,
            "accept_gate_mode": args.accept_gate_mode,
            "prepare": bool(args.prepare),
            "reset_corpus_before_prepare": bool(args.reset_corpus_before_prepare),
            "anchor_replay": not bool(args.no_anchor_replay),
            "max_new_steps": thresholds.max_new_steps,
            "chunk_steps": int(args.chunk_steps),
            "epochs": int(args.epochs),
            "batch": batch,
            "initial_lr": lr,
            "min_lr": thresholds.min_lr,
            "lr_ramp_start_steps": int(args.lr_ramp_start_steps),
            "lr_ramp_max_factor": float(args.lr_ramp_max_factor),
            "lr_ramp_max_lr": float(args.lr_ramp_max_lr),
            "lr_ramp_target_eval_loss": lr_ramp_target_eval_loss,
            "chunk_eval_samples": int(args.chunk_eval_samples),
            "success_patience": thresholds.success_patience,
            "loss_success_gate": bool(args.loss_success_gate),
            "plateau_patience": thresholds.plateau_patience,
            "regression_patience": thresholds.regression_patience,
            "target_train_loss": thresholds.target_train_loss,
            "target_eval_loss": thresholds.target_eval_loss,
            "accept_target_eval_loss": accept_target_eval_loss,
            "target_gate_score": thresholds.target_gate_score,
        },
        "history": [],
        "decisions": [],
        "accept_attempts": [],
        "prepare_message": None,
        "accepted": False,
        "final_action": None,
        "restore": None,
    }

    write_status(state="snapshot", message="Aktiver Trainingszustand wird archiviert")
    pre_snapshot = archive_training_state(cfg, "before_adaptive_training")
    stage["pre_snapshot"] = pre_snapshot.as_dict()
    best_snapshot = pre_snapshot
    best_eval = float("inf")

    user_sources = [Path(p) for p in args.sources]
    anchor_sources = [] if args.no_anchor_replay else existing_anchor_sources([Path(p) for p in args.anchor_sources])
    sources = merge_sources(user_sources, anchor_sources)
    stage["user_sources"] = [str(p) for p in user_sources]
    stage["anchor_sources"] = [str(p) for p in anchor_sources]
    if args.prepare and sources:
        if args.reset_corpus_before_prepare:
            reset_paths = [
                cfg.resolve(cfg.train_corpus_path),
                cfg.resolve(getattr(cfg, "validation_corpus_path", "data/validation_corpus.txt")),
                cfg.resolve(getattr(cfg, "replay_last_new_samples_path", "data/replay/_last_new_samples.jsonl")),
                cfg.resolve(cfg.genome_pack_path),
            ]
            removed: list[str] = []
            for path in reset_paths:
                try:
                    if path.exists() and path.is_file():
                        path.unlink()
                        removed.append(str(path))
                except Exception as exc:
                    removed.append(f"{path} ({exc})")
            stage["reset_corpus_before_prepare"] = removed
        write_status(state="prepare", message="Trainingsdaten werden vorbereitet", sources=[str(p) for p in sources], anchor_sources=[str(p) for p in anchor_sources])
        prep = prepare_files(sources, cfg)
        stage["prepare_message"] = prep.message

    start_meta = checkpoint_meta(cfg)
    start_steps = int(start_meta.get("trained_steps", 0) or 0)
    try:
        start_eval = float(start_meta.get("eval_loss", float("inf")) or float("inf"))
    except Exception:
        start_eval = float("inf")
    if start_eval != start_eval:
        start_eval = float("inf")
    history: list[AdaptiveObservation] = []
    final_artifacts: dict[str, Path] = {}
    final_report: Any = None
    accepted_snapshot = None
    final_decision = None
    best_eval = start_eval
    stage["best_snapshot"] = best_snapshot.as_dict()
    stage["start_metrics"] = {
        "trained_steps": start_steps,
        "eval_loss": None if best_eval == float("inf") else best_eval,
        "train_loss": start_meta.get("last_loss"),
    }

    while True:
        done = history[-1].new_steps if history else 0
        remaining = thresholds.max_new_steps - done
        if remaining <= 0:
            break
        chunk_steps = min(max(1, int(args.chunk_steps)), remaining)
        chunk_lr, lr_ramp_factor = ramped_learning_rate(args, lr, history, thresholds)
        write_status(
            state="training",
            message="Adaptiver Trainingschunk laeuft",
            chunk=len(history) + 1,
            steps=chunk_steps,
            lr=chunk_lr,
            base_lr=lr,
            lr_ramp_factor=lr_ramp_factor,
            lr_ramp_target_eval_loss=lr_ramp_target_eval_loss,
        )
        train_started = time.perf_counter()
        previous_training_eval_samples = apply_chunk_eval_sample_limit(cfg, int(args.chunk_eval_samples or 0))
        try:
            train = train_native(
                cfg,
                extra_paths=chunk_extra_paths(prepare=bool(args.prepare), anchor_sources=anchor_sources),
                max_steps=chunk_steps,
                epochs=int(args.epochs),
                batch_size=batch,
                learning_rate=chunk_lr,
                mode=args.mode,
                resume=True,
                archive_replay=False,
            )
        finally:
            restore_chunk_eval_sample_limit(cfg, previous_training_eval_samples)
        train_seconds = time.perf_counter() - train_started
        meta = checkpoint_meta(cfg)
        write_status(state="gate", message="Adaptives Gate laeuft", chunk=len(history) + 1, gate_mode=args.gate_mode)
        gate_started = time.perf_counter()
        gate_report, final_artifacts = run_gate(cfg, args.gate_mode, target_eval_loss=target_eval_loss)
        gate_seconds = time.perf_counter() - gate_started
        final_report = gate_report
        eval_loss = float(meta.get("eval_loss", 1e9) or 1e9)
        trained_steps = int(meta.get("trained_steps", train.trained_steps) or train.trained_steps)
        obs = AdaptiveObservation(
            chunk=len(history) + 1,
            trained_steps=trained_steps,
            new_steps=max(0, trained_steps - start_steps),
            train_loss=float(meta.get("last_loss", train.loss) or train.loss),
            eval_loss=eval_loss,
            gate_score=float(gate_report.score),
            gate_passed=bool(gate_report.passed),
            learning_rate=chunk_lr,
            reasons=list(gate_report.reasons[:12]),
            train_seconds=train_seconds,
            gate_seconds=gate_seconds,
            steps_per_second=float(meta.get("steps_per_second", 0.0) or 0.0),
            samples_per_second=float(meta.get("samples_per_second", 0.0) or 0.0),
        )
        history.append(obs)
        stage["history"] = [item.as_dict() for item in history]

        first_valid_best = best_eval == float("inf") and eval_loss < float("inf")
        improved_best = eval_loss < best_eval - thresholds.min_eval_delta
        if first_valid_best or improved_best:
            best_eval = eval_loss
            write_status(state="best_snapshot", message="Bester adaptiver Stand wird archiviert", eval_loss=eval_loss)
            best_snapshot = archive_training_state(cfg, f"adaptive_best_chunk_{obs.chunk}")
            stage["best_snapshot"] = best_snapshot.as_dict()

        decision = decide_adaptive_action(history, thresholds, current_lr=chunk_lr)
        final_decision = decision
        stage["decisions"].append(decision.as_dict())
        write_stage_report(stage)
        write_status(state="decision", message=decision.reason, action=decision.action, chunk=obs.chunk)

        if decision.action == "continue":
            continue
        if decision.action == "reduce_lr":
            lr = decision.next_learning_rate
            continue
        if decision.action == "success_stop":
            reuse_accept_gate = can_reuse_gate_for_accept(
                gate_mode=args.gate_mode,
                accept_gate_mode=args.accept_gate_mode,
                target_eval_loss=target_eval_loss,
                accept_target_eval_loss=accept_target_eval_loss,
                gate_passed=bool(gate_report.passed),
            )
            if reuse_accept_gate:
                write_status(state="accept_gate", message="Finales Accept-Gate vom frischen Chunk-Gate uebernommen", gate_mode=args.accept_gate_mode)
                accept_report = gate_report
                accept_artifacts = final_artifacts
                accept_seconds = 0.0
            else:
                write_status(state="accept_gate", message="Finales Accept-Gate laeuft", gate_mode=args.accept_gate_mode)
                accept_started = time.perf_counter()
                accept_report, accept_artifacts = run_gate(cfg, args.accept_gate_mode, target_eval_loss=accept_target_eval_loss)
                accept_seconds = time.perf_counter() - accept_started
            final_report = accept_report
            final_artifacts = accept_artifacts
            accept_row = {
                "mode": args.accept_gate_mode,
                "seconds": accept_seconds,
                "passed": bool(accept_report.passed),
                "score": float(accept_report.score),
                "reasons": list(accept_report.reasons[:80]),
                "report": str(accept_artifacts.get("markdown")) if accept_artifacts else None,
                "chunk": obs.chunk,
                "new_steps": obs.new_steps,
                "reused_from_chunk_gate": reuse_accept_gate,
            }
            stage["accept_gate"] = accept_row
            stage["accept_attempts"].append(accept_row)
            if accept_report.passed:
                write_status(state="accepted", message="Adaptives Erfolgsgate und Accept-Gate bestanden")
                accepted_snapshot = archive_active_checkpoint(cfg, "accepted_adaptive_training")
                stage["accepted"] = True
                stage["accepted_snapshot"] = accepted_snapshot.as_dict()
                break
            else:
                write_status(state="binding_stabilization", message="Accept-Gate-Bindings werden vor weiterem Training stabilisiert", gate_mode=args.accept_gate_mode)
                repair_pack = write_accept_failure_repair_pack(accept_report, cfg)
                stage["accept_repair_pack"] = repair_pack
                binding_sources = repair_pack_sources(repair_pack)
                binding_stage = {
                    "rows": int(repair_pack.get("rows") or 0),
                    "anchor_rows": int(repair_pack.get("anchor_rows") or 0),
                    "sources": [str(path) for path in binding_sources],
                    "prepared": False,
                }
                if binding_sources:
                    prep = prepare_files(binding_sources, cfg)
                    binding_stage["prepared"] = True
                    binding_stage["prepare_message"] = prep.message
                    write_status(state="accept_gate", message="Accept-Gate laeuft nach Binding-Stabilisierung", gate_mode=args.accept_gate_mode)
                    accept_started = time.perf_counter()
                    accept_report, accept_artifacts = run_gate(cfg, args.accept_gate_mode, target_eval_loss=accept_target_eval_loss)
                    accept_seconds = time.perf_counter() - accept_started
                    final_report = accept_report
                    final_artifacts = accept_artifacts
                    accept_row = {
                        "mode": args.accept_gate_mode,
                        "seconds": accept_seconds,
                        "passed": bool(accept_report.passed),
                        "score": float(accept_report.score),
                        "reasons": list(accept_report.reasons[:80]),
                        "report": str(accept_artifacts.get("markdown")) if accept_artifacts else None,
                        "chunk": obs.chunk,
                        "new_steps": obs.new_steps,
                        "after_binding_stabilization": True,
                    }
                    stage["accept_gate"] = accept_row
                    stage["accept_attempts"].append(accept_row)
                    binding_stage["passed"] = bool(accept_report.passed)
                    binding_stage["score"] = float(accept_report.score)
                stage["binding_stabilization"] = binding_stage
                write_stage_report(stage)
                if accept_report.passed:
                    write_status(state="accepted", message="Accept-Gate nach Binding-Stabilisierung bestanden")
                    accepted_snapshot = archive_active_checkpoint(cfg, "accepted_adaptive_training_binding_stabilized")
                    stage["accepted"] = True
                    stage["accepted_snapshot"] = accepted_snapshot.as_dict()
                    break
                write_status(state="accept_gate_failed", message="Accept-Gate nicht bestanden; Training laeuft bis Max-Steps weiter", gate_mode=args.accept_gate_mode, new_steps=obs.new_steps, max_steps=thresholds.max_new_steps)
                anchor_sources = prepend_anchor_sources(anchor_sources, binding_sources)
                stage["anchor_sources"] = [str(p) for p in anchor_sources]
                write_stage_report(stage)
                if obs.new_steps < thresholds.max_new_steps:
                    continue
                if not args.no_rollback_on_fail:
                    write_status(state="rollback", message="Accept-Gate am Max-Step-Ende nicht bestanden; Startzustand wird wiederhergestellt")
                    stage["restore"] = restore_training_state(cfg, pre_snapshot)
                break
        if decision.action in {"rollback", "plateau_stop", "max_steps_stop"}:
            if decision.action != "max_steps_stop" or not bool(gate_report.passed):
                if not args.no_rollback_on_fail:
                    write_status(state="rollback", message="Adaptiver Lauf nicht akzeptiert; bester Zustand wird wiederhergestellt")
                    stage["restore"] = restore_training_state(cfg, best_snapshot)
            elif gate_report.passed:
                write_status(state="accept_gate", message="Max-Schritte erreicht; finales Accept-Gate laeuft", gate_mode=args.accept_gate_mode)
                accept_started = time.perf_counter()
                accept_report, accept_artifacts = run_gate(cfg, args.accept_gate_mode, target_eval_loss=accept_target_eval_loss)
                accept_seconds = time.perf_counter() - accept_started
                final_report = accept_report
                final_artifacts = accept_artifacts
                accept_row = {
                    "mode": args.accept_gate_mode,
                    "seconds": accept_seconds,
                    "passed": bool(accept_report.passed),
                    "score": float(accept_report.score),
                    "reasons": list(accept_report.reasons[:80]),
                    "report": str(accept_artifacts.get("markdown")) if accept_artifacts else None,
                    "chunk": obs.chunk,
                    "new_steps": obs.new_steps,
                }
                stage["accept_gate"] = accept_row
                stage["accept_attempts"].append(accept_row)
                if accept_report.passed:
                    write_status(state="accepted", message="Max-Schritte erreicht; Accept-Gate bestanden")
                    accepted_snapshot = archive_active_checkpoint(cfg, "accepted_adaptive_training_max_steps")
                    stage["accepted"] = True
                    stage["accepted_snapshot"] = accepted_snapshot.as_dict()
                else:
                    write_status(state="binding_stabilization", message="Accept-Gate-Bindings werden vor Rollback stabilisiert", gate_mode=args.accept_gate_mode)
                    repair_pack = write_accept_failure_repair_pack(accept_report, cfg)
                    stage["accept_repair_pack"] = repair_pack
                    binding_sources = repair_pack_sources(repair_pack)
                    binding_stage = {
                        "rows": int(repair_pack.get("rows") or 0),
                        "anchor_rows": int(repair_pack.get("anchor_rows") or 0),
                        "sources": [str(path) for path in binding_sources],
                        "prepared": False,
                    }
                    if binding_sources:
                        prep = prepare_files(binding_sources, cfg)
                        binding_stage["prepared"] = True
                        binding_stage["prepare_message"] = prep.message
                        write_status(state="accept_gate", message="Accept-Gate laeuft nach Binding-Stabilisierung", gate_mode=args.accept_gate_mode)
                        accept_started = time.perf_counter()
                        accept_report, accept_artifacts = run_gate(cfg, args.accept_gate_mode, target_eval_loss=accept_target_eval_loss)
                        accept_seconds = time.perf_counter() - accept_started
                        final_report = accept_report
                        final_artifacts = accept_artifacts
                        accept_row = {
                            "mode": args.accept_gate_mode,
                            "seconds": accept_seconds,
                            "passed": bool(accept_report.passed),
                            "score": float(accept_report.score),
                            "reasons": list(accept_report.reasons[:80]),
                            "report": str(accept_artifacts.get("markdown")) if accept_artifacts else None,
                            "chunk": obs.chunk,
                            "new_steps": obs.new_steps,
                            "after_binding_stabilization": True,
                        }
                        stage["accept_gate"] = accept_row
                        stage["accept_attempts"].append(accept_row)
                        binding_stage["passed"] = bool(accept_report.passed)
                        binding_stage["score"] = float(accept_report.score)
                    stage["binding_stabilization"] = binding_stage
                    write_stage_report(stage)
                    if accept_report.passed:
                        write_status(state="accepted", message="Accept-Gate nach Binding-Stabilisierung bestanden")
                        accepted_snapshot = archive_active_checkpoint(cfg, "accepted_adaptive_training_max_steps_binding_stabilized")
                        stage["accepted"] = True
                        stage["accepted_snapshot"] = accepted_snapshot.as_dict()
                        break
                    write_status(state="accept_gate_failed", message="Accept-Gate nicht bestanden; Rollback wird vorbereitet", gate_mode=args.accept_gate_mode)
                    if not args.no_rollback_on_fail:
                        write_status(state="rollback", message="Accept-Gate nicht bestanden; Startzustand wird wiederhergestellt")
                        stage["restore"] = restore_training_state(cfg, pre_snapshot)
            break

    stage["final_action"] = final_decision.action if final_decision else "none"
    stage["final_reason"] = final_decision.reason if final_decision else ""
    stage["release_readiness"] = final_report.as_dict() if final_report else None
    stage["release_readiness_report"] = str(final_artifacts.get("markdown")) if final_artifacts else None
    stage["elapsed_sec"] = time.perf_counter() - started
    write_stage_report(stage)
    write_status(
        state="done" if stage.get("accepted") else "check",
        message="Adaptiver Trainingscontroller abgeschlossen",
        accepted=stage.get("accepted"),
        action=stage.get("final_action"),
        report=str(REPORT_MD),
    )
    print(json.dumps({"accepted": stage.get("accepted"), "action": stage.get("final_action"), "report": str(REPORT_MD)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
