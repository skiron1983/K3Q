from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

CONFIG = ROOT / "configs" / "k3q_prime_78_native.json"
OUT_DIR = ROOT / "outputs" / "segmented_adaptive_training"
STATUS = OUT_DIR / "status.json"
REPORT_JSON = OUT_DIR / "latest.json"
REPORT_MD = OUT_DIR / "latest.md"


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def write_status(**data: object) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data["updated_at"] = now()
    STATUS.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl(samples: list[str], path: Path, *, source: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            text = (sample or "").strip()
            if text:
                handle.write(json.dumps({"text": text, "source": source}, ensure_ascii=False) + "\n")


def recommend_segment_lr(args: argparse.Namespace, sample_count: int) -> float:
    explicit = float(args.lr or 0.0)
    if explicit > 0.0:
        return explicit
    samples = int(sample_count or 0)
    if samples <= 10_000:
        return float(args.lr_small_segment)
    if samples <= 20_000:
        return float(args.lr_medium_segment)
    return float(args.lr_large_segment)


def segment_eval_loss_gate(args: argparse.Namespace, index: int, total: int) -> float:
    final_gate = float(args.final_eval_loss_gate)
    start_gate = max(final_gate, float(args.segment_eval_loss_start))
    if total <= 1:
        return final_gate
    pos = max(0.0, min(1.0, (int(index) - 1) / max(1, int(total) - 1)))
    if args.segment_gate_mode == "flat_final":
        gate = final_gate
    elif args.segment_gate_mode == "average_budget":
        # Center the schedule around the final gate. With final=1.0/start=1.2
        # and four segments this yields 1.2, 1.0667, 0.9333, 0.8.
        # Use this mode when early slack must be paid back by later segments.
        gate = final_gate + (start_gate - final_gate) * (1.0 - 2.0 * pos)
    else:
        # Default: progressive tightening. This keeps intermediate progress
        # useful while still forcing the final segment to meet the final loss.
        gate = final_gate + (start_gate - final_gate) * (1.0 - pos)
    return max(float(args.segment_eval_loss_floor), float(gate))


def safe_label(value: object) -> str:
    label = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(value or "stage").strip())
    return label.strip("._")[:80] or "stage"


def finite_float(value: object, default: float = float("inf")) -> float:
    try:
        result = float(value)
    except Exception:
        return default
    return result if math.isfinite(result) else default


def final_loss_gap(eval_loss: object, eval_gate: object) -> float:
    loss = finite_float(eval_loss)
    gate = finite_float(eval_gate, 1.0)
    if loss == float("inf"):
        return max(1.0, gate)
    return max(0.0, loss - gate)


def repair_pack_sources(repair_pack: dict[str, Any]) -> list[Path]:
    sources: list[Path] = []
    for key in ["train_path", "validation_path"]:
        value = repair_pack.get(key)
        if not value:
            continue
        path = Path(str(value))
        if path.exists():
            sources.append(path)
    return sources


def should_stop_gate_repair_for_score_drift(
    attempts: list[dict[str, Any]],
    *,
    repair_start_index: int,
    min_gain: float = 0.02,
    patience: int = 2,
) -> bool:
    if patience <= 0:
        return False
    previous = attempts[: max(0, repair_start_index)]
    repair_attempts = attempts[max(0, repair_start_index) :]
    if len(repair_attempts) < patience:
        return False
    best_before = max((finite_float(row.get("score"), 0.0) for row in previous), default=0.0)
    best_seen = best_before
    stale = 0
    for row in repair_attempts:
        score = finite_float(row.get("score"), 0.0)
        if score > best_seen + min_gain:
            best_seen = score
            stale = 0
        else:
            stale += 1
    return stale >= patience and best_seen <= best_before + min_gain


def collect_rescue_sources(manifest: dict[str, Any]) -> list[str]:
    sources: list[str] = []
    seen: set[str] = set()
    validation_path: str | None = None
    for segment in manifest.get("segments") or []:
        train_path = str(segment.get("train_path") or "").strip()
        if train_path and train_path not in seen:
            sources.append(train_path)
            seen.add(train_path)
        if not validation_path and segment.get("validation_path"):
            validation_path = str(segment.get("validation_path"))
    if validation_path and validation_path not in seen:
        sources.append(validation_path)
    return sources


def manifest_train_samples(manifest: dict[str, Any]) -> int:
    return int(sum(int((segment or {}).get("samples") or 0) for segment in manifest.get("segments") or []))


def dynamic_lr_from_final_gap(
    *,
    base_lr: float,
    eval_loss: object,
    eval_gate: object,
    min_lr: float,
    max_lr: float,
) -> tuple[float, float, float]:
    gate = max(1.0e-6, finite_float(eval_gate, 1.0))
    gap = final_loss_gap(eval_loss, gate)
    ratio = gap / gate
    factor = 0.75 + (0.75 * min(1.2, ratio))
    factor = max(0.60, min(1.60, factor))
    lr = max(float(min_lr), min(float(max_lr), float(base_lr) * factor))
    return lr, gap, factor


def recommend_rescue_lr(args: argparse.Namespace, sample_count: int, eval_loss: object, eval_gate: object) -> tuple[float, float, float]:
    explicit = float(args.rescue_lr or 0.0)
    if explicit > 0.0:
        gap = final_loss_gap(eval_loss, eval_gate)
        return explicit, gap, 1.0
    base_lr = recommend_segment_lr(args, sample_count)
    return dynamic_lr_from_final_gap(
        base_lr=base_lr,
        eval_loss=eval_loss,
        eval_gate=eval_gate,
        min_lr=max(float(args.min_lr), float(args.rescue_min_lr)),
        max_lr=float(args.rescue_max_lr),
    )


def recommend_segment_rescue_lr(args: argparse.Namespace, sample_count: int, eval_loss: object, eval_gate: object) -> tuple[float, float, float]:
    explicit = float(args.segment_rescue_lr or 0.0)
    if explicit > 0.0:
        gap = final_loss_gap(eval_loss, eval_gate)
        return explicit, gap, 1.0
    base_lr = recommend_segment_lr(args, sample_count)
    return dynamic_lr_from_final_gap(
        base_lr=base_lr,
        eval_loss=eval_loss,
        eval_gate=eval_gate,
        min_lr=max(float(args.min_lr), float(args.segment_rescue_min_lr)),
        max_lr=float(args.segment_rescue_max_lr),
    )


def recommend_repair_lr(args: argparse.Namespace, repair_rows: int, eval_loss: object, eval_gate: object) -> tuple[float, float, float]:
    explicit = float(args.rescue_repair_lr or 0.0)
    if explicit > 0.0:
        gap = final_loss_gap(eval_loss, eval_gate)
        return explicit, gap, 1.0
    base_lr = 6.0e-5
    return dynamic_lr_from_final_gap(
        base_lr=base_lr,
        eval_loss=eval_loss,
        eval_gate=eval_gate,
        min_lr=max(float(args.min_lr), float(args.rescue_repair_min_lr)),
        max_lr=float(args.rescue_repair_max_lr),
    )


def copy_if_exists(src: Path, dst: Path) -> str | None:
    if not src.exists():
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return str(dst)


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def split_train_validation(sources: list[Path]) -> tuple[list[str], list[str]]:
    from k3q_native.training import collect_chunks, split_train_validation_paths

    train_paths, validation_paths = split_train_validation_paths(sources)
    train = collect_chunks(train_paths)
    validation = collect_chunks(validation_paths)
    return train, validation


def build_segments(
    cfg: Any,
    sources: list[Path],
    *,
    segment_samples: int,
    train_limit: int,
    validation_limit: int,
) -> dict[str, Any]:
    root = Path(cfg.root_dir).resolve()
    train, validation = split_train_validation(sources)
    if train_limit > 0:
        train = train[:train_limit]
    if validation_limit > 0:
        validation = validation[:validation_limit]

    stamp = time.strftime("%Y%m%d_%H%M%S")
    pack_dir = OUT_DIR / "packs" / stamp
    pack_dir.mkdir(parents=True, exist_ok=True)
    segment_size = max(1, int(segment_samples))
    segment_count = max(1, math.ceil(len(train) / segment_size))
    validation_path = pack_dir / "shared_validation_val.jsonl"
    if validation:
        write_jsonl(validation, validation_path, source="segmented_validation")

    segments: list[dict[str, Any]] = []
    for idx in range(segment_count):
        part = train[idx * segment_size : (idx + 1) * segment_size]
        train_path = pack_dir / f"segment_{idx + 1:03d}_train.jsonl"
        write_jsonl(part, train_path, source=f"segmented_train_{idx + 1:03d}")
        sources_for_controller = [train_path]
        if validation:
            sources_for_controller.append(validation_path)
        segments.append(
            {
                "index": idx + 1,
                "samples": len(part),
                "train_path": str(train_path),
                "validation_path": str(validation_path) if validation else None,
                "sources": [str(p) for p in sources_for_controller],
            }
        )

    manifest = {
        "created_at": now(),
        "root": str(root),
        "pack_dir": str(pack_dir),
        "source_paths": [str(p) for p in sources],
        "segment_samples": segment_size,
        "train_samples": len(train),
        "validation_samples": len(validation),
        "segments": segments,
    }
    (pack_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def write_report(stage: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(stage, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest = stage.get("manifest") or {}
    segments = stage.get("segments") or []
    final_gate = stage.get("final_gate") or {}
    binding_stage = stage.get("binding_stabilization") or {}
    segment_total = len(manifest.get("segments") or [])
    segment_accepted = sum(1 for row in segments if bool(row.get("accepted")))
    real_repair = any(str(row.get("rescue_kind") or "").strip() for row in stage.get("rescue_rounds", []))
    lines = [
        "# Segmented Adaptive Training",
        "",
        f"Erstellt: `{stage.get('created_at')}`",
        f"Dauer: `{float(stage.get('elapsed_sec', 0.0)):.1f}s`",
        f"Status: `{stage.get('status')}`",
        f"Final akzeptiert: `{stage.get('accepted')}`",
        "",
        "## Status-Uebersicht",
        f"- Segmente bestanden: `{segment_accepted}/{segment_total}`",
        f"- Final-Gate bestanden: `{final_gate.get('passed') if final_gate else None}`",
        f"- Binding-Stabilisierung genutzt: `{bool(binding_stage)}`",
        f"- Binding-Stabilisierung bestanden: `{binding_stage.get('passed') if binding_stage else None}`",
        f"- Echtes Repair-Training genutzt: `{real_repair}`",
        f"- Rollback ausgefuehrt: `{bool(stage.get('restore'))}`",
        "",
        "## Segmentierung",
    ]
    lines.append(f"- Train-Samples: `{manifest.get('train_samples', 0)}`")
    lines.append(f"- Validation-Samples: `{manifest.get('validation_samples', 0)}`")
    lines.append(f"- Segmentgroesse: `{manifest.get('segment_samples', 0)}`")
    lines.append(f"- Segmente: `{len(manifest.get('segments') or [])}`")
    lines.extend(["", "## Segmente"])
    for row in stage.get("segments", []):
        lines.append(
            f"- Segment `{row.get('index')}` samples=`{row.get('samples')}` "
            f"return=`{row.get('returncode')}` accepted=`{row.get('accepted')}` "
            f"action=`{row.get('final_action')}` eval=`{row.get('final_eval_loss')}` "
            f"report=`{row.get('report_md')}`"
        )
    if stage.get("final_gate"):
        gate = stage["final_gate"]
        lines.extend(
            [
                "",
                "## Final Gate",
                f"- Bestanden: `{gate.get('passed')}`",
                f"- Release bestanden: `{gate.get('release_passed')}`",
                f"- Eval-Loss: `{gate.get('eval_loss')}` / Gate `{gate.get('eval_loss_gate')}`",
                f"- Score: `{float(gate.get('score', 0.0)):.3f}`",
                f"- Report: `{gate.get('report')}`",
            ]
        )
        reasons = gate.get("reasons") or []
        if reasons:
            lines.append("- Gruende:")
            lines.extend(f"  - {reason}" for reason in reasons[:40])
    if stage.get("final_gate_attempts"):
        lines.extend(["", "## Final-Gate-Versuche"])
        for row in stage.get("final_gate_attempts", []):
            lines.append(
                f"- `{row.get('label')}` passed=`{row.get('passed')}` "
                f"release=`{row.get('release_passed')}` "
                f"eval=`{row.get('eval_loss')}` gate=`{row.get('eval_loss_gate')}` "
                f"score=`{float(row.get('score', 0.0)):.3f}`"
            )
    if stage.get("rescue_rounds"):
        lines.extend(["", "## Rettungsrunden"])
        for row in stage.get("rescue_rounds", []):
            lines.append(
                f"- `{row.get('label')}` kind=`{row.get('rescue_kind')}` "
                f"return=`{row.get('returncode')}` mode=`{row.get('mode')}` "
                f"steps=`{row.get('max_steps')}` lr=`{row.get('learning_rate')}` "
                f"gap=`{row.get('loss_gap')}` eval=`{row.get('final_eval_loss')}` "
                f"report=`{row.get('report_md')}`"
            )
    if stage.get("segment_rescue_rounds"):
        lines.extend(["", "## Segment-Rettungsrunden"])
        for row in stage.get("segment_rescue_rounds", []):
            lines.append(
                f"- Segment `{row.get('index')}` `{row.get('label')}` "
                f"return=`{row.get('returncode')}` accepted=`{row.get('accepted')}` "
                f"steps=`{row.get('max_steps')}` lr=`{row.get('learning_rate')}` "
                f"gap=`{row.get('loss_gap')}` eval=`{row.get('final_eval_loss')}` "
                f"target=`{row.get('target_eval_loss')}`"
            )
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
                f"- Anchor-Rows: `{pack.get('anchor_rows', 0)}`",
                f"- Train: `{pack.get('train_path')}`",
                f"- Validation: `{pack.get('validation_path')}`",
            ]
        )
    if stage.get("candidate_snapshot"):
        lines.extend(["", "## Kandidat", f"- `{stage['candidate_snapshot'].get('path')}`"])
    if stage.get("rescue_candidate_snapshot"):
        lines.extend(["", "## Rettungskandidat", f"- `{stage['rescue_candidate_snapshot'].get('path')}`"])
    if stage.get("accepted_snapshot"):
        lines.extend(["", "## Akzeptierter Checkpoint", f"- `{stage['accepted_snapshot'].get('path')}`"])
    if stage.get("last_success_snapshot"):
        lines.extend(["", "## Letzter erfolgreicher Segmentstand", f"- `{stage['last_success_snapshot'].get('path')}`"])
    if stage.get("restore"):
        lines.extend(["", "## Restore", f"- `{stage['restore'].get('state_path')}`"])
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def run_controller_stage(
    args: argparse.Namespace,
    *,
    label: str,
    sources: list[str],
    mode: str,
    max_steps: int,
    chunk_steps: int,
    success_patience: int,
    plateau_patience: int,
    target_eval_loss: float,
    lr_ramp_target_eval_loss: float,
    learning_rate: float,
    run_dir: Path,
    sample_count: int = 0,
    status_state: str = "stage_training",
    status_message: str = "Trainings-Stage wird ausgefuehrt",
    status_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    controller = SCRIPT_DIR / "run_adaptive_training_controller.py"
    safe = safe_label(label)
    stdout = run_dir / f"{safe}_stdout.log"
    stderr = run_dir / f"{safe}_stderr.log"
    cmd = [
        sys.executable,
        str(controller),
        "--config",
        str(Path(args.config).resolve()),
        "--prepare",
        "--reset-corpus-before-prepare",
        "--sources",
        *[str(Path(p)) for p in sources],
        "--mode",
        mode,
        "--gate-mode",
        args.gate_mode,
        "--accept-gate-mode",
        "off",
        "--max-steps",
        str(max_steps),
        "--chunk-steps",
        str(chunk_steps),
        "--epochs",
        str(args.epochs),
        "--batch",
        str(args.batch),
        "--lr",
        str(learning_rate),
        "--min-lr",
        str(args.min_lr),
        "--lr-reduce-factor",
        str(args.lr_reduce_factor),
        "--lr-ramp-start-steps",
        str(0 if args.disable_lr_ramp else args.lr_ramp_start_steps),
        "--lr-ramp-max-factor",
        str(args.lr_ramp_max_factor),
        "--lr-ramp-max-lr",
        str(args.lr_ramp_max_lr),
        "--lr-ramp-target-eval-loss",
        str(lr_ramp_target_eval_loss),
        "--chunk-eval-samples",
        str(args.chunk_eval_samples),
        "--success-patience",
        str(success_patience),
        "--plateau-patience",
        str(plateau_patience),
        "--regression-patience",
        str(args.regression_patience),
        "--target-eval-loss",
        str(target_eval_loss),
        "--accept-target-eval-loss",
        str(target_eval_loss),
        "--target-gate-score",
        str(args.target_gate_score),
        "--min-eval-delta",
        str(args.min_eval_delta),
        "--max-eval-regression",
        str(args.max_eval_regression),
        "--loss-success-gate",
        "--no-rollback-on-fail",
    ]
    if args.no_anchor_replay:
        cmd.append("--no-anchor-replay")
    status_payload = {
        "state": status_state,
        "message": status_message,
        "label": label,
        "samples": sample_count,
        "mode": mode,
        "max_steps": max_steps,
        "lr": learning_rate,
        "target_eval_loss": target_eval_loss,
        "lr_ramp_target_eval_loss": lr_ramp_target_eval_loss,
    }
    status_payload.update(status_extra or {})
    write_status(**status_payload)
    started = time.perf_counter()
    with stdout.open("w", encoding="utf-8") as out_handle, stderr.open("w", encoding="utf-8") as err_handle:
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=out_handle, stderr=err_handle, text=True)
    elapsed = time.perf_counter() - started

    adaptive_json = ROOT / "outputs" / "adaptive_training" / "latest.json"
    adaptive_md = ROOT / "outputs" / "adaptive_training" / "latest.md"
    report_json = run_dir / f"{safe}_adaptive.json"
    report_md = run_dir / f"{safe}_adaptive.md"
    copied_json = copy_if_exists(adaptive_json, report_json)
    copied_md = copy_if_exists(adaptive_md, report_md)
    report = load_json(report_json)
    history = report.get("history") or []
    final_eval = None
    if history:
        final_eval = history[-1].get("eval_loss")
    return {
        "label": label,
        "mode": mode,
        "samples": sample_count,
        "returncode": proc.returncode,
        "elapsed_sec": elapsed,
        "max_steps": max_steps,
        "chunk_steps": chunk_steps,
        "learning_rate": learning_rate,
        "target_eval_loss": target_eval_loss,
        "lr_ramp_target_eval_loss": lr_ramp_target_eval_loss,
        "stdout": str(stdout),
        "stderr": str(stderr),
        "report_json": copied_json,
        "report_md": copied_md,
        "accepted": bool(report.get("accepted")),
        "final_action": report.get("final_action"),
        "final_eval_loss": final_eval,
    }


def run_controller_for_segment(
    args: argparse.Namespace,
    segment: dict[str, Any],
    *,
    success_patience: int,
    plateau_patience: int,
    target_eval_loss: float,
    learning_rate: float,
    run_dir: Path,
) -> dict[str, Any]:
    row = run_controller_stage(
        args,
        label=f"segment_{int(segment['index']):03d}",
        sources=[str(p) for p in segment["sources"]],
        mode=args.mode,
        max_steps=int(args.max_steps),
        chunk_steps=int(args.chunk_steps),
        success_patience=success_patience,
        plateau_patience=plateau_patience,
        target_eval_loss=target_eval_loss,
        lr_ramp_target_eval_loss=float(args.lr_ramp_target_eval_loss),
        learning_rate=learning_rate,
        run_dir=run_dir,
        sample_count=int(segment.get("samples") or 0),
        status_state="segment_training",
        status_message="Segment wird trainiert",
        status_extra={"segment": segment["index"]},
    )
    row["index"] = segment["index"]
    row["segment_gate_mode"] = args.segment_gate_mode
    return row


def evaluate_final_gate(
    cfg: Any,
    args: argparse.Namespace,
    *,
    label: str,
    run_dir: Path,
    run_full_gate: Any,
    checkpoint_meta: Any,
) -> tuple[dict[str, Any], Any]:
    write_status(state="final_gate", message="Finales Full-Gate laeuft", label=label)
    started = time.perf_counter()
    report, artifacts = run_full_gate(cfg)
    elapsed = time.perf_counter() - started
    meta = checkpoint_meta(cfg)
    final_eval_loss = finite_float(meta.get("eval_loss"))
    loss_gate = float(args.final_eval_loss_gate)
    loss_passed = final_eval_loss <= loss_gate
    reasons = list(getattr(report, "reasons", [])[:80])
    if not loss_passed:
        if final_eval_loss == float("inf"):
            reasons.insert(0, f"final_eval_loss fehlt oder ist ungueltig; Gate {loss_gate:.4f}")
        else:
            reasons.insert(0, f"final_eval_loss {final_eval_loss:.4f} > Gate {loss_gate:.4f}")
    copied_artifacts: dict[str, str] = {}
    for key, artifact_path in (artifacts or {}).items():
        src = Path(artifact_path)
        copied = copy_if_exists(src, run_dir / f"{safe_label(label)}_full_gate_{safe_label(key)}{src.suffix}")
        if copied:
            copied_artifacts[str(key)] = copied
    summary = {
        "label": label,
        "passed": bool(getattr(report, "passed", False)) and bool(loss_passed),
        "release_passed": bool(getattr(report, "passed", False)),
        "loss_passed": bool(loss_passed),
        "eval_loss": None if final_eval_loss == float("inf") else final_eval_loss,
        "eval_loss_gate": loss_gate,
        "loss_gap": final_loss_gap(final_eval_loss, loss_gate),
        "score": float(getattr(report, "score", 0.0) or 0.0),
        "seconds": elapsed,
        "reasons": reasons,
        "report": copied_artifacts.get("markdown") or str((artifacts or {}).get("markdown") or ""),
        "artifacts": copied_artifacts,
    }
    return summary, report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--sources", nargs="+", required=True)
    parser.add_argument("--segment-samples", type=int, default=20000)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--validation-limit", type=int, default=0)
    parser.add_argument("--max-segments", type=int, default=0)
    parser.add_argument("--mode", default="sft", choices=["sft", "pretrain", "repair", "antiphase"])
    parser.add_argument("--gate-mode", default="mini", choices=["mini", "quick", "full"])
    parser.add_argument("--max-steps", type=int, default=30000)
    parser.add_argument("--chunk-steps", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.0)
    parser.add_argument("--lr-small-segment", type=float, default=6.0e-5)
    parser.add_argument("--lr-medium-segment", type=float, default=6.0e-5)
    parser.add_argument("--lr-large-segment", type=float, default=6.0e-5)
    parser.add_argument("--min-lr", type=float, default=1.0e-6)
    parser.add_argument("--lr-reduce-factor", type=float, default=0.5)
    parser.add_argument("--lr-ramp-start-steps", type=int, default=5000)
    parser.add_argument("--lr-ramp-max-factor", type=float, default=5.0)
    parser.add_argument("--lr-ramp-max-lr", type=float, default=3.0e-4)
    parser.add_argument("--disable-lr-ramp", action="store_true")
    parser.add_argument("--chunk-eval-samples", type=int, default=8)
    parser.add_argument("--success-patience", type=int, default=2)
    parser.add_argument("--plateau-patience", type=int, default=0)
    parser.add_argument("--regression-patience", type=int, default=2)
    parser.add_argument("--target-eval-loss", type=float, default=1.1)
    parser.add_argument("--accept-target-eval-loss", type=float, default=1.1)
    parser.add_argument("--final-eval-loss-gate", type=float, default=1.1)
    parser.add_argument("--segment-eval-loss-start", type=float, default=1.1)
    parser.add_argument("--segment-eval-loss-floor", type=float, default=0.75)
    parser.add_argument("--segment-gate-mode", choices=["linear", "average_budget", "flat_final"], default="linear")
    parser.add_argument("--lr-ramp-target-eval-loss", type=float, default=0.9)
    parser.add_argument("--target-gate-score", type=float, default=1.0)
    parser.add_argument("--min-eval-delta", type=float, default=0.004)
    parser.add_argument("--max-eval-regression", type=float, default=0.12)
    parser.add_argument("--no-anchor-replay", action="store_true")
    parser.add_argument("--segment-rescue-rounds", type=int, default=1)
    parser.add_argument("--segment-rescue-steps", type=int, default=2500)
    parser.add_argument("--segment-rescue-chunk-steps", type=int, default=500)
    parser.add_argument("--segment-rescue-lr", type=float, default=0.0)
    parser.add_argument("--segment-rescue-min-lr", type=float, default=5.0e-4)
    parser.add_argument("--segment-rescue-max-lr", type=float, default=5.0e-4)
    parser.add_argument("--disable-segment-rescue", action="store_true")
    parser.add_argument("--rescue-rounds", type=int, default=1)
    parser.add_argument("--rescue-steps", type=int, default=2500)
    parser.add_argument("--rescue-chunk-steps", type=int, default=500)
    parser.add_argument("--rescue-lr", type=float, default=0.0)
    parser.add_argument("--rescue-min-lr", type=float, default=5.0e-4)
    parser.add_argument("--rescue-max-lr", type=float, default=5.0e-4)
    parser.add_argument("--rescue-repair-steps", type=int, default=5000)
    parser.add_argument("--rescue-repair-lr", type=float, default=0.0)
    parser.add_argument("--rescue-repair-min-lr", type=float, default=6.0e-5)
    parser.add_argument("--rescue-repair-max-lr", type=float, default=6.0e-5)
    parser.add_argument("--full-gate-anchor-repair-limit", type=int, default=128)
    parser.add_argument("--full-gate-anchor-repair-min-steps", type=int, default=1500)
    parser.add_argument("--disable-full-gate-binding-stabilization", action="store_true")
    parser.add_argument("--disable-full-gate-anchor-repair", action="store_true")
    parser.add_argument("--disable-final-rescue", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-final-rollback", action="store_true")
    args = parser.parse_args()

    from k3q_native.checkpoint_gate import archive_active_checkpoint, archive_training_state, restore_training_state
    from k3q_native.config import K3QNativeConfig
    from k3q_native.training import prepare_files
    from run_adaptive_training_controller import checkpoint_meta, run_full_gate, write_accept_failure_repair_pack

    started = time.perf_counter()
    cfg = K3QNativeConfig.from_file(Path(args.config))
    cfg.root_dir = str(ROOT)
    sources = [Path(p) for p in args.sources]
    write_status(state="segmenting", message="Trainingsdaten werden in Segmente aufgeteilt", sources=[str(p) for p in sources])
    manifest = build_segments(
        cfg,
        sources,
        segment_samples=args.segment_samples,
        train_limit=args.train_limit,
        validation_limit=args.validation_limit,
    )
    segments = list(manifest.get("segments") or [])
    if args.max_segments > 0:
        segments = segments[: args.max_segments]
        manifest["segments"] = segments
    run_dir = Path(manifest["pack_dir"]) / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    chunk_count = max(1, math.ceil(max(1, args.max_steps) / max(1, args.chunk_steps)))
    success_patience = max(1, int(args.success_patience))
    plateau_patience = int(args.plateau_patience or (chunk_count + 1))

    stage: dict[str, Any] = {
        "created_at": now(),
        "status": "dry_run" if args.dry_run else "running",
        "params": vars(args),
        "manifest": manifest,
        "segments": [],
        "segment_rescue_rounds": [],
        "final_gate_attempts": [],
        "rescue_rounds": [],
        "accept_repair_pack": None,
        "accepted": False,
        "initial_snapshot": None,
        "last_success_snapshot": None,
        "candidate_snapshot": None,
        "rescue_candidate_snapshot": None,
        "accepted_snapshot": None,
        "restore": None,
    }
    write_report(stage)
    if args.dry_run:
        write_status(state="dry_run", message="Segmentierung erstellt, Training nicht gestartet", report=str(REPORT_MD))
        print(json.dumps({"segments": len(segments), "report": str(REPORT_MD)}, ensure_ascii=False))
        return

    write_status(state="snapshot", message="Ausgangszustand wird vor segmentiertem Lauf archiviert")
    initial_snapshot = archive_training_state(cfg, "before_segmented_adaptive_training")
    stage["initial_snapshot"] = initial_snapshot.as_dict()
    last_success_snapshot = initial_snapshot
    stage["last_success_snapshot"] = last_success_snapshot.as_dict()
    write_report(stage)

    failed = False
    for segment in segments:
        segment_gate = segment_eval_loss_gate(args, int(segment["index"]), len(segments))
        segment_lr = recommend_segment_lr(args, int(segment.get("samples") or 0))
        row = run_controller_for_segment(
            args,
            segment,
            success_patience=success_patience,
            plateau_patience=plateau_patience,
            target_eval_loss=segment_gate,
            learning_rate=segment_lr,
            run_dir=run_dir,
        )
        stage["segments"].append(row)
        if row["returncode"] != 0:
            failed = True
            stage["status"] = "controller_failed"
            write_status(state="controller_failed", message="Segment-Controller endete mit Fehler", segment=row["index"], returncode=row["returncode"])
            write_report(stage)
            break
        if (
            not row.get("accepted")
            and not bool(args.disable_segment_rescue)
            and int(args.segment_rescue_rounds) > 0
            and int(args.segment_rescue_steps) > 0
        ):
            row["rescue_rounds"] = []
            rescue_total_steps = max(1, int(args.segment_rescue_steps))
            rescue_chunk_steps = max(1, int(args.segment_rescue_chunk_steps))
            rescue_chunks_per_round = max(1, math.ceil(rescue_total_steps / rescue_chunk_steps))
            rescue_attempts = max(1, int(args.segment_rescue_rounds)) * rescue_chunks_per_round
            for rescue_index in range(1, rescue_attempts + 1):
                rescue_lr, loss_gap, lr_factor = recommend_segment_rescue_lr(
                    args,
                    int(segment.get("samples") or 0),
                    row.get("final_eval_loss"),
                    segment_gate,
                )
                round_index = ((rescue_index - 1) // rescue_chunks_per_round) + 1
                offset_in_round = ((rescue_index - 1) % rescue_chunks_per_round) * rescue_chunk_steps
                rescue_steps = min(rescue_chunk_steps, max(1, rescue_total_steps - offset_in_round))
                rescue_row = run_controller_stage(
                    args,
                    label=f"segment_{int(segment['index']):03d}_rescue_{rescue_index:02d}",
                    sources=[str(p) for p in segment["sources"]],
                    mode=args.mode,
                    max_steps=rescue_steps,
                    chunk_steps=rescue_chunk_steps,
                    success_patience=1,
                    plateau_patience=2,
                    target_eval_loss=segment_gate,
                    lr_ramp_target_eval_loss=float(args.lr_ramp_target_eval_loss),
                    learning_rate=rescue_lr,
                    run_dir=run_dir,
                    sample_count=int(segment.get("samples") or 0),
                    status_state="segment_rescue_training",
                    status_message="Segment-Gate nicht bestanden; 500er-Rettungsblock laeuft",
                    status_extra={
                        "segment": segment["index"],
                        "rescue_round": round_index,
                        "rescue_attempt": rescue_index,
                        "rescue_attempts": rescue_attempts,
                        "loss_gap": loss_gap,
                        "lr_factor": lr_factor,
                    },
                )
                rescue_row.update(
                    {
                        "index": segment["index"],
                        "rescue_kind": "segment_loss_bridge",
                        "rescue_round": round_index,
                        "rescue_attempt": rescue_index,
                        "loss_gap": loss_gap,
                        "lr_factor": lr_factor,
                    }
                )
                row["rescue_rounds"].append(rescue_row)
                stage["segment_rescue_rounds"].append(rescue_row)
                row["final_eval_loss"] = rescue_row.get("final_eval_loss")
                row["accepted"] = bool(rescue_row.get("accepted"))
                row["final_action"] = (
                    "accepted_after_segment_rescue"
                    if row["accepted"]
                    else rescue_row.get("final_action")
                )
                write_report(stage)
                if rescue_row["returncode"] != 0:
                    row["returncode"] = rescue_row["returncode"]
                    row["rescue_failed"] = True
                    write_status(
                        state="segment_rescue_failed",
                        message="Segment-Rettungsrunde endete mit Fehler",
                        segment=row["index"],
                        rescue_round=round_index,
                        rescue_attempt=rescue_index,
                        returncode=rescue_row["returncode"],
                    )
                    break
                if row["accepted"]:
                    write_status(
                        state="segment_rescue_accepted",
                        message="Segment wurde nach Rettungsrunde akzeptiert",
                        segment=row["index"],
                        rescue_round=round_index,
                        rescue_attempt=rescue_index,
                        final_eval_loss=row.get("final_eval_loss"),
                    )
                    break

        if row.get("accepted"):
            write_status(
                state="segment_checkpoint",
                message="Erfolgreiches Segment wird als neuer Restore-Punkt archiviert",
                segment=row["index"],
            )
            last_success_snapshot = archive_training_state(cfg, f"after_segment_{int(row['index']):03d}_successful")
            stage["last_success_snapshot"] = last_success_snapshot.as_dict()
            row["success_snapshot"] = last_success_snapshot.as_dict()
        else:
            failed = True
            stage["status"] = "segment_not_accepted"
            write_status(
                state="segment_not_accepted",
                message="Segment-Gate nicht bestanden; Lauf stoppt beim letzten erfolgreichen Segmentstand",
                segment=row["index"],
                final_eval_loss=row.get("final_eval_loss"),
            )
            write_report(stage)
            break
        write_report(stage)

    write_status(state="candidate_snapshot", message="Segmentierter Kandidat wird archiviert")
    candidate_snapshot = archive_active_checkpoint(cfg, "candidate_segmented_adaptive_training")
    stage["candidate_snapshot"] = candidate_snapshot.as_dict()
    write_report(stage)

    final_report = None
    final_passed = False
    if not failed:
        gate_summary, final_report = evaluate_final_gate(
            cfg,
            args,
            label="final_initial",
            run_dir=run_dir,
            run_full_gate=run_full_gate,
            checkpoint_meta=checkpoint_meta,
        )
        stage["final_gate"] = gate_summary
        stage["final_gate_attempts"].append(gate_summary)
        final_passed = bool(gate_summary.get("passed"))
        write_report(stage)

        rescue_enabled = not bool(args.disable_final_rescue)
        rescue_sources = collect_rescue_sources(manifest)
        rescue_samples = manifest_train_samples(manifest)
        if (
            rescue_enabled
            and not final_passed
            and not bool((stage.get("final_gate") or {}).get("loss_passed"))
            and int(args.rescue_rounds) > 0
            and int(args.rescue_steps) > 0
            and rescue_sources
        ):
            rescue_total_steps = max(1, int(args.rescue_steps))
            rescue_chunk_steps = max(1, int(args.rescue_chunk_steps))
            rescue_chunks_per_round = max(1, math.ceil(rescue_total_steps / rescue_chunk_steps))
            rescue_attempts = max(1, int(args.rescue_rounds)) * rescue_chunks_per_round
            for rescue_index in range(1, rescue_attempts + 1):
                current_gate = stage.get("final_gate") or {}
                rescue_lr, loss_gap, lr_factor = recommend_rescue_lr(
                    args,
                    rescue_samples,
                    current_gate.get("eval_loss"),
                    current_gate.get("eval_loss_gate", args.final_eval_loss_gate),
                )
                round_index = ((rescue_index - 1) // rescue_chunks_per_round) + 1
                offset_in_round = ((rescue_index - 1) % rescue_chunks_per_round) * rescue_chunk_steps
                rescue_steps = min(rescue_chunk_steps, max(1, rescue_total_steps - offset_in_round))
                rescue_row = run_controller_stage(
                    args,
                    label=f"rescue_{rescue_index:02d}_loss_bridge",
                    sources=rescue_sources,
                    mode=args.mode,
                    max_steps=rescue_steps,
                    chunk_steps=rescue_chunk_steps,
                    success_patience=1,
                    plateau_patience=2,
                    target_eval_loss=float(args.final_eval_loss_gate),
                    lr_ramp_target_eval_loss=float(args.lr_ramp_target_eval_loss),
                    learning_rate=rescue_lr,
                    run_dir=run_dir,
                    sample_count=rescue_samples,
                    status_state="final_rescue_training",
                    status_message="Final-Gate nicht bestanden; 500er-Loss-Rettungsblock laeuft",
                    status_extra={
                        "rescue_round": round_index,
                        "rescue_attempt": rescue_index,
                        "rescue_attempts": rescue_attempts,
                        "loss_gap": loss_gap,
                        "lr_factor": lr_factor,
                    },
                )
                rescue_row.update(
                    {
                        "rescue_kind": "loss_bridge",
                        "rescue_round": round_index,
                        "rescue_attempt": rescue_index,
                        "loss_gap": loss_gap,
                        "lr_factor": lr_factor,
                    }
                )
                stage["rescue_rounds"].append(rescue_row)
                write_report(stage)
                if rescue_row["returncode"] != 0:
                    stage["status"] = "rescue_failed"
                    write_status(
                        state="rescue_failed",
                        message="Loss-Rettungsrunde endete mit Fehler",
                        rescue_round=round_index,
                        rescue_attempt=rescue_index,
                        returncode=rescue_row["returncode"],
                    )
                    break

                gate_summary, final_report = evaluate_final_gate(
                    cfg,
                    args,
                    label=f"final_after_rescue_{rescue_index:02d}",
                    run_dir=run_dir,
                    run_full_gate=run_full_gate,
                    checkpoint_meta=checkpoint_meta,
                )
                stage["final_gate"] = gate_summary
                stage["final_gate_attempts"].append(gate_summary)
                final_passed = bool(gate_summary.get("passed"))
                write_report(stage)
                if final_passed or bool(gate_summary.get("loss_passed")):
                    break

        if (
            rescue_enabled
            and not final_passed
            and final_report is not None
            and bool((stage.get("final_gate") or {}).get("loss_passed"))
            and not bool(args.disable_full_gate_binding_stabilization)
        ):
            anchor_repair_enabled = not bool(args.disable_full_gate_anchor_repair)
            write_status(
                state="binding_stabilization",
                message="Full-Gate-Bindings werden vor Repair-Training stabilisiert",
            )
            repair_pack = write_accept_failure_repair_pack(
                final_report,
                cfg,
                include_anchor_rows=anchor_repair_enabled,
                anchor_limit=max(0, int(args.full_gate_anchor_repair_limit)),
            )
            stage["accept_repair_pack"] = repair_pack
            binding_sources = repair_pack_sources(repair_pack)
            binding_stage: dict[str, Any] = {
                "rows": int(repair_pack.get("rows") or 0),
                "anchor_rows": int(repair_pack.get("anchor_rows") or 0),
                "sources": [str(path) for path in binding_sources],
                "prepared": False,
            }
            if binding_sources:
                prep = prepare_files(binding_sources, cfg)
                binding_stage["prepared"] = True
                binding_stage["prepare_message"] = prep.message
                gate_summary, final_report = evaluate_final_gate(
                    cfg,
                    args,
                    label="final_after_binding_stabilization",
                    run_dir=run_dir,
                    run_full_gate=run_full_gate,
                    checkpoint_meta=checkpoint_meta,
                )
                stage["final_gate"] = gate_summary
                stage["final_gate_attempts"].append(gate_summary)
                final_passed = bool(gate_summary.get("passed"))
                binding_stage["score"] = gate_summary.get("score")
                binding_stage["passed"] = final_passed
            stage["binding_stabilization"] = binding_stage
            write_report(stage)

        if (
            rescue_enabled
            and not final_passed
            and final_report is not None
            and int(args.rescue_repair_steps) > 0
        ):
            anchor_repair_enabled = not bool(args.disable_full_gate_anchor_repair)
            repair_step_budget = max(1, int(args.rescue_repair_steps))
            current_loss_gap = finite_float((stage.get("final_gate") or {}).get("loss_gap"), 0.0)
            if anchor_repair_enabled and current_loss_gap <= 0.0:
                repair_step_budget = max(repair_step_budget, int(args.full_gate_anchor_repair_min_steps))
            repair_check_steps = min(max(1, int(args.rescue_chunk_steps)), repair_step_budget)
            repair_attempts = max(1, math.ceil(repair_step_budget / repair_check_steps))
            repair_steps_done = 0
            repair_start_index = len(stage.get("final_gate_attempts") or [])
            for repair_index in range(1, repair_attempts + 1):
                if final_report is None or final_passed:
                    break
                write_status(
                    state="repair_pack",
                    message="Accept-Repair-Pack aus aktuellem Final-Gate-Fehlerbild wird erstellt",
                    repair_attempt=repair_index,
                    repair_attempts=repair_attempts,
                )
                repair_pack = write_accept_failure_repair_pack(
                    final_report,
                    cfg,
                    include_anchor_rows=anchor_repair_enabled,
                    anchor_limit=max(0, int(args.full_gate_anchor_repair_limit)),
                )
                stage["accept_repair_pack"] = repair_pack
                write_report(stage)
                repair_rows = int(repair_pack.get("rows") or 0)
                repair_sources = [
                    str(Path(p))
                    for p in [repair_pack.get("train_path"), repair_pack.get("validation_path")]
                    if p and Path(str(p)).exists()
                ]
                if repair_rows <= 0 or not repair_sources:
                    write_status(
                        state="repair_pack_empty",
                        message="Final-Gate fiel, aber es gibt keine reparierbaren Erwartungsbeispiele",
                        repair_attempt=repair_index,
                    )
                    break
                current_gate = stage.get("final_gate") or {}
                repair_lr, loss_gap, lr_factor = recommend_repair_lr(
                    args,
                    repair_rows,
                    current_gate.get("eval_loss"),
                    current_gate.get("eval_loss_gate", args.final_eval_loss_gate),
                )
                remaining_steps = max(1, repair_step_budget - repair_steps_done)
                repair_steps = min(repair_check_steps, remaining_steps)
                repair_steps_done += repair_steps
                repair_row = run_controller_stage(
                    args,
                    label=f"rescue_gate_repair_{repair_index:02d}",
                    sources=repair_sources,
                    mode="repair",
                    max_steps=repair_steps,
                    chunk_steps=repair_steps,
                    success_patience=1,
                    plateau_patience=2,
                    target_eval_loss=float(args.final_eval_loss_gate),
                    lr_ramp_target_eval_loss=float(args.lr_ramp_target_eval_loss),
                    learning_rate=repair_lr,
                    run_dir=run_dir,
                    sample_count=repair_rows,
                    status_state="final_rescue_repair",
                    status_message="Gezielter 500er-Repairblock aus Gate-Fehlern laeuft",
                    status_extra={
                        "repair_rows": repair_rows,
                        "anchor_rows": int(repair_pack.get("anchor_rows") or 0),
                        "repair_attempt": repair_index,
                        "repair_attempts": repair_attempts,
                        "loss_gap": loss_gap,
                        "lr_factor": lr_factor,
                    },
                )
                repair_row.update(
                    {
                        "rescue_kind": "gate_repair",
                        "repair_rows": repair_rows,
                        "repair_attempt": repair_index,
                        "repair_steps_done": repair_steps_done,
                        "loss_gap": loss_gap,
                        "lr_factor": lr_factor,
                    }
                )
                stage["rescue_rounds"].append(repair_row)
                write_report(stage)
                if repair_row["returncode"] != 0:
                    stage["status"] = "rescue_failed"
                    write_status(
                        state="rescue_failed",
                        message="Repair-Rettungsrunde endete mit Fehler",
                        repair_attempt=repair_index,
                        returncode=repair_row["returncode"],
                    )
                    break
                gate_summary, final_report = evaluate_final_gate(
                    cfg,
                    args,
                    label=f"final_after_gate_repair_{repair_index:02d}",
                    run_dir=run_dir,
                    run_full_gate=run_full_gate,
                    checkpoint_meta=checkpoint_meta,
                )
                stage["final_gate"] = gate_summary
                stage["final_gate_attempts"].append(gate_summary)
                final_passed = bool(gate_summary.get("passed"))
                write_report(stage)
                if should_stop_gate_repair_for_score_drift(
                    list(stage.get("final_gate_attempts") or []),
                    repair_start_index=repair_start_index,
                ):
                    stage["repair_stop_reason"] = "Full-Gate-Score verbesserte sich durch Repair-Training nicht."
                    write_status(
                        state="repair_score_drift_stop",
                        message="Repair-Training gestoppt, weil der Full-Gate-Score nicht besser wird",
                        repair_attempt=repair_index,
                        score=gate_summary.get("score"),
                    )
                    break
                if final_passed or repair_steps_done >= repair_step_budget:
                    break

        if final_passed:
            accepted = archive_active_checkpoint(cfg, "accepted_segmented_adaptive_training")
            stage["accepted"] = True
            stage["accepted_snapshot"] = accepted.as_dict()
            stage["status"] = "accepted"
            write_status(state="accepted", message="Segmentierter Lauf wurde akzeptiert", report=str(REPORT_MD))
        else:
            stage["status"] = "check"
            if stage.get("rescue_rounds"):
                write_status(state="rescue_candidate_snapshot", message="Rettungskandidat wird vor Rollback archiviert")
                rescue_candidate = archive_training_state(cfg, "candidate_segmented_adaptive_training_after_rescue")
                stage["rescue_candidate_snapshot"] = rescue_candidate.as_dict()
            if not args.no_final_rollback:
                write_status(state="rollback", message="Final-Gate nicht bestanden; letzter erfolgreicher Segmentstand wird wiederhergestellt")
                stage["restore"] = restore_training_state(cfg, last_success_snapshot)
            write_status(state="check", message="Segmentierter Lauf braucht Pruefung", report=str(REPORT_MD), accepted=False)
    elif not args.no_final_rollback:
        write_status(state="rollback", message="Segmentierter Lauf fehlgeschlagen; letzter erfolgreicher Segmentstand wird wiederhergestellt")
        stage["restore"] = restore_training_state(cfg, last_success_snapshot)

    stage["elapsed_sec"] = time.perf_counter() - started
    write_report(stage)
    print(json.dumps({"accepted": stage.get("accepted"), "status": stage.get("status"), "report": str(REPORT_MD)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
