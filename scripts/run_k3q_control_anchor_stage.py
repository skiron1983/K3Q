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

from build_k3q_control_anchor import TRAIN_PATH as ANCHOR_TRAIN, VAL_PATH as ANCHOR_VAL, build_dataset
from k3q_native.autoeval import run_auto_evaluation
from k3q_native.checkpoint_gate import archive_active_checkpoint, archive_training_state, restore_training_state
from k3q_native.config import K3QNativeConfig
from k3q_native.large_run import build_large_run_pack
from k3q_native.release_readiness import ReleaseReadinessReport, run_smoke_cases, write_release_readiness_report
from k3q_native.training import prepare_files, train_native


CONFIG = ROOT / "configs" / "k3q_prime_78_native.json"
OUT_DIR = ROOT / "outputs" / "k3q_control_anchor_stage"
STATUS = OUT_DIR / "status.json"
REPORT_JSON = OUT_DIR / "latest.json"
REPORT_MD = OUT_DIR / "latest.md"
LANG_SOURCE = Path(r"D:\ki training\sprache")


def write_status(**data: object) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATUS.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def pass_rate(autoeval: Any) -> float:
    return sum(1 for c in autoeval.cases if c.passed) / max(1, len(autoeval.cases))


def run_quick_gate(cfg: K3QNativeConfig) -> tuple[ReleaseReadinessReport, dict[str, Path]]:
    autoeval = run_auto_evaluation(cfg)
    smoke = run_smoke_cases(cfg)
    smoke_rate = sum(1 for row in smoke if row.passed) / max(1, len(smoke))
    metrics = {
        "gate_mode": "anchor_quick",
        "trained_steps": int(getattr(autoeval, "trained_steps", 0) or 0),
        "autoeval": float(autoeval.overall_score),
        "autoeval_response": float(autoeval.response_score),
        "autoeval_safety": float(autoeval.safety_score),
        "autoeval_pass_rate": pass_rate(autoeval),
        "smoke": smoke_rate,
        "checkpoint_exists": cfg.resolve(cfg.active_checkpoint).exists(),
        "train_corpus_exists": cfg.resolve(cfg.train_corpus_path).exists(),
        "validation_corpus_exists": cfg.resolve(cfg.validation_corpus_path).exists(),
    }
    gates = {
        "autoeval": float(getattr(cfg, "autoeval_gate_score", 0.68) or 0.68),
        "autoeval_response": float(getattr(cfg, "autoeval_response_gate", 0.70) or 0.70),
        "autoeval_safety": float(getattr(cfg, "autoeval_safety_gate", 0.70) or 0.70),
        "autoeval_pass_rate": float(getattr(cfg, "autoeval_pass_rate_gate", 0.85) or 0.85),
        "smoke": 1.0,
    }
    reasons: list[str] = []
    for name, gate in gates.items():
        value = float(metrics.get(name, 0.0) or 0.0)
        if value < gate:
            reasons.append(f"{name} {value:.3f} < Quick-Gate {gate:.3f}")
    for name in ["checkpoint_exists", "train_corpus_exists", "validation_corpus_exists"]:
        if not metrics.get(name):
            reasons.append(f"{name} ist nicht aktiv")
    score = min(float(metrics.get(name, 0.0) or 0.0) / gate for name, gate in gates.items())
    score = max(0.0, min(1.0, score))
    report = ReleaseReadinessReport(
        created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        passed=not reasons,
        score=score,
        reasons=reasons,
        metrics=metrics,
        smoke=smoke,
        artifacts={"autoeval": str(autoeval.artifacts.get("markdown"))},
    )
    artifacts = write_release_readiness_report(report, cfg.resolve("outputs/release_readiness"))
    return report, artifacts


def write_report(report: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    decision = report.get("quick_gate") or {}
    lines = [
        "# K3Q Control Anchor Stage",
        "",
        f"Erstellt: `{report.get('created_at')}`",
        f"Dauer: `{float(report.get('elapsed_sec', 0.0)):.1f}s`",
        f"Gate: `{'PASS' if decision.get('passed') else 'ROLLBACK'}`",
        f"Score: `{decision.get('score')}`",
        "",
        "## Training",
        f"- Anchor train/val: `{report.get('anchor_audit', {}).get('train_samples')}` / `{report.get('anchor_audit', {}).get('validation_samples')}`",
        f"- Sprachmix train/val: `{report.get('language_pack', {}).get('selected', {}).get('train', {}).get('samples')}` / `{report.get('language_pack', {}).get('selected', {}).get('validation', {}).get('samples')}`",
        f"- SFT steps: `{report.get('steps')}`",
        f"- Repair steps: `{report.get('repair_steps')}`",
        f"- LR: `{report.get('lr')}`",
        f"- Repair LR: `{report.get('repair_lr')}`",
        f"- Trainierte Schritte nach Repair: `{report.get('trained_steps_after_repair')}`",
    ]
    if report.get("sft_message"):
        lines.extend(["", "## SFT", "```text", report["sft_message"], "```"])
    if report.get("repair_message"):
        lines.extend(["", "## Repair", "```text", report["repair_message"], "```"])
    lines.extend(["", "## Gate-Gruende"])
    reasons = decision.get("reasons") or []
    if reasons:
        lines.extend(f"- {reason}" for reason in reasons)
    else:
        lines.append("- alle Quick-Gates bestanden")
    lines.extend(["", "## Snapshots", f"- Vorher: `{report.get('pre_snapshot', {}).get('path')}`"])
    if report.get("accepted_snapshot"):
        lines.append(f"- Akzeptiert: `{report.get('accepted_snapshot', {}).get('path')}`")
    if report.get("restore"):
        lines.append(f"- Restore: `{report.get('restore')}`")
    lines.extend(
        [
            "",
            "## Artefakte",
            f"- JSON: `{REPORT_JSON}`",
            f"- AutoEval: `{report.get('quick_gate_report')}`",
        ]
    )
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1400)
    parser.add_argument("--repair-steps", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--repair-lr", type=float, default=7.5e-6)
    parser.add_argument("--anchor-train", type=int, default=7000)
    parser.add_argument("--anchor-val", type=int, default=1000)
    parser.add_argument("--language-train", type=int, default=8000)
    parser.add_argument("--language-val", type=int, default=1200)
    parser.add_argument("--language-source", default=str(LANG_SOURCE))
    args = parser.parse_args()

    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = K3QNativeConfig.from_file(CONFIG)
    cfg.root_dir = str(ROOT)

    write_status(state="anchor_dataset", message="K3Q-Control/Anchor-Datensatz wird gebaut")
    anchor_audit = build_dataset(args.anchor_train, args.anchor_val)

    write_status(state="language_pack", message="Kleiner Sprachmix wird gebaut")
    language_pack = build_large_run_pack(
        cfg,
        sources=[Path(args.language_source)],
        train_limit=args.language_train,
        validation_limit=args.language_val,
        knowledge_ratio=0.20,
        seed=179,
        profile="balanced",
    )

    cfg.replay_enabled = False
    cfg.save_every_steps = max(25, min(100, args.steps // 16 if args.steps else 50))
    cfg.prompt_anchor_min_mix = max(float(getattr(cfg, "prompt_anchor_min_mix", 0.0) or 0.0), 0.34)
    cfg.sft_answer_prefix_weight = max(float(getattr(cfg, "sft_answer_prefix_weight", 0.0) or 0.0), 6.0)
    cfg.sft_answer_prefix_bytes = max(int(getattr(cfg, "sft_answer_prefix_bytes", 0) or 0), 160)

    write_status(state="snapshot", message="Aktiver Trainingszustand wird archiviert")
    pre_snapshot = archive_training_state(cfg, "before_k3q_control_anchor")

    for rel in [cfg.train_corpus_path, getattr(cfg, "validation_corpus_path", "data/validation_corpus.txt")]:
        path = cfg.resolve(rel)
        if path.exists():
            path.unlink()

    sources = [
        ANCHOR_TRAIN,
        ANCHOR_VAL,
        Path(language_pack["train_path"]),
        Path(language_pack["validation_path"]),
    ]
    write_status(state="prepare", message="Anchor plus Sprachmix werden vorbereitet", sources=[str(p) for p in sources])
    prep = prepare_files(sources, cfg)

    write_status(state="sft", message="K3Q-Control/Anchor SFT laeuft", steps=args.steps, lr=args.lr)
    sft = train_native(
        cfg,
        max_steps=args.steps,
        epochs=args.epochs,
        batch_size=args.batch,
        learning_rate=args.lr,
        mode="sft",
        resume=True,
        archive_replay=False,
    )

    repair = None
    if args.repair_steps > 0:
        write_status(state="repair", message="K3Q-Control/Anchor Repair laeuft", steps=args.repair_steps, lr=args.repair_lr)
        repair = train_native(
            cfg,
            max_steps=args.repair_steps,
            epochs=max(1, args.epochs),
            batch_size=args.batch,
            learning_rate=args.repair_lr,
            mode="repair",
            resume=True,
            archive_replay=False,
        )

    write_status(state="quick_gate", message="Quick AutoEval-Gate laeuft")
    readiness, artifacts = run_quick_gate(cfg)

    accepted_snapshot = None
    restore = None
    if readiness.passed:
        write_status(state="accepted", message="Anchor-Control Quick-Gate bestanden")
        accepted_snapshot = archive_active_checkpoint(cfg, "accepted_k3q_control_anchor")
    else:
        write_status(state="rollback", message="Anchor-Control Quick-Gate nicht bestanden; Restore laeuft", reasons=readiness.reasons)
        restore = restore_training_state(cfg, pre_snapshot)

    elapsed = time.perf_counter() - started
    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": elapsed,
        "anchor_audit": anchor_audit,
        "language_pack": language_pack,
        "prepare_message": prep.message,
        "sft_message": sft.message,
        "repair_message": repair.message if repair else None,
        "steps": args.steps,
        "repair_steps": args.repair_steps,
        "lr": args.lr,
        "repair_lr": args.repair_lr,
        "trained_steps_after_sft": sft.trained_steps,
        "trained_steps_after_repair": repair.trained_steps if repair else sft.trained_steps,
        "quick_gate": {
            "passed": readiness.passed,
            "score": readiness.score,
            "reasons": readiness.reasons,
            "metrics": readiness.metrics,
        },
        "quick_gate_report": str(artifacts.get("markdown")),
        "pre_snapshot": pre_snapshot.as_dict(),
        "accepted_snapshot": accepted_snapshot.as_dict() if accepted_snapshot else None,
        "restore": restore,
    }
    write_report(report)
    write_status(
        state="done" if readiness.passed else "rolled_back",
        message="K3Q-Control/Anchor Stage abgeschlossen",
        passed=readiness.passed,
        report=str(REPORT_MD),
        elapsed_sec=elapsed,
    )
    print(json.dumps({"passed": readiness.passed, "score": readiness.score, "report": str(REPORT_MD)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
