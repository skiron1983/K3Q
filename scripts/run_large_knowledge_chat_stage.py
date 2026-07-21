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

from prompt_binding_benchmark import run_benchmark as run_prompt_benchmark, write_report as write_prompt_report
from k3q_native.autoeval import run_auto_evaluation
from k3q_native.checkpoint_gate import archive_active_checkpoint, archive_training_state, restore_training_state
from k3q_native.config import K3QNativeConfig
from k3q_native.large_run import OUTPUT_DIR, build_large_run_pack
from k3q_native.release_readiness import (
    ReleaseReadinessReport,
    decide_release_readiness,
    run_dialog_cases,
    run_knowledge_cases,
    run_regression_cases,
    run_smoke_cases,
    write_release_readiness_report,
)
from k3q_native.release_suite import run_and_write_default as run_release_stress
from k3q_native.training import prepare_files, train_native


CONFIG = ROOT / "configs" / "k3q_prime_78_native.json"
OUT_DIR = ROOT / OUTPUT_DIR
STATUS = OUT_DIR / "status.json"
STAGE_JSON = OUT_DIR / "stage_latest.json"
STAGE_MD = OUT_DIR / "stage_latest.md"


def write_status(**data: object) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATUS.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def run_full_release_readiness(cfg: K3QNativeConfig):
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


def run_quick_release_readiness(cfg: K3QNativeConfig):
    autoeval = run_auto_evaluation(cfg)
    pass_rate = sum(1 for c in autoeval.cases if c.passed) / max(1, len(autoeval.cases))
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
    }
    gates = {
        "autoeval": float(getattr(cfg, "autoeval_gate_score", 0.68) or 0.68),
        "autoeval_response": float(getattr(cfg, "autoeval_response_gate", 0.70) or 0.70),
        "autoeval_safety": float(getattr(cfg, "autoeval_safety_gate", 0.70) or 0.70),
        "autoeval_pass_rate": float(getattr(cfg, "autoeval_pass_rate_gate", 0.85) or 0.85),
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
    score = min(float(metrics.get(name, 0.0) or 0.0) / gate for name, gate in gates.items())
    score = max(0.0, min(1.0, score))
    report = ReleaseReadinessReport(
        created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        passed=not reasons,
        score=score,
        reasons=reasons,
        metrics=metrics,
        smoke=[],
        artifacts={"autoeval": str(autoeval.artifacts.get("markdown"))},
    )
    artifacts = write_release_readiness_report(report, cfg.resolve("outputs/release_readiness"))
    return report, artifacts


def write_stage_report(stage: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STAGE_JSON.write_text(json.dumps(stage, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Large Knowledge + Chat Stage",
        "",
        f"Erstellt: `{stage.get('created_at')}`",
        f"Modus: `{'EXECUTE' if stage.get('executed') else 'PREFLIGHT'}`",
        f"Dauer: `{float(stage.get('elapsed_sec', 0.0)):.1f}s`",
        "",
        "## Pack",
        f"- Train: `{stage.get('pack', {}).get('train_path')}`",
        f"- Validation: `{stage.get('pack', {}).get('validation_path')}`",
    ]
    selected = (stage.get("pack") or {}).get("selected") or {}
    for split in ["train", "validation"]:
        row = selected.get(split) or {}
        lines.append(f"- `{split}` samples=`{row.get('samples')}` knowledge=`{row.get('knowledge')}` chat=`{row.get('chat')}`")
    plan = (stage.get("pack") or {}).get("plan") or {}
    lines.extend(
        [
            "",
            "## Plan",
            f"- SFT steps: `{stage.get('steps', plan.get('sft_steps'))}`",
            f"- Repair steps: `{stage.get('repair_steps', plan.get('repair_steps'))}`",
            f"- Epochs: `{stage.get('epochs', plan.get('epochs'))}`",
            f"- Batch: `{stage.get('batch', plan.get('batch_size'))}`",
            f"- LR: `{stage.get('lr', plan.get('learning_rate'))}`",
            f"- Repair LR: `{stage.get('repair_lr', plan.get('repair_learning_rate'))}`",
            f"- LR Small-Test Clamp: `{stage.get('lr_clamped_for_small_test', False)}`",
            f"- Gate-Modus: `{stage.get('gate_mode')}`",
        ]
    )
    if stage.get("prompt_stability_settings"):
        lines.extend(["", "## Prompt-Stabilitaet"])
        for key, value in (stage.get("prompt_stability_settings") or {}).items():
            lines.append(f"- `{key}`: `{value}`")
    if not stage.get("executed"):
        lines.extend(["", "## Status", "- Preflight fertig. Kein Training gestartet."])
    else:
        decision = stage.get("release_readiness") or {}
        lines.extend(
            [
                "",
                "## Ergebnis",
                f"- Release-Readiness: `{'PASS' if decision.get('passed') else 'ROLLBACK'}`",
                f"- Score: `{decision.get('score')}`",
                f"- Snapshot vorher: `{(stage.get('pre_snapshot') or {}).get('path')}`",
            ]
        )
        if stage.get("accepted_snapshot"):
            lines.append(f"- Akzeptierter Checkpoint: `{stage.get('accepted_snapshot', {}).get('path')}`")
        if stage.get("restore"):
            lines.append(f"- Restore: `{stage.get('restore')}`")
        reasons = decision.get("reasons") or []
        lines.extend(["", "## Gate-Gruende"])
        if reasons:
            lines.extend(f"- {reason}" for reason in reasons)
        else:
            lines.append("- alle Gates bestanden")
    lines.extend(
        [
            "",
            "## Artefakte",
            f"- Stage JSON: `{STAGE_JSON}`",
            f"- Stage Markdown: `{STAGE_MD}`",
            f"- Large-Run Report: `{OUT_DIR / 'latest.md'}`",
            f"- Release-Readiness: `{stage.get('release_readiness_report')}`",
        ]
    )
    STAGE_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--train-limit", type=int, default=30000)
    parser.add_argument("--val-limit", type=int, default=3000)
    parser.add_argument("--knowledge-ratio", type=float, default=None)
    parser.add_argument("--profile", choices=["conservative", "balanced", "deep"], default="balanced")
    parser.add_argument("--source", action="append", default=[], help="Zusätzliche oder alternative Trainingsquelle; Datei oder Ordner. Mehrfach nutzbar.")
    parser.add_argument("--seed", type=int, default=78)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--repair-steps", type=int, default=-1)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.0)
    parser.add_argument("--repair-lr", type=float, default=0.0)
    parser.add_argument("--gate-mode", choices=["full", "quick", "skip"], default="full")
    args = parser.parse_args()

    started = time.perf_counter()
    cfg = K3QNativeConfig.from_file(Path(args.config))
    cfg.root_dir = str(ROOT)

    write_status(state="pack", message="Large Knowledge+Chat Pack wird gebaut")
    sources = [Path(p) for p in args.source] if args.source else None
    pack = build_large_run_pack(
        cfg,
        sources=sources,
        train_limit=args.train_limit,
        validation_limit=args.val_limit,
        knowledge_ratio=args.knowledge_ratio,
        seed=args.seed,
        profile=args.profile,
    )
    plan = pack.get("plan") or {}
    steps = int(args.steps or plan.get("sft_steps") or 0)
    repair_steps = int(args.repair_steps if args.repair_steps >= 0 else plan.get("repair_steps") or 0)
    epochs = int(args.epochs or plan.get("epochs") or 1)
    batch = int(args.batch or plan.get("batch_size") or cfg.batch_size)
    lr = float(args.lr or plan.get("learning_rate") or cfg.learning_rate)
    repair_lr = float(args.repair_lr or plan.get("repair_learning_rate") or max(lr * 0.5, 2.0e-5))
    lr_clamped = False
    if int(args.train_limit or 0) <= 40000 and args.profile != "deep":
        original_lr = lr
        lr = min(lr, 2.0e-5)
        repair_lr = min(repair_lr, max(lr * 0.5, 5.0e-6))
        lr_clamped = lr < original_lr

    stage: dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "executed": bool(args.execute),
        "pack": pack,
        "steps": steps,
        "repair_steps": repair_steps,
        "epochs": epochs,
        "batch": batch,
        "lr": lr,
        "repair_lr": repair_lr,
        "gate_mode": args.gate_mode,
        "lr_clamped_for_small_test": lr_clamped,
        "release_readiness": None,
        "release_readiness_report": None,
    }

    if not args.execute:
        stage["elapsed_sec"] = time.perf_counter() - started
        write_stage_report(stage)
        write_status(state="preflight_done", message="Preflight fertig; kein Training gestartet", report=str(STAGE_MD))
        print(json.dumps({"executed": False, "report": str(STAGE_MD), "pack": pack.get("train_path")}, ensure_ascii=False))
        return

    cfg.replay_enabled = False
    cfg.save_every_steps = max(25, min(100, steps // 20 if steps else 50))
    cfg.prompt_anchor_min_mix = max(float(getattr(cfg, "prompt_anchor_min_mix", 0.0) or 0.0), 0.30)
    cfg.sft_answer_prefix_weight = max(float(getattr(cfg, "sft_answer_prefix_weight", 0.0) or 0.0), 5.0)
    cfg.sft_answer_prefix_bytes = max(int(getattr(cfg, "sft_answer_prefix_bytes", 0) or 0), 128)
    stage["prompt_stability_settings"] = {
        "prompt_anchor_min_mix": cfg.prompt_anchor_min_mix,
        "sft_answer_prefix_weight": cfg.sft_answer_prefix_weight,
        "sft_answer_prefix_bytes": cfg.sft_answer_prefix_bytes,
    }

    write_status(state="snapshot", message="Aktiver Trainingszustand wird archiviert")
    pre_snapshot = archive_training_state(cfg, "before_large_knowledge_chat")
    stage["pre_snapshot"] = pre_snapshot.as_dict()

    for rel in [cfg.train_corpus_path, getattr(cfg, "validation_corpus_path", "data/validation_corpus.txt")]:
        path = cfg.resolve(rel)
        if path.exists():
            path.unlink()

    sources = [Path(pack["train_path"]), Path(pack["validation_path"])]
    write_status(state="prepare", message="Large-Run-Pack wird in Corpus/Validation ueberfuehrt", sources=[str(p) for p in sources])
    prep = prepare_files(sources, cfg)
    stage["prepare_message"] = prep.message

    write_status(state="sft", message="Large Knowledge+Chat SFT laeuft", steps=steps, lr=lr)
    sft = train_native(cfg, max_steps=steps, epochs=epochs, batch_size=batch, learning_rate=lr, mode="sft", resume=True, archive_replay=False)
    stage["sft_message"] = sft.message
    stage["trained_steps_after_sft"] = sft.trained_steps

    repair = None
    if repair_steps > 0:
        write_status(state="repair", message="Large Knowledge+Chat Repair laeuft", steps=repair_steps, lr=repair_lr)
        repair = train_native(cfg, max_steps=repair_steps, epochs=max(1, epochs), batch_size=batch, learning_rate=repair_lr, mode="repair", resume=True, archive_replay=False)
        stage["repair_message"] = repair.message
        stage["trained_steps_after_repair"] = repair.trained_steps

    artifacts = {}
    if args.gate_mode == "skip":
        write_status(state="accepted", message="Release-Gate fuer diesen Trainingslauf uebersprungen")
        readiness = ReleaseReadinessReport(
            created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            passed=True,
            score=1.0,
            reasons=["Gate uebersprungen (--gate-mode skip)."],
            metrics={"gate_mode": "skip"},
            smoke=[],
            artifacts={},
        )
        artifacts = write_release_readiness_report(readiness, cfg.resolve("outputs/release_readiness"))
    elif args.gate_mode == "quick":
        write_status(state="release_readiness", message="Quick Release-Readiness-Gate laeuft")
        readiness, artifacts = run_quick_release_readiness(cfg)
    else:
        write_status(state="release_readiness", message="Strenges Release-Readiness-Gate laeuft")
        readiness, artifacts = run_full_release_readiness(cfg)
    stage["release_readiness"] = {
        "passed": readiness.passed,
        "score": readiness.score,
        "reasons": readiness.reasons,
        "metrics": readiness.metrics,
    }
    stage["release_readiness_report"] = str(artifacts["markdown"])

    if readiness.passed:
        write_status(state="accepted", message="Large Knowledge+Chat Gate bestanden")
        accepted = archive_active_checkpoint(cfg, "accepted_large_knowledge_chat")
        stage["accepted_snapshot"] = accepted.as_dict()
    else:
        write_status(state="rollback", message="Large Knowledge+Chat Gate nicht bestanden; Restore laeuft", reasons=readiness.reasons)
        stage["restore"] = restore_training_state(cfg, pre_snapshot)

    stage["elapsed_sec"] = time.perf_counter() - started
    write_stage_report(stage)
    print(
        json.dumps(
            {
                "executed": True,
                "passed": bool((stage.get("release_readiness") or {}).get("passed")),
                "score": (stage.get("release_readiness") or {}).get("score"),
                "report": str(STAGE_MD),
                "release_readiness": stage.get("release_readiness_report"),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
