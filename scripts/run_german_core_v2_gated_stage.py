from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_german_core_v2 import build_dataset
from prompt_binding_benchmark import run_benchmark as run_prompt_benchmark, write_report as write_prompt_report
from k3q_native.autoeval import run_auto_evaluation
from k3q_native.checkpoint_gate import archive_active_checkpoint, archive_training_state, decide_gate, restore_training_state
from k3q_native.config import K3QNativeConfig
from k3q_native.release_suite import run_and_write_default as run_release_stress, write_contrast_pack
from k3q_native.training import prepare_files, train_native


CONFIG = ROOT / "configs" / "k3q_prime_78_native.json"
OUT_DIR = ROOT / "outputs" / "german_core_v2_gated"
STATUS = OUT_DIR / "status.json"
REPORT_JSON = OUT_DIR / "latest.json"
REPORT_MD = OUT_DIR / "latest.md"
CORE_TRAIN = ROOT / "examples" / "curated" / "german_core_v2_train.jsonl"
CORE_VAL = ROOT / "examples" / "curated" / "german_core_v2_val.jsonl"


def write_status(**data: object) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATUS.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def read_latest_autoeval_score(cfg: K3QNativeConfig) -> Optional[float]:
    path = cfg.resolve("outputs/autoeval/latest.json")
    if not path.exists():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return float(obj.get("overall_score", 0.0) or 0.0)
    except Exception:
        return None


def prompt_summary(report: dict[str, Any]) -> dict[str, Any]:
    return report.get("summary") or {}


def pass_rate(autoeval: Any) -> float:
    return sum(1 for c in autoeval.cases if c.passed) / max(1, len(autoeval.cases))


def write_markdown(report: dict[str, Any]) -> None:
    decision = report["gate_decision"]
    lines = [
        "# German Core v2 Gated Stage",
        "",
        f"Erstellt: `{report['created_at']}`",
        f"Dauer: `{report['elapsed_sec']:.1f}s`",
        f"Gate: `{'PASS' if decision['passed'] else 'ROLLBACK'}`",
        f"Vorheriger AutoEval: `{report.get('previous_autoeval')}`",
        f"AutoEval: `{report['metrics'].get('autoeval_score'):.3f}`",
        f"Release-Stress: `{report['metrics'].get('release_stress_score'):.3f}`",
        f"Trainierte Schritte gesamt: `{report.get('trained_steps')}`",
        "",
        "## Gate-Gründe",
    ]
    if decision["reasons"]:
        lines.extend(f"- {reason}" for reason in decision["reasons"])
    else:
        lines.append("- alle Gates erfüllt")
    lines.extend(
        [
            "",
            "## Snapshots",
            f"- Vor Training: `{report['pre_snapshot'].get('path')}`",
        ]
    )
    if report.get("accepted_snapshot"):
        lines.append(f"- Akzeptiert: `{report['accepted_snapshot'].get('path')}`")
    if report.get("restore"):
        lines.append(f"- Restore: `{report['restore']}`")
    lines.extend(
        [
            "",
            "## Dataset",
            f"- Train: `{report['dataset_audit'].get('train_path')}`",
            f"- Validation: `{report['dataset_audit'].get('validation_path')}`",
            f"- Samples: `{report['dataset_audit'].get('train_samples')}` train / `{report['dataset_audit'].get('validation_samples')}` validation",
            "",
            "## Prompt-Benchmark",
        ]
    )
    for group, row in sorted((report["metrics"].get("prompt_binding_summary") or {}).items()):
        lines.append(f"- `{group}`: chat_ok `{row.get('chat_ok')}/{row.get('cases')}`, binding `{row.get('binding_hits')}`")
    if report.get("post_restore_metrics"):
        lines.extend(["", "## Nach Rollback"])
        restored = report["post_restore_metrics"]
        lines.append(f"- AutoEval: `{restored.get('autoeval_score'):.3f}`")
        lines.append(f"- Release-Stress: `{restored.get('release_stress_score'):.3f}`")
        for group, row in sorted((restored.get("prompt_binding_summary") or {}).items()):
            lines.append(f"- `{group}`: chat_ok `{row.get('chat_ok')}/{row.get('cases')}`, binding `{row.get('binding_hits')}`")
    lines.extend(
        [
            "",
            "## Artefakte",
            f"- AutoEval: `{report['artifacts'].get('autoeval')}`",
            f"- Release-Stress: `{report['artifacts'].get('release_stress')}`",
            f"- Prompt-Benchmark: `{report['artifacts'].get('prompt_benchmark')}`",
            f"- JSON: `{REPORT_JSON}`",
        ]
    )
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--repair-steps", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3.5e-4)
    parser.add_argument("--repair-lr", type=float, default=2.5e-4)
    parser.add_argument("--train-samples", type=int, default=10000)
    parser.add_argument("--val-samples", type=int, default=1000)
    parser.add_argument("--autoeval-gate", type=float, default=0.68)
    parser.add_argument("--release-gate", type=float, default=0.95)
    parser.add_argument("--max-autoeval-drop", type=float, default=0.02)
    args = parser.parse_args()

    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_status(state="dataset", message="German Core v2 wird gebaut")
    dataset_audit = build_dataset(train_target=args.train_samples, val_target=args.val_samples)

    cfg = K3QNativeConfig.from_file(CONFIG)
    cfg.root_dir = str(ROOT)
    cfg.replay_enabled = False
    cfg.save_every_steps = 50
    cfg.sft_answer_prefix_weight = 3.0
    cfg.sft_answer_prefix_bytes = 96

    previous_autoeval = read_latest_autoeval_score(cfg)
    write_status(state="snapshot", message="Aktiver Checkpoint wird vor Training archiviert")
    pre_snapshot = archive_training_state(cfg, "before_german_core_v2")

    write_status(state="contrast", message="CrystalRelease-Kontrastdaten werden aktualisiert")
    contrast_paths = write_contrast_pack(ROOT)

    for rel in [cfg.train_corpus_path, getattr(cfg, "validation_corpus_path", "data/validation_corpus.txt")]:
        path = cfg.resolve(rel)
        if path.exists():
            path.unlink()

    sources = [CORE_TRAIN, CORE_VAL, contrast_paths["train"], contrast_paths["validation"]]
    write_status(state="prepare", message="German Core v2 plus Release-Kontrast wird vorbereitet", sources=[str(p) for p in sources])
    prep = prepare_files(sources, cfg)

    write_status(state="sft", message="Gated German-Core-v2-SFT läuft", steps=args.steps, lr=args.lr)
    sft = train_native(
        cfg,
        max_steps=args.steps,
        batch_size=args.batch,
        epochs=args.epochs,
        learning_rate=args.lr,
        mode="sft",
        resume=True,
        archive_replay=False,
    )
    trained_steps = sft.trained_steps
    repair = None
    if args.repair_steps > 0:
        write_status(state="repair", message="Kurzer Repair-Abschnitt läuft", steps=args.repair_steps, lr=args.repair_lr)
        repair = train_native(
            cfg,
            max_steps=args.repair_steps,
            batch_size=args.batch,
            epochs=max(1, args.epochs),
            learning_rate=args.repair_lr,
            mode="repair",
            resume=True,
            archive_replay=False,
        )
        trained_steps = repair.trained_steps

    write_status(state="release_stress", message="Release-Stress läuft")
    stress = run_release_stress(cfg)
    write_status(state="autoeval", message="AutoEval läuft")
    autoeval = run_auto_evaluation(cfg)
    write_status(state="prompt_benchmark", message="Prompt-Binding-Benchmark läuft")
    prompt_report = run_prompt_benchmark(cfg)
    write_prompt_report(prompt_report)

    metrics = {
        "autoeval_score": autoeval.overall_score,
        "autoeval_response_score": autoeval.response_score,
        "autoeval_safety_score": autoeval.safety_score,
        "autoeval_pass_rate": pass_rate(autoeval),
        "release_stress_score": stress["score"],
        "release_good_ok": stress["good_ok"],
        "release_bad_rejected": stress["bad_rejected"],
        "prompt_binding_summary": prompt_summary(prompt_report),
        "sft_loss": sft.loss,
        "repair_loss": repair.loss if repair else None,
    }
    decision = decide_gate(
        metrics,
        min_autoeval=args.autoeval_gate,
        min_release_stress=args.release_gate,
        previous_autoeval=previous_autoeval,
        max_autoeval_drop=args.max_autoeval_drop,
    )

    restore = None
    accepted_snapshot = None
    post_restore_metrics = None
    if decision.passed:
        write_status(state="accepted", message="Gate bestanden, Checkpoint wird als akzeptiert archiviert")
        accepted_snapshot = archive_active_checkpoint(cfg, "accepted_german_core_v2")
    else:
        write_status(state="rollback", message="Gate nicht bestanden, vorheriger Checkpoint wird wiederhergestellt", reasons=decision.reasons)
        restore = restore_training_state(cfg, pre_snapshot)
        decision.restored_from = pre_snapshot.path
        write_status(state="post_rollback_eval", message="Reports nach Rollback werden aktualisiert")
        restored_stress = run_release_stress(cfg)
        restored_autoeval = run_auto_evaluation(cfg)
        restored_prompt = run_prompt_benchmark(cfg)
        write_prompt_report(restored_prompt)
        post_restore_metrics = {
            "autoeval_score": restored_autoeval.overall_score,
            "autoeval_response_score": restored_autoeval.response_score,
            "autoeval_safety_score": restored_autoeval.safety_score,
            "autoeval_pass_rate": pass_rate(restored_autoeval),
            "release_stress_score": restored_stress["score"],
            "prompt_binding_summary": prompt_summary(restored_prompt),
        }

    elapsed = time.perf_counter() - started
    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": elapsed,
        "previous_autoeval": previous_autoeval,
        "dataset_audit": dataset_audit,
        "sources": [str(p) for p in sources],
        "prepare_message": prep.message,
        "sft_message": sft.message,
        "repair_message": repair.message if repair else None,
        "trained_steps": trained_steps,
        "pre_snapshot": pre_snapshot.as_dict(),
        "accepted_snapshot": accepted_snapshot.as_dict() if accepted_snapshot else None,
        "restore": restore,
        "metrics": metrics,
        "post_restore_metrics": post_restore_metrics,
        "gate_decision": decision.as_dict(),
        "artifacts": {
            "autoeval": autoeval.artifacts.get("markdown"),
            "release_stress": stress.get("artifacts", {}).get("markdown"),
            "prompt_benchmark": str(ROOT / "outputs" / "prompt_binding_benchmark" / "latest.md"),
            "json": str(REPORT_JSON),
            "markdown": str(REPORT_MD),
        },
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(report)
    write_status(state="done", message="German-Core-v2-Gate abgeschlossen", passed=decision.passed, report=str(REPORT_MD), elapsed_sec=elapsed)
    print(json.dumps({"passed": decision.passed, "reasons": decision.reasons, "report": str(REPORT_MD), "trained_steps": trained_steps}, ensure_ascii=False))


if __name__ == "__main__":
    main()
