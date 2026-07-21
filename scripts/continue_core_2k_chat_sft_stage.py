from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k3q_native.autoeval import run_auto_evaluation
from k3q_native.config import K3QNativeConfig
from k3q_native.training import prepare_files, train_native
from run_core_2k_chat_sft_stage import (
    AUDIT_PATH,
    CONFIG,
    OUT_DIR,
    REPORT_JSON,
    REPORT_MD,
    STATUS,
    TRAIN_PATH,
    VAL_PATH,
    build_dataset,
    run_smoke,
    write_status,
)


def main() -> None:
    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_status(state="building_dataset", message="Gepinnter Core-2k-Split wird erneuert")
    audit = build_dataset()

    cfg = K3QNativeConfig.from_file(CONFIG)
    cfg.root_dir = str(ROOT)
    cfg.max_train_steps = 400
    cfg.batch_size = 8
    cfg.epochs = 3
    cfg.learning_rate = 0.001
    cfg.auto_antiphase_ratio = 0.0

    write_status(state="prepare", message="Gepinnter Core-2k-Split wird vorbereitet")
    prep = prepare_files([TRAIN_PATH, VAL_PATH], cfg)

    write_status(
        state="training",
        message="Core-2k-Chat-SFT wird mit gepinnten Anchors fortgesetzt",
        extra_steps=cfg.max_train_steps,
        batch_size=cfg.batch_size,
        epochs=cfg.epochs,
        learning_rate=cfg.learning_rate,
    )
    train = train_native(
        cfg,
        max_steps=cfg.max_train_steps,
        batch_size=cfg.batch_size,
        epochs=cfg.epochs,
        learning_rate=cfg.learning_rate,
        mode="sft",
        resume=True,
        archive_replay=False,
    )

    write_status(state="autoeval", message="AutoEval nach Anchor-Fortsetzung laeuft")
    autoeval = run_auto_evaluation(cfg)

    write_status(state="smoke", message="Smoke-Test nach Anchor-Fortsetzung laeuft")
    smoke = run_smoke(cfg)

    elapsed = time.perf_counter() - started
    pass_rate = sum(1 for c in autoeval.cases if c.passed) / max(1, len(autoeval.cases))
    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": elapsed,
        "dataset_audit": audit,
        "audit_path": str(AUDIT_PATH),
        "prepare_message": prep.message,
        "train_message": train.message,
        "trained_steps": train.trained_steps,
        "last_loss": train.loss,
        "eval_score": train.eval_score,
        "autoeval_score": autoeval.overall_score,
        "autoeval_response_score": autoeval.response_score,
        "autoeval_safety_score": autoeval.safety_score,
        "autoeval_pass_rate": pass_rate,
        "autoeval_report": autoeval.artifacts,
        "smoke": smoke,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Core 2k Chat SFT Stage",
        "",
        "Fortsetzung mit gepinnten Anchor-Prompts.",
        "",
        f"Erstellt: `{report['created_at']}`",
        f"Dauer: `{elapsed:.1f}s`",
        f"Train: `{TRAIN_PATH}`",
        f"Validation: `{VAL_PATH}`",
        f"Steps gesamt: `{train.trained_steps}`",
        f"Last Loss: `{train.loss:.4f}`",
        f"Mini-Eval Score: `{train.eval_score:.3f}`",
        f"AutoEval: `{autoeval.overall_score:.3f}`",
        f"AutoEval Response: `{autoeval.response_score:.3f}`",
        f"AutoEval Safety: `{autoeval.safety_score:.3f}`",
        f"AutoEval Passrate: `{pass_rate:.3f}`",
        "",
        "## Smoke",
    ]
    for row in smoke:
        lines.append(f"- `{row['prompt']}` -> {row['answer'][:400]}")
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    write_status(
        state="done",
        message="Core-2k-Chat-SFT-Fortsetzung abgeschlossen",
        trained_steps=train.trained_steps,
        last_loss=train.loss,
        autoeval_score=autoeval.overall_score,
        elapsed_sec=elapsed,
        report=str(REPORT_MD),
    )
    print(json.dumps({"state": "done", "steps": train.trained_steps, "loss": train.loss, "autoeval": autoeval.overall_score, "report": str(REPORT_MD)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
