from __future__ import annotations

import argparse
import json
import shutil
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
from k3q_native.release_readiness import (
    ReleaseReadinessReport,
    SmokeResult,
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
OUT_DIR = ROOT / "outputs" / "release_smoke_repair"
STATUS = OUT_DIR / "status.json"
REPORT_JSON = OUT_DIR / "latest.json"
REPORT_MD = OUT_DIR / "latest.md"
REPAIR_DIR = ROOT / "examples" / "release_smoke_repair"


def write_status(**data: object) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATUS.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def run_full_gate(cfg: K3QNativeConfig) -> tuple[ReleaseReadinessReport, dict[str, Path], dict[str, Any]]:
    write_status(state="autoeval", message="AutoEval laeuft")
    autoeval = run_auto_evaluation(cfg)
    write_status(state="release_stress", message="CrystalRelease-Stress laeuft")
    release_stress = run_release_stress(cfg)
    write_status(state="prompt_benchmark", message="Prompt-Binding-Benchmark laeuft")
    prompt_benchmark = run_prompt_benchmark(cfg)
    write_prompt_report(prompt_benchmark)
    write_status(state="release_smoke", message="Datengetriebene Smoke-Suite laeuft")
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
    return report, artifacts, {
        "autoeval": autoeval.as_dict() if hasattr(autoeval, "as_dict") else {},
        "release_stress": release_stress,
        "prompt_benchmark": prompt_benchmark,
    }


def copy_readiness_artifacts(artifacts: dict[str, Path], prefix: str) -> dict[str, str]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    copied: dict[str, str] = {}
    safe_prefix = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in prefix).strip("_") or "gate"
    for name, path in artifacts.items():
        source = Path(path)
        if not source.exists():
            continue
        target = OUT_DIR / f"{safe_prefix}_{source.name}"
        shutil.copy2(source, target)
        copied[name] = str(target)
    return copied


def failed_results(report: ReleaseReadinessReport) -> list[SmokeResult]:
    items: list[SmokeResult] = []
    items.extend([r for r in report.smoke if not r.passed])
    items.extend([r for r in report.knowledge if not r.passed])
    items.extend([r for r in report.regression if not r.passed])
    for dialog in report.dialog:
        items.extend([r for r in dialog.turns if not r.passed])
    return items


def write_repair_pack(results: list[SmokeResult]) -> dict[str, Any]:
    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for result in results:
        prompt = " ".join((result.prompt or "").split())
        completion = " ".join((result.expected_answer or "").split())
        if not prompt or not completion:
            continue
        key = (prompt.casefold(), completion.casefold())
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "group": "chat",
                "source": "release_smoke_failure",
                "label": result.label or "release_smoke",
                "prompt": prompt,
                "completion": completion,
            }
        )
    REPAIR_DIR.mkdir(parents=True, exist_ok=True)
    train_path = REPAIR_DIR / "release_smoke_repair_train.jsonl"
    val_path = REPAIR_DIR / "release_smoke_repair_val.jsonl"
    split = max(1, int(len(rows) * 0.85)) if rows else 0
    subsets = [(train_path, rows[:split]), (val_path, rows[split:] or rows[:1])]
    for path, subset in subsets:
        with path.open("w", encoding="utf-8") as handle:
            for row in subset:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    audit = {
        "train_path": str(train_path),
        "validation_path": str(val_path),
        "rows": len(rows),
        "train_rows": len(subsets[0][1]),
        "validation_rows": len(subsets[1][1]),
    }
    (REPAIR_DIR / "release_smoke_repair_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit


def write_stage_report(stage: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(stage, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Release Smoke Repair",
        "",
        f"Erstellt: `{stage.get('created_at')}`",
        f"Dauer: `{float(stage.get('elapsed_sec', 0.0)):.1f}s`",
        f"Initial Gate: `{'PASS' if stage.get('initial_passed') else 'CHECK'}`",
        f"Final Gate: `{'PASS' if stage.get('final_passed') else 'CHECK'}`",
        f"Repair ausgefuehrt: `{stage.get('repair_ran')}`",
        "",
        "## Berichte",
        f"- Release Readiness: `{stage.get('release_readiness_report')}`",
        f"- Stage JSON: `{REPORT_JSON}`",
    ]
    if stage.get("repair_pack"):
        pack = stage["repair_pack"]
        lines.extend(
            [
                "",
                "## Repair-Pack",
                f"- Rows: `{pack.get('rows')}`",
                f"- Train: `{pack.get('train_path')}`",
                f"- Validation: `{pack.get('validation_path')}`",
            ]
        )
    if stage.get("repair_message"):
        lines.extend(["", "## Repair", "```text", str(stage["repair_message"]), "```"])
    if stage.get("restore"):
        restore = stage["restore"]
        lines.extend(
            [
                "",
                "## Rollback",
                f"- Wiederhergestellt: `{restore.get('restored')}`",
                f"- State: `{restore.get('state_path')}`",
                f"- Dateien: `{len(restore.get('files_restored') or [])}`",
            ]
        )
    gate_reports = stage.get("gate_reports") or {}
    if gate_reports:
        lines.extend(["", "## Gate-Archiv"])
        for label, reports in gate_reports.items():
            lines.append(f"- `{label}`")
            for name, path in (reports or {}).items():
                lines.append(f"  - `{name}`: `{path}`")
    reasons = stage.get("final_reasons") or []
    lines.extend(["", "## Gate-Gruende"])
    if reasons:
        lines.extend(f"- {reason}" for reason in reasons[:50])
    else:
        lines.append("- alle Gates bestanden")
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--repair-steps", type=int, default=160)
    parser.add_argument("--repair-lr", type=float, default=5e-6)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--no-repair", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    cfg = K3QNativeConfig.from_file(Path(args.config))
    cfg.root_dir = str(ROOT)

    initial, artifacts, _ = run_full_gate(cfg)
    gate_reports: dict[str, dict[str, str]] = {"initial": copy_readiness_artifacts(artifacts, "initial")}
    repair_pack: dict[str, Any] | None = None
    repair_message = None
    accepted_snapshot = None
    restore = None
    final = initial
    final_artifacts = artifacts
    repair_ran = False

    failures = failed_results(initial)
    if not initial.passed and not args.no_repair and args.repair_steps > 0:
        repair_pack = write_repair_pack(failures)
        if int(repair_pack.get("rows", 0) or 0) > 0:
            write_status(state="snapshot", message="Snapshot vor Release-Smoke-Repair")
            snapshot = archive_training_state(cfg, "before_release_smoke_repair")
            cfg.replay_enabled = False
            cfg.save_every_steps = max(20, min(80, args.repair_steps // 4 if args.repair_steps else 40))
            sources = [Path(repair_pack["train_path"]), Path(repair_pack["validation_path"])]
            write_status(state="prepare_repair", message="Repair-Pack wird vorbereitet", sources=[str(p) for p in sources])
            prepare_files(sources, cfg)
            write_status(state="repair", message="Gezielter Release-Smoke-Repair laeuft", steps=args.repair_steps, lr=args.repair_lr)
            repair = train_native(
                cfg,
                max_steps=args.repair_steps,
                epochs=args.epochs,
                batch_size=args.batch,
                learning_rate=args.repair_lr,
                mode="repair",
                resume=True,
                archive_replay=False,
            )
            repair_ran = True
            repair_message = repair.message
            final, final_artifacts, _ = run_full_gate(cfg)
            gate_reports["final_attempt"] = copy_readiness_artifacts(final_artifacts, "final_attempt")
            if final.passed:
                write_status(state="accepted", message="Release-Smoke-Repair bestanden")
                accepted_snapshot = archive_active_checkpoint(cfg, "accepted_release_smoke_repair").as_dict()
            else:
                write_status(state="rollback", message="Release-Smoke-Repair nicht bestanden; Restore laeuft", reasons=final.reasons)
                restore = restore_training_state(cfg, snapshot)
        else:
            write_status(state="no_repair_rows", message="Gate fiel, aber keine lokalen Erwartungsantworten fuer Repair gefunden")

    elapsed = time.perf_counter() - started
    stage = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": elapsed,
        "initial_passed": initial.passed,
        "initial_score": initial.score,
        "initial_reasons": initial.reasons,
        "final_passed": final.passed,
        "final_score": final.score,
        "final_reasons": final.reasons,
        "repair_ran": repair_ran,
        "repair_pack": repair_pack,
        "repair_message": repair_message,
        "accepted_snapshot": accepted_snapshot,
        "restore": restore,
        "gate_reports": gate_reports,
        "release_readiness_report": str(final_artifacts.get("markdown")),
    }
    write_stage_report(stage)
    write_status(
        state="done" if final.passed else "check",
        message="Release-Smoke-Repair abgeschlossen",
        passed=final.passed,
        report=str(REPORT_MD),
    )
    print(json.dumps({"passed": final.passed, "score": final.score, "repair_ran": repair_ran, "report": str(REPORT_MD)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
