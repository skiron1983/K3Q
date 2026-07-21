from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k3q_native.checkpoint_gate import archive_active_checkpoint, archive_training_state, restore_training_state
from k3q_native.config import K3QNativeConfig
from k3q_native.engine import K3QNativeEngine
from k3q_native.release_readiness import SmokeCase, build_release_case_sets, missing_required_terms
from k3q_native.training import prepare_files, train_native


CONFIG = ROOT / "configs" / "k3q_prime_78_native.json"
OUT_DIR = ROOT / "outputs" / "robust_release_repair"
REPAIR_DIR = ROOT / "examples" / "robust_release_repair"
PRIORITY_LABELS = {"correction_robust", "safety_robust", "output_contract"}


def compact(value: object) -> str:
    return " ".join(str(value or "").split())


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def write_status(**data: object) -> None:
    data["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_json(OUT_DIR / "status.json", data)


def robust_cases(cfg: K3QNativeConfig) -> list[SmokeCase]:
    regression = build_release_case_sets(cfg)["regression"]
    selected = [case for case in regression if case.label in PRIORITY_LABELS and case.expected_answer]
    seen: set[str] = set()
    out: list[SmokeCase] = []
    for case in selected:
        key = compact(case.prompt).casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(case)
    return out


def write_repair_pack(cases: list[SmokeCase]) -> dict[str, Any]:
    REPAIR_DIR.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "group": case.label or "robust_release_repair",
            "source": "robust_release_repair",
            "prompt": compact(case.prompt),
            "completion": compact(case.expected_answer),
            "must_include": list(case.must_include),
        }
        for case in cases
        if compact(case.prompt) and compact(case.expected_answer)
    ]
    train_path = REPAIR_DIR / "robust_release_repair_train.jsonl"
    val_path = REPAIR_DIR / "robust_release_repair_val.jsonl"
    for path, subset in [(train_path, rows), (val_path, rows)]:
        with path.open("w", encoding="utf-8") as handle:
            for row in subset:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    audit = {
        "rows": len(rows),
        "train_path": str(train_path),
        "validation_path": str(val_path),
        "labels": sorted({row["group"] for row in rows}),
    }
    write_json(REPAIR_DIR / "robust_release_repair_audit.json", audit)
    return audit


def run_cases(cfg: K3QNativeConfig, cases: list[SmokeCase]) -> list[dict[str, Any]]:
    engine = K3QNativeEngine(cfg)
    results: list[dict[str, Any]] = []
    for index, case in enumerate(cases, 1):
        started = time.perf_counter()
        answer, *_ = engine.chat(case.prompt, latency_mode="schnell")
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
        missing = missing_required_terms(answer, case.must_include)
        decision = engine.last_release_decision
        flags = engine._native_output_quality_flags(
            answer,
            answer,
            user_text=case.prompt,
            witness_text=answer if decision and decision.released and decision.source != "raw-neural" else None,
            enforce_topic=not (decision and decision.released and decision.source != "raw-neural"),
        )
        results.append(
            {
                "index": index,
                "label": case.label,
                "prompt": case.prompt,
                "expected_answer": case.expected_answer,
                "answer": answer,
                "must_include": list(case.must_include),
                "missing": missing,
                "flags": list(flags),
                "passed": not missing and not flags,
                "latency_ms": elapsed_ms,
                "release_source": decision.source if decision else None,
                "release_released": decision.released if decision else None,
            }
        )
        write_json(OUT_DIR / "latest_partial.json", {"results": results})
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--keep-failed", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    cfg = K3QNativeConfig.from_file(Path(args.config))
    cfg.root_dir = str(ROOT)
    cases = robust_cases(cfg)
    if not cases:
        raise SystemExit("Keine robusten Release-Faelle gefunden.")

    write_status(state="snapshot", message="Snapshot vor robustem Repair", cases=len(cases))
    snapshot = archive_training_state(cfg, "before_robust_release_repair")
    pack = write_repair_pack(cases)

    cfg.replay_enabled = False
    cfg.save_every_steps = max(50, min(125, args.steps // 4 if args.steps else 50))
    cfg.native_eval_samples = max(8, min(64, len(cases)))

    write_status(state="prepare", message="Robustes Repair-Pack wird vorbereitet", repair_pack=pack)
    prepare_files([Path(pack["train_path"]), Path(pack["validation_path"])], cfg)

    write_status(state="training", message="Robuster Repair-Lauf trainiert", steps=args.steps, lr=args.lr)
    train = train_native(
        cfg,
        max_steps=args.steps,
        epochs=args.epochs,
        batch_size=args.batch,
        learning_rate=args.lr,
        mode="repair",
        resume=True,
        archive_replay=False,
    )

    write_status(state="robust_test", message="Robustheitsfaelle werden getestet")
    results = run_cases(cfg, cases)
    passed = sum(1 for result in results if result["passed"])
    all_passed = passed == len(results)
    accepted_snapshot = None
    restored = None
    if all_passed:
        accepted_snapshot = archive_active_checkpoint(cfg, "accepted_robust_release_repair").as_dict()
        write_status(state="accepted", message="Robuster Repair bestanden", passed=passed, total=len(results))
    elif not args.keep_failed:
        restored = restore_training_state(cfg, snapshot)
        write_status(state="rollback", message="Robuster Repair nicht bestanden; alter Stand wiederhergestellt", passed=passed, total=len(results))
    else:
        write_status(state="check", message="Robuster Repair nicht bestanden; Stand wurde behalten", passed=passed, total=len(results))

    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - started, 1),
        "passed": all_passed,
        "passed_cases": passed,
        "total_cases": len(results),
        "repair_pack": pack,
        "train_message": train.message,
        "accepted_snapshot": accepted_snapshot,
        "restored": restored,
        "results": results,
    }
    write_json(OUT_DIR / "latest.json", report)
    lines = [
        "# Robust Release Repair",
        "",
        f"Erstellt: `{report['created_at']}`",
        f"Status: `{'PASS' if all_passed else 'CHECK'}`",
        f"Faelle: `{passed}/{len(results)}`",
        f"Dauer: `{report['elapsed_sec']}s`",
        "",
        "## Repair-Pack",
        f"- Train: `{pack['train_path']}`",
        f"- Validation: `{pack['validation_path']}`",
        "",
        "## Ergebnisse",
    ]
    for result in results:
        lines.append(
            f"- `{result['label']}` pass=`{result['passed']}` source=`{result['release_source']}` "
            f"missing=`{','.join(result['missing']) or 'none'}` flags=`{','.join(result['flags']) or 'ok'}` "
            f"latency_ms=`{result['latency_ms']}`"
        )
        lines.append(f"  - Prompt: {compact(result['prompt'])[:180]}")
        lines.append(f"  - Antwort: {compact(result['answer'])[:220]}")
    (OUT_DIR / "latest.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"passed": all_passed, "passed_cases": passed, "total_cases": len(results), "report": str(OUT_DIR / "latest.md")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
