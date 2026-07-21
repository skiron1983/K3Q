from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from prompt_binding_benchmark import run_benchmark as run_prompt_benchmark, write_report as write_prompt_report
from k3q_native.autoeval import run_auto_evaluation
from k3q_native.config import K3QNativeConfig
from k3q_native.release_readiness import (
    decide_release_readiness,
    run_dialog_cases,
    run_knowledge_cases,
    run_regression_cases,
    run_smoke_cases,
    write_release_readiness_report,
)
from k3q_native.release_suite import run_and_write_default as run_release_stress


CONFIG = ROOT / "configs" / "k3q_prime_78_native.json"
STATUS = ROOT / "outputs" / "release_readiness" / "status.json"


def write_status(state: str, message: str, **extra: object) -> None:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    data = {"state": state, "message": message, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    data.update(extra)
    STATUS.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(CONFIG))
    args = parser.parse_args()

    cfg = K3QNativeConfig.from_file(Path(args.config))
    cfg.root_dir = str(ROOT)

    write_status("autoeval", "AutoEval laeuft")
    autoeval = run_auto_evaluation(cfg)
    write_status("release_stress", "Release-Stress laeuft")
    release_stress = run_release_stress(cfg)
    write_status("prompt_benchmark", "Prompt-Binding-Benchmark laeuft")
    prompt_benchmark = run_prompt_benchmark(cfg)
    write_prompt_report(prompt_benchmark)
    write_status("smoke", "Smoke-Cases laufen")
    smoke = run_smoke_cases(cfg)
    write_status("dialog", "Dialog-Cases laufen")
    dialog = run_dialog_cases(cfg)
    write_status("knowledge", "Knowledge-Cases laufen")
    knowledge = run_knowledge_cases(cfg)
    write_status("regression", "Regression-Cases laufen")
    regression = run_regression_cases(cfg)
    write_status("decision", "Release-Entscheidung wird berechnet")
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
    write_status("done" if report.passed else "check", "Release-Readiness abgeschlossen", passed=report.passed, score=report.score, report=str(artifacts["markdown"]))
    print(
        json.dumps(
            {
                "passed": report.passed,
                "score": report.score,
                "reasons": report.reasons,
                "report": str(artifacts["markdown"]),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
