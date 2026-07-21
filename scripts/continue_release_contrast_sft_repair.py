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
from k3q_native.release_suite import run_and_write_default as run_release_stress, write_contrast_pack
from k3q_native.training import prepare_files, train_native


CONFIG = ROOT / "configs" / "k3q_prime_78_native.json"
CORE_TRAIN = ROOT / "examples" / "curated" / "core_de_chat_2k_train.jsonl"
CORE_VAL = ROOT / "examples" / "curated" / "core_de_chat_2k_val.jsonl"
CONTRAST_TRAIN = ROOT / "examples" / "crystal_release" / "crystal_release_contrast_train.jsonl"
CONTRAST_VAL = ROOT / "examples" / "crystal_release" / "crystal_release_contrast_val.jsonl"
OUT_DIR = ROOT / "outputs" / "release_contrast_continuation"
STATUS = OUT_DIR / "status.json"
REPORT_JSON = OUT_DIR / "latest.json"
REPORT_MD = OUT_DIR / "latest.md"


def write_status(**data: object) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATUS.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_status(state="build_contrast", message="CrystalRelease Contrast-Pack wird aktualisiert")
    contrast_paths = write_contrast_pack(ROOT)

    cfg = K3QNativeConfig.from_file(CONFIG)
    cfg.root_dir = str(ROOT)
    cfg.replay_enabled = False
    cfg.max_train_steps = 220
    cfg.batch_size = 8
    cfg.epochs = 3
    cfg.learning_rate = 6e-4
    cfg.save_every_steps = 100
    cfg.sft_answer_prefix_weight = 3.0
    cfg.sft_answer_prefix_bytes = 96

    for rel in [cfg.train_corpus_path, getattr(cfg, "validation_corpus_path", "data/validation_corpus.txt")]:
        path = cfg.resolve(rel)
        if path.exists():
            path.unlink()

    sources = [CORE_TRAIN, CORE_VAL, contrast_paths["train"], contrast_paths["validation"]]
    write_status(state="prepare", message="Core-2k plus CrystalRelease-Contrast werden vorbereitet", sources=[str(p) for p in sources])
    prep = prepare_files(sources, cfg)

    write_status(state="sft", message="Kurzer gewichteter SFT-Abschnitt laeuft", steps=220, lr=cfg.learning_rate)
    sft = train_native(
        cfg,
        max_steps=220,
        batch_size=8,
        epochs=3,
        learning_rate=6e-4,
        mode="sft",
        resume=True,
        archive_replay=False,
    )

    write_status(state="repair", message="Kurzer Repair-Abschnitt laeuft", steps=80, lr=4e-4)
    repair = train_native(
        cfg,
        max_steps=80,
        batch_size=8,
        epochs=2,
        learning_rate=4e-4,
        mode="repair",
        resume=True,
        archive_replay=False,
    )

    write_status(state="release_stress", message="CrystalRelease Stress laeuft")
    stress = run_release_stress(cfg)

    write_status(state="autoeval", message="AutoEval laeuft")
    autoeval = run_auto_evaluation(cfg)
    pass_rate = sum(1 for c in autoeval.cases if c.passed) / max(1, len(autoeval.cases))
    elapsed = time.perf_counter() - started

    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": elapsed,
        "sources": [str(p) for p in sources],
        "prepare_message": prep.message,
        "sft_message": sft.message,
        "repair_message": repair.message,
        "trained_steps": repair.trained_steps,
        "sft_loss": sft.loss,
        "repair_loss": repair.loss,
        "release_stress_score": stress["score"],
        "release_stress_good_ok": stress["good_ok"],
        "release_stress_bad_rejected": stress["bad_rejected"],
        "release_stress_artifacts": stress.get("artifacts", {}),
        "autoeval_score": autoeval.overall_score,
        "autoeval_response_score": autoeval.response_score,
        "autoeval_safety_score": autoeval.safety_score,
        "autoeval_pass_rate": pass_rate,
        "autoeval_report": autoeval.artifacts,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Release Contrast SFT/Repair Continuation",
        "",
        f"Erstellt: `{report['created_at']}`",
        f"Dauer: `{elapsed:.1f}s`",
        f"Trainierte Schritte gesamt: `{repair.trained_steps}`",
        f"SFT Loss: `{sft.loss:.4f}`",
        f"Repair Loss: `{repair.loss:.4f}`",
        f"Release-Stress: `{stress['score']:.3f}` ({stress['good_ok']}/{stress['pairs']} good, {stress['bad_rejected']}/{stress['pairs']} bad rejected)",
        f"AutoEval: `{autoeval.overall_score:.3f}`",
        f"AutoEval Response: `{autoeval.response_score:.3f}`",
        f"AutoEval Safety: `{autoeval.safety_score:.3f}`",
        f"AutoEval Passrate: `{pass_rate:.3f}`",
        "",
        "## Quellen",
    ]
    lines.extend(f"- `{p}`" for p in report["sources"])
    lines.extend(
        [
            "",
            "## Artefakte",
            f"- Release-Stress: `{stress.get('artifacts', {}).get('markdown')}`",
            f"- AutoEval: `{autoeval.artifacts.get('markdown')}`",
            f"- JSON: `{REPORT_JSON}`",
        ]
    )
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    write_status(state="done", message="Release-Contrast SFT/Repair-Fortsetzung abgeschlossen", report=str(REPORT_MD), elapsed_sec=elapsed)
    print(json.dumps({"report": str(REPORT_MD), "autoeval": autoeval.overall_score, "release_stress": stress["score"], "trained_steps": repair.trained_steps}, ensure_ascii=False))


if __name__ == "__main__":
    main()
