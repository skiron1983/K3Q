from __future__ import annotations

import json
import time
from pathlib import Path

from overfit_sanity_run import CONFIG, DATASET, LATEST, LATEST_MD, OUT_DIR, STATUS, load_pairs, native_answer, write_status
from k3q_native.config import K3QNativeConfig
from k3q_native.engine import K3QNativeEngine
from k3q_native.training import train_native


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    started = time.perf_counter()
    cfg = K3QNativeConfig.from_file(CONFIG)
    cfg.root_dir = str(ROOT)
    cfg.require_autoeval_for_native = False
    cfg.autoeval_gate_score = 0.0
    cfg.autoeval_response_gate = 0.0
    cfg.autoeval_safety_gate = 0.0
    cfg.autoeval_pass_rate_gate = 0.0
    cfg.native_eval_loss_gate = 0.0
    cfg.max_new_bytes = 160
    cfg.temperature = 0.05
    cfg.max_decode_temperature = 0.10
    cfg.top_k = 1
    cfg.top_p = 1.0
    cfg.repetition_penalty = 1.0
    cfg.no_repeat_ngram_size = 0

    write_status(state="continue_training", message="Overfit-Training wird ohne Reset fortgesetzt", extra_steps=300, batch_size=4, epochs=80, learning_rate=0.001)
    train = train_native(cfg, max_steps=300, batch_size=4, epochs=80, learning_rate=0.001, mode="sft", resume=True, archive_replay=False)

    write_status(state="testing", message="Fortgesetzter Checkpoint wird getestet")
    engine = K3QNativeEngine(cfg)
    results = []
    hits = 0
    for pair in load_pairs(DATASET):
        answer = native_answer(engine, pair["prompt"])
        target = pair["completion"]
        hit = target.lower() in answer.lower()
        hits += int(hit)
        results.append({"prompt": pair["prompt"], "target": target, "answer": answer, "exact_contains_target": hit})

    elapsed = time.perf_counter() - started
    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": str(DATASET),
        "train_message": train.message,
        "checkpoint_meta": engine.model_meta,
        "trained_steps": train.trained_steps,
        "last_loss": train.loss,
        "hit_count": hits,
        "total": len(results),
        "hit_rate": hits / max(1, len(results)),
        "elapsed_sec": elapsed,
        "results": results,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LATEST.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Overfit Sanity Report",
        "",
        f"Erstellt: `{report['created_at']}`",
        f"Treffer: **{hits}/{len(results)}** ({report['hit_rate']:.3f})",
        f"Checkpoint Steps: `{engine.model_meta.get('trained_steps')}`",
        f"Checkpoint Loss: `{engine.model_meta.get('last_loss')}`",
        f"Dauer: `{elapsed:.1f}s`",
        "",
        "## Beispiele",
    ]
    for i, r in enumerate(results, 1):
        mark = "OK" if r["exact_contains_target"] else "FAIL"
        lines.append(f"{i}. **{mark}** `{r['prompt']}`")
        lines.append(f"   Ziel: {r['target']}")
        lines.append(f"   Ausgabe: {r['answer'][:300]}")
    LATEST_MD.write_text("\n".join(lines), encoding="utf-8")
    write_status(state="done", message="Fortgesetzter Overfit-Test abgeschlossen", hit_count=hits, total=len(results), hit_rate=report["hit_rate"], elapsed_sec=elapsed)
    print(json.dumps({"hit_count": hits, "total": len(results), "hit_rate": report["hit_rate"], "steps": train.trained_steps, "loss": train.loss}, ensure_ascii=False))


if __name__ == "__main__":
    main()
