from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k3q_native.config import K3QNativeConfig
from k3q_native.engine import K3QNativeEngine
from k3q_native.training import prepare_files, reset_learned_state, train_native


CONFIG = ROOT / "configs" / "k3q_prime_78_native.json"
DATASET = ROOT / "examples" / "overfit_20_chat_sft.jsonl"
OUT_DIR = ROOT / "outputs" / "overfit_sanity"
STATUS = OUT_DIR / "status.json"
LATEST = OUT_DIR / "latest.json"
LATEST_MD = OUT_DIR / "latest.md"


def write_status(**payload) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATUS.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_pairs(path: Path) -> list[dict[str, str]]:
    pairs: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        pairs.append({"prompt": str(obj["prompt"]), "completion": str(obj["completion"])})
    return pairs


def native_answer(engine: K3QNativeEngine, prompt: str, max_new: int = 140) -> str:
    cfg = engine.cfg
    graph = engine._native_decoder_crystal(prompt)
    prefix = f"user: {prompt}\nassistant: "
    ids = engine.tokenizer.encode(prefix, add_bos=True, add_eos=False)
    stop_sequences = [
        engine.tokenizer.encode("\nuser:", add_bos=False, add_eos=False),
        engine.tokenizer.encode("\nassistant:", add_bos=False, add_eos=False),
        engine.tokenizer.encode("\nsystem:", add_bos=False, add_eos=False),
    ]
    produced = engine.model.generate(
        prefix_ids=ids[-cfg.max_seq_len :],
        crystal_tensor=graph.tensor(cfg.crystal_dim, cfg.slot_dim, cfg.tensor_slots),
        max_new=max_new,
        temperature=0.0,
        top_k=1,
        top_p=1.0,
        repetition_penalty=1.0,
        no_repeat_ngram_size=0,
        eos_id=engine.tokenizer.eos_id,
        device=engine.device,
        stop_sequences=stop_sequences,
    )
    return engine._clean_generated_answer(engine.tokenizer.decode(produced))


def main() -> None:
    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_status(state="starting", message="Overfit-Sanity-Test startet")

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

    write_status(state="reset", message="Lernstand, Replay und AutoEval werden geloescht")
    reset = reset_learned_state(cfg, include_replay=True, include_autoeval=True)

    write_status(state="prepare", message="20 Overfit-Samples werden vorbereitet")
    prep = prepare_files([DATASET], cfg)

    write_status(state="training", message="Training laeuft", steps=1000, batch_size=4, epochs=260, learning_rate=0.003)
    train = train_native(cfg, max_steps=1000, batch_size=4, epochs=260, learning_rate=0.003, mode="sft", resume=False)

    write_status(state="testing", message="Native-Ausgaben werden gegen die 20 Trainingsprompts getestet")
    engine = K3QNativeEngine(cfg)
    pairs = load_pairs(DATASET)
    results = []
    hits = 0
    for pair in pairs:
        answer = native_answer(engine, pair["prompt"])
        target = pair["completion"]
        hit = target.lower() in answer.lower()
        hits += int(hit)
        results.append({
            "prompt": pair["prompt"],
            "target": target,
            "answer": answer,
            "exact_contains_target": hit,
        })

    elapsed = time.perf_counter() - started
    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": str(DATASET),
        "reset": reset,
        "prepare_message": prep.message,
        "train_message": train.message,
        "trained_steps": train.trained_steps,
        "last_loss": train.loss,
        "hit_count": hits,
        "total": len(results),
        "hit_rate": hits / max(1, len(results)),
        "elapsed_sec": elapsed,
        "results": results,
    }
    LATEST.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Overfit Sanity Report",
        "",
        f"Erstellt: `{report['created_at']}`",
        f"Treffer: **{hits}/{len(results)}** ({report['hit_rate']:.3f})",
        f"Trainierte Schritte: `{train.trained_steps}`",
        f"Letzter Loss: `{train.loss:.4f}`",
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

    write_status(state="done", message="Overfit-Sanity-Test abgeschlossen", hit_count=hits, total=len(results), hit_rate=report["hit_rate"], elapsed_sec=elapsed)
    print(json.dumps({"hit_count": hits, "total": len(results), "hit_rate": report["hit_rate"], "report": str(LATEST)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
