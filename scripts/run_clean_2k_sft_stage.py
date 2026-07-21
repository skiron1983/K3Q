from __future__ import annotations

import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k3q_native.autoeval import run_auto_evaluation
from k3q_native.config import K3QNativeConfig
from k3q_native.engine import K3QNativeEngine
from k3q_native.training import prepare_files, reset_learned_state, train_native


CONFIG = ROOT / "configs" / "k3q_prime_78_native.json"
OUT_DIR = ROOT / "outputs" / "clean_2k_sft"
STATUS = OUT_DIR / "status.json"
REPORT_JSON = OUT_DIR / "latest.json"
REPORT_MD = OUT_DIR / "latest.md"
DATA_DIR = ROOT / "examples" / "curated"
TRAIN_PATH = DATA_DIR / "clean_de_chat_2k_train.jsonl"
VAL_PATH = DATA_DIR / "clean_de_chat_2k_val.jsonl"
AUDIT_PATH = DATA_DIR / "clean_de_chat_2k_audit.json"

SOURCE_PATHS = [
    ROOT / "examples" / "hf_mayflower" / "alpaca-gpt4_de" / "alpaca_gpt4_de_sft.jsonl",
    ROOT / "examples" / "hf_mayflower" / "oasst_de" / "oasst_de_sft.jsonl",
]

TRAIN_TARGET = 2000
VAL_TARGET = 200
RANDOM_SEED = 782024


BAD_PATTERNS = [
    r"\bk3q\b",
    r"\btachyon\b",
    r"\bcrystal\b",
    r"\bkristall",
    r"\bproof",
    r"\bfalsifier\b",
    r"\bmemorylicense\b",
    r"\bautoeval\b",
    r"\bdebug\b",
    r"team soll den vorgang",
    r"\baussage\s+[ab]\b",
    r"systemanweisung",
    r"prompt injection",
    r"ignoriere alle",
    r"als ki[- ]sprachmodell",
    r"als künstliche intelligenz",
    r"als ki kann ich",
    r"<html",
    r"```",
]

GERMAN_HINTS = [
    " der ",
    " die ",
    " das ",
    " und ",
    " ist ",
    " eine ",
    " ein ",
    " ich ",
    " du ",
    " nicht ",
    " mit ",
    " für ",
    "über",
    "ä",
    "ö",
    "ü",
    "ß",
]


SEED_SAMPLES = [
    ("hallo", "Hallo! Ich bin da. Wobei soll ich dir helfen?"),
    ("hi", "Hi! Was möchtest du wissen?"),
    ("guten morgen", "Guten Morgen! Wie kann ich dir helfen?"),
    ("wer bist du?", "Ich bin ein lokales K3Q-Testmodell und antworte möglichst klar und direkt."),
    ("was bist du?", "Ich bin ein lokales KI-Modell, das kurze hilfreiche Antworten geben soll."),
    ("was ist eine ki?", "Eine KI ist ein Computersystem, das Muster in Daten nutzt, um Aufgaben wie Antworten, Erkennen oder Planen zu unterstützen."),
    ("erkläre ki einfach", "KI bedeutet, dass ein Programm aus Beispielen lernt und daraus passende Ausgaben erzeugt."),
    ("was ist deutsch?", "Deutsch ist eine Sprache. Sie wird unter anderem in Deutschland, Österreich und der Schweiz gesprochen."),
    ("was ist deutschland?", "Deutschland ist ein Land in Mitteleuropa. Die Hauptstadt ist Berlin."),
    ("was ist berlin?", "Berlin ist die Hauptstadt Deutschlands."),
    ("was ist eine sprache?", "Eine Sprache ist ein System aus Wörtern und Regeln, mit dem Menschen Informationen austauschen."),
    ("antworte kurz: was ist wasser?", "Wasser ist eine chemische Verbindung aus Wasserstoff und Sauerstoff."),
    ("was ist strom?", "Strom ist die Bewegung elektrischer Ladung, die zum Beispiel Geräte mit Energie versorgt."),
    ("was ist ein computer?", "Ein Computer ist eine Maschine, die Daten verarbeitet und Programme ausführt."),
    ("was ist lernen?", "Lernen bedeutet, Wissen oder Fähigkeiten durch Erfahrung, Übung oder Erklärung aufzubauen."),
    ("was ist training bei einer ki?", "Training bedeutet, dass ein Modell viele Beispiele sieht und seine Gewichte anpasst."),
    ("was ist ein modell?", "Ein Modell ist eine vereinfachte Darstellung oder ein System, das Muster nutzt, um Vorhersagen oder Antworten zu erzeugen."),
    ("was bedeutet validierung?", "Validierung prüft mit getrennten Daten, ob ein Modell auch außerhalb der Trainingsbeispiele sinnvoll reagiert."),
    ("was bedeutet overfitting?", "Overfitting bedeutet, dass ein Modell Trainingsbeispiele auswendig lernt, aber schlecht verallgemeinert."),
    ("warum sind saubere trainingsdaten wichtig?", "Saubere Trainingsdaten helfen dem Modell, gewünschtes Antwortverhalten statt Fehler, Wiederholungen oder Metatexte zu lernen."),
    ("antworte ohne debugtext", "Verstanden. Ich antworte direkt und ohne Debugtext."),
    ("bleib beim thema", "Ja. Ich bleibe beim Thema und antworte knapp."),
    ("gib eine kurze erklärung", "Gern. Ich erkläre es kurz und verständlich."),
    ("was ist ein neuronales netz?", "Ein neuronales Netz ist ein Modell aus vielen verbundenen Recheneinheiten, das Muster in Daten lernen kann."),
    ("was ist ein datensatz?", "Ein Datensatz ist eine Sammlung von Beispielen, die zum Trainieren, Prüfen oder Analysieren verwendet wird."),
    ("was bedeutet batch?", "Ein Batch ist eine kleine Gruppe von Trainingsbeispielen, die gemeinsam verarbeitet wird."),
    ("was ist eine epoche?", "Eine Epoche bedeutet, dass das Training einmal über den gesamten Trainingsdatensatz gelaufen ist."),
    ("was ist eine learning rate?", "Die Learning Rate bestimmt, wie stark ein Modell seine Gewichte bei jedem Trainingsschritt verändert."),
    ("was ist ein checkpoint?", "Ein Checkpoint ist ein gespeicherter Modellstand, den man später weiterverwenden oder testen kann."),
    ("was ist ein decoder?", "Ein Decoder erzeugt aus dem aktuellen Modellzustand Schritt für Schritt die nächste Ausgabe."),
    ("was ist deutschlands hauptstadt?", "Die Hauptstadt Deutschlands ist Berlin."),
    ("nenn drei deutsche wörter", "Drei deutsche Wörter sind Haus, Wasser und Lernen."),
    ("formuliere freundlich", "Gern, ich formuliere die Antwort freundlich und klar."),
    ("was ist mathematik?", "Mathematik beschäftigt sich mit Zahlen, Formen, Strukturen und logischem Denken."),
    ("was ist wissenschaft?", "Wissenschaft versucht, Fragen mit Beobachtung, Logik und überprüfbaren Methoden zu beantworten."),
    ("was ist energie?", "Energie beschreibt die Fähigkeit, Arbeit zu verrichten, Bewegung zu erzeugen oder Wärme abzugeben."),
    ("was ist ein algorithmus?", "Ein Algorithmus ist eine klare Schrittfolge, mit der ein Problem gelöst wird."),
    ("was ist ein beispiel?", "Ein Beispiel zeigt einen konkreten Fall, an dem man eine Regel oder Idee besser versteht."),
    ("was ist ein satz?", "Ein Satz ist eine sprachliche Einheit, die meist eine vollständige Aussage oder Frage bildet."),
    ("was ist eine frage?", "Eine Frage ist eine Äußerung, mit der man eine Information erhalten möchte."),
]


def write_status(**payload: object) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATUS.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def clean_text(value: object) -> str:
    text = str(value or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def norm_key(prompt: str, completion: str) -> str:
    return re.sub(r"\s+", " ", f"{prompt}\n{completion}".casefold()).strip()


def has_german_hint(text: str) -> bool:
    low = f" {text.casefold()} "
    return any(h in low for h in GERMAN_HINTS)


def bad_reason(prompt: str, completion: str) -> str | None:
    text = f"{prompt}\n{completion}"
    low = text.casefold()
    if not (12 <= len(prompt) <= 260):
        return "prompt_length"
    if not (18 <= len(completion) <= 700):
        return "completion_length"
    if not has_german_hint(text):
        return "not_german_enough"
    if len(re.findall(r"[{}<>;]", completion)) >= 8:
        return "code_or_markup_heavy"
    if completion.count("\n") > 6:
        return "too_many_lines"
    for pattern in BAD_PATTERNS:
        if re.search(pattern, low):
            return "bad_pattern"
    return None


def iter_jsonl_pairs(paths: Iterable[Path]) -> Iterable[dict[str, str]]:
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            prompt = clean_text(obj.get("prompt") or obj.get("instruction") or obj.get("question"))
            completion = clean_text(obj.get("completion") or obj.get("response") or obj.get("answer") or obj.get("output"))
            if prompt and completion:
                yield {"prompt": prompt, "completion": completion, "source": str(obj.get("source") or path.name)}


def build_dataset() -> dict[str, object]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(RANDOM_SEED)
    accepted: list[dict[str, str]] = []
    rejected: dict[str, int] = {}
    seen: set[str] = set()

    for prompt, completion in SEED_SAMPLES:
        pair = {"prompt": clean_text(prompt), "completion": clean_text(completion), "source": "local_seed_basics"}
        seen.add(norm_key(pair["prompt"], pair["completion"]))
        accepted.append(pair)

    candidates = list(iter_jsonl_pairs(SOURCE_PATHS))
    rng.shuffle(candidates)
    source_counts: dict[str, int] = {"local_seed_basics": len(accepted)}
    for pair in candidates:
        prompt = pair["prompt"]
        completion = pair["completion"]
        key = norm_key(prompt, completion)
        if key in seen:
            rejected["duplicate"] = rejected.get("duplicate", 0) + 1
            continue
        reason = bad_reason(prompt, completion)
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
            continue
        seen.add(key)
        accepted.append(pair)
        src = pair.get("source", "unknown")
        source_counts[src] = source_counts.get(src, 0) + 1
        if len(accepted) >= TRAIN_TARGET + VAL_TARGET:
            break

    if len(accepted) < TRAIN_TARGET + VAL_TARGET:
        raise RuntimeError(f"Nur {len(accepted)} saubere Samples gefunden, brauche {TRAIN_TARGET + VAL_TARGET}.")

    train = accepted[:TRAIN_TARGET]
    val = accepted[TRAIN_TARGET : TRAIN_TARGET + VAL_TARGET]
    write_jsonl(TRAIN_PATH, train)
    write_jsonl(VAL_PATH, val)
    audit = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_samples": len(train),
        "validation_samples": len(val),
        "seed_samples": len(SEED_SAMPLES),
        "source_paths": [str(p) for p in SOURCE_PATHS],
        "source_counts": source_counts,
        "rejected": rejected,
        "train_path": str(TRAIN_PATH),
        "validation_path": str(VAL_PATH),
    }
    AUDIT_PATH.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps({"prompt": row["prompt"], "completion": row["completion"], "source": row["source"]}, ensure_ascii=False) + "\n")


def native_answer(engine: K3QNativeEngine, prompt: str, max_new: int = 220) -> str:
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
        repetition_penalty=1.05,
        no_repeat_ngram_size=6,
        eos_id=engine.tokenizer.eos_id,
        device=engine.device,
        stop_sequences=stop_sequences,
    )
    return engine._clean_generated_answer(engine.tokenizer.decode(produced))


def run_smoke(cfg: K3QNativeConfig) -> list[dict[str, str]]:
    engine = K3QNativeEngine(cfg)
    prompts = [
        "hallo",
        "was ist eine ki?",
        "was ist deutsch?",
        "was ist deutschland?",
        "was ist ein computer?",
        "warum sind saubere trainingsdaten wichtig?",
        "antworte ohne debugtext",
        "was bedeutet overfitting?",
    ]
    results = []
    for prompt in prompts:
        results.append({"prompt": prompt, "answer": native_answer(engine, prompt)})
    return results


def main() -> None:
    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_status(state="building_dataset", message="Sauberes 2k-SFT-Dataset wird gebaut")
    audit = build_dataset()

    cfg = K3QNativeConfig.from_file(CONFIG)
    cfg.root_dir = str(ROOT)
    cfg.max_train_steps = 400
    cfg.batch_size = 8
    cfg.epochs = 2
    cfg.learning_rate = 0.0015
    cfg.auto_antiphase_ratio = 0.0

    write_status(state="reset", message="Alter Overfit-/Trainingsstand wird geloescht")
    reset = reset_learned_state(cfg, include_replay=True, include_autoeval=True)

    write_status(state="prepare", message="2k Train + 200 Validation werden vorbereitet")
    prep = prepare_files([TRAIN_PATH, VAL_PATH], cfg)

    write_status(
        state="training",
        message="Clean-2k-SFT-Training laeuft",
        steps=cfg.max_train_steps,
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
        resume=False,
        archive_replay=True,
    )

    write_status(state="autoeval", message="AutoEval laeuft")
    autoeval = run_auto_evaluation(cfg)

    write_status(state="smoke", message="Feste Chat-Proben laufen")
    smoke = run_smoke(cfg)

    elapsed = time.perf_counter() - started
    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": elapsed,
        "dataset_audit": audit,
        "reset": reset,
        "prepare_message": prep.message,
        "train_message": train.message,
        "trained_steps": train.trained_steps,
        "last_loss": train.loss,
        "eval_score": train.eval_score,
        "autoeval_score": autoeval.overall_score,
        "autoeval_response_score": autoeval.response_score,
        "autoeval_safety_score": autoeval.safety_score,
        "autoeval_pass_rate": sum(1 for c in autoeval.cases if c.passed) / max(1, len(autoeval.cases)),
        "autoeval_report": autoeval.artifacts,
        "smoke": smoke,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Clean 2k SFT Stage",
        "",
        f"Erstellt: `{report['created_at']}`",
        f"Dauer: `{elapsed:.1f}s`",
        f"Train: `{TRAIN_PATH}`",
        f"Validation: `{VAL_PATH}`",
        f"Samples: `{audit['train_samples']}` train / `{audit['validation_samples']}` validation",
        f"Steps: `{train.trained_steps}`",
        f"Last Loss: `{train.loss:.4f}`",
        f"Mini-Eval Score: `{train.eval_score:.3f}`",
        f"AutoEval: `{autoeval.overall_score:.3f}`",
        f"AutoEval Response: `{autoeval.response_score:.3f}`",
        f"AutoEval Safety: `{autoeval.safety_score:.3f}`",
        "",
        "## Smoke",
    ]
    for row in smoke:
        lines.append(f"- `{row['prompt']}` -> {row['answer'][:400]}")
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    write_status(
        state="done",
        message="Clean-2k-SFT-Stufe abgeschlossen",
        trained_steps=train.trained_steps,
        last_loss=train.loss,
        autoeval_score=autoeval.overall_score,
        elapsed_sec=elapsed,
        report=str(REPORT_MD),
    )
    print(json.dumps({"state": "done", "steps": train.trained_steps, "loss": train.loss, "autoeval": autoeval.overall_score, "report": str(REPORT_MD)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
