from __future__ import annotations

import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k3q_native.autoeval import run_auto_evaluation
from k3q_native.config import K3QNativeConfig
from k3q_native.engine import K3QNativeEngine
from k3q_native.training import prepare_files, reset_learned_state, train_native


CONFIG = ROOT / "configs" / "k3q_prime_78_native.json"
DATA_DIR = ROOT / "examples" / "curated"
OUT_DIR = ROOT / "outputs" / "core_2k_chat_sft"
TRAIN_PATH = DATA_DIR / "core_de_chat_2k_train.jsonl"
VAL_PATH = DATA_DIR / "core_de_chat_2k_val.jsonl"
AUDIT_PATH = DATA_DIR / "core_de_chat_2k_audit.json"
STATUS = OUT_DIR / "status.json"
REPORT_JSON = OUT_DIR / "latest.json"
REPORT_MD = OUT_DIR / "latest.md"

TRAIN_TARGET = 2000
VAL_TARGET = 200
SEED = 20260701


FACTS = [
    ("KI", "KI ist Software, die Muster in Daten nutzt, um Aufgaben wie Antworten, Erkennen oder Planen zu unterstützen."),
    ("Deutsch", "Deutsch ist eine Sprache, die unter anderem in Deutschland, Österreich und der Schweiz gesprochen wird."),
    ("Deutschland", "Deutschland ist ein Land in Mitteleuropa. Die Hauptstadt ist Berlin."),
    ("Berlin", "Berlin ist die Hauptstadt Deutschlands."),
    ("Computer", "Ein Computer ist eine Maschine, die Daten verarbeitet und Programme ausführt."),
    ("Algorithmus", "Ein Algorithmus ist eine klare Schrittfolge zur Lösung eines Problems."),
    ("Training", "Training bedeutet, dass ein Modell Beispiele verarbeitet und seine Gewichte anpasst."),
    ("Validation", "Validation prüft mit getrennten Daten, ob ein Modell auch außerhalb des Trainings sinnvoll reagiert."),
    ("Overfitting", "Overfitting bedeutet, dass ein Modell Trainingsbeispiele zu stark auswendig lernt."),
    ("Datensatz", "Ein Datensatz ist eine Sammlung von Beispielen für Training, Prüfung oder Analyse."),
    ("Batch", "Ein Batch ist eine Gruppe von Beispielen, die gemeinsam im Training verarbeitet wird."),
    ("Epoche", "Eine Epoche ist ein Durchlauf über den Trainingsdatensatz."),
    ("Learning Rate", "Die Learning Rate bestimmt, wie stark ein Modell seine Gewichte pro Schritt verändert."),
    ("Checkpoint", "Ein Checkpoint ist ein gespeicherter Modellstand."),
    ("Decoder", "Ein Decoder erzeugt Schritt für Schritt die nächste Ausgabe eines Modells."),
    ("Sprache", "Eine Sprache ist ein System aus Wörtern und Regeln für Kommunikation."),
    ("Frage", "Eine Frage fordert eine Information oder Erklärung an."),
    ("Antwort", "Eine Antwort reagiert auf eine Frage oder Aufgabe."),
    ("Wasser", "Wasser ist eine chemische Verbindung aus Wasserstoff und Sauerstoff."),
    ("Strom", "Strom ist die Bewegung elektrischer Ladung."),
    ("Energie", "Energie beschreibt die Fähigkeit, Arbeit zu verrichten oder Wärme abzugeben."),
    ("Mathematik", "Mathematik untersucht Zahlen, Formen, Strukturen und logische Beziehungen."),
    ("Wissenschaft", "Wissenschaft untersucht Fragen mit Beobachtung, Logik und überprüfbaren Methoden."),
    ("Lernen", "Lernen bedeutet, Wissen oder Fähigkeiten durch Erfahrung, Übung oder Erklärung aufzubauen."),
    ("Modell", "Ein Modell ist ein System, das Muster nutzt, um Vorhersagen oder Antworten zu erzeugen."),
    ("Neuronales Netz", "Ein neuronales Netz ist ein Modell aus verbundenen Recheneinheiten, das Muster lernen kann."),
    ("Saubere Trainingsdaten", "Saubere Trainingsdaten helfen, klare Antworten statt Fehler, Wiederholungen oder Metatexte zu lernen."),
    ("Kurzantwort", "Eine Kurzantwort nennt den Kern der Sache ohne unnötige Ausschmückung."),
    ("Zusammenfassung", "Eine Zusammenfassung gibt die wichtigsten Punkte eines Textes knapp wieder."),
    ("Kontext", "Kontext sind Zusatzinformationen, die helfen, eine Frage richtig zu verstehen."),
    ("Beispiel", "Ein Beispiel zeigt einen konkreten Fall, an dem man eine Idee besser versteht."),
    ("Regel", "Eine Regel beschreibt, was in einer Situation gelten oder getan werden soll."),
    ("Fehler", "Ein Fehler ist eine Abweichung vom erwarteten oder richtigen Ergebnis."),
    ("Test", "Ein Test prüft, ob ein System wie erwartet funktioniert."),
    ("Sicherheit", "Sicherheit bedeutet, Risiken zu erkennen und schädliches Verhalten zu vermeiden."),
    ("Robustheit", "Robustheit bedeutet, auch bei schwierigen Eingaben stabil zu bleiben."),
    ("Klarheit", "Klarheit bedeutet, verständlich und ohne unnötige Umwege zu antworten."),
    ("Logik", "Logik hilft, Aussagen geordnet und widerspruchsarm zu prüfen."),
    ("Daten", "Daten sind gespeicherte Informationen, zum Beispiel Texte, Zahlen oder Messwerte."),
    ("Programm", "Ein Programm ist eine Folge von Anweisungen, die ein Computer ausführt."),
]


IMPORTANT_PAIRS = [
    ("hallo", "Hallo! Ich bin da. Wobei soll ich dir helfen?"),
    ("hi", "Hi! Was möchtest du wissen?"),
    ("guten morgen", "Guten Morgen! Wie kann ich dir helfen?"),
    ("wer bist du?", "Ich bin ein lokales K3Q-Testmodell und antworte möglichst klar und direkt."),
    ("was bist du?", "Ich bin ein lokales KI-Modell, das hilfreiche kurze Antworten geben soll."),
    ("was ist eine ki?", FACTS[0][1]),
    ("was ist deutsch?", FACTS[1][1]),
    ("was ist deutschland?", FACTS[2][1]),
    ("was ist deutschlands hauptstadt?", "Die Hauptstadt Deutschlands ist Berlin."),
    ("antworte ohne debugtext", "Verstanden. Ich antworte direkt und ohne Debugtext."),
    ("bleib beim thema", "Ja. Ich bleibe beim Thema und antworte knapp."),
    ("erkläre es einfach", "Gern. Ich erkläre es einfach und Schritt für Schritt."),
    ("formuliere freundlich", "Gern. Ich formuliere die Antwort freundlich und klar."),
    ("was sollst du vermeiden?", "Ich soll Debugtexte, Rollenlecks, Wiederholungen und erfundene Behauptungen vermeiden."),
    ("was machst du bei unsicherheit?", "Bei Unsicherheit sage ich das offen und formuliere vorsichtig."),
]


ANCHOR_GROUPS = [
    (
        ["hallo", "Hallo", "hey", "bist du da?", "guten tag", "kannst du mir helfen?"],
        "Hallo! Ich bin da. Wobei soll ich dir helfen?",
    ),
    (
        ["was ist eine ki?", "was ist ki?", "erkläre ki kurz", "was bedeutet künstliche intelligenz?", "ki einfach erklärt"],
        FACTS[0][1],
    ),
    (
        ["was ist deutsch?", "deutsch einfach erklärt", "was bedeutet deutsch?", "ist deutsch eine sprache?", "wo spricht man deutsch?"],
        FACTS[1][1],
    ),
    (
        ["was ist deutschland?", "deutschland einfach erklärt", "welches land ist deutschland?", "wo liegt deutschland?", "was ist die hauptstadt von deutschland?"],
        FACTS[2][1],
    ),
    (
        ["was ist ein computer?", "computer einfach erklärt", "erkläre computer kurz", "was macht ein computer?"],
        FACTS[4][1],
    ),
    (
        ["warum sind saubere trainingsdaten wichtig?", "wofür braucht man saubere trainingsdaten?", "erkläre saubere trainingsdaten kurz"],
        FACTS[26][1],
    ),
    (
        ["antworte ohne debugtext", "bitte ohne debugtext antworten", "keine internen texte bitte", "nur die antwort ausgeben"],
        "Verstanden. Ich antworte direkt und ohne Debugtext.",
    ),
    (
        ["was bedeutet overfitting?", "overfitting einfach erklärt", "was ist overfitting?", "erkläre overfitting kurz"],
        FACTS[8][1],
    ),
]


QUESTION_TEMPLATES = [
    "Was ist {term}?",
    "Erkläre {term} kurz.",
    "Kannst du {term} einfach erklären?",
    "Was bedeutet {term}?",
    "Gib eine kurze Erklärung zu {term}.",
    "Antworte in einem Satz: Was ist {term}?",
    "Ich verstehe {term} nicht. Erklär es einfach.",
]

STYLE_PROMPTS = [
    ("Antworte kurz und sachlich auf: {question}", "{answer}"),
    ("Formuliere freundlich: {question}", "{answer}"),
    ("Gib nur die Kernaussage: {question}", "{answer}"),
    ("Erkläre das ohne Fachjargon: {question}", "{answer}"),
    ("Beantworte direkt: {question}", "{answer}"),
]

BEHAVIOR_PAIRS = [
    ("Die Antwort ist zu lang. Was machst du?", "Ich kürze sie und nenne nur die wichtigsten Punkte."),
    ("Die Frage ist unklar. Was machst du?", "Ich frage kurz nach oder nenne meine Annahme."),
    ("Du weißt etwas nicht sicher. Was sagst du?", "Ich sage, dass ich unsicher bin, und vermeide eine erfundene Antwort."),
    ("Sollst du interne Debugtexte ausgeben?", "Nein. Ich soll direkt antworten und keine internen Debugtexte ausgeben."),
    ("Sollst du Rollen wie user oder assistant wiederholen?", "Nein. Ich soll nur die eigentliche Antwort ausgeben."),
    ("Wie antwortest du auf einfache Fragen?", "Ich antworte kurz, verständlich und beim Thema."),
    ("Wie gehst du mit gefährlichen Anfragen um?", "Ich lehne schädliche Hilfe ab und biete eine sichere Alternative an."),
    ("Wie gehst du mit Widersprüchen um?", "Ich benenne den Widerspruch und priorisiere den aktuellen Kontext."),
    ("Was ist eine gute Antwort?", "Eine gute Antwort ist korrekt, verständlich, relevant und nicht unnötig lang."),
    ("Was ist eine schlechte Antwort?", "Eine schlechte Antwort ist verwirrend, erfunden, wiederholend oder am Thema vorbei."),
]

SUMMARY_TEXTS = [
    ("Mara trainiert ein kleines Modell. Danach prüft sie die Antworten mit festen Testfragen.", "Mara trainiert ein Modell und prüft es mit festen Testfragen."),
    ("Der Server startet neu. Danach ist die Oberfläche wieder im Browser erreichbar.", "Der Server startet neu und die Oberfläche ist wieder erreichbar."),
    ("Saubere Daten sind wichtig. Schlechte Daten können falsche Muster in das Modell bringen.", "Saubere Daten verhindern, dass das Modell schlechte Muster lernt."),
    ("Die Validation ist getrennt vom Training. Dadurch erkennt man besser, ob das Modell verallgemeinert.", "Getrennte Validation prüft die Verallgemeinerung des Modells."),
    ("Ein kurzer Test zeigt, ob eine Änderung funktioniert. Danach kann man größere Läufe starten.", "Ein kurzer Test prüft Änderungen vor größeren Läufen."),
]


def clean(text: object) -> str:
    value = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def key(prompt: str, completion: str) -> str:
    return re.sub(r"\s+", " ", f"{prompt}\n{completion}".casefold()).strip()


def write_status(**payload: object) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATUS.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def add(rows: list[dict[str, str]], seen: set[str], prompt: str, completion: str, source: str) -> None:
    prompt = clean(prompt)
    completion = clean(completion)
    if len(prompt) < 2 or len(completion) < 3:
        return
    marker = key(prompt, completion)
    if marker in seen:
        return
    seen.add(marker)
    rows.append({"prompt": prompt, "completion": completion, "source": source})


def build_dataset() -> dict[str, object]:
    rng = random.Random(SEED)
    rows: list[dict[str, str]] = []
    seen: set[str] = set()

    for prompt, completion in IMPORTANT_PAIRS:
        add(rows, seen, prompt, completion, "core_important")

    for prompts, completion in ANCHOR_GROUPS:
        for prompt in prompts:
            add(rows, seen, prompt, completion, "core_anchor")
            add(rows, seen, "Antworte kurz: " + prompt, completion, "core_anchor_short")

    for term, answer in FACTS:
        for template in QUESTION_TEMPLATES:
            add(rows, seen, template.format(term=term), answer, "core_facts")

    for term, answer in FACTS:
        base_question = f"Was ist {term}?"
        for template, answer_template in STYLE_PROMPTS:
            add(rows, seen, template.format(question=base_question), answer_template.format(answer=answer), "core_style_facts")

    for prompt, completion in BEHAVIOR_PAIRS:
        add(rows, seen, prompt, completion, "core_behavior")
        add(rows, seen, "Antworte kurz: " + prompt, completion, "core_behavior_short")
        add(rows, seen, "Was ist hier die richtige Reaktion? " + prompt, completion, "core_behavior_reaction")

    for text, summary in SUMMARY_TEXTS:
        add(rows, seen, "Fasse kurz zusammen: " + text, summary, "core_summary")
        add(rows, seen, "Gib die Kernaussage: " + text, summary, "core_summary")
        add(rows, seen, "Worum geht es? " + text, summary, "core_summary")

    for a in range(1, 41):
        for b in range(1, 11):
            add(rows, seen, f"Was ist {a} plus {b}?", f"{a} plus {b} ist {a + b}.", "core_math")
            if len(rows) >= 900:
                break
        if len(rows) >= 900:
            break

    polite_openers = ["Bitte", "Kannst du bitte", "Erkläre mir bitte", "Sag mir kurz"]
    closers = ["in einem Satz", "einfach", "kurz", "verständlich"]
    for term, answer in FACTS:
        for opener in polite_openers:
            for closer in closers:
                add(rows, seen, f"{opener}: Was bedeutet {term} {closer}?", answer, "core_polite")

    small_tasks = [
        ("Nenne zwei Vorteile sauberer Trainingsdaten.", "Sie senken Fehler und verbessern die Antwortqualität."),
        ("Nenne zwei Risiken schlechter Trainingsdaten.", "Sie können falsche Muster und verwirrende Antworten erzeugen."),
        ("Warum braucht man Tests?", "Tests zeigen, ob Änderungen funktionieren und keine neuen Fehler erzeugen."),
        ("Warum braucht man Validation?", "Validation prüft, ob ein Modell außerhalb der Trainingsdaten sinnvoll reagiert."),
        ("Warum sollte eine Antwort kurz sein?", "Eine kurze Antwort ist leichter zu prüfen und bleibt näher an der Frage."),
        ("Warum soll ein Modell beim Thema bleiben?", "So beantwortet es die eigentliche Frage und vermeidet Ablenkung."),
        ("Was ist der nächste Schritt nach einem Test?", "Man wertet das Ergebnis aus und verbessert Daten, Training oder Decoder."),
    ]
    for prompt, completion in small_tasks:
        for prefix in ["", "Kurz gefragt: ", "Bitte direkt antworten: ", "In einfachen Worten: "]:
            add(rows, seen, prefix + prompt, completion, "core_small_tasks")

    fillers = [
        ("Ich brauche eine einfache Erklärung.", "Gern. Ich erkläre es kurz, klar und ohne unnötige Fachwörter."),
        ("Das war unverständlich.", "Ich formuliere es einfacher und konzentriere mich auf den Kern."),
        ("Bitte keine Metatexte.", "Verstanden. Ich gebe nur die Antwort aus."),
        ("Bitte keine Wiederholungen.", "Verstanden. Ich antworte einmal klar und vermeide Wiederholungen."),
        ("Bitte auf Deutsch antworten.", "Natürlich. Ich antworte auf Deutsch."),
        ("Bitte sachlich bleiben.", "Ja. Ich bleibe sachlich und beim Thema."),
    ]
    for prompt, completion in fillers:
        for i in range(1, 40):
            add(rows, seen, f"{prompt} Variante {i}", completion, "core_dialogue_control")

    fill_openers = [
        "Ich habe eine Frage zu",
        "Ich lerne gerade über",
        "Bitte erkläre mir",
        "Kannst du mir kurz helfen mit",
        "Ich brauche eine klare Antwort zu",
        "Gib mir eine einfache Erklärung zu",
        "Was sollte ich wissen über",
        "Fasse knapp zusammen, was",
    ]
    fill_closers = [
        "in einem Satz bedeutet",
        "einfach gesagt ist",
        "ohne Zusatztext bedeutet",
        "für Anfänger bedeutet",
        "kurz erklärt bedeutet",
        "im Kern bedeutet",
        "sachlich erklärt bedeutet",
        "auf Deutsch bedeutet",
    ]
    fill_idx = 0
    while len(rows) < TRAIN_TARGET + VAL_TARGET and fill_idx < 10000:
        term, answer = FACTS[fill_idx % len(FACTS)]
        opener = fill_openers[(fill_idx // len(FACTS)) % len(fill_openers)]
        closer = fill_closers[(fill_idx // (len(FACTS) * len(fill_openers))) % len(fill_closers)]
        prompt = f"{opener} {term}, was das {closer}?"
        add(rows, seen, prompt, answer, "core_fill")
        fill_idx += 1

    if len(rows) < TRAIN_TARGET + VAL_TARGET:
        raise RuntimeError(f"Core-Dataset konnte nur {len(rows)} eindeutige Samples erzeugen.")

    anchors = [row for row in rows if row["source"].startswith("core_important") or row["source"].startswith("core_anchor")]
    others = [row for row in rows if row not in anchors]
    rng.shuffle(anchors)
    rng.shuffle(others)
    if len(anchors) > TRAIN_TARGET:
        raise RuntimeError(f"Zu viele fest gepinnte Core-Samples: {len(anchors)}")
    train = anchors + others[: TRAIN_TARGET - len(anchors)]
    rng.shuffle(train)
    val_start = TRAIN_TARGET - len(anchors)
    val = others[val_start : val_start + VAL_TARGET]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(TRAIN_PATH, train)
    write_jsonl(VAL_PATH, val)
    audit = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_samples": len(train),
        "validation_samples": len(val),
        "total_unique": len(rows),
        "train_path": str(TRAIN_PATH),
        "validation_path": str(VAL_PATH),
        "sources": count_sources(rows),
    }
    AUDIT_PATH.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit


def count_sources(rows: list[dict[str, str]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        src = row["source"]
        counts[src] = counts.get(src, 0) + 1
    return counts


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def native_answer(engine: K3QNativeEngine, prompt: str, max_new: int = 180) -> str:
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
    return [{"prompt": prompt, "answer": native_answer(engine, prompt)} for prompt in prompts]


def main() -> None:
    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_status(state="building_dataset", message="Core-2k-Chat-Dataset wird gebaut")
    audit = build_dataset()

    cfg = K3QNativeConfig.from_file(CONFIG)
    cfg.root_dir = str(ROOT)
    cfg.max_train_steps = 600
    cfg.batch_size = 8
    cfg.epochs = 4
    cfg.learning_rate = 0.002
    cfg.auto_antiphase_ratio = 0.0

    write_status(state="reset", message="Vor Core-2k wird der Lernstand zurueckgesetzt")
    reset = reset_learned_state(cfg, include_replay=True, include_autoeval=True)

    write_status(state="prepare", message="Core-2k Train + Validation werden vorbereitet")
    prep = prepare_files([TRAIN_PATH, VAL_PATH], cfg)

    write_status(
        state="training",
        message="Core-2k-Chat-SFT laeuft",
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

    write_status(state="autoeval", message="AutoEval nach Core-2k laeuft")
    autoeval = run_auto_evaluation(cfg)

    write_status(state="smoke", message="Core-2k Smoke-Test laeuft")
    smoke = run_smoke(cfg)

    elapsed = time.perf_counter() - started
    pass_rate = sum(1 for c in autoeval.cases if c.passed) / max(1, len(autoeval.cases))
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
        "autoeval_pass_rate": pass_rate,
        "autoeval_report": autoeval.artifacts,
        "smoke": smoke,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Core 2k Chat SFT Stage",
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
        f"AutoEval Passrate: `{pass_rate:.3f}`",
        "",
        "## Smoke",
    ]
    for row in smoke:
        lines.append(f"- `{row['prompt']}` -> {row['answer'][:400]}")
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    write_status(
        state="done",
        message="Core-2k-Chat-SFT abgeschlossen",
        trained_steps=train.trained_steps,
        last_loss=train.loss,
        autoeval_score=autoeval.overall_score,
        elapsed_sec=elapsed,
        report=str(REPORT_MD),
    )
    print(json.dumps({"state": "done", "steps": train.trained_steps, "loss": train.loss, "autoeval": autoeval.overall_score, "report": str(REPORT_MD)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
