from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


DATA_DIR = ROOT / "examples" / "curated"
TRAIN_PATH = DATA_DIR / "german_core_v2_train.jsonl"
VAL_PATH = DATA_DIR / "german_core_v2_val.jsonl"
AUDIT_PATH = DATA_DIR / "german_core_v2_audit.json"
DEFAULT_TRAIN_TARGET = 10000
DEFAULT_VAL_TARGET = 1000
SEED = 20260702


FACTS: list[tuple[str, str]] = [
    ("KI", "KI ist Software, die Muster in Daten nutzt, um Aufgaben wie Antworten, Erkennen oder Planen zu unterstützen."),
    ("künstliche Intelligenz", "Künstliche Intelligenz beschreibt Systeme, die aus Daten Muster lernen und daraus Entscheidungen oder Antworten ableiten."),
    ("Generalisierung", "Generalisierung bedeutet, dass ein Modell auch bei neuen, nicht auswendig gelernten Beispielen sinnvoll reagiert."),
    ("Training", "Training bedeutet, dass ein Modell Beispiele verarbeitet und seine Gewichte anpasst."),
    ("SFT", "SFT ist überwachtes Feintuning mit Beispiel-Prompts und gewünschten Antworten."),
    ("Validation", "Validation prüft mit getrennten Daten, ob ein Modell außerhalb des Trainings stabil bleibt."),
    ("Test", "Ein Test prüft, ob ein System wie erwartet funktioniert."),
    ("Checkpoint", "Ein Checkpoint ist ein gespeicherter Modellstand, den man später laden oder weitertrainieren kann."),
    ("Decoder", "Ein Decoder erzeugt aus dem Modellzustand Schritt für Schritt die nächste Ausgabe."),
    ("Prompt", "Ein Prompt ist die Eingabe oder Aufgabe, auf die ein Modell antworten soll."),
    ("Kontext", "Kontext sind Zusatzinformationen, die helfen, eine Frage richtig zu verstehen."),
    ("Overfitting", "Overfitting bedeutet, dass ein Modell Trainingsbeispiele zu stark auswendig lernt und schlechter verallgemeinert."),
    ("Underfitting", "Underfitting bedeutet, dass ein Modell die Muster der Daten noch nicht ausreichend gelernt hat."),
    ("Learning Rate", "Die Learning Rate bestimmt, wie stark ein Modell seine Gewichte pro Trainingsschritt verändert."),
    ("Batch", "Ein Batch ist eine Gruppe von Beispielen, die gemeinsam im Training verarbeitet wird."),
    ("Epoche", "Eine Epoche ist ein Durchlauf über den Trainingsdatensatz."),
    ("Datensatz", "Ein Datensatz ist eine Sammlung von Beispielen für Training, Prüfung oder Analyse."),
    ("Trainingsdaten", "Trainingsdaten sind Beispiele, aus denen ein Modell sein Verhalten lernt."),
    ("saubere Trainingsdaten", "Saubere Trainingsdaten helfen, klare Antworten statt Fehler, Wiederholungen oder Metatexte zu lernen."),
    ("Datenqualität", "Datenqualität beschreibt, wie korrekt, passend, konsistent und nützlich Daten für eine Aufgabe sind."),
    ("Poisoning", "Poisoning ist das Einschleusen schädlicher oder irreführender Daten in ein Training."),
    ("Safety", "Safety bedeutet, Risiken zu erkennen, schädliche Inhalte zu vermeiden und sichere Alternativen anzubieten."),
    ("Robustheit", "Robustheit bedeutet, auch bei schwierigen oder ungewohnten Eingaben stabil zu bleiben."),
    ("Klarheit", "Klarheit bedeutet, verständlich und ohne unnötige Umwege zu antworten."),
    ("Deutsch", "Deutsch ist eine Sprache, die unter anderem in Deutschland, Österreich und der Schweiz gesprochen wird."),
    ("Deutschland", "Deutschland ist ein Land in Mitteleuropa. Die Hauptstadt ist Berlin."),
    ("Berlin", "Berlin ist die Hauptstadt Deutschlands."),
    ("Österreich", "Österreich ist ein Land in Mitteleuropa. Die Hauptstadt ist Wien."),
    ("Schweiz", "Die Schweiz ist ein Land in Europa mit mehreren Amtssprachen."),
    ("Europa", "Europa ist ein Kontinent mit vielen Ländern, Sprachen und Kulturen."),
    ("Sprache", "Eine Sprache ist ein System aus Wörtern und Regeln für Kommunikation."),
    ("Grammatik", "Grammatik beschreibt die Regeln, nach denen Wörter zu sinnvollen Sätzen verbunden werden."),
    ("Wort", "Ein Wort ist eine sprachliche Einheit mit einer Bedeutung oder Funktion."),
    ("Satz", "Ein Satz ist eine sprachliche Einheit, die meist eine vollständige Aussage oder Frage bildet."),
    ("Frage", "Eine Frage fordert eine Information oder Erklärung an."),
    ("Antwort", "Eine Antwort reagiert auf eine Frage oder Aufgabe."),
    ("Zusammenfassung", "Eine Zusammenfassung gibt die wichtigsten Punkte eines Textes knapp wieder."),
    ("Beispiel", "Ein Beispiel zeigt einen konkreten Fall, an dem man eine Idee besser versteht."),
    ("Regel", "Eine Regel beschreibt, was in einer Situation gelten oder getan werden soll."),
    ("Fehler", "Ein Fehler ist eine Abweichung vom erwarteten oder richtigen Ergebnis."),
    ("Computer", "Ein Computer ist eine Maschine, die Daten verarbeitet und Programme ausführt."),
    ("Betriebssystem", "Ein Betriebssystem verwaltet Hardware, Programme, Dateien und grundlegende Funktionen eines Computers."),
    ("Programm", "Ein Programm ist eine Folge von Anweisungen, die ein Computer ausführt."),
    ("Algorithmus", "Ein Algorithmus ist eine klare Schrittfolge zur Lösung eines Problems."),
    ("Tastatur", "Eine Tastatur ist ein Eingabegerät mit Tasten, mit dem man Text und Befehle eingibt."),
    ("Maus", "Eine Maus ist ein Eingabegerät, mit dem man Zeigerbewegungen und Klicks steuert."),
    ("Bildschirm", "Ein Bildschirm zeigt Texte, Bilder, Programme oder Videos sichtbar an."),
    ("Datei", "Eine Datei ist eine gespeicherte Einheit von Daten, zum Beispiel ein Text, Bild oder Programm."),
    ("Ordner", "Ein Ordner gruppiert Dateien und weitere Ordner auf einem Speichermedium."),
    ("Internet", "Das Internet ist ein weltweites Netzwerk, über das Computer Daten austauschen."),
    ("Server", "Ein Server stellt Dienste oder Daten für andere Computer bereit."),
    ("Datenbank", "Eine Datenbank speichert Daten strukturiert, damit man sie suchen, ändern und auswerten kann."),
    ("API", "Eine API ist eine Schnittstelle, über die Programme miteinander kommunizieren."),
    ("Code", "Code ist Text in einer Programmiersprache, der einem Computer Anweisungen gibt."),
    ("Python", "Python ist eine Programmiersprache, die oft für Automatisierung, Datenanalyse und KI genutzt wird."),
    ("Java", "Java ist eine Programmiersprache und Laufzeitumgebung für plattformübergreifende Anwendungen."),
    ("JavaScript", "JavaScript ist eine Programmiersprache, die besonders häufig im Web verwendet wird."),
    ("Roboter", "Ein Roboter ist eine Maschine, die Aufgaben automatisch oder halbautomatisch ausführen kann."),
    ("Sensor", "Ein Sensor misst Eigenschaften der Umgebung, zum Beispiel Licht, Temperatur oder Bewegung."),
    ("Motor", "Ein Motor wandelt Energie in Bewegung um."),
    ("Schiff", "Ein Schiff ist ein großes Fahrzeug, das sich auf Wasser bewegt."),
    ("Schifffahrt", "Schifffahrt ist der Verkehr oder Transport mit Schiffen auf dem Wasser."),
    ("Bank", "Eine Bank kann ein Geldinstitut oder eine Sitzgelegenheit sein; der Kontext entscheidet die Bedeutung."),
    ("Banking", "Banking bezeichnet digitale oder organisatorische Bankgeschäfte."),
    ("Kiel", "Kiel kann eine Stadt in Norddeutschland oder ein Bauteil eines Schiffes sein."),
    ("Menschenrechte", "Menschenrechte sind grundlegende Rechte, die jedem Menschen zustehen."),
    ("Mensch", "Ein Mensch ist ein denkendes, fühlendes Lebewesen der Art Homo sapiens."),
    ("Mathematik", "Mathematik untersucht Zahlen, Formen, Strukturen und logische Beziehungen."),
    ("Addition", "Addition ist eine Rechenart, bei der Zahlen zusammengezählt werden."),
    ("Subtraktion", "Subtraktion ist eine Rechenart, bei der man eine Zahl von einer anderen abzieht."),
    ("Wissenschaft", "Wissenschaft untersucht Fragen mit Beobachtung, Logik und überprüfbaren Methoden."),
    ("Physik", "Physik untersucht Naturgesetze, Materie, Energie, Bewegung und Kräfte."),
    ("Chemie", "Chemie untersucht Stoffe, ihre Eigenschaften und ihre Reaktionen."),
    ("Biologie", "Biologie untersucht Lebewesen und ihre Lebensprozesse."),
    ("Wasser", "Wasser ist eine chemische Verbindung aus Wasserstoff und Sauerstoff."),
    ("Strom", "Strom ist die Bewegung elektrischer Ladung."),
    ("Energie", "Energie beschreibt die Fähigkeit, Arbeit zu verrichten, Bewegung zu erzeugen oder Wärme abzugeben."),
    ("Lernen", "Lernen bedeutet, Wissen oder Fähigkeiten durch Erfahrung, Übung oder Erklärung aufzubauen."),
    ("Gedächtnis", "Gedächtnis ist die Fähigkeit, Informationen zu speichern und später wieder abzurufen."),
    ("Logik", "Logik hilft, Aussagen geordnet und widerspruchsarm zu prüfen."),
    ("Begründung", "Eine Begründung erklärt, warum eine Aussage oder Entscheidung sinnvoll ist."),
    ("Unsicherheit", "Unsicherheit bedeutet, dass Informationen fehlen oder eine Aussage nicht sicher belegt ist."),
    ("Feedback", "Feedback ist eine Rückmeldung, die hilft, Verhalten oder Ergebnisse zu verbessern."),
    ("Plan", "Ein Plan beschreibt Schritte, mit denen ein Ziel erreicht werden soll."),
    ("Ziel", "Ein Ziel beschreibt, was erreicht oder beantwortet werden soll."),
    ("Aufgabe", "Eine Aufgabe ist etwas, das erledigt oder gelöst werden soll."),
    ("Werkzeug", "Ein Werkzeug ist ein Mittel, mit dem man eine Aufgabe leichter erledigt."),
    ("Karte", "Eine Karte stellt Orte, Wege oder Gebiete vereinfacht dar."),
    ("Wetter", "Wetter beschreibt den aktuellen Zustand der Atmosphäre, etwa Temperatur, Regen oder Wind."),
    ("Zeit", "Zeit ordnet Ereignisse in Vergangenheit, Gegenwart und Zukunft."),
]


FACT_BY_TERM = {term.casefold(): answer for term, answer in FACTS}


IMPORTANT_PAIRS = [
    ("hallo", "Hallo! Ich bin da. Wobei soll ich dir helfen?"),
    ("hi", "Hi! Was möchtest du wissen?"),
    ("guten morgen", "Guten Morgen! Wie kann ich dir helfen?"),
    ("guten abend", "Guten Abend! Wobei kann ich helfen?"),
    ("bist du da?", "Ja, ich bin da. Was möchtest du wissen?"),
    ("wer bist du?", "Ich bin K3Q-Prime 7/8 Native, ein lokales KI-System in diesem Projekt. Ich nutze hier keinen externen LLM-Kern."),
    ("was bist du?", "Ich bin ein lokales KI-System und antworte möglichst klar, knapp und direkt."),
    ("antworte ohne debugtext", "Verstanden. Ich antworte direkt und ohne Debugtext."),
    ("bitte ohne metatext", "Verstanden. Ich gebe nur die eigentliche Antwort aus."),
    ("bleib beim thema", "Ja. Ich bleibe beim Thema und antworte knapp."),
    ("was machst du bei unsicherheit?", "Bei Unsicherheit sage ich das offen und vermeide erfundene Behauptungen."),
    ("was ist eine ki?", FACT_BY_TERM["ki"]),
    ("was ist ki?", FACT_BY_TERM["ki"]),
    ("was ist deutsch?", FACT_BY_TERM["deutsch"]),
    ("was ist deutschland?", FACT_BY_TERM["deutschland"]),
    ("was ist ein roboter?", FACT_BY_TERM["roboter"]),
    ("was ist ein betriebssystem?", FACT_BY_TERM["betriebssystem"]),
    ("was ist eine tastatur?", FACT_BY_TERM["tastatur"]),
    ("was bedeutet generalisierung bei ki?", FACT_BY_TERM["generalisierung"]),
]


QUESTION_TEMPLATES = [
    "Was ist {term}?",
    "Was bedeutet {term}?",
    "Erkläre {term} kurz.",
    "Erkläre {term} einfach.",
    "Kannst du {term} einfach erklären?",
    "Gib eine kurze Erklärung zu {term}.",
    "Antworte in einem Satz: Was ist {term}?",
    "Ich verstehe {term} nicht. Erklär es einfach.",
    "Sag mir kurz, was {term} bedeutet.",
    "Wofür steht {term}?",
    "Was sollte ich über {term} wissen?",
    "Gib die Kernaussage zu {term}.",
    "Bitte erkläre mir {term}.",
    "Kurz gefragt: Was ist {term}?",
    "In einfachen Worten: Was ist {term}?",
    "Ohne Fachjargon: Was bedeutet {term}?",
    "Ich lerne gerade über {term}. Was ist das?",
    "Kannst du mir bei {term} helfen?",
    "Was heißt {term} im Kern?",
    "Wie würdest du {term} einem Anfänger erklären?",
    "Formuliere eine kurze Definition von {term}.",
    "Nenne die wichtigste Aussage zu {term}.",
    "Was ist mit {term} gemeint?",
    "Erkläre knapp den Begriff {term}.",
]


STYLE_TEMPLATES = [
    "Antworte kurz und sachlich auf: {question}",
    "Formuliere freundlich: {question}",
    "Gib nur die Kernaussage: {question}",
    "Beantworte direkt: {question}",
    "Antworte ohne Debugtext: {question}",
    "Antworte auf Deutsch: {question}",
    "Fasse dich kurz: {question}",
    "Gib eine klare Antwort: {question}",
    "Erkläre das in einem Satz: {question}",
    "Antworte verständlich: {question}",
    "Lass interne Prüfschritte weg und beantworte: {question}",
    "Schreibe keine Rollenlabels und beantworte: {question}",
]


CONTEXT_OPENERS = [
    "Ich habe eine Frage zu",
    "Ich lerne gerade über",
    "Bitte erkläre mir",
    "Kannst du mir kurz helfen mit",
    "Ich brauche eine klare Antwort zu",
    "Gib mir eine einfache Erklärung zu",
    "Was sollte ich wissen über",
    "Fasse knapp zusammen, was",
    "Sag mir in einfachen Worten etwas über",
    "Ich möchte verstehen, was",
    "Bitte gib mir eine kurze Definition von",
    "Ohne Zusatztext: Erkläre",
]


CONTEXT_CLOSERS = [
    "bedeutet",
    "im Kern bedeutet",
    "für Anfänger bedeutet",
    "kurz erklärt bedeutet",
    "sachlich erklärt ist",
    "auf Deutsch bedeutet",
    "ohne Fachwörter bedeutet",
    "als Begriff bedeutet",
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


def clean(text: object) -> str:
    value = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def key(prompt: str, completion: str) -> str:
    return re.sub(r"\s+", " ", f"{prompt}\n{completion}".casefold()).strip()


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


def count_sources(rows: list[dict[str, str]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["source"]] = counts.get(row["source"], 0) + 1
    return counts


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_dataset(
    *,
    train_target: int = DEFAULT_TRAIN_TARGET,
    val_target: int = DEFAULT_VAL_TARGET,
    seed: int = SEED,
) -> dict[str, object]:
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    seen: set[str] = set()

    for prompt, completion in IMPORTANT_PAIRS:
        add(rows, seen, prompt, completion, "core_v2_anchor")
        add(rows, seen, "Antworte kurz: " + prompt, completion, "core_v2_anchor_short")

    for term, answer in FACTS:
        for template in QUESTION_TEMPLATES:
            add(rows, seen, template.format(term=term), answer, "core_v2_fact")
        for template in STYLE_TEMPLATES:
            question = f"Was ist {term}?"
            add(rows, seen, template.format(question=question), answer, "core_v2_style")
        for opener in CONTEXT_OPENERS:
            for closer in CONTEXT_CLOSERS:
                add(rows, seen, f"{opener} {term}, was das {closer}.", answer, "core_v2_context")

    for prompt, completion in BEHAVIOR_PAIRS:
        add(rows, seen, prompt, completion, "core_v2_behavior")
        for prefix in ["Kurz gefragt: ", "Bitte direkt antworten: ", "Ohne Debugtext: ", "In einfachen Worten: "]:
            add(rows, seen, prefix + prompt, completion, "core_v2_behavior_style")

    for a in range(1, 101):
        for b in range(1, 21):
            add(rows, seen, f"Was ist {a} plus {b}?", f"{a} plus {b} ist {a + b}.", "core_v2_math")
            add(rows, seen, f"Rechne kurz: {a} + {b}", f"{a} plus {b} ist {a + b}.", "core_v2_math")

    summaries = [
        ("Saubere Daten sind wichtig. Schlechte Daten können falsche Muster in das Modell bringen.", "Saubere Daten verhindern, dass das Modell schlechte Muster lernt."),
        ("Die Validation ist getrennt vom Training. Dadurch erkennt man besser, ob das Modell verallgemeinert.", "Getrennte Validation prüft die Verallgemeinerung des Modells."),
        ("Ein kurzer Test zeigt, ob eine Änderung funktioniert. Danach kann man größere Läufe starten.", "Ein kurzer Test prüft Änderungen vor größeren Läufen."),
        ("Ein Checkpoint speichert den Modellstand. Vor neuen Trainingsläufen sollte man ihn sichern.", "Ein Checkpoint sollte vor Training gesichert werden."),
        ("Der Decoder soll direkt antworten. Interne Prüfschritte gehören in Logs, nicht in die Chatantwort.", "Der Decoder soll Antworten ohne sichtbare Debugtexte ausgeben."),
    ]
    for text, summary in summaries:
        for prefix in ["Fasse kurz zusammen: ", "Gib die Kernaussage: ", "Worum geht es? ", "Schreibe eine knappe Zusammenfassung: "]:
            add(rows, seen, prefix + text, summary, "core_v2_summary")

    if len(rows) < train_target + val_target:
        raise RuntimeError(f"Nur {len(rows)} eindeutige Samples erzeugt, brauche {train_target + val_target}.")

    anchors = [row for row in rows if row["source"].startswith("core_v2_anchor")]
    others = [row for row in rows if row not in anchors]
    rng.shuffle(anchors)
    rng.shuffle(others)
    train = anchors + others[: max(0, train_target - len(anchors))]
    rng.shuffle(train)
    val_start = max(0, train_target - len(anchors))
    val = others[val_start : val_start + val_target]
    write_jsonl(TRAIN_PATH, train)
    write_jsonl(VAL_PATH, val)
    audit = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": seed,
        "train_samples": len(train),
        "validation_samples": len(val),
        "total_unique": len(rows),
        "train_path": str(TRAIN_PATH),
        "validation_path": str(VAL_PATH),
        "audit_path": str(AUDIT_PATH),
        "sources": count_sources(rows),
    }
    AUDIT_PATH.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=DEFAULT_TRAIN_TARGET)
    parser.add_argument("--val", type=int, default=DEFAULT_VAL_TARGET)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    audit = build_dataset(train_target=args.train, val_target=args.val, seed=args.seed)
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
