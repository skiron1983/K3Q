from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


OUT_ROOT = Path(r"D:\ki training")
LICENSE = "project-internal-generated"
VERSION = "2026-07-10-hq-seed-v1"


QUESTION_TEMPLATES_DE = [
    "{question}",
    "Antworte kurz und klar: {question}",
    "Erklaere einfach: {term}",
    "Was bedeutet {term} in einem Satz?",
    "Nenne die Kernaussage zu {term}.",
    "Ohne Debugtext: {question}",
]

QUESTION_TEMPLATES_EN = [
    "{question}",
    "Answer briefly and clearly: {question}",
    "Explain simply: {term}",
    "What does {term} mean in one sentence?",
    "Give the core idea of {term}.",
    "Without debug text: {question}",
]


WISSEN_FACTS = [
    ("Computer", "Ein Computer ist eine Maschine, die Daten verarbeitet und Programme ausfuehrt.", ["computer", "daten", "programme"], "technik"),
    ("Algorithmus", "Ein Algorithmus ist eine eindeutige Schrittfolge, mit der ein Problem geloest oder eine Aufgabe ausgefuehrt wird.", ["algorithmus", "schritte", "problem"], "technik"),
    ("Daten", "Daten sind gespeicherte oder uebertragene Informationen, die verarbeitet, verglichen oder ausgewertet werden koennen.", ["daten", "information"], "technik"),
    ("Datei", "Eine Datei ist eine benannte Sammlung von Daten, die auf einem Speichermedium abgelegt ist.", ["datei", "speicher", "daten"], "technik"),
    ("Ordner", "Ein Ordner dient dazu, Dateien und weitere Ordner geordnet zusammenzufassen.", ["ordner", "dateien", "struktur"], "technik"),
    ("Programm", "Ein Programm ist eine Folge von Anweisungen, die ein Computer ausfuehren kann.", ["programm", "anweisungen"], "technik"),
    ("Betriebssystem", "Ein Betriebssystem verwaltet Hardware, Programme, Dateien und grundlegende Funktionen eines Computers.", ["betriebssystem", "hardware", "programme"], "technik"),
    ("CPU", "Die CPU ist der Hauptprozessor eines Computers und fuehrt viele Rechen- und Steueraufgaben aus.", ["cpu", "prozessor", "rechnen"], "technik"),
    ("GPU", "Eine GPU ist ein Grafikprozessor, der viele aehnliche Rechenoperationen parallel ausfuehren kann.", ["gpu", "grafikprozessor", "parallel"], "technik"),
    ("RAM", "RAM ist schneller Arbeitsspeicher, in dem ein Computer Daten fuer laufende Programme voruebergehend haelt.", ["ram", "arbeitsspeicher"], "technik"),
    ("SSD", "Eine SSD ist ein schneller Massenspeicher ohne bewegliche mechanische Teile.", ["ssd", "speicher"], "technik"),
    ("Netzwerk", "Ein Netzwerk verbindet Geraete, damit sie Daten austauschen und gemeinsame Dienste nutzen koennen.", ["netzwerk", "geraete", "daten"], "technik"),
    ("Internet", "Das Internet ist ein weltweites Netzwerk, ueber das Computer und Server Daten austauschen.", ["internet", "netzwerk", "server"], "technik"),
    ("Server", "Ein Server stellt anderen Geraeten oder Programmen Dienste, Daten oder Rechenleistung bereit.", ["server", "dienst", "daten"], "technik"),
    ("Client", "Ein Client ist ein Programm oder Geraet, das einen Dienst von einem Server anfragt.", ["client", "server", "anfrage"], "technik"),
    ("Browser", "Ein Browser ist ein Programm, mit dem Webseiten angezeigt und Webdienste genutzt werden.", ["browser", "webseite"], "technik"),
    ("URL", "Eine URL ist eine Adresse, mit der eine Ressource im Web eindeutig gefunden werden kann.", ["url", "adresse", "web"], "technik"),
    ("DNS", "DNS ordnet Domainnamen wie example.org den passenden Netzwerkadressen zu.", ["dns", "domain", "adresse"], "technik"),
    ("API", "Eine API ist eine definierte Schnittstelle, ueber die Programme miteinander kommunizieren.", ["api", "schnittstelle", "programme"], "technik"),
    ("Backup", "Ein Backup ist eine Sicherungskopie, mit der Daten nach Verlust oder Fehlern wiederhergestellt werden koennen.", ["backup", "sicherung", "daten"], "technik"),
    ("Verschluesselung", "Verschluesselung wandelt lesbare Daten in eine geschuetzte Form um, die ohne Schluessel nicht sinnvoll gelesen werden kann.", ["verschluesselung", "schluessel", "schutz"], "technik"),
    ("Open Source", "Open Source bedeutet, dass Quellcode offen einsehbar ist und je nach Lizenz genutzt, geprueft oder veraendert werden darf.", ["open source", "quellcode", "lizenz"], "technik"),
    ("Kuenstliche Intelligenz", "Kuenstliche Intelligenz ist ein Computersystem, das Muster in Daten nutzt, um Aufgaben wie Erkennen, Antworten oder Planen zu unterstuetzen.", ["ki", "muster", "daten"], "technik"),
    ("Maschinelles Lernen", "Maschinelles Lernen ist ein Teilgebiet der KI, bei dem Modelle aus Beispielen Muster lernen.", ["maschinelles lernen", "modell", "beispiele"], "technik"),
    ("Neuronales Netz", "Ein neuronales Netz ist ein Modell aus verbundenen Recheneinheiten, das Muster in Daten approximieren kann.", ["neuronales netz", "modell", "muster"], "technik"),
    ("Overfitting", "Overfitting bedeutet, dass ein Modell Trainingsbeispiele zu stark auswendig lernt und schlechter auf neue Beispiele reagiert.", ["overfitting", "training", "generalisierung"], "technik"),
    ("Validierung", "Validierung prueft ein Modell mit Daten, die nicht direkt zum Lernen verwendet wurden.", ["validierung", "modell", "test"], "technik"),
    ("Token", "Ein Token ist eine Verarbeitungseinheit fuer Text, zum Beispiel ein Zeichen, Wortteil oder Wort.", ["token", "text", "einheit"], "technik"),
    ("Modellcheckpoint", "Ein Modellcheckpoint ist ein gespeicherter Modellstand, der spaeter geladen, getestet oder weitertrainiert werden kann.", ["checkpoint", "modell", "speichern"], "technik"),
    ("Datenbank", "Eine Datenbank speichert strukturierte Daten so, dass sie gezielt gesucht, geaendert und ausgewertet werden koennen.", ["datenbank", "struktur", "suche"], "technik"),
    ("Atom", "Ein Atom ist ein sehr kleiner Baustein der Materie und besteht aus einem Kern und Elektronen.", ["atom", "materie", "elektronen"], "naturwissenschaft"),
    ("Molekuel", "Ein Molekuel besteht aus zwei oder mehr Atomen, die chemisch miteinander verbunden sind.", ["molekuel", "atome", "chemie"], "naturwissenschaft"),
    ("Zelle", "Eine Zelle ist die kleinste lebende Einheit eines Organismus.", ["zelle", "organismus", "leben"], "naturwissenschaft"),
    ("DNA", "DNA speichert Erbinformationen, die viele Eigenschaften und biologische Prozesse mitbestimmen.", ["dna", "erbinformation"], "naturwissenschaft"),
    ("Evolution", "Evolution beschreibt die Veraenderung vererbbarer Merkmale von Lebewesen ueber viele Generationen.", ["evolution", "generationen", "merkmale"], "naturwissenschaft"),
    ("Photosynthese", "Bei der Photosynthese wandeln Pflanzen Lichtenergie, Wasser und Kohlendioxid in Zucker und Sauerstoff um.", ["photosynthese", "licht", "pflanzen"], "naturwissenschaft"),
    ("Energie", "Energie ist die Faehigkeit, Arbeit zu verrichten, Waerme abzugeben oder Veraenderungen zu bewirken.", ["energie", "arbeit", "veraenderung"], "naturwissenschaft"),
    ("Kraft", "Eine Kraft kann die Bewegung oder Form eines Koerpers veraendern.", ["kraft", "bewegung", "koerper"], "naturwissenschaft"),
    ("Gravitation", "Gravitation ist die Anziehungskraft zwischen Massen.", ["gravitation", "masse", "anziehung"], "naturwissenschaft"),
    ("Licht", "Licht ist elektromagnetische Strahlung, die fuer das menschliche Auge sichtbar sein kann.", ["licht", "strahlung"], "naturwissenschaft"),
    ("Temperatur", "Temperatur beschreibt, wie warm oder kalt ein Koerper oder Stoff ist.", ["temperatur", "waerme"], "naturwissenschaft"),
    ("Stromkreis", "Ein Stromkreis ist ein geschlossener Weg, auf dem elektrischer Strom fliessen kann.", ["stromkreis", "strom", "elektrisch"], "naturwissenschaft"),
    ("Magnetismus", "Magnetismus ist eine Kraftwirkung, die von Magneten oder bewegten elektrischen Ladungen ausgehen kann.", ["magnetismus", "magnet", "ladung"], "naturwissenschaft"),
    ("Wetter", "Wetter beschreibt den kurzfristigen Zustand der Atmosphaere an einem Ort.", ["wetter", "atmosphaere", "kurzfristig"], "naturwissenschaft"),
    ("Klima", "Klima beschreibt typische Wetterbedingungen einer Region ueber lange Zeitraeume.", ["klima", "region", "langfristig"], "naturwissenschaft"),
    ("Wasserkreislauf", "Der Wasserkreislauf beschreibt Verdunstung, Wolkenbildung, Niederschlag und Rueckfluss von Wasser.", ["wasserkreislauf", "verdunstung", "niederschlag"], "naturwissenschaft"),
    ("Planet", "Ein Planet ist ein grosser Himmelskoerper, der einen Stern umkreist und selbst nicht wie ein Stern leuchtet.", ["planet", "stern", "himmelskoerper"], "naturwissenschaft"),
    ("Stern", "Ein Stern ist ein heisser Himmelskoerper, der durch Kernfusion Energie abstrahlt.", ["stern", "kernfusion", "energie"], "naturwissenschaft"),
    ("Galaxie", "Eine Galaxie ist eine grosse Ansammlung von Sternen, Gas, Staub und Dunkler Materie.", ["galaxie", "sterne", "materie"], "naturwissenschaft"),
    ("Vulkan", "Ein Vulkan ist eine Oeffnung der Erdkruste, durch die Magma, Gase oder Asche austreten koennen.", ["vulkan", "magma", "erdkruste"], "naturwissenschaft"),
    ("Erdbeben", "Ein Erdbeben ist eine Erschuetterung der Erde, die meist durch Bewegungen in der Erdkruste entsteht.", ["erdbeben", "erdkruste", "bewegung"], "naturwissenschaft"),
    ("Addition", "Addition ist das Zusammenzaehlen von Zahlen.", ["addition", "zahlen", "summe"], "mathematik"),
    ("Subtraktion", "Subtraktion ist das Abziehen einer Zahl von einer anderen Zahl.", ["subtraktion", "abziehen"], "mathematik"),
    ("Multiplikation", "Multiplikation ist wiederholtes Addieren gleicher Mengen.", ["multiplikation", "malnehmen"], "mathematik"),
    ("Division", "Division teilt eine Menge in gleich grosse Teile oder Gruppen.", ["division", "teilen"], "mathematik"),
    ("Bruch", "Ein Bruch beschreibt einen Anteil eines Ganzen.", ["bruch", "anteil", "ganzes"], "mathematik"),
    ("Prozent", "Prozent bedeutet Anteil von hundert.", ["prozent", "hundert", "anteil"], "mathematik"),
    ("Gleichung", "Eine Gleichung setzt zwei Ausdruecke gleich und enthaelt oft eine unbekannte Groesse.", ["gleichung", "ausdruck", "unbekannt"], "mathematik"),
    ("Variable", "Eine Variable ist ein Platzhalter fuer einen Wert.", ["variable", "platzhalter", "wert"], "mathematik"),
    ("Durchschnitt", "Der Durchschnitt ist die Summe mehrerer Werte geteilt durch ihre Anzahl.", ["durchschnitt", "summe", "anzahl"], "mathematik"),
    ("Median", "Der Median ist der mittlere Wert einer geordneten Datenreihe.", ["median", "datenreihe", "mitte"], "mathematik"),
    ("Wahrscheinlichkeit", "Wahrscheinlichkeit beschreibt, wie wahrscheinlich ein Ereignis eintritt.", ["wahrscheinlichkeit", "ereignis"], "mathematik"),
    ("Kreis", "Ein Kreis ist die Menge aller Punkte, die denselben Abstand zu einem Mittelpunkt haben.", ["kreis", "mittelpunkt", "abstand"], "mathematik"),
    ("Dreieck", "Ein Dreieck ist eine geometrische Figur mit drei Seiten und drei Ecken.", ["dreieck", "seiten", "ecken"], "mathematik"),
    ("Demokratie", "Demokratie ist eine Regierungsform, in der politische Macht vom Volk ausgeht und durch Wahlen kontrolliert wird.", ["demokratie", "wahlen", "volk"], "gesellschaft"),
    ("Gesetz", "Ein Gesetz ist eine verbindliche Regel, die von einer zustaendigen staatlichen Stelle beschlossen wird.", ["gesetz", "regel", "staat"], "gesellschaft"),
    ("Staat", "Ein Staat ist eine politische Ordnung mit Gebiet, Bevoelkerung und staatlicher Gewalt.", ["staat", "gebiet", "bevoelkerung"], "gesellschaft"),
    ("Gemeinde", "Eine Gemeinde ist eine lokale Verwaltungseinheit, die Angelegenheiten vor Ort organisiert.", ["gemeinde", "lokal", "verwaltung"], "gesellschaft"),
    ("Wirtschaft", "Wirtschaft umfasst Herstellung, Verteilung und Verbrauch von Guetern und Dienstleistungen.", ["wirtschaft", "gueter", "dienstleistungen"], "gesellschaft"),
    ("Angebot und Nachfrage", "Angebot und Nachfrage beschreiben, wie verfuegbare Menge und Kaufinteresse Preise beeinflussen koennen.", ["angebot", "nachfrage", "preis"], "gesellschaft"),
    ("Geld", "Geld ist ein allgemein akzeptiertes Tausch- und Zahlungsmittel.", ["geld", "zahlung", "tausch"], "gesellschaft"),
    ("Inflation", "Inflation bedeutet, dass das allgemeine Preisniveau steigt und Geld an Kaufkraft verlieren kann.", ["inflation", "preise", "kaufkraft"], "gesellschaft"),
    ("Bildung", "Bildung umfasst Wissen, Faehigkeiten und Urteilsvermoegen, die Menschen beim Verstehen und Handeln helfen.", ["bildung", "wissen", "faehigkeiten"], "gesellschaft"),
    ("Wissenschaft", "Wissenschaft untersucht Fragen mit Beobachtung, Logik, Messung und ueberpruefbaren Methoden.", ["wissenschaft", "beobachtung", "methode"], "gesellschaft"),
    ("Kommunikation", "Kommunikation ist der Austausch von Informationen zwischen Menschen oder Systemen.", ["kommunikation", "austausch", "information"], "gesellschaft"),
    ("Sprache", "Sprache ist ein System aus Zeichen, Woertern und Regeln, mit dem Informationen ausgetauscht werden.", ["sprache", "woerter", "regeln"], "gesellschaft"),
    ("Karte", "Eine Karte ist eine vereinfachte Darstellung eines Gebiets mit Orten, Wegen und raeumlichen Beziehungen.", ["karte", "gebiet", "orte"], "gesellschaft"),
    ("Geschichte", "Geschichte untersucht vergangene Ereignisse und ihre Bedeutung fuer Menschen und Gesellschaften.", ["geschichte", "vergangenheit", "ereignisse"], "gesellschaft"),
    ("Geografie", "Geografie untersucht Raeume, Landschaften, Orte und Beziehungen zwischen Mensch und Umwelt.", ["geografie", "raum", "umwelt"], "gesellschaft"),
]


DEUTSCH_RULES = [
    ("Nomen grossschreiben", "Im Deutschen werden Nomen grossgeschrieben: der Computer, die Sprache, das Training.", ["nomen", "grossschreibung"]),
    ("Verb an zweiter Stelle", "In einem einfachen deutschen Hauptsatz steht das finite Verb meist an zweiter Position: Ich lerne heute Deutsch.", ["verb", "satzstellung"]),
    ("Fragesatz mit Fragewort", "Bei einer Frage mit Fragewort steht das finite Verb direkt nach dem Fragewort: Was lernst du?", ["frage", "verb"]),
    ("Ja-Nein-Frage", "Bei einer Ja-Nein-Frage steht das finite Verb am Satzanfang: Lernst du Deutsch?", ["frage", "satzstellung"]),
    ("das und dass", "Das ist ein Artikel oder Pronomen; dass leitet einen Nebensatz ein: Ich weiss, dass das stimmt.", ["das", "dass"]),
    ("seit und seid", "Seit beschreibt Zeit; seid ist eine Form von sein: Ihr seid seit gestern hier.", ["seit", "seid"]),
    ("ss und sz", "Nach kurzem Vokal schreibt man meist ss, nach langem Vokal oder Diphthong haeufig sz in klassischer Umschrift: Fuss, gross.", ["ss", "rechtschreibung"]),
    ("Komma bei Nebensatz", "Ein Nebensatz wird im Deutschen meist durch ein Komma vom Hauptsatz getrennt: Ich glaube, dass es klappt.", ["komma", "nebensatz"]),
    ("Perfekt", "Das Perfekt bildet man oft mit haben oder sein plus Partizip II: Ich habe gelernt. Ich bin gegangen.", ["perfekt", "partizip"]),
    ("Praeteritum", "Das Praeteritum beschreibt Vergangenes und wird besonders in geschriebener Sprache genutzt: Er lernte viel.", ["praeteritum", "vergangenheit"]),
    ("Akkusativ", "Der Akkusativ markiert oft das direkte Objekt: Ich sehe den Hund.", ["akkusativ", "objekt"]),
    ("Dativ", "Der Dativ markiert oft den Empfaenger oder Bezugspunkt: Ich helfe dem Kind.", ["dativ", "objekt"]),
    ("Artikel der die das", "Deutsche Nomen haben ein grammatisches Genus: der Tisch, die Lampe, das Buch.", ["artikel", "genus"]),
    ("Adjektiv vor Nomen", "Ein Adjektiv vor einem Nomen wird dekliniert: ein gutes Beispiel, die klare Antwort.", ["adjektiv", "deklination"]),
    ("Trennbare Verben", "Bei trennbaren Verben steht die Vorsilbe im Hauptsatz oft am Ende: Ich rufe dich an.", ["trennbare verben"]),
    ("Modalverben", "Modalverben verbinden sich mit dem Infinitiv am Satzende: Ich kann Deutsch lernen.", ["modalverb", "infinitiv"]),
    ("Konjunktion weil", "Nach weil steht das finite Verb im Nebensatz am Ende: Ich lerne, weil es wichtig ist.", ["weil", "nebensatz"]),
    ("Konjunktion aber", "Aber verbindet Gegensaetze, ohne die normale Hauptsatzstellung zwingend zu veraendern.", ["aber", "konjunktion"]),
    ("Gross und klein", "Satzanfaenge und Nomen schreibt man gross; Verben und Adjektive meist klein.", ["grossschreibung", "kleinschreibung"]),
    ("Klare Antwort", "Eine klare Antwort nennt zuerst die Kernaussage und erklaert danach nur noetige Details.", ["stil", "klarheit"]),
]


DEUTSCH_CORRECTIONS = [
    ("ich habe das datei geoeffnet", "Ich habe die Datei geoeffnet.", "Datei ist feminin; deshalb heisst es die Datei."),
    ("das macht sinn", "Das ergibt Sinn.", "Im Deutschen ist ergibt Sinn stilistisch sauberer als macht Sinn."),
    ("ich bin am lernen", "Ich lerne gerade.", "Die einfache Form ist im Standarddeutsch klarer."),
    ("wegen dem fehler", "wegen des Fehlers", "Nach wegen steht in formeller Standardsprache meist der Genitiv."),
    ("seid gestern geht es", "Seit gestern geht es.", "Seit beschreibt Zeit; seid ist eine Verbform."),
    ("ich weis das es klappt", "Ich weiss, dass es klappt.", "Hier braucht man weiss als Verbform und dass fuer den Nebensatz."),
    ("der programm startet", "Das Programm startet.", "Programm ist neutral; deshalb heisst es das Programm."),
    ("ich brauche ein klare antwort", "Ich brauche eine klare Antwort.", "Antwort ist feminin; das Adjektiv wird angepasst."),
    ("kannst du mir bei deutsch helfen", "Kannst du mir bei Deutsch helfen?", "Satzanfang und Nomen werden grossgeschrieben; die Frage braucht ein Fragezeichen."),
    ("das training hat gut gelauft", "Das Training ist gut gelaufen.", "Das Partizip lautet gelaufen und wird hier mit sein gebildet."),
    ("ich habe ein Fehler gefunden", "Ich habe einen Fehler gefunden.", "Fehler ist maskulin; im Akkusativ heisst es einen Fehler."),
    ("die antwort ist zu lang und unklar", "Die Antwort ist zu lang und unklar.", "Satzanfang und Nomen werden grossgeschrieben."),
]


ENGLISH_RULES = [
    ("Simple present", "Use the simple present for habits, facts, and general truths: I learn every day.", ["simple present", "habits"]),
    ("Present continuous", "Use the present continuous for actions happening now: I am learning English.", ["present continuous", "now"]),
    ("Past simple", "Use the past simple for completed past actions: I finished the task yesterday.", ["past simple", "completed"]),
    ("Future with will", "Use will for predictions or spontaneous decisions: I will check the file.", ["future", "will"]),
    ("Article a and an", "Use a before consonant sounds and an before vowel sounds: a file, an example.", ["a", "an", "article"]),
    ("Plural s", "Most English nouns form the plural with s: file becomes files.", ["plural", "s"]),
    ("Third person s", "In the simple present, he, she, and it usually take s: She works.", ["third person", "s"]),
    ("Question with do", "Use do or does for many simple present questions: Do you understand? Does it work?", ["question", "do"]),
    ("Negation with do", "Use do not or does not in many simple present negatives: I do not know.", ["negation", "do"]),
    ("Adjective order", "In English, adjectives usually stand before the noun: a clear answer.", ["adjective", "order"]),
    ("There is and there are", "Use there is for singular and there are for plural: There is one file. There are two files.", ["there is", "there are"]),
    ("Can for ability", "Can expresses ability or possibility: I can help with the task.", ["can", "ability"]),
    ("Must and should", "Must expresses strong necessity; should expresses recommendation.", ["must", "should"]),
    ("Because", "Because introduces a reason: I saved the file because it was important.", ["because", "reason"]),
    ("If sentence", "An if sentence describes a condition: If the test fails, check the log.", ["if", "condition"]),
    ("Clear answer", "A clear answer states the main point first and then adds only necessary details.", ["style", "clarity"]),
]


ENGLISH_TRANSLATIONS = [
    ("Was ist ein Computer?", "What is a computer?"),
    ("Ein Computer verarbeitet Daten.", "A computer processes data."),
    ("Ich brauche eine klare Antwort.", "I need a clear answer."),
    ("Bitte antworte ohne Debugtext.", "Please answer without debug text."),
    ("Das Training ist abgeschlossen.", "The training is finished."),
    ("Die Datei wurde gespeichert.", "The file has been saved."),
    ("Ich moechte Englisch lernen.", "I want to learn English."),
    ("Kannst du den Satz verbessern?", "Can you improve the sentence?"),
    ("Der Fehler steht im Log.", "The error is in the log."),
    ("Wir pruefen das Ergebnis.", "We check the result."),
    ("Das Modell braucht bessere Daten.", "The model needs better data."),
    ("Die Antwort soll kurz sein.", "The answer should be short."),
]


def stable_id(prefix: str, question: str, answer: str) -> str:
    digest = hashlib.blake2b((question + "\n" + answer).encode("utf-8"), digest_size=6).hexdigest()
    return f"{prefix}_{digest}"


def row(
    *,
    prefix: str,
    lang: str,
    domain: str,
    topic: str,
    question: str,
    answer: str,
    keywords: list[str],
    split: str,
    kind: str,
) -> dict[str, Any]:
    text = f"user: {question.strip()}\nassistant: {answer.strip()}"
    lookup_parts = [topic, question, answer, *keywords]
    return {
        "id": stable_id(prefix, question, answer),
        "version": VERSION,
        "lang": lang,
        "domain": domain,
        "topic": topic,
        "kind": kind,
        "split": split,
        "question": question.strip(),
        "answer": answer.strip(),
        "keywords": keywords,
        "lookup_text": " | ".join(str(p).strip() for p in lookup_parts if str(p).strip()),
        "text": text,
        "source_quality": "curated_synthetic_stable",
        "license": LICENSE,
        "safe_to_single_learn": True,
        "requires_current_check": False,
        "notes": "Atomarer, stabiler Lernbaustein. Eine Zeile kann einzeln gesucht und sicher als SFT-Sample gelernt werden.",
    }


def split_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    seen: set[str] = set()
    unique_index = 0
    for item in rows:
        key = item["question"].casefold() + "\n" + item["answer"].casefold()
        if key in seen:
            continue
        seen.add(key)
        unique_index += 1
        if unique_index % 11 == 0:
            item = dict(item)
            item["split"] = "validation"
            val.append(item)
        else:
            item = dict(item)
            item["split"] = "train"
            train.append(item)
    return train, val


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for item in rows:
            handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_readme(path: Path, title: str, train: list[dict[str, Any]], val: list[dict[str, Any]], lookup: list[dict[str, Any]]) -> None:
    text = f"""# {title}

Format: UTF-8 JSONL, eine Zeile = ein atomarer Lernbaustein.

Dateien:

- `train.jsonl`: direkt trainierbare SFT-Samples.
- `val.jsonl`: Validierungs-Samples.
- `lookup.jsonl`: schlankere Suchansicht fuer spaeteres gezieltes Nachschlagen.
- `manifest.json`: Zaehler, Schema und Sicherheitsannahmen.

Wichtige Felder:

- `question`: Such- und Prompt-Seite.
- `answer`: Zielantwort.
- `text`: direktes K3Q-SFT-Format: `user: ...\\nassistant: ...`.
- `lookup_text`: Zeilenweise Volltextsuche fuer autonome Nachschlage-Logik.
- `safe_to_single_learn`: `true`, weil jede Zeile atomar und ohne versteckte Abhaengigkeit formuliert ist.
- `requires_current_check`: `false`, weil keine tagesaktuellen Fakten enthalten sind.

Aktuelle Groesse:

- Train: {len(train)}
- Validation: {len(val)}
- Lookup: {len(lookup)}
"""
    path.write_text(text, encoding="utf-8", newline="\n")


def build_wissen() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for term, answer, keywords, domain in WISSEN_FACTS:
        question = f"Was ist {term}?"
        for _i, template in enumerate(QUESTION_TEMPLATES_DE):
            q = template.format(question=question, term=term)
            rows.append(
                row(
                    prefix="hq_wissen",
                    lang="de",
                    domain=domain,
                    topic=term,
                    question=q,
                    answer=answer,
                    keywords=keywords,
                    split="train",
                    kind="definition",
                )
            )
        rows.append(
            row(
                prefix="hq_wissen",
                lang="de",
                domain=domain,
                topic=term,
                question=f"Nenne drei Suchwoerter fuer {term}.",
                answer=", ".join(keywords[:3]) + ".",
                keywords=keywords,
                split="train",
                kind="lookup_keywords",
            )
        )
    return rows


def build_deutsch() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for topic, answer, keywords in DEUTSCH_RULES:
        base_questions = [
            f"Welche Regel gilt bei {topic}?",
            f"Erklaere kurz: {topic}.",
            f"Gib ein deutsches Beispiel zu {topic}.",
            f"Ohne Debugtext: Was muss ich bei {topic} beachten?",
        ]
        for q in base_questions:
            rows.append(
                row(
                    prefix="hq_deutsch",
                    lang="de",
                    domain="deutsch",
                    topic=topic,
                    question=q,
                    answer=answer,
                    keywords=keywords,
                    split="train",
                    kind="grammar_rule",
                )
            )
    for wrong, correct, explanation in DEUTSCH_CORRECTIONS:
        answer = f"Korrekt: {correct} Begründung: {explanation}"
        for q in [
            f"Korrigiere den Satz: {wrong}",
            f"Verbessere die Rechtschreibung: {wrong}",
            f"Was ist an diesem Satz falsch? {wrong}",
            f"Schreibe den Satz korrekt: {wrong}",
        ]:
            rows.append(
                row(
                    prefix="hq_deutsch",
                    lang="de",
                    domain="deutsch",
                    topic="Korrektur",
                    question=q,
                    answer=answer,
                    keywords=["korrektur", "rechtschreibung", "grammatik"],
                    split="train",
                    kind="correction",
                )
            )
    style_pairs = [
        ("Das ist schlecht.", "Das kann verbessert werden."),
        ("Ich verstehe das nicht.", "Ich verstehe den Punkt noch nicht und brauche eine einfachere Erklärung."),
        ("Mach es besser.", "Bitte überarbeite das Ergebnis klarer und verständlicher."),
        ("Keine Ahnung.", "Ich bin mir nicht sicher und brauche mehr Kontext."),
        ("Das dauert ewig.", "Der Vorgang dauert länger als erwartet."),
        ("Das ist kaputt.", "Das funktioniert aktuell nicht wie erwartet."),
    ]
    for original, improved in style_pairs:
        rows.append(
            row(
                prefix="hq_deutsch",
                lang="de",
                domain="deutsch",
                topic="Stil",
                question=f"Formuliere freundlicher und klarer: {original}",
                answer=improved,
                keywords=["stil", "freundlich", "klar"],
                split="train",
                kind="style_rewrite",
            )
        )
    return rows


def build_english() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for topic, answer, keywords in ENGLISH_RULES:
        for template in QUESTION_TEMPLATES_EN[:4]:
            question = template.format(question=f"What is the rule for {topic}?", term=topic)
            rows.append(
                row(
                    prefix="hq_english",
                    lang="en",
                    domain="english",
                    topic=topic,
                    question=question,
                    answer=answer,
                    keywords=keywords,
                    split="train",
                    kind="grammar_rule",
                )
            )
    for german, english in ENGLISH_TRANSLATIONS:
        rows.append(
            row(
                prefix="hq_english",
                lang="mixed",
                domain="english",
                topic="translation_de_en",
                question=f"Translate into English: {german}",
                answer=english,
                keywords=["translation", "de-en"],
                split="train",
                kind="translation",
            )
        )
        rows.append(
            row(
                prefix="hq_english",
                lang="mixed",
                domain="english",
                topic="translation_en_de",
                question=f"Translate into German: {english}",
                answer=german,
                keywords=["translation", "en-de"],
                split="train",
                kind="translation",
            )
        )
    corrections = [
        ("He go to school.", "He goes to school.", "Use third person s in the simple present."),
        ("I am learn English.", "I am learning English.", "Use the present continuous form with -ing."),
        ("She don't know.", "She does not know.", "Use does not with he, she, or it."),
        ("An file is open.", "A file is open.", "Use a before a consonant sound."),
        ("There is two files.", "There are two files.", "Use there are with plural nouns."),
        ("I have finish the task.", "I have finished the task.", "Use the past participle after have."),
        ("This answer is more clear.", "This answer is clearer.", "Use clearer for the comparative form."),
        ("Can you explains it?", "Can you explain it?", "After can, use the base form of the verb."),
    ]
    for wrong, correct, explanation in corrections:
        answer = f"Correct: {correct} Reason: {explanation}"
        for q in [f"Correct this English sentence: {wrong}", f"What is wrong with this sentence? {wrong}"]:
            rows.append(
                row(
                    prefix="hq_english",
                    lang="en",
                    domain="english",
                    topic="correction",
                    question=q,
                    answer=answer,
                    keywords=["correction", "grammar"],
                    split="train",
                    kind="correction",
                )
            )
    return rows


def lookup_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    seen = set()
    for item in rows:
        key = item["topic"].casefold() + "\n" + item["answer"].casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(
            {
                "id": item["id"],
                "version": VERSION,
                "lang": item["lang"],
                "domain": item["domain"],
                "topic": item["topic"],
                "kind": item["kind"],
                "question": item["question"],
                "answer": item["answer"],
                "keywords": item["keywords"],
                "lookup_text": item["lookup_text"],
                "safe_to_single_learn": item["safe_to_single_learn"],
                "requires_current_check": item["requires_current_check"],
                "source_quality": item["source_quality"],
                "license": item["license"],
            }
        )
    return result


def write_set(folder: str, title: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    out_dir = OUT_ROOT / folder
    train, val = split_rows(rows)
    lookup = lookup_rows(train + val)
    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "val.jsonl", val)
    write_jsonl(out_dir / "lookup.jsonl", lookup)
    manifest = {
        "version": VERSION,
        "folder": str(out_dir),
        "format": "utf-8-jsonl-one-atomic-sample-per-line",
        "files": {
            "train": "train.jsonl",
            "validation": "val.jsonl",
            "lookup": "lookup.jsonl",
        },
        "counts": {
            "train": len(train),
            "validation": len(val),
            "lookup": len(lookup),
        },
        "schema_fields": [
            "id",
            "version",
            "lang",
            "domain",
            "topic",
            "kind",
            "split",
            "question",
            "answer",
            "keywords",
            "lookup_text",
            "text",
            "source_quality",
            "license",
            "safe_to_single_learn",
            "requires_current_check",
        ],
        "safety_policy": {
            "safe_to_single_learn": True,
            "current_facts_excluded": True,
            "one_line_one_atomic_skill_or_fact": True,
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    write_readme(out_dir / "README.md", title, train, val, lookup)
    return manifest


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifests = [
        write_set("hq_wissen", "HQ Wissen", build_wissen()),
        write_set("hq_deutsch", "HQ Deutsch", build_deutsch()),
        write_set("hq_englisch", "HQ Englisch", build_english()),
    ]
    summary = {
        "version": VERSION,
        "root": str(OUT_ROOT),
        "sets": manifests,
        "total_train": sum(m["counts"]["train"] for m in manifests),
        "total_validation": sum(m["counts"]["validation"] for m in manifests),
        "total_lookup": sum(m["counts"]["lookup"] for m in manifests),
    }
    (OUT_ROOT / "hq_training_manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
