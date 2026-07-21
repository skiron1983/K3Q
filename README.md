# K3Q

K3Q ist ein lokales KI-Projekt von BengaTech - Rainer Heidlas. Der Kern entsteht fuer BengaOS und soll dort spaeter als lokale Assistenz- und Lernschicht dienen.

BengaTech: https://www.bengatech.de  
BengaOS: https://www.bengaos.de

Dieses Repository ist fuer den Quellcode gedacht. Checkpoints, Trainingsdaten, lokale Memory-Dateien, Laufberichte, Web-Entwuerfe und andere erzeugte Dateien gehoeren nicht in den oeffentlichen Source.

## Was K3Q macht

K3Q ist kein Aufsatz auf ein externes Sprachmodell. Der Laufzeitpfad besteht aus einem nativen Byte-Modell, CrystalTensor, lokaler Memory-Pruefung, Safety-Regeln und einem Freigabe-Decoder. Die Idee dahinter ist einfach: Antworten sollen lokal entstehen, aber nicht ungeprueft direkt aus dem Rohdecoder kommen.

Das System ist kompakt ausgelegt. Es soll nicht durch Groesse konkurrieren, sondern durch Kontrolle: kleine Trainingslaeufe, klar getrennte Validation, Gate-Pruefungen, Rollback und ein nachvollziehbarer Umgang mit Memory.

## Technik

Der Sprachkern arbeitet bytebasiert. Dadurch bleibt der Tokenizer sehr klein, und deutsche Sonderzeichen muessen nicht ueber ein grosses Subword-Vokabular abgebildet werden.

CrystalTensor ist der strukturierte Zustand neben dem Textpfad. Aus Aufgabe, Kontext und Memory entsteht ein Tensor, der den Modellzustand mitsteuert. Diese Struktur ist Teil des Modells, aber sie soll nicht als sichtbares Debug-Protokoll in der Antwort landen.

Memory Court behandelt Erinnerungen als Zeugen. Eine Erinnerung kann helfen, aber sie ist keine Wahrheit. Der aktuelle Kontext und Safety bleiben staerker als alte Eintraege.

Antiphase sucht Gegenpunkte: Drift, Rollenleck, unsichere Behauptungen, Prompt-Injection und Antworten, die am Nutzerziel vorbeigehen.

Tachyon ist der schnelle Pruefpfad. Stabile Teile der Kristallstruktur koennen stehen bleiben, waehrend aktive Stellen aktualisiert werden.

Der Release-Decoder entscheidet am Ende, was wirklich ausgegeben wird. Wenn der Rohdecoder schwach ist und ein sauberer lokaler Zeuge passt, gewinnt der stabilere Kandidat.

## Training

K3Q trainiert lokal und checkpointbasiert. Ein normaler Lauf wird in Segmente geteilt. Nach einem Segment zaehlen nicht nur Loss-Werte, sondern auch Verhaltenstests.

Ein typischer Ablauf:

1. Daten einlesen und filtern.
2. Training und Validation trennen.
3. In begrenzten Chunks trainieren.
4. Mini-Gate pruefen.
5. Segment nur bei bestandenem Gate behalten.
6. Am Ende Full-Gate laufen lassen.
7. Bei Fehlern Repair-Pack schreiben oder auf den letzten brauchbaren Stand zurueckgehen.

Fuer grosse Laeufe ist das wichtiger als ein einzelner langer Trainingsprozess. Ein niedriger Eval-Loss hilft wenig, wenn Chat-Anker, Safety oder K3Q-Erklaerungen danach brechen.

## Freigabe

Ein Checkpoint wird nicht nur wegen Loss akzeptiert. Das Full-Gate prueft unter anderem:

- normales Chatverhalten
- deutsche Kurzantworten
- Korrekturaufgaben
- K3Q-Identitaet und Architektur
- Safety und Prompt-Injection
- Memory-Grenzen
- Regressionen aus frueheren Fehlern

Faellt das Full-Gate durch, wird daraus automatisch Reparaturmaterial erzeugt. Falls der Trainingsstand insgesamt nicht tragfaehig ist, bleibt der letzte akzeptierte Snapshot massgeblich.

## Projektstruktur

`app.py` startet die lokale UI.  
`k3q_native/` enthaelt Modell, CrystalTensor, Training, Memory, Safety und Release-Logik.  
`scripts/` enthaelt Werkzeuge fuer Training, Evaluation, Repair und Source-Export.  
`configs/` enthaelt die lokale Konfiguration.  
`tests/` enthaelt Regressionstests.

Nicht im Source enthalten: `checkpoints/`, `data/`, `examples/`, `outputs/`, `Projektplanung/Website/`, virtuelle Umgebungen und Caches.

## Start

Windows:

```bat
start.bat
```

Manuell:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Die UI bindet standardmaessig lokal.

## Lizenz

Code: AGPL-3.0-or-later.

Kommerzielle Nutzung ohne AGPL-Pflichten ist nur mit separater Benga-Tech-Lizenz moeglich.

Name, Logo und Branding von K3Q, K3Q-Prime und verwandten Kennzeichen bleiben vorbehalten und werden nicht durch die AGPL-Quellcodelizenz freigegeben.
