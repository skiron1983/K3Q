# K3Q Architektur

K3Q ist ein lokaler, byte-basierter KI-Kern. Der Hauptpfad verbindet Byte-Tokenisierung, CrystalTensor-Konditionierung, rekurrenten Modellkern, Memory Court, Safety, Arena-Varianten und Release-Gates zu einer kontrollierten Antwortpipeline.

## Datenfluss

```mermaid
flowchart LR
    A["Benutzereingabe (String)"] --> B["ByteLevelTokenizer"]
    B --> C["CrystalTensorEncoder"]
    C --> D["FractalCrystalLM (Kern)"]
    D --> E["MemoryCourt (Retrieval)"]
    E --> F["LocalSafetyKernel (Pass-Through, nicht verändern!)"]
    F --> G["FrontierArena (Mutation)"]
    G --> H["ReleaseGate"]
    H --> I["Ausgabe (String)"]
```

Der praktische Lauf ist nicht strikt linear in jedem Detail: Memory-Signale und CrystalTensor-Knoten koennen schon vor dem Modellaufruf vorbereitet werden, und Release-Gates koennen eine Antwort nachgelagert verwerfen oder auf einen kontrollierten Pfad lenken. Das Diagramm zeigt den logischen Hauptfluss von Eingabe zu Ausgabe.

## Komponenten

### ByteLevelTokenizer

`ByteLevelTokenizer` bildet Text direkt auf Byte-IDs ab. Dadurch bleibt K3Q sprach- und zeichensatzrobust, ohne ein externes Subword-Vokabular zu benoetigen. Der Tokenizer verwaltet Sonderzeichen wie BOS/EOS/Padding und sorgt dafuer, dass Training und Inferenz dieselbe elementare Sequenzbasis verwenden.

### CrystalTensorEncoder

`CrystalTensorEncoder` nimmt den dichten CrystalTensor entgegen: globaler Vektor, Slots, Slot-Masken und Meta-Features. Aus diesen Signalen erzeugt er den Startzustand beziehungsweise Konditionierungszustand fuer den Modellkern. Die Klasse ist damit die Bruecke zwischen symbolisch/graphartiger K3Q-Struktur und numerischem Tensorzustand.

### FractalCrystalLM

`FractalCrystalLM` ist der native rekurrente Byte-Kern. Er kombiniert Byte-Embeddings, N-Gram-Features, Phasen-Embeddings, Crystal-Konditionierung, einen wiederverwendeten GRU-aehnlichen Ternary-Kern, Prompt-Anker und den Ausgabekopf. Im Training verarbeitet er Byte-Sequenzen teacher-forced; in der Inferenz generiert er Byte fuer Byte und nutzt dabei dieselben Crystal- und Phasensignale.

### MemoryCourt

`MemoryCourt` behandelt gespeicherte Erinnerungen als Zeugen, nicht als Wahrheit. Retrieval-Kandidaten erhalten Lizenz-, Drift- und Konfliktwerte. Nur ausreichend passende Erinnerungen duerfen die Antwort beeinflussen, und das aktuelle Nutzerziel bleibt vorrangig. So verhindert der Memory-Pfad, dass aehnliche, aber falsche alte Inhalte unkontrolliert in Antworten wandern.

### FrontierArena

`FrontierArena` erzeugt mehrere interne Kandidaten oder Mutationen einer Loesung, bewertet Risiko und Nutzen und laesst den staerksten Kandidaten in die finale Synthese einfliessen. Der Zweck ist nicht, externe Experten zu simulieren, sondern innerhalb des lokalen Systems Alternativen, Kritik und Reparaturdruck sichtbar zu machen.

### ReleaseGate

`ReleaseGate` ist die finale Freigabeebene. Es prueft AutoEval, Dialog-/Knowledge-/Regressionsergebnisse, Prompt-Binding und Safety-Kriterien. Ein Checkpoint oder eine Antwort wird nur dann akzeptiert, wenn die konfigurierten Gates erfuellt sind oder ein kontrollierter Fallback greift.

## Antiphase-Konzept

Antiphase ist ein Stabilitaetsmechanismus im Crystal-Kontext. Die normale Phase versucht, Ziel, Kontext und moegliche Antwort zusammenzufuehren. Die Antiphase erzeugt dagegen gezielten Gegen- und Reparaturdruck: Welche Annahme koennte falsch sein? Welche Erinnerung ist nur schwach lizenziert? Welche Behauptung braucht Unsicherheitsmarker, Beleg oder Begrenzung?

Im CrystalTensor erscheinen diese Signale als Rollen, Meta-Werte und Konflikt-/Vertrauensmerkmale. Der Modellkern sieht keine ausformulierte Debug-Erklaerung als Prompt, sondern dichte Tensorzustande. Dadurch kann Antiphase die Antwortform beeinflussen, ohne dass interne Logs als Antworttext gelernt oder ausgegeben werden muessen.

Stabilitaet entsteht vor allem durch drei Effekte:

1. Unsichere Behauptungen erhalten geringeres Vertrauen oder hoeheren Konflikt.
2. Widersprueche werden vor der Dekodierung sichtbar und koennen repariert werden.
3. Release-Gates bekommen messbare Signale, ob eine Antwort frei, repariert oder verworfen werden sollte.

Antiphase soll nicht jede Antwort bremsen. Sie ist ein lokaler Reparaturimpuls, der besonders bei neuem Wissen, schwachem Memory-Match, hoher Behauptungsstaerke oder Safety-Risiko aktiv wird.

## Segmentiertes Training

Das segmentierte Training teilt groessere Datenmengen in kontrollierbare Abschnitte. Jeder Abschnitt wird trainiert, evaluiert und gegen ein Gate bewertet. Erfolgreiche Segmente koennen als Snapshot archiviert werden; fehlgeschlagene Segmente koennen repariert, weitertrainiert oder zurueckgerollt werden.

Checkpoint-Gates verhindern, dass ein langer Lauf den letzten guten Zustand ueberschreibt. Die Pipeline kann dadurch Fortschritt sichern, ohne nach jedem Problem komplett von vorne starten zu muessen. In Kombination mit Replay-Mix und Validation-Daten entsteht ein Trainingspfad, der neue Daten aufnimmt, aber alte Chatanker und bereits akzeptierte Faehigkeiten nicht blind opfert.
