# Venture Exploration: Multi-Agent Lab

Ein experimenteller Python-Prototyp zur Untersuchung von Venture-Ideen mit synthetischen Dokumenten. Er stellt einen Multi-Agent-Workflow einer Ein-Agenten-Baseline gegenüber. Das Lab ist eine technische Arbeitsprobe, kein Produktionssystem und kein Nachweis für einen generellen Qualitätsvorteil.

## Was das Lab zeigt

- Mehrere Rollen arbeiten mit einem gemeinsamen strukturierten Kontext.
- Ein Entscheidungspunkt erlaubt menschliche oder vorgegebene Entscheidungen.
- Quellenverweise werden programmatisch geprüft; Ausgaben und Abläufe werden protokolliert.
- Drei fiktive Testfälle ermöglichen einen Vergleich mit einer Ein-Agenten-Baseline.

## Schnellstart

Voraussetzung: Python 3.10 oder neuer. Der Mock-Modus benötigt keine externen Pakete und keinen API-Schlüssel. Befehle im Projektverzeichnis ausführen:

```bash
PYTHONPATH=src python3 -m venture_explorer list-cases
PYTHONPATH=src python3 -m venture_explorer evaluate --mode mock
python3 -m unittest discover -s tests -v
```

Die Evaluation durchläuft alle drei Fälle mit beiden Workflows. Ergebnisse liegen im Verzeichnis `runs/`, darunter Berichte, strukturierte Kontexte und Traces. Der Mock-Modus ruft kein echtes Modell auf.

Für einen interaktiven Mock-Lauf:

```bash
PYTHONPATH=src python3 -m venture_explorer run --case data/cases/case_01_balanced_pilot --mode mock
```

## Live-Modus

Der Live-Modus nutzt einen OpenAI-kompatiblen Chat-Completions-Endpunkt. Er übermittelt die Falldokumente an den konfigurierten Anbieter und kann Kosten verursachen. `VENTURE_LLM_API_KEY` muss über einen sicheren Kanal gesetzt werden; den Schlüssel nicht im Repository speichern. `VENTURE_LLM_BASE_URL` und `VENTURE_LLM_MODEL` konfigurieren Endpunkt und Modell.

```bash
PYTHONPATH=src python3 -m venture_explorer run --case data/cases/case_01_balanced_pilot --mode live
```

Nur Daten verwenden, deren Übermittlung an den gewählten Anbieter erlaubt ist. `runs/` und `.env` sind in `.gitignore` aufgeführt; Logs vor einer Weitergabe gesondert prüfen.

## Beobachtung aus einem Vergleich

Am 18. Dezember 2026 wurden drei synthetische Fälle je dreimal mit beiden Workflows und gpt-6-luna live ausgeführt: neun Multi-Agent- und neun Ein-Agenten-Läufe. Der Multi-Agent-Workflow verbrauchte insgesamt 114.173 Tokens, die Baseline 28.065 – etwa das 4,07-Fache an Gesamt-Tokens. Das ist nicht automatisch das Kostenverhältnis.

Die Multi-Agent-Läufe nutzten vorgegebene Entscheidungen, keine echten menschlichen Reviews; die Baseline hatte keinen entsprechenden Entscheidungsschritt. Die Quellenprüfung markierte Baseline-Zitate als unverifiziert. Mindestens ein wortgetreues Zitat wurde wegen Dateiname statt erwarteter Quellen-ID nicht verifiziert. Daraus lässt sich kein allgemeiner Qualitätsvorteil ableiten.

## Grenzen

Die Stichprobe ist klein und wiederholt dieselben drei künstlichen Fälle. Unterschiedliche Workflow-Schritte und die Quellen-ID-Ausgabe erschweren den fairen Vergleich. Ergebnisse sind modell- und promptabhängig. Das Lab ersetzt weder eine unabhängige Evaluation noch menschliche Prüfung oder eine Produktionserprobung.
