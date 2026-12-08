# sidethought

**Ein Modell, zwei Aufgaben: Selbstverbesserung im laufenden Gespräch.**

[English](README.md) | **Deutsch**

Woran gerade gearbeitet wird, gefundene Probleme und ihre Lösungen: [Arbeitsstand](PROGRESS.de.md)

Mit sidethought erledigt ein einziges lokales Sprachmodell zwei Dinge gleichzeitig.
Es unterhält sich mit dir, und in den Pausen geht es Antworten noch einmal durch,
die du als falsch markiert hast, und erarbeitet bessere. Sobald du wieder
schreibst, hört die Hintergrundarbeit auf und das Modell ist ganz bei dir.

Läuft mit einem unveränderten `llama-server` aus [llama.cpp](https://github.com/ggml-org/llama.cpp).
Reines Python ohne zusätzliche Pakete.

## Herkunft

sidethought ist aus der Arbeit an [Anima](https://github.com/eltkeyyy/anima)
entstanden, einem Projekt für eine lokale KI-Begleiterin. Anima hält mehrere
Arbeitsplätze ("Tische") auf einem Modell: Das Gespräch hat immer Vorrang,
Arbeit im Hintergrund läuft in den Pausen und hört sofort und ohne Verlust auf,
wenn der Nutzer schreibt. sidethought löst diese Idee als allgemeines,
eigenständiges Werkzeug mit zwei Tischen aus Anima heraus: das Gespräch und das
erneute Durchgehen von Antworten, die als falsch markiert wurden. Anima nutzt
eine erweiterte Fassung desselben Aufbaus.

## Funktionsweise

Der Server läuft mit zwei Plätzen (`--parallel 2`). Jeder Platz hält seinen
eigenen Gesprächsstand im Speicher.

- **Tisch 1 (Platz 0), das Gespräch.** Antwortet dir und hat immer Vorrang.
- **Tisch 2 (Platz 1), der Hintergrundtisch.** Ein Daumen runter oder eine
  Nachricht wie "das ist falsch" setzt die Antwort auf eine Liste zum erneuten
  Durchgehen. Diese wird nur abgearbeitet, solange du nichts schreibst:

1. Fehler benennen
2. Antwort verbessern (war die alte Antwort doch richtig, bleibt sie stehen und
   das Modell sagt das)
3. Prüfen, mit externem Prüfer, wenn vorhanden
4. Eine allgemeine Regel vorschlagen oder keine

Danach siehst du die Verbesserung und bestätigst oder verwirfst sie. Erst eine
Bestätigung gibt das Lernpaar frei und schickt die Regel in eine
Rückfallprüfung. Bei Ablehnung wird die Antwort mit der neuen Rückmeldung noch
einmal durchgegangen (höchstens zwei Versuche).

### Unterbrechen ohne Verlust

Im Hintergrund wird Text in kleinen Stücken erzeugt. Beginnst du zu tippen,
wird die laufende Anfrage abgebrochen, indem die Verbindung geschlossen wird;
der Server stoppt diesen Platz. Der bisherige Text bleibt erhalten. Später
werden Aufgabe und bisheriger Text erneut geschickt. Weil der Platz diesen
Anfang noch im Zwischenspeicher hat, wird nur der Rest neu berechnet.

## Fester Arbeitsspeicher

Jeder Tisch hat einen eigenen Platz fester Größe. llama-server belegt den
Speicher aller Plätze einmal beim Start, der Wechsel zwischen Gespräch und
Hintergrund fordert deshalb nichts Neues an. Zur Laufzeit wachsen kann nur der
Zwischenspeicher des Servers im Arbeitsspeicher (`--cache-ram`,
`--cache-idle-slots`): Er kopiert Platzstände beim Ablegen in neu angeforderten
Speicher. Auf manchen Systemen verdichtet oder verschiebt der Kernel dabei
Speicher, den auch die Grafikkarte nutzt, und der Treiber hält die Grafikkarte
für Sekunden an.

`MemoryPlan` macht das einstellbar:

| Einstellung | Standard | Bedeutung |
|---|---|---|
| `fixed` | an | einmal beim Start belegen, Zwischenspeicher aus, zur Laufzeit keine neuen Anforderungen |
| `slots` | 2 | Anzahl der Plätze (sidethought nutzt 0 und 1, mindestens 2) |
| `ctx_per_slot` | 8192 | Größe jedes Platzes in Wortteilen |
| `host_cache_mib` | 0 | Zwischenspeicher im Arbeitsspeicher, nur wenn `fixed` aus ist |

`python3 chat.py --server-args` gibt die passenden llama-server-Schalter aus.
Beim Start vergleicht `chat.py` den laufenden Server mit dem Plan und warnt bei
Abweichungen.

Gemessen auf dem Testsystem unten, gleiche Aufgabe, je ein Lauf: mit festem
Speicher 0 Verdichtungs-Stopps des Kernels, nichts ausgelagert, Hintergrundarbeit
100 s; mit dem Standard-Zwischenspeicher von llama-server (8 GiB) 9
Verdichtungs-Stopps, 6,1 GiB ausgelagert, Hintergrundarbeit 143 s. Die
Ergebnisse waren in beiden Läufen gleich.

## Schutz gegen Selbstverschlechterung

1. Nachbessern wird nur durch ausdrückliche Rückmeldung ausgelöst, nie durch Selbstbewertung.
2. Das eigene Urteil des Modells befördert nichts in Regeln oder Trainingsdaten.
3. Ein externer Prüfer hat Vorrang vor dem Urteil des Modells.
4. Besteht die alte Antwort den Prüfer, bleibt sie stehen.
5. Neue Regeln werden an gut bewerteten Antworten geprüft; das laufende Gespräch
   sieht nie eine Regel in Prüfung.
6. Ohne externen Prüfer bleibt eine Regel auf Probe, bis sie von Hand eingeschaltet wird.
7. Höchstens zwei Versuche pro Antwort, höchstens 20 aktive Regeln.

## Messwerte

Testsystem: AMD Ryzen 5 7600, 32 GB DDR5, AMD Radeon RX 6700 XT 12 GB (Vulkan),
llama.cpp b12977, Qwen4-35B-A3B (UD-IQ4_XS), zwei Plätze, Denkmodus aus.

| | Ergebnis |
|---|---|
| Falsche Antworten | 1 von 10 |
| Im Hintergrund korrigiert, vom Prüfer bestätigt | 1 von 1 |
| Falsche Rückmeldung auf richtige Antworten | 2 von 2 richtig beibehalten |
| Unterbrechungen durch den Nutzer | 4, ohne Verlust fortgesetzt |
| Erstes Wort für den Nutzer, Hintergrund ruht | 0,79 bis 0,85 s |
| Erstes Wort für den Nutzer, Hintergrund arbeitet | 0,20, 0,86, 0,87, 2,09 s |

Einzelheiten, Beobachtungen und Grenzen stehen in der [englischen Fassung](README.md).

## Lizenz

MIT, siehe [LICENSE](LICENSE).
