# Arbeitsstand

[English](PROGRESS.md) · **Deutsch** · [Zurück zur README](README.de.md)

Woran gerade gearbeitet wird, auf welche Probleme die Entwicklung gestoßen ist und wie sie gelöst wurden. Einträge sind datiert und, wo möglich, mit Messwerten belegt. Status: *gelöst*, *in Arbeit*, *offen*.

Stand: 8. Dezember 2026

## Gerade in Arbeit

| Thema | Stand |
| --- | --- |
| Größere Auswertung mit mehr Aufgaben und mehr Fehlern als im ersten Lauf (1 Fehler in 10 Aufgaben) | geplant |
| Erfahrungen aus [Anima](https://github.com/eltkeyyy/anima), das eine erweiterte Fassung desselben Aufbaus nutzt | erster Praxistest dort erfolgt; Befunde unten |

## Probleme und Lösungen

| Datum | Problem | Lösung | Ergebnis | Status |
| --- | --- | --- | --- | --- |
| 08.12.2026 | Grafikkarten-Pausen können neben Speicheranforderungen zur Laufzeit eine zweite Ursache haben: Modellgewichte, die über den Datei-Zwischenspeicher von Linux gelesen werden (eingeblendete Dateien), wenn das Modell nicht ganz in den Arbeitsspeicher passt. Der Kernel räumt diesen Zwischenspeicher ständig auf, und auf dem Testsystem hielt der Grafiktreiber dabei an (in Anima gefunden; dort verringerte direktes Lesen am Zwischenspeicher vorbei die Pausen weit stärker als feste Plätze allein) | Noch nicht in sidethought. Mit llama-server zu messen: `--no-mmap` und `--mlock`. Der feste Arbeitsspeicher bleibt, weil er Anforderungen beim Wechsel der Tische vermeidet; sein eigener Anteil am Effekt ist nicht getrennt gemessen | | offen |
| 08.12.2026 | Speicher, der zur Laufzeit angefordert wird, kann die Grafikkarte anhalten: Auf dem Testsystem führte das Ablegen von Arbeitsständen in frisch angefordertem Speicher zu Pausen von mehreren Sekunden (in Anima gefunden). In llama-server entspricht dem der Zwischenspeicher im Arbeitsspeicher | `MemoryPlan`: Plätze fester Größe, einmal beim Start belegt, Zwischenspeicher aus; Anzahl, Größe und Zwischenspeicher einstellbar, der laufende Server wird gegen den Plan geprüft | gleiche Aufgabe mit Qwen4-35B-A3B: fester Speicher 0 Verdichtungs-Stopps, 0 Seiten ausgelagert, Hintergrundarbeit 100 s; Standard-Zwischenspeicher (8 GiB) 9 Verdichtungs-Stopps, 6,1 GiB ausgelagert, Hintergrundarbeit 143 s. Je ein Lauf | gelöst |
| 08.12.2026 | Zwei sich überschneidende Nutzeranfragen: Die zuerst fertige ließ die Hintergrundarbeit weiterlaufen, während die zweite noch lief | Zähler aktiver Nutzeranfragen; der Hintergrund bleibt angehalten, bis die letzte fertig ist | neuer Test | gelöst |
| 06.12.2026 | Im ersten Lauf gab das Modell falscher Rückmeldung zu richtigen Antworten nach. Dabei entstanden zwei Trainingspaare mit gleicher abgelehnter und gewählter Antwort | Regel "kept": Besteht die frühere Antwort die Prüfung, endet der Revisit ohne Änderung; ein externer Prüfer hat Vorrang vor dem Urteil des Modells | zweiter Lauf: 2 von 2 falschen Rückmeldungen abgewiesen, Antwort unverändert | gelöst |
| 06.12.2026 | Hintergrundarbeit verlangsamte die Antworten an den Nutzer, wenn beide Plätze einfach parallel liefen | Vorrang: Hintergrundausgabe in kleinen Stücken, beim ersten Tastendruck abgebrochen, später aus dem Zwischenspeicher fortgesetzt | simuliert: 76 ms mit Vorrang gegen 137 ms parallel (72 ms ohne Hintergrundarbeit); echter Lauf: 4 Unterbrechungen, insgesamt 73 Wortteile neu berechnet | gelöst |
| 06.12.2026 | Eine Nutzeranfrage wartete 2,09 s: Ein bereits laufendes Einlesen auf dem Server wird nicht abgebrochen, nur das Schreiben zwischen zwei Wortteilen | Ursache dokumentiert | übrige Anfragen 0,20 bis 0,87 s | offen |
| 06.12.2026 | Der Terminal-Chat kann Hintergrundarbeit erst nach Enter anhalten | Grafische Oberflächen rufen `user_typing()` beim ersten Tastendruck auf | | offen für den Terminal-Chat |
| 06.12.2026 (in Anima gefunden) | Mehrere Rückmeldungen zur selben Antwort (Daumen runter plus Kommentar) erzeugten mehrere Nachreichungen, das Modell antwortete sich selbst | In Anima: höchstens eine Nachreichung je Antwort, keine Nachreichung, wenn die Sache im Gespräch schon geklärt ist | keine Wiederholung in Folgetests | in Anima gelöst; Übernahme in sidethought geplant |
