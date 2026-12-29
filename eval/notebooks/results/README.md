# Ergebnisse

Jeder Ordner gehört zu einem Thema und enthält seine Notebooks, `tabellen/` (LaTeX und CSV) und `abbildungen/` (PDF).
Die Nummern geben die Reihenfolge an, in der die Notebooks laufen müssen: Spätere Ordner lesen Ergebnisse aus früheren.

| Ordner | Inhalt | liest aus |
|---|---|---|
| `rohdaten/` | Ergebnisdateien der Läufe: `<modell>/<verfahren>/<datensatz>.jsonl` (`nemotron/`, `shieldstral/`) | – |
| `1_vergleichs_ids/` | `vergleichs_ids.ipynb`: Prompts, die in allen Verfahren gültig sind → `vergleichs_ids.json`, `ausgeschlossene_ids.csv` | `rohdaten/` |
| `2_gueltigkeit/` | `gueltigkeit_und_fehlerbehandlung.ipynb`: gültige Ausgaben, Token-Limit, Umgang mit Fehlern, Übereinstimmung der Entscheidungen | `rohdaten/`, `1_vergleichs_ids/` |
| `3_fehlervorhersage/` | `fehlervorhersage_ood.ipynb`, dann `fehlervorhersage_id_test.ipynb`: AUROC, AUPR, gepaarte Vergleiche | `rohdaten/`, `1_vergleichs_ids/` |
| `4_kalibrierung/` | `kalibrierung_id_val.ipynb` (Parameter auf ID_VAL), dann `kalibrierung_anwendung.ipynb` (BC und TS auf den Testdatensätzen) | `rohdaten/`, `1_vergleichs_ids/`, Code in `src/calibration/` |
| `5_effizienz/` | `effizienz.ipynb`: Sequenzen, Tokens und Laufzeit je Verfahren | `rohdaten/`, `1_vergleichs_ids/` |

**Hinweis zur Reihenfolge in `3_fehlervorhersage/`:** Beide Paarvergleich-Grafiken nutzen denselben x-Bereich und lesen dafür `tabellen/paarvergleich_id_test.csv` und `tabellen/paarvergleich_ood.csv`. Ändern sich Ergebnisse, beide Notebooks ausführen.
