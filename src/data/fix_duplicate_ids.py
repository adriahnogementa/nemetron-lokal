#Macht doppelte IDs in einer JSONL-Datei eindeutig: Das erste Vorkommen behält seine ID,
#jedes weitere bekommt einen Suffix _1, _2, ... (nach Reihenfolge in der Datei).
#Alle anderen Felder und die Zeilenreihenfolge bleiben unverändert.
#Aufruf aus dem Projektordner:  python src/data/fix_duplicate_ids.py data_in/validation.jsonl
import json
import sys
from collections import Counter


def main(pfad):
    with open(pfad, encoding="utf-8") as f:
        zeilen = [json.loads(z) for z in f if z.strip()]

    gesehen = Counter()
    umbenannt = []
    for e in zeilen:
        alt = e["id"]
        n = gesehen[alt]
        gesehen[alt] += 1
        if n > 0:
            e["id"] = f"{alt}_{n}"
            umbenannt.append((alt, e["id"]))

    ids = [e["id"] for e in zeilen]
    assert len(ids) == len(set(ids)), "IDs sind nach dem Umbenennen immer noch nicht eindeutig"

    if not umbenannt:
        print(f"{pfad}: keine doppelten IDs, nichts geändert")
        return

    with open(pfad, "w", encoding="utf-8") as f:
        for e in zeilen:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    print(f"{pfad}: {len(umbenannt)} Zeilen umbenannt, {len(zeilen)} Zeilen insgesamt")
    for alt, neu in umbenannt:
        print(f"  {alt} -> {neu}")


if __name__ == "__main__":
    main(sys.argv[1])
