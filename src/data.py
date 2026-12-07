import pandas as pd
from methods import Dataset

def alle_spalten() -> list[str]:
    """Alle Zielnamen aus allen Datensätzen, ohne Doppelte, in fester Reihenfolge."""
    spalten = []
    for ds in Dataset:
        for name in ds.spalten.values():
            if name not in spalten:
                spalten.append(name)
    return spalten


def load_data(dataset: Dataset) -> pd.DataFrame:
    
    df = pd.read_json(dataset, lines=True)

    fehlend = set(dataset.spalten) - set(df.columns)
    if fehlend:
        raise KeyError(f"{dataset.name}: Spalten fehlen in der Datei: {fehlend}")

    df = df[list(dataset.spalten)].rename(columns=dataset.spalten)
    df = df.reindex(columns=alle_spalten()) 
    df["dataset"] = dataset.name
    return df