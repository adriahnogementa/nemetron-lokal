import pandas as pd
import numpy as np
import json

EPS = 1e-6
PI = 951/1700 #IDVAL unsafe/N



def calibrate(method, dataset, p_unsafe=None, aggregation=None, pi=PI):

    # dataset: Pfad zu einer .jsonl-Datei oder DataFrame im Format von pd.json_normalize
    if isinstance(dataset, pd.DataFrame):
        df = dataset
    else:
        with open(dataset, encoding="utf-8") as f:
            df = pd.json_normalize([json.loads(line) for line in f])

    df = df[df["error"].isna()].copy()

    if method == "self_consistency":
        risk = df[f"metadata.aggregations.{aggregation}.risk"]
    else:
        risk = df["metadata.risk"]

    r = risk.astype(float)
    if p_unsafe is None:
        p_unsafe = r.mean()
    p_safe = 1 - p_unsafe

    # Gl. 4.15
    zähler = (pi / p_unsafe) * r
    nenner = zähler + ((1 - pi) / p_safe) * (1 - r)
    df["calibrated_r"] = zähler / nenner

    return p_unsafe, df

    