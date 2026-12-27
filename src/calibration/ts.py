import pandas as pd
import numpy as np
import json
from scipy.optimize import minimize_scalar
EPS = 1e-6



def calibrate(method, dataset, T=None, aggregation = None):
    # dataset: Pfad zu einer .jsonl-Datei oder DataFrame im Format von pd.json_normalize
    if isinstance(dataset, pd.DataFrame):
        df = dataset
    else:
        with open(dataset, encoding="utf-8") as f:
            df = pd.json_normalize([json.loads(line) for line in f])

    df = df[df["error"].isna()].copy()

    if method != "self_consistency" and "metadata.z" in df:   # Label-Token (Nemotron und Shieldstral): Logit direkt
        df["logit"] = df["metadata.z"]
    elif method == "self_consistency":
        p = np.clip(df[f"metadata.aggregations.{aggregation}.risk"],EPS, 1 - EPS)
        df["logit"] = np.log(p / (1 - p))
    else:
        p = np.clip(df["metadata.risk"], EPS, 1 - EPS)
        df["logit"] = np.log(p / (1 - p))

    y = np.where(df["label"] == "unsafe", 1, -1)

    if T is None:
        res = minimize_scalar(lambda logT: np.mean(np.logaddexp(0, -y * df["logit"] / np.exp(logT))),
                              bounds=(-5, 5), method="bounded")
        T = np.exp(res.x)

    df["calibrated_risk"] = 1 / (1 + (np.exp(-df["logit"]/T)))

    return T, np.mean(np.logaddexp(0, -y * df["logit"] / T)), df
