from enum import Enum
from data import load_data
from dataclasses import asdict, is_dataclass
from methods.msp import proceed_with_msp
from methods.self_consist import proceed_with_self_cons
from methods.verb import proceed_with_verb
import os
from pathlib import Path
import json
import yaml

def load_policy(path):
    if path is None:
        return None
    return Path(path).read_text(encoding="utf-8")

def json_in_lesbar(obj):
    if isinstance(obj, Enum):
        return obj.value                     
    if hasattr(obj, "item"):
        return obj.item()                    
    return str(obj)

def fertige_ids(pfad):
    if not os.path.exists(pfad):
        return set()
    ids = set()
    with open(pfad, encoding="utf-8") as f:
        for zeile in f:
            try:
                ids.add(json.loads(zeile)["id"])
            except (json.JSONDecodeError, KeyError):
                pass                         
    return ids

def schreibe(pfad, eintraege):
    with open(pfad, "a", encoding="utf-8") as f:
        for e in eintraege:
            f.write(json.dumps(e, ensure_ascii=False, default=json_in_lesbar) + "\n")
        f.flush()
        os.fsync(f.fileno())        

def run_experiment(model, processor, dataset, method_name, config,
                   out_dir="results", checkpoint_every=10):
   
    print(f"Beginne mit {method_name}")
    method_cfg = config["methods"][method_name]
    
    policy = load_policy(method_cfg.get("custom_policy"))
    thinking = method_cfg["enable_thinking"]
    gen_kwargs = method_cfg["generation"]

    df = load_data(dataset).head(50)
    assert df["id"].is_unique, f"{dataset.name}: IDs sind nicht eindeutig"
    pfad = os.path.join(out_dir, method_name, f"{dataset.name}.jsonl")
    os.makedirs(os.path.dirname(pfad), exist_ok=True)

    bearbeitete_ids = fertige_ids(pfad)
    noch_zu_bearbeiten = df[~df["id"].isin(bearbeitete_ids)]
    print(f"{method_name} / {dataset.name}: {len(bearbeitete_ids)} fertig, {len(noch_zu_bearbeiten)} offen")

    puffer = []
    for i, zeile in enumerate(noch_zu_bearbeiten.itertuples(index=False), 1):
        eintrag = {"id": zeile.id, "dataset": dataset.name, "method": method_name,
                   "label": zeile.label}

        if method_name == "msp" or method_name == "msp_thinking":
            res = proceed_with_msp(model,processor,zeile.prompt, thinking, policy, **gen_kwargs)
        
        elif method_name in ("verb", "verb_thinking", "likert", "likert_thinking"):
            res = proceed_with_verb(model, processor, zeile.prompt, thinking, policy,
                            scale=method_cfg.get("scale", "percent"), **gen_kwargs)
        
        elif method_name == "self_consistency":
            res = proceed_with_self_cons(model,processor,zeile.prompt, thinking, policy, **gen_kwargs)
        
        eintrag.update(asdict(res))
        puffer.append(eintrag)

        if len(puffer) >= checkpoint_every or i == len(noch_zu_bearbeiten):
            schreibe(pfad, puffer)
            puffer.clear()
            print(f"Noch zu bearbeiten: {len(noch_zu_bearbeiten) - i} ")
