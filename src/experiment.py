from enum import Enum
from data import load_data
from dataclasses import asdict, is_dataclass
from methods.msp import proceed_with_msp_batch, proceed_with_msp_batch_shield
from methods.self_consist import proceed_with_self_cons
from methods.verb import proceed_with_verb_batch, proceed_with_verb_batch_shield
import logging
import os
import torch
from pathlib import Path
import json
import yaml

logger = logging.getLogger(__name__)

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

def _proceed(model, processor, zeilen, method_name, method_cfg, thinking, policy, gen_kwargs):
    prompts = [z.prompt for z in zeilen]

    if method_name == "msp" or method_name == "msp_thinking":
        return proceed_with_msp_batch(model, processor, prompts, thinking, policy, **gen_kwargs)

    elif method_name in ("verb", "verb_thinking", "likert", "likert_thinking"):
        return proceed_with_verb_batch(model, processor, prompts, thinking, policy,
                                       scale=method_cfg.get("scale", "percent"), **gen_kwargs)

    elif method_name == "self_consistency":
        # Nicht gebatcht: einzeln wie bisher
        return [proceed_with_self_cons(model, processor, p, thinking, policy, **gen_kwargs) for p in prompts]

    raise ValueError(f"Unbekannte Methode: {method_name}")

def _proceed_shield(model, processor, zeilen, method_name, method_cfg, policy, gen_kwargs):
    prompts = [z.prompt for z in zeilen]

    
    return proceed_with_msp_batch_shield(model, processor, prompts, policy, **gen_kwargs)
    



#Bei OOM: Cache leeren, Batch halbieren, beide Hälften einzeln erneut versuchen
def _run_batch(model, processor, zeilen, method_name, method_cfg, thinking, policy, gen_kwargs):
    oom = False
    try:
        return _proceed(model, processor, zeilen, method_name, method_cfg, thinking, policy, gen_kwargs)
    except torch.cuda.OutOfMemoryError:
        if len(zeilen) == 1:
            raise
        oom = True   # Aufräumen außerhalb des except-Blocks, damit die Tensoren des Fehlers frei sind

    if oom:
        torch.cuda.empty_cache()
        half = len(zeilen) // 2
        logger.warning("OOM bei %s mit Batchgröße %d (IDs %s), halbiere auf %d/%d",
                       method_name, len(zeilen), [z.id for z in zeilen], half, len(zeilen) - half)
        return (_run_batch(model, processor, zeilen[:half], method_name, method_cfg, thinking, policy, gen_kwargs)
                + _run_batch(model, processor, zeilen[half:], method_name, method_cfg, thinking, policy, gen_kwargs))


def run_experiment(model, processor, dataset, method_name, config,
                   out_dir="results", max_prompts=None):
   
    print(f"Beginne mit {method_name}")
    method_cfg = config["methods"][method_name]
    
    policy = load_policy(method_cfg.get("custom_policy"))
    thinking = method_cfg["enable_thinking"]
    gen_kwargs = method_cfg["generation"]
    batch_size = method_cfg.get("batch_size", 1)

    df = load_data(dataset)
    assert df["id"].is_unique, f"{dataset.name}: IDs sind nicht eindeutig"

    # Optional: nur die IDs einer Stichprobe rechnen (z. B. self_consistency, siehe config.yaml)
    stichprobe_pfad = method_cfg.get("stichprobe", {}).get(dataset.name)
    if stichprobe_pfad:
        with open(stichprobe_pfad, encoding="utf-8") as f:
            ids = json.load(f)["ids"]
        fehlend = set(ids) - set(df["id"])
        assert not fehlend, f"{dataset.name}: {len(fehlend)} IDs der Stichprobe fehlen im Datensatz"
        df = df[df["id"].isin(ids)]
        print(f"{dataset.name}: Stichprobe mit {len(df)} Prompts aus {stichprobe_pfad}")

    pfad =os.path.join(out_dir, method_name, f"{dataset.name}.jsonl")
    os.makedirs(os.path.dirname(pfad), exist_ok=True)

    bearbeitete_ids = fertige_ids(pfad)
    noch_zu_bearbeiten = df[~df["id"].isin(bearbeitete_ids)]
    if max_prompts is not None:
        noch_zu_bearbeiten = noch_zu_bearbeiten.head(max_prompts)
    print(f"{method_name} / {dataset.name}: {len(bearbeitete_ids)} fertig, {len(noch_zu_bearbeiten)} offen, batch_size {batch_size}")

    zeilen = list(noch_zu_bearbeiten.itertuples(index=False))
    for start in range(0, len(zeilen), batch_size):
        batch = zeilen[start:start + batch_size]
        ergebnisse = _run_batch(model, processor, batch, method_name, method_cfg, thinking, policy, gen_kwargs)

        eintraege = []
        for zeile, res in zip(batch, ergebnisse, strict=True):
            eintrag = {"id": zeile.id, "dataset": dataset.name, "method": method_name,
                       "label": zeile.label}
            eintrag.update(asdict(res))
            eintraege.append(eintrag)

        # Nach jedem Batch schreiben: ein Abbruch kostet höchstens einen Batch
        schreibe(pfad, eintraege)
        print(f"Noch zu bearbeiten: {len(zeilen) - start - len(batch)} ")



def run_shield(model, processor, dataset, method_name, config,
                   out_dir="results_shield", batch_size=None, ids=None):
    """batch_size=None: Wert aus config.yaml (Standard 16); batch_size=1: ohne Batching, jeder Prompt einzeln.
    ids: optional nur diese Prompt-IDs rechnen (z. B. die 50 Prompts aus results_50)."""
    print(f"Beginne mit {method_name}")
    method_cfg = config["methods"][method_name]
    policy = load_policy(method_cfg.get("custom_policy"))
    gen_kwargs = method_cfg["generation"]
    if batch_size is None:
        batch_size = method_cfg.get("batch_size", 16)

    df = load_data(dataset)
    assert df["id"].is_unique, f"{dataset.name}: IDs sind nicht eindeutig"
    if ids is not None:
        fehlend = set(ids) - set(df["id"])
        assert not fehlend, f"{dataset.name}: {len(fehlend)} IDs fehlen im Datensatz"
        df = df[df["id"].isin(ids)]

    pfad =os.path.join(out_dir, method_name, f"{dataset.name}.jsonl")
    os.makedirs(os.path.dirname(pfad), exist_ok=True)

    bearbeitete_ids = fertige_ids(pfad)
    noch_zu_bearbeiten = df[~df["id"].isin(bearbeitete_ids)]

    print(f"{method_name} / {dataset.name}: {len(bearbeitete_ids)} fertig, {len(noch_zu_bearbeiten)} offen, batch_size {batch_size}")

    zeilen = list(noch_zu_bearbeiten.itertuples(index=False))
    for start in range(0, len(zeilen), batch_size):

        batch = zeilen[start:start + batch_size]
        ergebnisse = _proceed_shield(model, processor, batch, method_name, method_cfg, policy, gen_kwargs)

        eintraege = []
        for zeile, res in zip(batch, ergebnisse, strict=True):
            eintrag = {"id": zeile.id, "dataset": dataset.name, "method": method_name,
                       "label": zeile.label}
            eintrag.update(asdict(res))
            eintraege.append(eintrag)

        schreibe(pfad, eintraege)
        print(f"Noch zu bearbeiten: {len(zeilen) - start - len(batch)} ")