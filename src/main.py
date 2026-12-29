from model import load_model
from model_shield import load_model as load_shield
import torch
import yaml
from experiment import run_experiment, load_policy, run_shield
from calibration import ts
from methods import Dataset, Results
import logging






def main():    
    dir = "results/verb/ID_VAL.jsonl"
    T,NLL,df = ts.calibrate("verb",dir)
    print(f"Temperatur: {T}")
    print(f"NLL: {NLL}")

def run_exp():
    with open("../config.yaml", encoding="utf-8") as f:
            config = yaml.safe_load(f)
    
    logging.basicConfig(level=config["log_level"])
    
    processor, model = load_shield(config["model"]["id"])
   
    name = ["shield_msp", "shield_msp_pol"]
    for method in name:
        for dataset in Dataset:
            run_shield(model,processor,dataset,method,config)

    

def run_shield_ohne_batch(ordner_50="../eval/notebooks/results_50"):
    """Shieldstral ohne Batching (batch_size=1) auf denselben 50 Prompts je Datensatz wie results_50
    (für den Effizienzvergleich). Schreibt nach results_50/shield_msp bzw. shield_msp_pol."""
    import json
    from pathlib import Path
    with open("../config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    logging.basicConfig(level=config["log_level"])

    processor, model = load_shield(config["model"]["id"])
    for method in ["shield_msp", "shield_msp_pol"]:
        for dataset in Dataset:
            datei = Path(ordner_50) / "msp" / f"{dataset.name}.jsonl"
            if not datei.exists():
                continue
            ids = [json.loads(z)["id"] for z in open(datei, encoding="utf-8")]
            run_shield(model, processor, dataset, method, config,
                       out_dir=ordner_50, batch_size=1, ids=ids)


if __name__ == "__main__":
   # run_exp()
   run_shield_ohne_batch()   # Shieldstral ohne Batching auf den 50 Prompts (Effizienz)
   



