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

    

if __name__ == "__main__":
   run_exp()
   



