from model import load_model
import yaml
from experiment import run_experiment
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
    
    processor, model = load_model(config["model"]["id"])
    name = ["self_consistency"]
    for method in name:
        for dataset in Dataset:
            run_experiment(model,processor,dataset,method,config)

    

if __name__ == "__main__":
   main()
   



