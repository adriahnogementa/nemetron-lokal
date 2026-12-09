from model import load_model
import yaml
from experiment import run_experiment
from methods.inference import infer
from methods.verb import proceed_with_verb
from methods import Dataset
import logging
from data import load_data






def main():    
    with open("../config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    logging.basicConfig(level=config["log_level"])

    processor, model = load_model(config["model"]["id"])
    name = ["verb","msp", "verb_thinking", "msp_thinking", "self_consistency", "likert", "likert_thinking"]
    for method in name:
        for dataset in Dataset:
            run_experiment(model,processor,dataset,method,config)




    

if __name__ == "__main__":
   main()
   



