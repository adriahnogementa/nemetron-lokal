from model import load_model
import yaml
from experiment import run_experiment
from methods import Dataset
import logging






def main():    
    with open("../config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    logging.basicConfig(level=config["log_level"])

    processor, model = load_model(config["model"]["id"])
    name = "msp"
    run_experiment(model,processor,Dataset.ID_TEST,name,config)



    

if __name__ == "__main__":
   main()
   



