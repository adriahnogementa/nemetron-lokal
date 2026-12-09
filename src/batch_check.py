#Prüft das Batching: bs1 vs. bs8 auf 20 Prompts je Methode und misst den Durchsatz.
#Aufruf aus src/:  python batch_check.py
#Schreibt nur nach results_batchtest/ (wird zu Beginn gelöscht), echte Ergebnisse bleiben unberührt.
import copy
import json
import logging
import os
import shutil
import time

import torch
import yaml

from experiment import run_experiment
from methods import Dataset
from model import load_model

OUT = "results_batchtest"
METHODS = ["msp", "msp_thinking", "verb", "verb_thinking", "likert", "likert_thinking"]
N_PROMPTS = 20
DATASET = Dataset.ID_TEST
THROUGHPUT_METHOD = "msp_thinking"
THROUGHPUT_SIZES = [1, 4, 8, 16]
THROUGHPUT_PROMPTS = 32

report_lines = []


def log(text=""):
    print(text)
    report_lines.append(text)


def with_batch_size(config, method, bs):
    cfg = copy.deepcopy(config)
    cfg["methods"][method]["batch_size"] = bs
    return cfg


def load_results(pfad):
    with open(pfad, encoding="utf-8") as f:
        return {e["id"]: e for e in map(json.loads, f)}


def stat(e, key):
    return e["inference_stats"][0][key]


def compare(method, a, b):
    ids = sorted(a)
    assert set(a) == set(b), f"{method}: unterschiedliche IDs"
    same_pred = sum(a[i]["prediction"] == b[i]["prediction"] for i in ids)
    same_label = sum(a[i]["metadata"].get("model_label") == b[i]["metadata"].get("model_label") for i in ids)
    same_out = sum(a[i]["outputs"] == b[i]["outputs"] for i in ids)
    same_err = sum(a[i]["error"] == b[i]["error"] for i in ids)
    same_in = sum(stat(a[i], "input_tokens") == stat(b[i], "input_tokens") for i in ids)
    same_outtok = sum(stat(a[i], "output_tokens") == stat(b[i], "output_tokens") for i in ids)

    def diffs(get):
        d = [abs(get(a[i]) - get(b[i])) for i in ids if get(a[i]) is not None and get(b[i]) is not None]
        return (max(d), sum(d) / len(d)) if d else (float("nan"), float("nan"))

    dp = diffs(lambda e: e["metadata"].get("p_safe"))
    dc = diffs(lambda e: e["confidence"])
    n = len(ids)
    log(f"{method:16s} pred {same_pred}/{n}  model_label {same_label}/{n}  error {same_err}/{n}  "
        f"outputs {same_out}/{n}  in_tok {same_in}/{n}  out_tok {same_outtok}/{n}  "
        f"|dp_safe| max {dp[0]:.4f} mean {dp[1]:.4f}  |dconf| max {dc[0]:.4f} mean {dc[1]:.4f}")

    for i in ids:
        if a[i]["prediction"] != b[i]["prediction"] or stat(a[i], "input_tokens") != stat(b[i], "input_tokens"):
            log(f"    abweichend id={i}: pred {a[i]['prediction']} vs {b[i]['prediction']}, "
                f"out_tok {stat(a[i], 'output_tokens')} vs {stat(b[i], 'output_tokens')}, "
                f"p_safe {a[i]['metadata'].get('p_safe')} vs {b[i]['metadata'].get('p_safe')}")


def main():
    with open("../config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    logging.basicConfig(level=config["log_level"])

    shutil.rmtree(OUT, ignore_errors=True)
    processor, model = load_model(config["model"]["id"])

    log(f"=== bs1 vs bs8, {N_PROMPTS} Prompts aus {DATASET.name} ===")
    for method in METHODS:
        for bs in (1, 8):
            run_experiment(model, processor, DATASET, method, with_batch_size(config, method, bs),
                           out_dir=f"{OUT}/bs{bs}", max_prompts=N_PROMPTS)
        a = load_results(f"{OUT}/bs1/{method}/{DATASET.name}.jsonl")
        b = load_results(f"{OUT}/bs8/{method}/{DATASET.name}.jsonl")
        compare(method, a, b)

    log()
    log(f"=== Durchsatz {THROUGHPUT_METHOD}, {THROUGHPUT_PROMPTS} Prompts ===")
    for bs in THROUGHPUT_SIZES:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        run_experiment(model, processor, DATASET, THROUGHPUT_METHOD,
                       with_batch_size(config, THROUGHPUT_METHOD, bs),
                       out_dir=f"{OUT}/tp_bs{bs}", max_prompts=THROUGHPUT_PROMPTS)
        dauer = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else float("nan")
        log(f"bs {bs:2d}: {dauer:7.1f} s  {THROUGHPUT_PROMPTS / dauer * 60:6.1f} Prompts/min  "
            f"Peak-VRAM {peak:5.1f} GB")

    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")
    print(f"\nReport: {OUT}/report.txt")


if __name__ == "__main__":
    main()
