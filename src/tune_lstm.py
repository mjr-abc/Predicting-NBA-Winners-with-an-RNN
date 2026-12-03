"""Tune the LSTM hyperparameters on the validation seasons

For each model, the search goes through the stages below. In every stage, all other
hyperparameters stay at their current best value. A new value replaces the current one only if it
lowers the validation log-loss (seed 0) by more than MIN_GAIN. Smaller differences are within the
noise between random seeds, so the simpler default is kept. Afterwards the final configuration is
trained with seeds 1-4, so that evaluate.py can average 5 seeds.

Usage:
 python src/tune_lstm.py            # both models
 python src/tune_lstm.py matchup    # one model

Outputs: 
 reports/lstm_runs.csv (every run)
 reports/lstm_best_config.json, models/*.pt
"""
import json
import sys

from config import ROOT
from train_lstm import DEFAULT, run

STAGES = [("hidden_size", [8, 16, 32, 64]),
          ("num_layers", [1, 2]),
          ("dropout", [0.0, 0.3, 0.5]),
          ("lr", [3e-4, 1e-3, 3e-3]),
          ("m", [4, 6, 8, 10])]
SEEDS = [0, 1, 2, 3, 4]
MIN_GAIN = 0.0005   # about one standard deviation of validation log-loss between seeds
CONFIG_FILE = ROOT / "reports" / "lstm_best_config.json"


def tune(model_name):
    best = dict(DEFAULT)
    done = {}   # configuration -> validation log-loss (seed 0)
    for param, values in STAGES:
        print(f"\n=== {model_name}: tuning {param} over {values} ===")
        for value in values:
            cfg = {**best, param: value}
            key = tuple(cfg.items())
            if key not in done:
                done[key] = run(model_name, cfg, seed=0, stage=param, verbose=False)
        scores = {value: done[tuple({**best, param: value}.items())] for value in values}
        candidate = min(scores, key=scores.get)
        if scores[candidate] < scores[best[param]] - MIN_GAIN:
            best[param] = candidate
        print(f"-> keep {param} = {best[param]} (val log-loss {scores[best[param]]:.4f})")

    print(f"\n=== {model_name}: final configuration {best}; training seeds 1-4 ===")
    for seed in SEEDS[1:]:
        run(model_name, best, seed=seed, stage="seeds", verbose=False)
    return best


def main():
    models = sys.argv[1:] or ["form", "matchup"]
    configs = json.loads(CONFIG_FILE.read_text()) if CONFIG_FILE.exists() else {}
    for model_name in models:
        configs[model_name] = tune(model_name)
        CONFIG_FILE.write_text(json.dumps(configs, indent=2))
    print(f"\nSaved {CONFIG_FILE}:\n{json.dumps(configs, indent=2)}")


if __name__ == "__main__":
    main()