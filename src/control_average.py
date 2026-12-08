"""Control for research question (ii): is it really the ORDER of the games that helps?

Model (4) is trained again with the same settings and seeds, but every team's 10 games are
replaced by their average (repeated 10 times). The network is identical and only the order is
removed, so (4) vs. this control isolates the value of the order.

This is an unplanned check made after the test run. It changes no frozen model or result file.

Usage:  python src/control_average.py      (about 3-5 minutes on a CPU)
"""
import json

import numpy as np
import pandas as pd
import torch

from baselines import bootstrap_diff, scores
from config import M_MAX, PROCESSED
from evaluate import NEW_DATA_END, logit, lstm_predict, refit_offset, sigmoid
from train_lstm import get_loader, make_model, train
from tune_lstm import CONFIG_FILE, SEEDS


def average_games(seq, m):
    last = seq[:, -m:, :]
    return np.repeat(last.mean(axis=1, keepdims=True), m, axis=1).astype(np.float32)


def main():
    file = np.load(PROCESSED / f"sequences_m{M_MAX}.npz")
    d = {k: file[k] for k in ["home_seq", "away_seq", "x", "y", "split"]}
    meta = pd.read_csv(PROCESSED / f"sequences_m{M_MAX}_meta.csv")
    y, split = d["y"], d["split"]
    cfg = json.loads(CONFIG_FILE.read_text())["matchup"]
    m = cfg["m"]

    ctrl = {"x": d["x"], "y": y, "home_seq": average_games(d["home_seq"], m),
            "away_seq": average_games(d["away_seq"], m)}
    inputs = [torch.tensor(ctrl[k]) for k in ["home_seq", "away_seq", "x"]]

    probs = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        train_loader = get_loader(ctrl, split == "train", m, shuffle=True)
        val_loader = get_loader(ctrl, split == "val", m, shuffle=False)
        model = make_model("matchup", cfg)
        _, val_losses, best_epoch = train(model, train_loader, val_loader, cfg["lr"], verbose=False)
        model.eval()
        with torch.no_grad():
            probs.append(torch.sigmoid(model(*inputs)).numpy())
        print(f"seed {seed}: best epoch {best_epoch}, val log-loss {val_losses[best_epoch - 1]:.4f}")

    preds = {"(4) original": lstm_predict(d, "matchup"), "(4) averages only": np.mean(probs, axis=0)}

    masks = {"val": split == "val", "test": split == "test",
             "new": (split == "new") & (meta["date"] <= NEW_DATA_END).to_numpy()}
    refit = split == "retrain"
    for name, mask in masks.items():
        p = {}
        for k, v in preds.items():
            offset = 0.0 if name == "val" else refit_offset(y[refit], v[refit])
            p[k] = sigmoid(logit(v) + offset)[mask]
        print(f"\n{name} ({mask.sum()} games)")
        for k in p:
            print(f"  {k}: log-loss {scores(y[mask], p[k])['log_loss']:.4f}")
        diff, low, high = bootstrap_diff(y[mask], p["(4) original"], p["(4) averages only"])
        print(f"  original - averages only: {diff:+.4f} [{low:+.4f}, {high:+.4f}]")


if __name__ == "__main__":
    main()
