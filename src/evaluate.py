"""Evaluate the frozen models on one split (val, test or new).

Everything here was decided on the validation seasons:
- baselines: logistic regression with C = 0.003, static averages over the last 6 games
- LSTMs: settings from tune_lstm.py, average of the 5 seeds
- home advantage: one offset per model, re-fitted on 2021/22

Run it only once on test and once on the new 2026/27 games.

Usage:
 python src/evaluate.py val
 python src/evaluate.py test
 python src/evaluate.py new
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baselines import bootstrap_diff, confidence_table, scores, static_features
from config import PROCESSED, ROOT, M_MAX
from train_lstm import MODELS_DIR, make_model, run_name
from tune_lstm import CONFIG_FILE, SEEDS

NEW_DATA_END = "2026-12-05"   # last day of the new data
C = 0.003                     # chosen on validation
M_STATIC = 6                  # chosen on validation

MODELS = ["Home team", "(1) Net ratings and rest", "(2) Static averages",
          "(3) Shared LSTM", "(4) Shared LSTM + bilinear"]

# comparisons for research question
COMPARISONS = [
    ("(2) Static averages", "(1) Net ratings and rest"),    # does style help?
    ("(3) Shared LSTM", "(1) Net ratings and rest"),        # does recent form help?
    ("(4) Shared LSTM + bilinear", "(3) Shared LSTM"),      # do matchups help?
    ("(4) Shared LSTM + bilinear", "(2) Static averages"),  # does the order help?
]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def lstm_predict(d, model_name):
    # load the 5 saved seeds and average predictions
    configs = json.loads(CONFIG_FILE.read_text())
    cfg = configs[model_name]
    m = cfg["m"]
    home_seq = torch.tensor(d["home_seq"][:, -m:, :])
    away_seq = torch.tensor(d["away_seq"][:, -m:, :])
    x = torch.tensor(d["x"])

    all_probs = []
    for seed in SEEDS:
        model = make_model(model_name, cfg)
        model.load_state_dict(torch.load(MODELS_DIR / (run_name(model_name, cfg, seed) + ".pt")))
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(home_seq, away_seq, x)).numpy()
        all_probs.append(p)
    return np.mean(all_probs, axis=0)


def refit_offset(y, p):
    # find the offset that gives the lowest log-loss on 2021/22
    def loss(offset):
        q = sigmoid(logit(p) + offset)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    result = minimize_scalar(loss, bounds=(-1, 1), method="bounded")
    return result.x


def calibration_plot(y, p2, p4, path, title):
    bins = np.linspace(0, 1, 11)
    plt.figure(figsize=(4.2, 3.2), dpi=200)
    plt.plot([0, 1], [0, 1], "--", color="gray", label="perfect")
    for p, label in [(p2, "(2) Static averages"), (p4, "(4) Shared LSTM + bilinear")]:
        xs, ys = [], []
        for i in range(10):
            in_bin = (p >= bins[i]) & (p < bins[i + 1])
            if in_bin.sum() >= 20:
                xs.append(p[in_bin].mean())
                ys.append(y[in_bin].mean())
        plt.plot(xs, ys, marker="o", label=label)
    plt.xlim(0.1, 0.95)
    plt.ylim(0.1, 0.95)
    plt.xlabel("Predicted P(home win)")
    plt.ylabel("Observed home-win rate")
    plt.title(title, fontsize=10)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main():
    split_name = sys.argv[1] if len(sys.argv) > 1 else "val"

    d = np.load(PROCESSED / f"sequences_m{M_MAX}.npz")
    meta = pd.read_csv(PROCESSED / f"sequences_m{M_MAX}_meta.csv")
    y = d["y"]
    split = d["split"]
    train = split == "train"

    # 1) predictions of all models for all games
    preds = {}
    preds["Home team"] = np.full(len(y), y[train].mean())

    lr_net = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
    lr_net.fit(d["x"][train], y[train])
    preds["(1) Net ratings and rest"] = lr_net.predict_proba(d["x"])[:, 1]

    X_static = static_features(d, M_STATIC)
    lr_static = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
    lr_static.fit(X_static[train], y[train])
    preds["(2) Static averages"] = lr_static.predict_proba(X_static)[:, 1]

    preds["(3) Shared LSTM"] = lstm_predict(d, "form")
    preds["(4) Shared LSTM + bilinear"] = lstm_predict(d, "matchup")

    # 2) re-fit home advantage on 2021/22
    refit = split == "retrain"
    for name in MODELS:
        if split_name == "val":
            offset = 0.0
        else:
            offset = refit_offset(y[refit], preds[name][refit])
        print(f"{name}: home-advantage offset {offset:.3f}")
        preds[name] = sigmoid(logit(preds[name]) + offset)

    # 3) select games to evaluate
    mask = split == split_name
    if split_name == "new":
        mask = mask & (meta["date"] <= NEW_DATA_END).to_numpy()
    y_eval = y[mask]
    print(f"\nEvaluating on {split_name}: {mask.sum()} games, home-win rate {y_eval.mean():.3f}")

    # 4) quantitative results
    print("\nModel | log-loss | Brier | accuracy")
    rows = []
    for name in MODELS:
        s = scores(y_eval, preds[name][mask])
        print(f"{name} | {s['log_loss']:.4f} | {s['brier']:.4f} | {s['accuracy']:.3f}")
        rows.append({"model": name, **s})
    pd.DataFrame(rows).round(4).to_csv(ROOT / "reports" / f"final_{split_name}_results.csv", index=False)

    print("\nBootstrap (difference in log-loss, negative = first model is better):")
    rows = []
    for a, b in COMPARISONS + [(name, "Home team") for name in MODELS[1:]]:
        diff, low, high = bootstrap_diff(y_eval, preds[a][mask], preds[b][mask])
        significant = high < 0 or low > 0
        print(f"{a} vs {b}: {diff:+.4f} [{low:+.4f}, {high:+.4f}] significant: {significant}")
        rows.append({"comparison": f"{a} vs {b}", "diff": diff, "low": low, "high": high,
                     "significant": significant})
    pd.DataFrame(rows).round(4).to_csv(ROOT / "reports" / f"final_{split_name}_bootstrap.csv", index=False)

    # 5) qualitative results
    games = meta[mask].reset_index(drop=True)[["date", "home", "away", "home_win"]]
    for name in MODELS:
        games[name] = preds[name][mask].round(3)
    games.to_csv(ROOT / "reports" / f"final_{split_name}_predictions.csv", index=False)

    p2 = games["(2) Static averages"].to_numpy()
    p4 = games["(4) Shared LSTM + bilinear"].to_numpy()
    same_pick = np.mean((p4 > 0.5) == (p2 > 0.5))
    print(f"\n(4) and (2) pick the same winner in {same_pick:.1%} of games")

    print("\nAccuracy by confidence, model (4):")
    print(confidence_table(y_eval, p4))
    print("\nAccuracy by confidence, model (2):")
    print(confidence_table(y_eval, p2))

    games["difference"] = (p4 - p2).round(3)
    biggest = games.loc[games["difference"].abs().sort_values(ascending=False).index].head(10)
    print("\nGames where (4) and (2) disagree the most:")
    print(biggest[["date", "home", "away", "home_win", "(2) Static averages",
                   "(4) Shared LSTM + bilinear"]].to_string(index=False))
    biggest.to_csv(ROOT / "reports" / f"final_{split_name}_disagreements.csv", index=False)

    wrong = games[(p4 > 0.5) != (games["home_win"] == 1)].copy()
    wrong["confidence"] = np.maximum(wrong["(4) Shared LSTM + bilinear"],
                                     1 - wrong["(4) Shared LSTM + bilinear"])
    misses = wrong.sort_values("confidence", ascending=False).head(10)
    print("\nBiggest misses of (4) (confident but wrong):")
    print(misses[["date", "home", "away", "home_win", "(4) Shared LSTM + bilinear"]].to_string(index=False))
    misses.to_csv(ROOT / "reports" / f"final_{split_name}_misses.csv", index=False)

    calibration_plot(y_eval, p2, p4, ROOT / "reports" / "figures" / f"calibration_{split_name}.png",
                     f"Calibration ({split_name})")
    print(f"\nSaved results to reports/final_{split_name}_*.csv")


if __name__ == "__main__":
    main()