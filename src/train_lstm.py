"""Neural models (3) and (4), final version for the final report.

  (3) FormLSTM     shared LSTM -> one form score per team
  (4) MatchupLSTM  shared LSTM -> offense state o and defense state d -> bilinear matchup

Both models also get x (net rating difference, home rest, away rest) through one linear layer.
Trained on the training seasons; early stopping and all choices use the validation seasons only.
The best weights are saved to models/ so that evaluate.py can use the frozen models later.

Usage (one run):
python src/train_lstm.py matchup --hidden_size 32 --num_layers 1 --dropout 0.3
python src/train_lstm.py form --lr 3e-4 --m 6 --seed 1

Tuning of all hyperparameters: see tune_lstm.py
"""
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import PROCESSED, ROOT, M_MAX, TEAM_STEP

# Defaults (tune_lstm.py changes hidden_size, num_layers, dropout, lr and m)
DEFAULT = {"hidden_size": 16, "num_layers": 1, "dropout": 0.3, "lr": 1e-3, "m": M_MAX}
STATE_SIZE = 8
WEIGHT_DECAY = 1e-3
BATCH_SIZE = 256
MAX_EPOCHS = 60
PATIENCE = 8    # early stopping: stop after 8 epochs without a better validation loss

MODELS_DIR = ROOT / "models"


class FormLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1, dropout=0.3):
        super(FormLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rnn = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,
                           dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc_form = nn.Linear(hidden_size, 1)
        self.fc_x = nn.Linear(3, 1)

    def encode(self, seq):
        h0 = torch.zeros(self.num_layers, seq.size(0), self.hidden_size)
        c0 = torch.zeros(self.num_layers, seq.size(0), self.hidden_size)
        out, __ = self.rnn(seq, (h0, c0))
        return self.dropout(out[:, -1, :])

    def forward(self, home_seq, away_seq, x):
        f_home = self.fc_form(self.encode(home_seq))
        f_away = self.fc_form(self.encode(away_seq))
        return (f_home - f_away + self.fc_x(x)).squeeze(1)


class MatchupLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1, dropout=0.3, state_size=STATE_SIZE):
        super(MatchupLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rnn = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,
                           dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc_off = nn.Linear(hidden_size, state_size)
        self.fc_def = nn.Linear(hidden_size, state_size)
        self.bilinear = nn.Bilinear(state_size, state_size, 1)
        self.fc_x = nn.Linear(3, 1)

    def encode(self, seq):
        h0 = torch.zeros(self.num_layers, seq.size(0), self.hidden_size)
        c0 = torch.zeros(self.num_layers, seq.size(0), self.hidden_size)
        out, __ = self.rnn(seq, (h0, c0))
        h = self.dropout(out[:, -1, :])
        return self.fc_off(h), self.fc_def(h)

    def forward(self, home_seq, away_seq, x):
        o_home, d_home = self.encode(home_seq)
        o_away, d_away = self.encode(away_seq)
        matchup = self.bilinear(o_home, d_away) - self.bilinear(o_away, d_home)
        return (matchup + self.fc_x(x)).squeeze(1)


def make_model(model_name, cfg):
    model_class = FormLSTM if model_name == "form" else MatchupLSTM
    return model_class(len(TEAM_STEP), cfg["hidden_size"], cfg["num_layers"], cfg["dropout"])


def run_name(model_name, cfg, seed):
    return (f"{model_name}_h{cfg['hidden_size']}_l{cfg['num_layers']}_d{cfg['dropout']}"
            f"_lr{cfg['lr']}_m{cfg['m']}_seed{seed}")


def get_loader(d, mask, m, shuffle):
    ds = TensorDataset(torch.tensor(d["home_seq"][mask][:, -m:, :]),
                       torch.tensor(d["away_seq"][mask][:, -m:, :]),
                       torch.tensor(d["x"][mask]), torch.tensor(d["y"][mask]))
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


def get_loss(model, loader, criterion):
    model.eval()
    total, n, probs = 0.0, 0, []
    with torch.no_grad():
        for home_seq, away_seq, x, y in loader:
            pred = model(home_seq, away_seq, x)
            total += criterion(pred, y).item() * len(y)
            n += len(y)
            probs.append(torch.sigmoid(pred))
    return total / n, torch.cat(probs).numpy()


def train(model, train_loader, val_loader, lr, verbose=True):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    train_losses, val_losses = [], []
    best_loss, best_epoch, best_state = float("inf"), 0, None

    for epoch in range(MAX_EPOCHS):
        model.train()
        for home_seq, away_seq, x, y in train_loader:
            optimizer.zero_grad()
            pred = model(home_seq, away_seq, x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()

        train_loss, __ = get_loss(model, train_loader, criterion)
        val_loss, __ = get_loss(model, val_loader, criterion)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        if verbose:
            print(f"Epoch {epoch + 1}: train loss {train_loss:.4f}, val loss {val_loss:.4f}")

        # early stopping
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch + 1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch + 1 - best_epoch >= PATIENCE:
            break

    model.load_state_dict(best_state)
    return train_losses, val_losses, best_epoch


def plot_curves(train_losses, val_losses, best_epoch, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(4.2, 3.2), dpi=200)
    plt.plot(epochs, train_losses, label="training")
    plt.plot(epochs, val_losses, label="validation")
    plt.axvline(best_epoch, ls="--", color="gray", lw=1)
    plt.xlabel("Epoch")
    plt.ylabel("Log-loss")
    plt.title(title, fontsize=10)
    plt.legend(frameon=False)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path)
    plt.close()


def run(model_name, cfg, seed, stage="single", verbose=True):
    torch.manual_seed(seed)
    d = np.load(PROCESSED / f"sequences_m{M_MAX}.npz")
    train_loader = get_loader(d, d["split"] == "train", cfg["m"], shuffle=True)
    val_loader = get_loader(d, d["split"] == "val", cfg["m"], shuffle=False)

    model = make_model(model_name, cfg)
    name = run_name(model_name, cfg, seed)
    n_params = sum(p.numel() for p in model.parameters())
    train_losses, val_losses, best_epoch = train(model, train_loader, val_loader, cfg["lr"], verbose)

    MODELS_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODELS_DIR / f"{name}.pt")
    row = {"stage": stage, "run": name, "model": model_name, **cfg, "seed": seed,
           "parameters": n_params, "best_epoch": best_epoch,
           "train_log_loss": round(train_losses[best_epoch - 1], 4),
           "val_log_loss": round(val_losses[best_epoch - 1], 4)}
    out = ROOT / "reports"
    results_file = out / "lstm_runs.csv"
    pd.DataFrame([row]).to_csv(results_file, mode="a", header=not results_file.exists(), index=False)

    title = {"form": "(3) Shared LSTM", "matchup": "(4) Shared LSTM + bilinear"}[model_name]
    plot_curves(train_losses, val_losses, best_epoch, title,
                out / "figures" / f"learning_curves_{name}.png")
    print(f"{name}: {n_params} parameters, best epoch {best_epoch}, "
          f"val log-loss {row['val_log_loss']:.4f}")
    return row["val_log_loss"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["form", "matchup"])
    ap.add_argument("--hidden_size", type=int, default=DEFAULT["hidden_size"])
    ap.add_argument("--num_layers", type=int, default=DEFAULT["num_layers"])
    ap.add_argument("--dropout", type=float, default=DEFAULT["dropout"])
    ap.add_argument("--lr", type=float, default=DEFAULT["lr"])
    ap.add_argument("--m", type=int, default=DEFAULT["m"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = {k: getattr(args, k) for k in DEFAULT}
    run(args.model, cfg, args.seed)


if __name__ == "__main__":
    main()