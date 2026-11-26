"""Train the BiLSTM on step-1 train, early-stop on validation. Never touches the test set.

Run from the signsense folder:  .venv\\Scripts\\python.exe src\\train_lstm.py
Outputs: results/models/bilstm_step1.pt, results/train_log_step1.json,
         results/figures/step1_training_curves.png
"""
import json
import os
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from dataset import ROOT, ClipDataset, load_split  # noqa: E402
from models import BiLSTM  # noqa: E402
from plots import training_curves  # noqa: E402

SEED = 42
CFG = dict(hidden=128, layers=2, dropout=0.3, lr=1e-3, batch_size=32, max_epochs=300,
           patience=40, grad_clip=1.0, seed=SEED,
           early_stopping="best val top-1 accuracy; ties broken by lower val loss")
RES = os.path.join(ROOT, "results")


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.use_deterministic_algorithms(True)


def run_epoch(model, loader, opt=None):
    train = opt is not None
    model.train(train)
    tot_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            if train:
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
                opt.step()
            tot_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return tot_loss / n, correct / n


def main():
    set_seed(SEED)
    os.makedirs(os.path.join(RES, "models"), exist_ok=True)
    os.makedirs(os.path.join(RES, "figures"), exist_ok=True)
    with open(os.path.join(ROOT, "data", "splits", "step1", "label_map.json")) as f:
        label_map = json.load(f)

    tr, va = load_split("train"), load_split("val")
    assert not np.isnan(tr["X"]).any() and not np.isnan(va["X"]).any()
    g = torch.Generator().manual_seed(SEED)
    tr_dl = DataLoader(ClipDataset(tr["X"], tr["y"], tr["zero_mask"], train=True, seed=SEED),
                       batch_size=CFG["batch_size"], shuffle=True, generator=g)
    va_dl = DataLoader(ClipDataset(va["X"], va["y"]), batch_size=128)

    model = BiLSTM(n_classes=len(label_map), hidden=CFG["hidden"], layers=CFG["layers"],
                   dropout=CFG["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
    hist = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc"]}
    best = (-1.0, float("inf"))
    best_epoch, bad, t0 = 0, 0, time.time()

    for ep in range(1, CFG["max_epochs"] + 1):
        trl, tra = run_epoch(model, tr_dl, opt)
        val, vaa = run_epoch(model, va_dl)
        for k, v in zip(hist, (trl, tra, val, vaa)):
            hist[k].append(v)
        if (vaa, -val) > (best[0], -best[1]):
            best, best_epoch, bad = (vaa, val), ep, 0
            torch.save({"state_dict": model.state_dict(), "cfg": CFG, "label_map": label_map,
                        "epoch": ep, "val_acc": vaa, "val_loss": val},
                       os.path.join(RES, "models", "bilstm_step1.pt"))
        else:
            bad += 1
        if ep % 10 == 0 or ep == 1:
            print(f"ep {ep:3d}  train loss {trl:.3f} acc {tra:.3f} | val loss {val:.3f} acc {vaa:.3f}"
                  f" | best ep {best_epoch} ({best[0]:.3f})  {time.time() - t0:.0f}s", flush=True)
        if bad >= CFG["patience"]:
            print(f"early stop at epoch {ep}")
            break

    training_curves(hist, best_epoch, os.path.join(RES, "figures", "step1_training_curves.png"))
    log = {"cfg": CFG, "best_epoch": best_epoch, "best_val_acc": best[0], "best_val_loss": best[1],
           "epochs_run": len(hist["train_loss"]), "n_train": int(len(tr["y"])),
           "n_val": int(len(va["y"])), "seconds": round(time.time() - t0, 1), "history": hist}
    with open(os.path.join(RES, "train_log_step1.json"), "w") as f:
        json.dump(log, f, indent=1)
    print(f"best epoch {best_epoch}: val acc {best[0]:.4f}, val loss {best[1]:.4f}")


if __name__ == "__main__":
    main()
