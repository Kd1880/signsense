"""Evaluate the saved BiLSTM ONCE on the step-1 test set.

The test arrays keep their natural NaNs; for this clean evaluation they are filled with the
same rule as training (linear interpolation, then 0). A marker file blocks accidental
re-runs (pass --force to override, and say so in the report if you do).

Run from the signsense folder:  .venv\\Scripts\\python.exe src\\test_lstm.py
Outputs: results/metrics_step1.json, results/figures/step1_confusion_matrix.png
"""
import json
import os
import sys
from datetime import datetime

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, top_k_accuracy_score

sys.path.insert(0, os.path.dirname(__file__))
from dataset import ROOT, fill_split, load_split  # noqa: E402
from models import BiLSTM  # noqa: E402
from plots import confusion_matrix_png  # noqa: E402

RES = os.path.join(ROOT, "results")
MARKER = os.path.join(RES, ".step1_test_done")


def main():
    if os.path.exists(MARKER) and "--force" not in sys.argv:
        sys.exit(f"Test set already evaluated ({open(MARKER).read().strip()}). "
                 "Use --force only if you have a documented reason.")
    ck = torch.load(os.path.join(RES, "models", "bilstm_step1.pt"), weights_only=False)
    label_map = ck["label_map"]
    names = [k for k, _ in sorted(label_map.items(), key=lambda kv: kv[1])]
    cfg = ck["cfg"]
    model = BiLSTM(n_classes=len(names), hidden=cfg["hidden"], layers=cfg["layers"],
                   dropout=cfg["dropout"])
    model.load_state_dict(ck["state_dict"])
    model.eval()

    te = load_split("test")
    X = fill_split(te["X"])
    y = te["y"]
    with torch.no_grad():
        prob = torch.softmax(model(torch.from_numpy(X)), 1).numpy()
    pred = prob.argmax(1)
    all_labels = list(range(len(names)))
    present = sorted(set(y.tolist()))

    per_f1 = f1_score(y, pred, labels=present, average=None, zero_division=0)
    support = np.bincount(y, minlength=len(names))
    cm = confusion_matrix(y, pred, labels=all_labels)

    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if cm[i, j] + cm[j, i]:
                pairs.append({"pair": [names[i], names[j]], "total": int(cm[i, j] + cm[j, i]),
                              f"{names[i]}->{names[j]}": int(cm[i, j]),
                              f"{names[j]}->{names[i]}": int(cm[j, i])})
    pairs.sort(key=lambda p: -p["total"])

    metrics = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "model": "BiLSTM 2x128, dropout 0.3",
        "checkpoint_epoch": ck["epoch"], "checkpoint_val_acc": ck["val_acc"],
        "n_test": int(len(y)), "n_classes_in_test": len(present),
        "classes_absent_from_test": [names[i] for i in all_labels if i not in present],
        "test_nan_handling": "natural NaNs filled like training: per clip and feature, linear "
                             "interpolation between observed frames, nearest value held at clip "
                             "start/end, 0 if never observed (preprocess.fill_nan)",
        "top1_accuracy": float(accuracy_score(y, pred)),
        "top5_accuracy": float(top_k_accuracy_score(y, prob, k=5, labels=all_labels)),
        "macro_f1": float(np.mean(per_f1)),
        "macro_f1_note": f"mean of per-class F1 over the {len(present)} classes present in test",
        "per_class_f1": {names[c]: {"f1": round(float(f), 4), "test_support": int(support[c])}
                         for c, f in zip(present, per_f1)},
        "top5_confused_pairs": pairs[:5],
        "confusion_matrix": {"labels": names, "counts_true_rows_pred_cols": cm.tolist()},
        "limitations": ["clip-level split, possible signer overlap (no signer IDs in INCLUDE CSVs)",
                        "small test set: 192 clips, 1-9 per class"],
    }
    with open(os.path.join(RES, "metrics_step1.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    confusion_matrix_png(cm, names, os.path.join(RES, "figures", "step1_confusion_matrix.png"),
                         f"BiLSTM on INCLUDE-50 test (n={len(y)}): top-1 {metrics['top1_accuracy']:.3f}")
    with open(MARKER, "w") as f:
        f.write(metrics["evaluated_at"])

    print(f"test clips {len(y)} | top-1 {metrics['top1_accuracy']:.4f} | top-5 "
          f"{metrics['top5_accuracy']:.4f} | macro F1 {metrics['macro_f1']:.4f}")
    print("5 most-confused pairs:")
    for p in pairs[:5]:
        print("  ", p)
    worst = sorted(metrics["per_class_f1"].items(), key=lambda kv: kv[1]["f1"])[:8]
    print("lowest per-class F1:", [(k, v["f1"], v["test_support"]) for k, v in worst])


if __name__ == "__main__":
    main()
