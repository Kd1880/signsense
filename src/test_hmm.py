"""Step 2: evaluate the selected HMM ONCE on test, and compare with the step-1 BiLSTM.

Test NaNs are filled exactly as for the LSTM (dataset.fill_split = preprocess.fill_nan).
The LSTM is re-run on the same test clips only to get its per-clip predictions for a paired
(McNemar) comparison; the script asserts this reproduces the step-1 top-1 exactly.
Inference time is measured on the VALIDATION clips, one clip at a time, for both models.

Run from the signsense folder:  .venv\\Scripts\\python.exe src\\test_hmm.py
Outputs: results/metrics_step2.json, results/figures/step2_confusion_matrix.png
"""
import json
import os
import pickle
import sys
import time
from datetime import datetime

import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, top_k_accuracy_score

sys.path.insert(0, os.path.dirname(__file__))
from dataset import ROOT, fill_split, load_split  # noqa: E402
from models import BiLSTM  # noqa: E402
from plots import confusion_matrix_png  # noqa: E402
import train_hmm  # noqa: E402  (needed to unpickle HMMClassifier)

# a pickle written by `python src/train_hmm.py` records the class as __main__.HMMClassifier
sys.modules["__main__"].HMMClassifier = train_hmm.HMMClassifier

RES = os.path.join(ROOT, "results")
MARKER = os.path.join(RES, ".step2_test_done")


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 4), round(c + h, 4)]


def metric_block(y, scores, names):
    pred = scores.argmax(1)
    labels = list(range(len(names)))
    present = sorted(set(y.tolist()))
    per_f1 = f1_score(y, pred, labels=present, average=None, zero_division=0)
    cm = confusion_matrix(y, pred, labels=labels)
    pairs = []
    for i in labels:
        for j in range(i + 1, len(names)):
            if cm[i, j] + cm[j, i]:
                pairs.append({"pair": [names[i], names[j]], "total": int(cm[i, j] + cm[j, i]),
                              f"{names[i]}->{names[j]}": int(cm[i, j]),
                              f"{names[j]}->{names[i]}": int(cm[j, i])})
    pairs.sort(key=lambda p: -p["total"])
    support = np.bincount(y, minlength=len(names))
    k = int((pred == y).sum())
    return pred, cm, {
        "n_test": int(len(y)),
        "top1_accuracy": float(accuracy_score(y, pred)),
        "top1_correct": k,
        "top1_95ci_wilson": wilson(k, len(y)),
        "top5_accuracy": float(top_k_accuracy_score(y, scores, k=5, labels=labels)),
        "macro_f1": float(np.mean(per_f1)),
        "macro_f1_note": f"mean per-class F1 over the {len(present)} classes present in test",
        "per_class_f1": {names[c]: {"f1": round(float(f), 4), "test_support": int(support[c])}
                         for c, f in zip(present, per_f1)},
        "top5_confused_pairs": pairs[:5],
        "confusion_matrix": {"labels": names, "counts_true_rows_pred_cols": cm.tolist()},
    }


def ms_per_clip(fn, X, warmup=3):
    for x in X[:warmup]:
        fn(x[None])
    t = []
    for x in X:
        t0 = time.perf_counter()
        fn(x[None])
        t.append((time.perf_counter() - t0) * 1000)
    return round(float(np.median(t)), 2)


def main():
    if os.path.exists(MARKER) and "--force" not in sys.argv:
        sys.exit(f"Test set already evaluated for step 2 ({open(MARKER).read().strip()}).")
    with open(os.path.join(ROOT, "data", "splits", "step1", "label_map.json")) as f:
        label_map = json.load(f)
    names = [k for k, _ in sorted(label_map.items(), key=lambda kv: kv[1])]
    with open(os.path.join(RES, "models", "hmm_step2.pkl"), "rb") as f:
        hmm = pickle.load(f)
    with open(os.path.join(RES, "hmm_val_grid_step2.json")) as f:
        grid = json.load(f)
    with open(os.path.join(RES, "metrics_step1.json")) as f:
        m1 = json.load(f)
    with open(os.path.join(RES, "train_log_step1.json")) as f:
        lstm_log = json.load(f)

    te, va = load_split("test"), load_split("val")
    X, y = fill_split(te["X"]), te["y"]

    # ---- HMM on test (the one evaluation) --------------------------------------------
    ll = hmm.loglik(X)
    hmm_pred, hmm_cm, hmm_block = metric_block(y, ll, names)

    # ---- LSTM per-clip predictions (reproduces step 1) --------------------------------
    ck = torch.load(os.path.join(RES, "models", "bilstm_step1.pt"), weights_only=False)
    c = ck["cfg"]
    lstm = BiLSTM(n_classes=len(names), hidden=c["hidden"], layers=c["layers"], dropout=c["dropout"])
    lstm.load_state_dict(ck["state_dict"])
    lstm.eval()
    with torch.no_grad():
        lstm_pred = lstm(torch.from_numpy(X)).argmax(1).numpy()
    lstm_acc = float((lstm_pred == y).mean())
    assert abs(lstm_acc - m1["top1_accuracy"]) < 1e-9, (lstm_acc, m1["top1_accuracy"])

    # paired comparison on the same clips (exact McNemar = binomial test on disagreements)
    lstm_only = int(((lstm_pred == y) & (hmm_pred != y)).sum())
    hmm_only = int(((hmm_pred == y) & (lstm_pred != y)).sum())
    mcnemar_p = float(binomtest(lstm_only, lstm_only + hmm_only, 0.5).pvalue) \
        if lstm_only + hmm_only else 1.0

    # ---- timing (validation clips, batch size 1, CPU) ---------------------------------
    torch.set_num_threads(max(1, torch.get_num_threads()))
    with torch.no_grad():
        lstm_ms = ms_per_clip(lambda x: lstm(torch.from_numpy(x)), va["X"])
    hmm_ms = ms_per_clip(hmm.loglik, va["X"])

    sel = grid["selected"]
    k_lstm = int((lstm_pred == y).sum())
    comparison = [
        {"model": f"HMM (PCA {sel['pca']}, {sel['states']} states, left-to-right)",
         "top1": round(hmm_block["top1_accuracy"], 4), "top1_95ci": hmm_block["top1_95ci_wilson"],
         "top5": round(hmm_block["top5_accuracy"], 4), "macro_f1": round(hmm_block["macro_f1"], 4),
         "train_seconds": sel["fit_seconds"], "inference_ms_per_clip": hmm_ms},
        {"model": "BiLSTM 2x128 (step 1)",
         "top1": round(m1["top1_accuracy"], 4), "top1_95ci": wilson(k_lstm, len(y)),
         "top5": round(m1["top5_accuracy"], 4), "macro_f1": round(m1["macro_f1"], 4),
         "train_seconds": lstm_log["seconds"], "inference_ms_per_clip": lstm_ms},
    ]
    out = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "hmm_config": sel, "hmm_selection": grid["selection_rule"],
        "test_nan_handling": "identical to step 1 (preprocess.fill_nan via dataset.fill_split)",
        **hmm_block,
        "comparison_with_bilstm": comparison,
        "paired_test": {"lstm_right_hmm_wrong": lstm_only, "hmm_right_lstm_wrong": hmm_only,
                        "exact_mcnemar_p": round(mcnemar_p, 6)},
        "notes": [
            "95% CIs are Wilson intervals on 192 test clips (about +/-3 points near 95%).",
            "train_seconds: HMM = fitting 50 HMMs for the selected config only (grid search "
            "not included); BiLSTM = full training run incl. per-epoch validation.",
            "inference_ms_per_clip: median over 77 validation clips, batch size 1, CPU, "
            "includes scaler+PCA for the HMM.",
            "clip-level split, possible signer overlap (no signer IDs).",
        ],
    }
    with open(os.path.join(RES, "metrics_step2.json"), "w") as f:
        json.dump(out, f, indent=1)
    confusion_matrix_png(hmm_cm, names, os.path.join(RES, "figures", "step2_confusion_matrix.png"),
                         f"HMM on INCLUDE-50 test (n={len(y)}): top-1 {hmm_block['top1_accuracy']:.3f}")
    with open(MARKER, "w") as f:
        f.write(out["evaluated_at"])

    for r in comparison:
        print(r)
    print("paired:", out["paired_test"])
    print("HMM top confused pairs:")
    for p in hmm_block["top5_confused_pairs"]:
        print("  ", p)
    worst = sorted(hmm_block["per_class_f1"].items(), key=lambda kv: kv[1]["f1"])[:8]
    print("HMM lowest per-class F1:", [(k, v["f1"], v["test_support"]) for k, v in worst])


if __name__ == "__main__":
    main()
