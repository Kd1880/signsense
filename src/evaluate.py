"""Step 3: landmark dropout x recovery experiment on the FROZEN step-1 LSTM and step-2 HMM.

  1. Tune Kalman/RTS (q, r) on VALIDATION only (same dropout types, separate seeds), by the
     reconstruction RMSE on simulated gaps. Freeze.
  2. Test set (natural NaNs kept), no model or parameter selection on it:
       A  natural gaps only
       B  random whole-hand dropout p in {10..50%}       hands: right / left / both
       C  burst whole-hand dropout L in {3,6,9,12} frames hands: right / left / both
     5 seeds each; every method sees the identical corrupted clips (paired design).
     LSTM: all settings. HMM: A, and B/C with both hands.
  3. Paired comparisons (bootstrap over clips + exact McNemar per seed) at p=30% and L=9.

Run from the signsense folder:  .venv\\Scripts\\python.exe src\\evaluate.py
Outputs: results/metrics_step3.json, results/step3_runs.csv, results/figures/step3_*.png
"""
import json
import os
import pickle
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest, spearmanr

sys.path.insert(0, os.path.dirname(__file__))
import train_hmm  # noqa: E402
from build_dataset import process  # noqa: E402
from dataset import ROOT, load_split  # noqa: E402
from dropout import apply_dropout, make_rng  # noqa: E402
from extract import N_POINTS  # noqa: E402
from hmm_fast import hmm_loglik_fast  # noqa: E402
from models import BiLSTM  # noqa: E402
from recovery import CAUSAL, METHODS, recover  # noqa: E402

sys.modules["__main__"].HMMClassifier = train_hmm.HMMClassifier

RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
SEEDS = [0, 1, 2, 3, 4]
P_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5]
L_LEVELS = [3, 6, 9, 12]
HANDS = ["right", "left", "both"]
TUNE_SEEDS = [100, 101]
Q_GRID = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
R_GRID = [1e-4, 1e-3, 1e-2]
KEY_SETTINGS = [("random", 0.3, "both"), ("burst", 9, "both"),
                ("random", 0.3, "right"), ("burst", 9, "right")]
COMPARISONS = [("hold", "kalman", "causal vs causal"), ("linear", "rts", "offline vs offline"),
               ("kalman", "linear", "best causal candidate vs step-1 offline method")]


def val_with_nans():
    path = os.path.join(ROOT, "data", "landmarks", "step3", "val_nan.npz")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df = pd.read_csv(os.path.join(ROOT, "data", "splits", "step1", "val.csv"))
        data, _ = process(df, keep_nan=True)
        assert np.array_equal(data["y"], load_split("val")["y"])
        np.savez_compressed(path, **data)
    return dict(np.load(path))


def rmse_on_sim(rec, truth, sim):
    """RMSE in shoulder-widths over x, y of points hidden by the simulation only."""
    if not sim.any():
        return np.nan
    r = rec.reshape(*sim.shape, 3)[..., :2][sim]
    t = truth.reshape(*sim.shape, 3)[..., :2][sim]
    return float(np.sqrt(np.mean((r - t) ** 2)))


def tune(Xv):
    corrupted = []
    for seed in TUNE_SEEDS:
        for kind, levels in (("random", P_LEVELS), ("burst", L_LEVELS)):
            for lv in levels:
                corrupted.append(apply_dropout(Xv, kind, lv, "both", make_rng(seed, kind, lv, "both")))
    grid = []
    for q in Q_GRID:
        for r in R_GRID:
            p = {"kalman": {"q": q, "r": r}, "rts": {"q": q, "r": r}}
            row = {"q": q, "r": r}
            for m in ("kalman", "rts"):
                row[f"{m}_val_rmse"] = float(np.mean([rmse_on_sim(recover(m, Xc, p), Xv, s)
                                                      for Xc, s in corrupted]))
            grid.append(row)
    best = {m: min(grid, key=lambda g: g[f"{m}_val_rmse"]) for m in ("kalman", "rts")}
    params = {m: {"q": best[m]["q"], "r": best[m]["r"]} for m in best}
    return params, grid


def bootstrap_diff(ca, cb, n_boot=10000, seed=0):
    """ca, cb: (seeds, clips) correctness. Mean-over-seeds per-clip difference, resampled by clip."""
    d = (ca.astype(float) - cb.astype(float)).mean(0)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return float(d.mean()), [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], \
        float(min(1.0, p))


def main():
    t_start = time.time()
    with open(os.path.join(ROOT, "data", "splits", "step1", "label_map.json")) as f:
        n_classes = len(json.load(f))
    ck = torch.load(os.path.join(RES, "models", "bilstm_step1.pt"), weights_only=False)
    c = ck["cfg"]
    lstm = BiLSTM(n_classes=n_classes, hidden=c["hidden"], layers=c["layers"], dropout=c["dropout"])
    lstm.load_state_dict(ck["state_dict"])
    lstm.eval()
    with open(os.path.join(RES, "models", "hmm_step2.pkl"), "rb") as f:
        hmm = pickle.load(f)

    def lstm_correct(X, y):
        with torch.no_grad():
            return lstm(torch.from_numpy(X)).argmax(1).numpy() == y

    def hmm_correct(X, y):
        return hmm_loglik_fast(hmm, X).argmax(1) == y

    # ---- 1. tune on validation ----------------------------------------------------------
    params, tune_grid = tune(val_with_nans()["X"])
    print("tuned on validation:", params, flush=True)

    te = load_split("test")
    Xt, y = te["X"], te["y"]
    rows, key_correct = [], {}

    # ---- 2A. natural gaps only ------------------------------------------------------------
    for m in METHODS:
        rec = recover(m, Xt, params)
        for model, fn in (("lstm", lstm_correct), ("hmm", hmm_correct)):
            corr = fn(rec, y)
            rows.append({"model": model, "kind": "natural", "level": 0, "hands": "-", "seed": -1,
                         "method": m, "acc": float(corr.mean()), "rmse": np.nan, "n_sim_frames": 0})
    print("A done", flush=True)

    # ---- 2B/C. simulated dropout ----------------------------------------------------------
    for kind, levels in (("random", P_LEVELS), ("burst", L_LEVELS)):
        for lv in levels:
            for hands in HANDS:
                for seed in SEEDS:
                    Xc, sim = apply_dropout(Xt, kind, lv, hands, make_rng(seed, kind, lv, hands))
                    n_sim = int(sim[:, :, ::21].sum())    # hand-frames hidden (1 point per hand)
                    for m in METHODS:
                        rec = recover(m, Xc, params)
                        err = rmse_on_sim(rec, Xt, sim)
                        models = [("lstm", lstm_correct)] + ([("hmm", hmm_correct)] if hands == "both" else [])
                        for model, fn in models:
                            corr = fn(rec, y)
                            rows.append({"model": model, "kind": kind, "level": lv, "hands": hands,
                                         "seed": seed, "method": m, "acc": float(corr.mean()),
                                         "rmse": err, "n_sim_frames": n_sim})
                            if (kind, lv, hands) in KEY_SETTINGS:
                                key_correct.setdefault((model, kind, lv, hands, m), []).append(corr)
                print(f"{kind} {lv} {hands} done  ({time.time() - t_start:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "step3_runs.csv"), index=False)

    # ---- aggregate --------------------------------------------------------------------------
    agg = (df.groupby(["model", "kind", "level", "hands", "method"], sort=False)
             .agg(acc_mean=("acc", "mean"), acc_std=("acc", "std"), rmse_mean=("rmse", "mean"),
                  rmse_std=("rmse", "std"), n_seeds=("acc", "size"),
                  sim_hand_frames_mean=("n_sim_frames", "mean")).reset_index())
    agg = agg.round(4)

    nat = df[df.kind == "natural"].set_index(["model", "method"]).acc
    m1 = json.load(open(os.path.join(RES, "metrics_step1.json")))
    m2 = json.load(open(os.path.join(RES, "metrics_step2.json")))

    # ---- 3. paired comparisons ------------------------------------------------------------
    paired = []
    for model in ("lstm", "hmm"):
        for kind, lv, hands in KEY_SETTINGS:
            if model == "hmm" and hands != "both":
                continue
            for a, b, label in COMPARISONS:
                ca = np.stack(key_correct[(model, kind, lv, hands, a)])
                cb = np.stack(key_correct[(model, kind, lv, hands, b)])
                diff, ci, p_boot = bootstrap_diff(ca, cb)
                mcn = []
                for s in range(len(SEEDS)):
                    a_only = int((ca[s] & ~cb[s]).sum())
                    b_only = int((cb[s] & ~ca[s]).sum())
                    pv = binomtest(a_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
                    mcn.append({"seed": SEEDS[s], f"{a}_right_{b}_wrong": a_only,
                                f"{b}_right_{a}_wrong": b_only, "exact_p": round(float(pv), 4)})
                paired.append({"model": model, "setting": f"{kind} {lv} {hands}", "comparison": label,
                               "a": a, "b": b, "acc_diff_a_minus_b": round(diff, 4),
                               "bootstrap_95ci": [round(v, 4) for v in ci],
                               "bootstrap_p": round(p_boot, 4), "mcnemar_per_seed": mcn})

    # ---- reconstruction vs accuracy --------------------------------------------------------
    rank_corr = []
    sim_agg = agg[(agg.kind != "natural") & (agg.model == "lstm")]
    for (kind, lv, hands), g in sim_agg.groupby(["kind", "level", "hands"]):
        rho_all = spearmanr(g.rmse_mean, g.acc_mean).statistic
        g4 = g[g.method != "zero"]
        rho_4 = spearmanr(g4.rmse_mean, g4.acc_mean).statistic
        rank_corr.append({"setting": f"{kind} {lv} {hands}", "spearman_all5": round(float(rho_all), 3),
                          "spearman_without_zero": round(float(rho_4), 3)})

    out = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": {
            "models": "step-1 BiLSTM and step-2 HMM, frozen (no retraining)",
            "test_reuse_note": "The test set is reused only to evaluate fixed models under "
                               "corruption; no model, method or parameter was selected on it. "
                               "Kalman/RTS (q, r) were tuned on validation only.",
            "dropout": "whole hand per frame, only on frames where that hand was observed; "
                       "'both' = independent draws per hand",
            "seeds": SEEDS, "p_levels": P_LEVELS, "L_levels": L_LEVELS,
            "std": "sample std (ddof=1) over the 5 seeds",
            "rmse": "x,y of hidden hand points only, in shoulder-widths, simulated gaps only",
            "kalman_model": "constant velocity, state [pos, vel] per coordinate, dt=1 frame, "
                            "Q = q*[[1/4,1/2],[1/2,1]], R = r, P0 = 1e3*I, x0 = 0",
            "fills_only_gaps": "observed values are never changed by any method",
            "causal_start_rule": "hold and kalman output 0 before a hand's first observation "
                                 "in the clip (no future information)",
        },
        "kalman_tuning_on_validation": {"selected": params, "grid": tune_grid,
                                        "objective": "mean RMSE over random p 10-50% and burst "
                                                     "L 3-12 (both hands), seeds 100-101"},
        "A_natural_gaps": {
            "lstm": {m: float(nat[("lstm", m)]) for m in METHODS},
            "hmm": {m: float(nat[("hmm", m)]) for m in METHODS},
            "linear_reproduces_step1_lstm": float(nat[("lstm", "linear")]) == m1["top1_accuracy"],
            "linear_reproduces_step2_hmm": float(nat[("hmm", "linear")]) == m2["top1_accuracy"],
        },
        "summary_table": agg.to_dict(orient="records"),
        "paired_comparisons": paired,
        "rmse_vs_accuracy_rank_correlation_lstm": rank_corr,
        "runtime_seconds": round(time.time() - t_start, 1),
    }
    with open(os.path.join(RES, "metrics_step3.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)

    from plots import step3_accuracy, step3_example, step3_rmse
    step3_accuracy(agg, "random", P_LEVELS, os.path.join(FIG, "step3_acc_vs_p.png"))
    step3_accuracy(agg, "burst", L_LEVELS, os.path.join(FIG, "step3_acc_vs_L.png"))
    step3_rmse(agg, P_LEVELS, L_LEVELS, os.path.join(FIG, "step3_rmse.png"))
    step3_example(Xt, params, os.path.join(FIG, "step3_example_gap.png"))
    print("A natural:", out["A_natural_gaps"])
    print("done in", out["runtime_seconds"], "s")


if __name__ == "__main__":
    main()
