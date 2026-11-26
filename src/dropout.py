"""Simulated whole-hand landmark dropout (step 3).

MediaPipe loses a WHOLE hand in a frame (all 21 points at once); the arm points are never
missing. So dropout hides all 63 numbers of one hand in a frame, and only in frames where that
hand was actually observed (so the hidden true values are known and RMSE can be measured).

  random : hide a hand in round(p * n_observed) of its observed frames, chosen at random
  burst  : hide a hand for L consecutive frames starting at a random frame in [0, 30-L]
           (frames inside the window that were already missing stay missing)
  hands  : "right", "left" or "both" (for "both", each hand gets its own independent draw)
"""
import numpy as np

from extract import LH, N_POINTS, RH

HAND_SLICES = {"left": LH, "right": RH}
HAND_SETS = {"right": ["right"], "left": ["left"], "both": ["left", "right"]}
_KIND_ID = {"random": 1, "burst": 2}
_HANDS_ID = {"right": 1, "left": 2, "both": 3}


def make_rng(seed, kind, level, hands):
    """Same (seed, setting) -> same corruption, for every method and both models."""
    return np.random.default_rng([seed, _KIND_ID[kind], int(round(level * 100)), _HANDS_ID[hands]])


def apply_dropout(X, kind, level, hands, rng):
    """X: (N, T, 144) with natural NaNs.
    Returns (X_corrupted, sim_mask) where sim_mask (N, T, 48) marks points hidden by simulation."""
    N, T, F = X.shape
    X4 = X.reshape(N, T, N_POINTS, 3).copy()
    sim = np.zeros((N, T, N_POINTS), dtype=bool)
    for i in range(N):
        for h in HAND_SETS[hands]:
            sl = HAND_SLICES[h]
            observed = np.where(np.isfinite(X4[i, :, sl, 0]).all(1))[0]
            if kind == "random":
                k = int(np.round(level * len(observed)))
                drop = rng.choice(observed, size=k, replace=False) if k else np.array([], int)
            elif kind == "burst":
                L = int(level)
                s = int(rng.integers(0, T - L + 1))
                drop = np.intersect1d(np.arange(s, s + L), observed)
            else:
                raise ValueError(kind)
            X4[i, drop, sl, :] = np.nan
            sim[i, drop, sl] = True
    return X4.reshape(N, T, F), sim
