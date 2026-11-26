"""Mean right-wrist and right-index-fingertip trajectories for 'fan' vs 'black' (training clips).

Uses the NaN-preserving pipeline (load -> normalise -> resample to 30), averaging only frames
where the point was actually detected, so filled values do not shape the curves.
Right wrist = pose point 16 (never missing); fingertip = right-hand point 8 (missing when the
right hand is not detected).

Run from the signsense folder:  .venv\\Scripts\\python.exe src\\plot_fan_black.py
Output: results/figures/step2_fan_vs_black.png
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from build_dataset import pkl_path  # noqa: E402
from dataset import ROOT  # noqa: E402
from extract import load_clip  # noqa: E402
from plots import BLUE, INK, INK2, ORANGE, _style, plt  # noqa: E402
from preprocess import normalize, resample  # noqa: E402

POINTS = {"right wrist (pose 16)": 47, "right index fingertip (hand point 8)": 29}
WORDS = {"fan": BLUE, "black": ORANGE}


def main():
    df = pd.read_csv(os.path.join(ROOT, "data", "splits", "step1", "train.csv"))
    data = {w: np.stack([resample(normalize(load_clip(pkl_path(p))))
                         for p in df.FilePath[df.word == w]]) for w in WORDS}
    t = np.arange(30)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True)
    for r, (pname, idx) in enumerate(POINTS.items()):
        for c, (coord, cname) in enumerate([(0, "x (+ = signer's left)"), (1, "y (+ = down)")]):
            ax = axes[r, c]
            for w, col in WORDS.items():
                v = data[w][:, :, idx, coord]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    mu, sd = np.nanmean(v, 0), np.nanstd(v, 0)
                ax.fill_between(t, mu - sd, mu + sd, color=col, alpha=0.15, lw=0)
                ax.plot(t, mu, color=col, lw=2, label=f"{w} (n={len(v)} clips)")
            ax.set_title(f"{pname}: {cname}", color=INK, fontsize=10, loc="left")
            if r == 1:
                ax.set_xlabel("frame (resampled to 30)", color=INK2)
            ax.set_ylabel("shoulder-widths", color=INK2, fontsize=9)
            _style(ax)
    axes[0, 0].legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle("'fan' vs 'black', training clips: mean (line) and ±1 SD (band)",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    path = os.path.join(ROOT, "results", "figures", "step2_fan_vs_black.png")
    fig.savefig(path, dpi=150)
    print("saved", path)


if __name__ == "__main__":
    main()
