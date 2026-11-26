"""Matplotlib figures (default reference palette: blue #257de0 / orange #f47230, blue ramp)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2 = "#191919", "#666666"
SEQ = LinearSegmentedColormap.from_list(
    "blue_seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def training_curves(hist, best_epoch, path):
    ep = np.arange(1, len(hist["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in [(axes[0], "loss", "Cross-entropy loss"), (axes[1], "acc", "Top-1 accuracy")]:
        ax.plot(ep, hist[f"train_{key}"], color=BLUE, lw=2, label="train (augmented)")
        ax.plot(ep, hist[f"val_{key}"], color=ORANGE, lw=2, label="validation")
        ax.axvline(best_epoch, color=INK2, lw=1, ls="--")
        ax.text(best_epoch, ax.get_ylim()[1], f" best epoch {best_epoch}", color=INK2, fontsize=8, va="top")
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("epoch", color=INK2)
        _style(ax)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


def hmm_val_grid(grid, pca_grid, state_grid, path):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for k, p in enumerate(pca_grid):
        name = p or "none"
        acc = [next(r["val_top1"] for r in grid if r["pca"] == name and r["states"] == s)
               for s in state_grid]
        lab = "no PCA (144 dims)" if p is None else f"PCA {p}"
        ax.plot(state_grid, acc, color=CATEGORICAL[k], lw=2, marker="o", ms=7, label=lab)
    ax.set_xticks(state_grid)
    ax.set_xlabel("HMM states per word", color=INK2)
    ax.set_title("HMM validation top-1 accuracy (n=77)", color=INK, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def confusion_matrix_png(cm, names, path, title):
    """cm: raw counts (true rows x predicted cols). Shaded by row-normalised rate."""
    rows = cm.sum(1, keepdims=True)
    rate = np.divide(cm, rows, out=np.zeros_like(cm, dtype=float), where=rows > 0)
    n = len(names)
    fig, ax = plt.subplots(figsize=(14, 13))
    im = ax.imshow(rate, cmap=SEQ, vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=6,
                        color="#ffffff" if rate[i, j] > 0.55 else INK)
    ax.set_xticks(range(n), names, rotation=90, fontsize=7, color=INK2)
    ax.set_yticks(range(n), names, fontsize=7, color=INK2)
    ax.set_xlabel("predicted word", color=INK2)
    ax.set_ylabel("true word", color=INK2)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xticks(np.arange(-0.5, n), minor=True)
    ax.set_yticks(np.arange(-0.5, n), minor=True)
    ax.grid(which="minor", color="#f0f0f0", linewidth=0.5)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("fraction of the true word's test clips (numbers = clip counts)", color=INK2, fontsize=8)
    cb.ax.tick_params(colors=INK2, labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- step 3
METHOD_STYLE = {   # fixed categorical order; causal = solid, offline = dashed
    "zero": dict(color=CATEGORICAL[0], ls="-", label="zero-fill (causal)"),
    "hold": dict(color=CATEGORICAL[1], ls="-", label="hold-last (causal)"),
    "kalman": dict(color=CATEGORICAL[2], ls="-", label="Kalman CV (causal)"),
    "linear": dict(color=CATEGORICAL[3], ls="--", label="linear interp. (offline)"),
    "rts": dict(color=CATEGORICAL[4], ls="--", label="RTS smoother (offline)"),
}


def _series(agg, model, kind, hands, method, levels, col):
    nat = agg[(agg.model == model) & (agg.kind == "natural") & (agg.method == method)]
    g = agg[(agg.model == model) & (agg.kind == kind) & (agg.hands == hands) & (agg.method == method)]
    g = g.set_index("level").loc[levels]
    x = [0] + list(levels)
    mu = [float(nat[f"{col}_mean"].iloc[0]) if col == "acc" else np.nan] + list(g[f"{col}_mean"])
    sd = [0.0] + list(g[f"{col}_std"])
    return np.array(x, float), np.array(mu, float), np.array(sd, float)


def step3_accuracy(agg, kind, levels, path):
    panels = [("lstm", "right"), ("lstm", "left"), ("lstm", "both"), ("hmm", "both")]
    xl = "extra dropout p (% of observed hand frames)" if kind == "random" else "burst length L (frames of 30)"
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4), sharey=True)
    for ax, (model, hands) in zip(axes, panels):
        for m, st in METHOD_STYLE.items():
            x, mu, sd = _series(agg, model, kind, hands, m, levels, "acc")
            xs = x * 100 if kind == "random" else x
            ax.fill_between(xs, mu - sd, mu + sd, color=st["color"], alpha=0.15, lw=0)
            ax.plot(xs, mu, color=st["color"], ls=st["ls"], lw=2, marker="o", ms=4, label=st["label"])
        ax.set_title(f"{model.upper()} - {hands} hand{'s' if hands == 'both' else ''}",
                     color=INK, fontsize=11, loc="left")
        ax.set_xlabel(xl, color=INK2, fontsize=9)
        ax.set_xticks([0] + [lv * 100 if kind == "random" else lv for lv in levels])
        _style(ax)
    axes[0].set_ylabel("test top-1 accuracy (mean ± 1 SD, 5 seeds)", color=INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left")
    fig.text(0.01, 0.005, "x = 0: natural gaps only (experiment A).", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def step3_rmse(agg, p_levels, l_levels, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, kind, levels, xl in [(axes[0], "random", p_levels, "extra dropout p (%)"),
                                 (axes[1], "burst", l_levels, "burst length L (frames)")]:
        for m, st in METHOD_STYLE.items():
            g = agg[(agg.model == "lstm") & (agg.kind == kind) & (agg.hands == "both") & (agg.method == m)]
            g = g.set_index("level").loc[levels]
            xs = np.array(levels, float) * (100 if kind == "random" else 1)
            ax.fill_between(xs, g.rmse_mean - g.rmse_std, g.rmse_mean + g.rmse_std,
                            color=st["color"], alpha=0.15, lw=0)
            ax.plot(xs, g.rmse_mean, color=st["color"], ls=st["ls"], lw=2, marker="o", ms=4,
                    label=st["label"])
        ax.set_yscale("log")
        ax.set_xticks(xs)
        ax.set_xlabel(xl, color=INK2)
        ax.set_title(f"Reconstruction error, {kind} dropout, both hands", color=INK, fontsize=11, loc="left")
        _style(ax)
    axes[0].set_ylabel("RMSE on hidden points (shoulder-widths, log scale)", color=INK2, fontsize=9)
    axes[1].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def step3_example(Xt, params, path, gap=(9, 18), point=29, coord=1):
    """Illustrative example: hide the right hand in frames gap[0]..gap[1]-1 of the test clip
    where it is fully observed and its index fingertip moves the most inside that window."""
    from recovery import recover
    N, T, _ = Xt.shape
    X4 = Xt.reshape(N, T, -1, 3)
    full = np.isfinite(X4[:, :, 21:42, 0]).all((1, 2))
    move = np.where(full, np.ptp(X4[:, gap[0]:gap[1], point, coord], axis=1), -1)
    i = int(np.argmax(move))
    clip = Xt[i:i + 1].copy()
    c4 = clip.reshape(1, T, -1, 3)
    c4[0, gap[0]:gap[1], 21:42, :] = np.nan
    clip = c4.reshape(1, T, -1)
    truth = X4[i, :, point, coord]
    t = np.arange(T)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.axvspan(gap[0] - 0.5, gap[1] - 0.5, color="#f0f0f0", lw=0)
    ax.text((gap[0] + gap[1] - 1) / 2, 0.98, f"hidden: {gap[1] - gap[0]} frames", transform=ax.get_xaxis_transform(),
            ha="center", va="top", color=INK2, fontsize=9)
    ax.plot(t, truth, color=INK, lw=2.5, label="true (observed) trajectory")
    for m, st in METHOD_STYLE.items():
        rec = recover(m, clip, params).reshape(T, -1, 3)[:, point, coord]
        seg = slice(gap[0] - 1, gap[1] + 1)
        ax.plot(t[seg], rec[seg], color=st["color"], ls=st["ls"], lw=2, label=st["label"])
    ax.invert_yaxis()
    ax.set_xlabel("frame", color=INK2)
    ax.set_ylabel("right index fingertip y\n(shoulder-widths, up = higher)", color=INK2, fontsize=9)
    ax.set_title(f"Filling a 9-frame right-hand gap (test clip #{i})", color=INK, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return i
