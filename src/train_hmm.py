"""Step 2: one GaussianHMM per word (diag covariance, Baum-Welch), chosen on VALIDATION only.

Data: exactly the step-1 arrays (data/landmarks/step1): same split, normalisation and fill.
Pipeline per configuration:
  StandardScaler (fit on train frames) -> optional PCA (fit on train frames) ->
  50 left-to-right HMMs, each trained on that word's training clips -> classify by the
  highest log-likelihood.
Grid: PCA in {none, 20, 30, 40} x states in {3, 5, 8}. Selection: best val top-1, ties broken
by val macro F1, then by the smaller model. The test set is never loaded here.

Run from the signsense folder:  .venv\\Scripts\\python.exe src\\train_hmm.py
Outputs: results/models/hmm_step2.pkl, results/hmm_val_grid_step2.json,
         results/figures/step2_val_grid.png
"""
import json
import os
import pickle
import sys
import time
import warnings

import numpy as np
from hmmlearn.hmm import GaussianHMM
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from dataset import ROOT, load_split  # noqa: E402

SEED = 42
PCA_GRID = [None, 20, 30, 40]
STATE_GRID = [3, 5, 8]
N_ITER, TOL, MIN_COVAR = 100, 1e-3, 1e-3
RES = os.path.join(ROOT, "results")


def make_hmm(n_states, seqs):
    """Left-to-right HMM: start in state 0, each state either stays or moves one step on.
    Means/variances start from cutting every training clip into n_states equal pieces."""
    m = GaussianHMM(n_components=n_states, covariance_type="diag", n_iter=N_ITER, tol=TOL,
                    min_covar=MIN_COVAR, random_state=SEED, init_params="", params="stmc")
    start = np.zeros(n_states)
    start[0] = 1.0
    trans = np.zeros((n_states, n_states))
    for i in range(n_states - 1):
        trans[i, i] = trans[i, i + 1] = 0.5
    trans[-1, -1] = 1.0
    pieces = [[] for _ in range(n_states)]
    for s in seqs:
        for k, chunk in enumerate(np.array_split(s, n_states)):
            pieces[k].append(chunk)
    pieces = [np.concatenate(p) for p in pieces]
    m.startprob_, m.transmat_ = start, trans
    m.means_ = np.stack([p.mean(0) for p in pieces])
    m.covars_ = np.stack([p.var(0) + MIN_COVAR for p in pieces])
    m.fit(np.concatenate(seqs), lengths=[len(s) for s in seqs])
    return m


class HMMClassifier:
    def __init__(self, n_states, n_pca):
        self.n_states, self.n_pca = n_states, n_pca

    def _transform(self, X):                      # X: (N, 30, F)
        N, T, F = X.shape
        Z = self.scaler.transform(X.reshape(-1, F))
        if self.pca is not None:
            Z = self.pca.transform(Z)
        return Z.reshape(N, T, -1)

    def fit(self, X, y, n_classes):
        F = X.shape[-1]
        self.scaler = StandardScaler().fit(X.reshape(-1, F))
        Z = self.scaler.transform(X.reshape(-1, F))
        self.pca = PCA(self.n_pca, random_state=SEED).fit(Z) if self.n_pca else None
        self.explained_var = float(self.pca.explained_variance_ratio_.sum()) if self.pca else 1.0
        Z = self._transform(X)
        self.models, self.converged = [], 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for c in range(n_classes):
                m = make_hmm(self.n_states, list(Z[y == c]))
                self.converged += int(m.monitor_.converged)
                self.models.append(m)
        return self

    def loglik(self, X):
        """(N, n_classes) log-likelihood of every clip under every word's HMM."""
        Z = self._transform(X)
        return np.array([[m.score(z) for m in self.models] for z in Z])


def main():
    os.makedirs(os.path.join(RES, "models"), exist_ok=True)
    tr, va = load_split("train"), load_split("val")
    with open(os.path.join(ROOT, "data", "splits", "step1", "label_map.json")) as f:
        n_classes = len(json.load(f))
    labels = list(range(n_classes))

    grid, best, best_key = [], None, None
    for n_pca in PCA_GRID:
        for n_states in STATE_GRID:
            t0 = time.time()
            clf = HMMClassifier(n_states, n_pca).fit(tr["X"], tr["y"], n_classes)
            fit_s = time.time() - t0
            pred = clf.loglik(va["X"]).argmax(1)
            acc = accuracy_score(va["y"], pred)
            f1 = f1_score(va["y"], pred, labels=labels, average="macro", zero_division=0)
            row = {"pca": n_pca or "none", "states": n_states, "val_top1": round(acc, 4),
                   "val_macro_f1": round(f1, 4), "fit_seconds": round(fit_s, 1),
                   "pca_explained_variance": round(clf.explained_var, 4),
                   "hmms_converged": f"{clf.converged}/{n_classes}"}
            grid.append(row)
            print(row, flush=True)
            dim = n_pca or tr["X"].shape[-1]
            key = (acc, f1, -n_states * dim)
            if best_key is None or key > best_key:
                best_key, best = key, (clf, row)

    clf, row = best
    HMMClassifier.__module__ = "train_hmm"   # so the pickle loads from other scripts
    with open(os.path.join(RES, "models", "hmm_step2.pkl"), "wb") as f:
        pickle.dump(clf, f)
    out = {"grid": grid, "selected": row,
           "selection_rule": "max val top-1, then val macro F1, then fewer parameters",
           "topology": "left-to-right (stay or advance one state), start in state 0",
           "n_iter": N_ITER, "tol": TOL, "min_covar": MIN_COVAR, "seed": SEED}
    with open(os.path.join(RES, "hmm_val_grid_step2.json"), "w") as f:
        json.dump(out, f, indent=1)

    from plots import hmm_val_grid
    hmm_val_grid(grid, PCA_GRID, STATE_GRID, os.path.join(RES, "figures", "step2_val_grid.png"))
    print("selected:", row)


if __name__ == "__main__":
    main()
