"""Loads every number the app shows from the saved result files (nothing is hard-coded)."""
import glob
import json
import os
import re

import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
LIVE_DIR = os.path.join(RES, "live")          # one set of log files per tester


def safe_name(name):
    """'Kriti D.' -> 'Kriti_D' (safe as a file name)."""
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", (name or "").strip()).strip("_")[:40]
    return s or "anonymous"


def live_path(tester, kind):
    """kind: 'tests' (recorded clips), 'latency' (confirmed words), 'sessions' (camera runs)."""
    return os.path.join(LIVE_DIR, f"{safe_name(tester)}_{kind}.csv")


def read_live(kind):
    """All testers' logs of one kind, with a 'tester' column."""
    frames = []
    for path in sorted(glob.glob(os.path.join(LIVE_DIR, f"*_{kind}.csv"))):
        df = pd.read_csv(path)
        df.insert(0, "tester", os.path.basename(path)[: -len(f"_{kind}.csv")])
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _mtime(path):
    return os.path.getmtime(path) if os.path.exists(path) else 0


@st.cache_data
def _load_json(path, _mt):
    with open(path) as f:
        return json.load(f)


def metrics(step):
    path = os.path.join(RES, f"metrics_step{step}.json")
    return _load_json(path, _mtime(path))


def train_log():
    path = os.path.join(RES, "train_log_step1.json")
    return _load_json(path, _mtime(path))


def hmm_grid():
    path = os.path.join(RES, "hmm_val_grid_step2.json")
    return _load_json(path, _mtime(path))


def split_summary():
    path = os.path.join(ROOT, "data", "splits", "step1", "build_summary.json")
    return _load_json(path, _mtime(path))


def fig(name):
    return os.path.join(FIG, name)


def read_csv(path):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def step3_table():
    return pd.DataFrame(metrics(3)["summary_table"])


def step3_cell(model, kind, level, hands, method):
    t = step3_table()
    r = t[(t.model == model) & (t.kind == kind) & (t.level == level) & (t.hands == hands) & (t.method == method)]
    return r.iloc[0] if len(r) else None


def kalman_vs_hold():
    """How many settings (incl. natural gaps) hold-last beat Kalman, per model."""
    t = step3_table()
    piv = t.pivot_table(index=["model", "kind", "level", "hands"], columns="method", values="acc_mean")
    piv = piv.dropna(subset=["hold", "kalman"])
    return int((piv.hold > piv.kalman).sum()), int(len(piv))


def paired(model, setting, a, b):
    for p in metrics(3)["paired_comparisons"]:
        if p["model"] == model and p["setting"] == setting and p["a"] == a and p["b"] == b:
            return p
    return None
