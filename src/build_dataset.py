"""Step 1 data build: official INCLUDE-50 split -> train / val / test arrays.

  train : official train minus validation; NaN filled (linear, then 0)   -> train.npz
  val   : 10% of official train, stratified, seed 42; filled the same way -> val.npz
  test  : official test; NaN KEPT (for the step-3 dropout experiment)    -> test_nan.npz

Run from the signsense folder:  .venv\\Scripts\\python.exe src\\build_dataset.py
"""
import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from extract import LH, N_FEAT, RH, load_clip  # noqa: E402
from preprocess import SEQ_LEN, fill_nan, normalize, resample  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "openhands_dl", "extracted")
POSE_DIR = os.path.join(RAW, "Pose_Signs")
SPLIT_DIR = os.path.join(ROOT, "data", "splits", "step1")
OUT_DIR = os.path.join(ROOT, "data", "landmarks", "step1")
SEED = 42
VAL_FRAC = 0.10


def clean_word(w):
    """'42.T-Shirt' -> 'tshirt', '46.you(plural)' -> 'youplural'."""
    w = re.sub(r"^\d+\.\s*", "", w)
    return re.sub(r"[^a-z0-9]", "", w.lower())


def pkl_path(file_path):
    return os.path.join(POSE_DIR, os.path.splitext(file_path)[0] + ".pkl")


def process(df, keep_nan):
    X, Z, y, paths, stats = [], [], [], [], {"dropped_no_shoulders": [], "frames": [],
                                             "nan_frac_lh": [], "nan_frac_rh": [], "hashes": []}
    for fp, lab in zip(df.FilePath, df.label):
        raw = load_clip(pkl_path(fp))
        stats["hashes"].append(hashlib.sha1(np.nan_to_num(raw, nan=-9).tobytes()).hexdigest())
        norm = normalize(raw)
        if norm is None:
            stats["dropped_no_shoulders"].append(fp)
            continue
        seq = resample(norm, SEQ_LEN)                          # (30, 48, 3), NaN kept
        stats["frames"].append(len(raw))
        stats["nan_frac_lh"].append(float(np.isnan(seq[:, LH, 0]).mean()))
        stats["nan_frac_rh"].append(float(np.isnan(seq[:, RH, 0]).mean()))
        if keep_nan:
            X.append(seq)
        else:
            filled, zmask = fill_nan(seq)
            X.append(filled)
            Z.append(zmask)
        y.append(lab)
        paths.append(fp)
    X = np.stack(X).reshape(len(X), SEQ_LEN, N_FEAT).astype(np.float32)
    out = {"X": X, "y": np.array(y, dtype=np.int64), "paths": np.array(paths)}
    if Z:
        out["zero_mask"] = np.stack(Z)                     # (N, 48, 3) bool
    return out, stats


def main():
    os.makedirs(SPLIT_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    tr = pd.read_csv(os.path.join(RAW, "Train_Test_Split", "train_include50.csv"))
    te = pd.read_csv(os.path.join(RAW, "Train_Test_Split", "test_include50.csv"))
    for df in (tr, te):
        df["word"] = df.Word.map(clean_word)
    classes = sorted(tr.word.unique())
    assert len(classes) == 50, len(classes)
    label_map = {c: i for i, c in enumerate(classes)}
    for df in (tr, te):
        df["label"] = df.word.map(label_map)
    assert te.label.notna().all(), "test word not in train classes"

    missing = [fp for fp in pd.concat([tr, te]).FilePath if not os.path.exists(pkl_path(fp))]
    assert not missing, f"{len(missing)} pose files missing, e.g. {missing[:3]}"

    tr_idx, va_idx = train_test_split(np.arange(len(tr)), test_size=VAL_FRAC,
                                      stratify=tr.label, random_state=SEED)
    splits = {"train": tr.iloc[np.sort(tr_idx)], "val": tr.iloc[np.sort(va_idx)], "test": te}

    # --- leakage checks: no clip in two splits ------------------------------------
    sets = {k: set(v.FilePath) for k, v in splits.items()}
    for k, v in splits.items():
        assert v.FilePath.is_unique, f"duplicate rows inside {k}"
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not (sets[a] & sets[b]), f"clip in both {a} and {b}: {list(sets[a] & sets[b])[:3]}"

    summary = {"label_map": label_map, "seed": SEED, "val_frac": VAL_FRAC,
               "signer_ids_available": False,
               "split_note": "official INCLUDE-50 train/test; val carved from train (stratified). "
                             "Clip-level split, possible signer overlap.",
               "splits": {}}
    hashes = {}
    for name, df in splits.items():
        df[["FilePath", "word", "label"]].to_csv(os.path.join(SPLIT_DIR, f"{name}.csv"), index=False)
        data, st = process(df, keep_nan=(name == "test"))
        fname = "test_nan.npz" if name == "test" else f"{name}.npz"
        np.savez_compressed(os.path.join(OUT_DIR, fname), **data)
        hashes[name] = set(st["hashes"])
        summary["splits"][name] = {
            "clips_listed": int(len(df)), "clips_kept": int(len(data["y"])),
            "dropped_no_shoulders": st["dropped_no_shoulders"],
            "classes_present": int(len(np.unique(data["y"]))),
            "raw_frames_min_median_max": [int(min(st["frames"])), int(np.median(st["frames"])),
                                          int(max(st["frames"]))],
            "mean_nan_frac_left_hand_after_resample": round(float(np.mean(st["nan_frac_lh"])), 4),
            "mean_nan_frac_right_hand_after_resample": round(float(np.mean(st["nan_frac_rh"])), 4),
            "file": fname,
        }
        print(name, summary["splits"][name])

    # content-level check: identical pose files (same recording duplicated) across splits
    dup = {f"{a}-{b}": len(hashes[a] & hashes[b])
           for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
    summary["identical_content_across_splits"] = dup
    print("identical pose content across splits:", dup)

    with open(os.path.join(SPLIT_DIR, "label_map.json"), "w") as f:
        json.dump(label_map, f, indent=1)
    with open(os.path.join(SPLIT_DIR, "build_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("saved splits to", SPLIT_DIR, "and arrays to", OUT_DIR)


if __name__ == "__main__":
    main()
