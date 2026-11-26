"""PyTorch Datasets over the step-1 arrays."""
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from extract import N_FEAT, N_POINTS
from preprocess import augment, fill_nan

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data", "landmarks", "step1")


def load_split(name):
    """train/val -> already filled. test -> NaN kept (use fill_split for model input)."""
    fname = "test_nan.npz" if name == "test" else f"{name}.npz"
    return dict(np.load(os.path.join(DATA_DIR, fname)))


def fill_split(X_nan):
    """Apply the training fill rule (linear interpolation, then 0) to every clip of (N, 30, 144)."""
    out = np.empty_like(X_nan)
    for i, x in enumerate(X_nan):
        out[i] = fill_nan(x.reshape(len(x), N_POINTS, 3))[0].reshape(len(x), N_FEAT)
    return out


class ClipDataset(Dataset):
    def __init__(self, X, y, zero_mask=None, train=False, seed=0):
        self.X, self.y, self.zero_mask, self.train = X, y, zero_mask, train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i]
        if self.train:
            x = augment(x.reshape(len(x), N_POINTS, 3), self.zero_mask[i], self.rng)
            x = x.reshape(len(x), N_FEAT)
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), int(self.y[i])
