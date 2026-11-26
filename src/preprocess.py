"""Normalisation, NaN-aware resampling, NaN filling and training augmentation.

All functions work on arrays shaped (T, 48, 3) (see extract.py for the point order) and
keep NaN = "not detected" until fill_nan() is called explicitly.
"""
import numpy as np

from extract import L_SHOULDER, POSE, R_SHOULDER

SEQ_LEN = 30


def _interp_over_time(values, valid):
    """Linearly interpolate rows of `values` (T, ...) at frames where valid is False.
    Edges are held at the nearest valid frame."""
    t = np.arange(len(values))
    flat = values.reshape(len(values), -1)
    out = np.empty_like(flat)
    for j in range(flat.shape[1]):
        out[:, j] = np.interp(t, t[valid], flat[valid, j])
    return out.reshape(values.shape)


def normalize(seq):
    """Shoulder-centred, shoulder-width-scaled coordinates.

    For every frame:
      origin = midpoint of the two shoulders
      unit   = distance between the shoulders (in the x-y image plane)
    x, y of every point: (p - origin) / unit
    z of the 6 arm points: (z - origin_z) / unit
    z of hand points: z / unit (MediaPipe hand z is already relative to that hand's wrist)
    Frames where a shoulder is missing get origin/unit interpolated from neighbouring frames.
    Returns None if no frame in the clip has both shoulders.
    """
    ls, rs = seq[:, L_SHOULDER], seq[:, R_SHOULDER]
    mid = (ls + rs) / 2.0                                    # (T, 3)
    width = np.linalg.norm(ls[:, :2] - rs[:, :2], axis=1)    # (T,)
    valid = np.isfinite(mid).all(1) & np.isfinite(width) & (width > 1e-6)
    if not valid.any():
        return None
    if not valid.all():
        mid = _interp_over_time(mid, valid)
        width = _interp_over_time(width, valid)

    out = seq.copy()
    out[..., :2] -= mid[:, None, :2]
    out[:, POSE, 2] -= mid[:, None, 2]
    out /= width[:, None, None]
    return out


def resample(seq, n=SEQ_LEN):
    """Resample (T, ...) to n frames by linear interpolation, keeping missingness.

    Each output frame sits between two input frames a and b (weight w towards b):
      both present        -> (1-w)*a + w*b
      only the nearer one present -> copy the nearer one
      otherwise           -> NaN
    So an output value is NaN exactly when the input frame closest to it was missing.
    """
    T = len(seq)
    t = np.linspace(0, T - 1, n)
    i0 = np.floor(t).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (t - i0).reshape((n,) + (1,) * (seq.ndim - 1))
    a, b = seq[i0], seq[i1]
    fa, fb = np.isfinite(a), np.isfinite(b)
    a0, b0 = np.nan_to_num(a), np.nan_to_num(b)
    out = np.where(fa & fb, (1 - w) * a0 + w * b0, np.nan)
    out = np.where(fa & ~fb & (w <= 0.5), a0, out)
    out = np.where(~fa & fb & (w >= 0.5), b0, out)
    return out.astype(np.float32)


def fill_nan(seq):
    """Fill NaN per feature: linear interpolation over time (edges held at the nearest
    observed value); features never observed in the clip become 0.
    Returns (filled, zero_mask) where zero_mask marks features that were set to 0."""
    T = len(seq)
    flat = seq.reshape(T, -1).copy()
    t = np.arange(T)
    zero_mask = np.zeros(flat.shape[1], dtype=bool)
    for j in range(flat.shape[1]):
        ok = np.isfinite(flat[:, j])
        if ok.all():
            continue
        if not ok.any():
            flat[:, j] = 0.0
            zero_mask[j] = True
        else:
            flat[:, j] = np.interp(t, t[ok], flat[ok, j])
    return flat.reshape(seq.shape), zero_mask.reshape(seq.shape[1:])


def augment(x, zero_mask, rng):
    """Training-only augmentation of one filled clip x (30, 48, 3).

    rotation  : +/-10 degrees in the image plane, around the shoulder midpoint (origin)
    scale     : x0.9 - x1.1
    shift     : +/-0.1 shoulder-widths in x and y
    speed     : random time warp. Every clip is resampled to 30 frames, so a *uniform*
                speed change would be undone; instead we trim up to 10% at each end and
                bend the time axis (u**g, g in [0.8, 1.25]) so the sign speeds up or slows
                down within the clip.
    Hand features that were never detected (zero_mask) stay exactly 0.
    """
    n = len(x)
    # speed / time warp
    start = rng.uniform(0, 0.1) * (n - 1)
    end = (n - 1) - rng.uniform(0, 0.1) * (n - 1)
    g = np.exp(rng.uniform(np.log(0.8), np.log(1.25)))
    tq = start + (end - start) * np.linspace(0, 1, n) ** g
    i0 = np.floor(tq).astype(int)
    i1 = np.minimum(i0 + 1, n - 1)
    w = (tq - i0)[:, None, None]
    x = (1 - w) * x[i0] + w * x[i1]

    # rotation + scale + shift in the x-y plane
    th = np.deg2rad(rng.uniform(-10, 10))
    s = rng.uniform(0.9, 1.1)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    xy = x[..., :2] @ R.T * s + rng.uniform(-0.1, 0.1, size=2)
    x = np.concatenate([xy, x[..., 2:] * s], axis=-1)

    x[:, zero_mask] = 0.0
    return x.astype(np.float32)
