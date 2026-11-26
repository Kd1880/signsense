"""Missing-landmark recovery (step 3). All functions: X (N, T, F) with NaN -> filled copy.

Every method only fills the gaps: observed values are returned unchanged.

  zero    : NaN -> 0 (what the base repo did; 0 = the shoulder midpoint after normalisation)
  hold    : causal. repeat the last observed value; 0 before the first observation
  kalman  : causal. constant-velocity Kalman filter per coordinate, forward pass only;
            its prediction fills each gap (0 before the first observation)
  linear  : offline. step-1 rule (preprocess.fill_nan): straight line between the observed
            frames on each side, nearest value held at clip start/end, 0 if never observed
  rts     : offline. Kalman forward pass + Rauch-Tung-Striebel backward pass
"""
import numpy as np

from dataset import fill_split

P0 = 1e3          # initial uncertainty: "we know nothing before the first observation"
F_MAT = np.array([[1.0, 1.0],     # position_next = position + velocity   (1 frame step)
                  [0.0, 1.0]])    # velocity_next = velocity
Q_SHAPE = np.array([[0.25, 0.5],  # process noise from a random acceleration a:
                    [0.5, 1.0]])  # position gets a/2, velocity gets a  ->  G G^T, G = [1/2, 1]


def zero_fill(X):
    return np.nan_to_num(X, nan=0.0)


def hold_fill(X):
    """Forward-fill along time; values before the first observation become 0."""
    out = X.copy()
    for t in range(1, out.shape[1]):
        gap = np.isnan(out[:, t])
        out[:, t][gap] = out[:, t - 1][gap]
    return np.nan_to_num(out, nan=0.0)


def linear_fill(X):
    return fill_split(X)


def _kalman_forward(Z, q, r):
    """Z: (T, M) measurements of M independent coordinates, NaN = missing.
    Returns predicted and filtered means/covariances for every frame."""
    T, M = Z.shape
    Q = q * Q_SHAPE
    x = np.zeros((M, 2))                          # state per coordinate: [position, velocity]
    P = np.tile(np.eye(2) * P0, (M, 1, 1))        # uncertainty of that state (2x2)
    x_pred = np.empty((T, M, 2)); P_pred = np.empty((T, M, 2, 2))
    x_filt = np.empty((T, M, 2)); P_filt = np.empty((T, M, 2, 2))
    for t in range(T):
        # ---- PREDICT: move one frame ahead assuming constant velocity -----------------
        if t > 0:
            x = x @ F_MAT.T                       # pos += vel ; vel unchanged
            P = F_MAT @ P @ F_MAT.T + Q           # uncertainty grows (by Q) every step
        x_pred[t], P_pred[t] = x, P
        # ---- UPDATE: correct the prediction where the coordinate was observed --------
        z = Z[t]
        seen = np.isfinite(z)
        S = P[:, 0, 0] + r                        # expected spread of the measurement
        K = P[:, :, 0] / S[:, None]               # Kalman gain: how far to move toward z
        innov = np.where(seen, z, 0.0) - x[:, 0]  # surprise = measured - predicted position
        x_new = x + K * innov[:, None]
        P_new = P - K[:, :, None] * P[:, None, 0, :]   # (I - K H) P : we are now more certain
        x = np.where(seen[:, None], x_new, x)          # missing -> keep the prediction
        P = np.where(seen[:, None, None], P_new, P)
        x_filt[t], P_filt[t] = x, P
    return x_pred, P_pred, x_filt, P_filt


def _inv2(A):
    """Inverse of a stack of 2x2 matrices: [[a,b],[c,d]]^-1 = [[d,-b],[-c,a]] / (ad - bc).
    (np.linalg.inv gives the same result but is ~50x slower on many tiny matrices.)"""
    a, b, c, d = A[..., 0, 0], A[..., 0, 1], A[..., 1, 0], A[..., 1, 1]
    det = a * d - b * c
    return np.stack([np.stack([d, -b], -1), np.stack([-c, a], -1)], -2) / det[..., None, None]


def _rts_backward(x_pred, P_pred, x_filt, P_filt):
    """Rauch-Tung-Striebel smoother: walk backwards, blending in information from the future."""
    T = len(x_filt)
    x_s, P_s = x_filt.copy(), P_filt.copy()
    for t in range(T - 2, -1, -1):
        # C: how much a correction at frame t+1 should change our belief at frame t
        C = P_filt[t] @ F_MAT.T @ _inv2(P_pred[t + 1])
        # smoothed = filtered + C * (what the future says at t+1  -  what we had predicted)
        x_s[t] = x_filt[t] + (C @ (x_s[t + 1] - x_pred[t + 1])[..., None])[..., 0]
        P_s[t] = P_filt[t] + C @ (P_s[t + 1] - P_pred[t + 1]) @ np.swapaxes(C, 1, 2)
    return x_s, P_s


def _kalman_family(X, q, r, smooth):
    N, T, F = X.shape
    Z = X.transpose(1, 0, 2).reshape(T, N * F).astype(np.float64)
    cols = np.isnan(Z).any(0)                     # only coordinates that have a gap
    out = Z.copy()
    if cols.any():
        xp, Pp, xf, Pf = _kalman_forward(Z[:, cols], q, r)
        est = _rts_backward(xp, Pp, xf, Pf)[0] if smooth else xf
        sub = Z[:, cols]
        out[:, cols] = np.where(np.isnan(sub), est[..., 0], sub)
    return out.reshape(T, N, F).transpose(1, 0, 2).astype(np.float32)


def kalman_fill(X, q, r):
    return _kalman_family(X, q, r, smooth=False)


def rts_fill(X, q, r):
    return _kalman_family(X, q, r, smooth=True)


METHODS = ["zero", "hold", "kalman", "linear", "rts"]
CAUSAL = {"zero": True, "hold": True, "kalman": True, "linear": False, "rts": False}


def recover(method, X, params=None):
    params = params or {}
    if method == "zero":
        return zero_fill(X)
    if method == "hold":
        return hold_fill(X)
    if method == "linear":
        return linear_fill(X)
    if method == "kalman":
        return kalman_fill(X, **params["kalman"])
    if method == "rts":
        return rts_fill(X, **params["rts"])
    raise ValueError(method)
