"""Live ISL recognition engine, shared by the Streamlit Translator page and the OpenCV fallback.

Per frame:  MediaPipe Holistic (on the UNMIRRORED camera frame) -> 48 points x (x, y, z)
            in pixel units, NaN for a missing hand  ->  rolling time buffer.
Every `stride` frames: take the last `window_s` seconds -> normalise (step 1) -> resample to
            30 frames -> fill (step 1 rule: linear inside the window, nearest value held at the
            window edges, which is hold-last for a gap still open at the newest frame) -> BiLSTM.
Stability:  a word is confirmed only if the same top word has probability >= threshold for
            n_consecutive predictions in a row; the same word is not confirmed again within
            cooldown_s seconds.

Coordinate notes (checked in step 4):
  * Live MediaPipe returns x, y as fractions of the image width / height and z on the x scale.
    Training used x*W, y*H, z*W pixels (after fixing the swapped scaling of the OpenHands
    files), so live features use exactly the same x*W, y*H, z*W.
  * INCLUDE videos are ordinary (unmirrored) recordings, so MediaPipe must see the raw camera
    frame. The selfie-style mirror is applied to the displayed image only.
"""
import os
import sys
import time
from collections import deque

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from extract import L_SHOULDER, N_FEAT, N_POINTS, R_SHOULDER  # noqa: E402
from models import BiLSTM  # noqa: E402
from preprocess import SEQ_LEN, fill_nan, normalize, resample  # noqa: E402

POSE_IDS = [11, 12, 13, 14, 15, 16]
L_WRIST_POSE, R_WRIST_POSE = 46, 47      # pose 15, 16 in our 48-point order
REST_Y = 1.2                             # wrist this many shoulder-widths below the shoulders = resting


def features_from_results(results, width, height):
    """MediaPipe Holistic results -> (48, 3) float32 in pixel units, NaN where missing."""
    out = np.full((N_POINTS, 3), np.nan, dtype=np.float32)
    scale = np.array([width, height, width], dtype=np.float32)

    def fill(lms, dst, ids=None):
        pts = lms.landmark if ids is None else [lms.landmark[i] for i in ids]
        out[dst] = np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float32) * scale

    if results.left_hand_landmarks:
        fill(results.left_hand_landmarks, slice(0, 21))
    if results.right_hand_landmarks:
        fill(results.right_hand_landmarks, slice(21, 42))
    if results.pose_landmarks:
        fill(results.pose_landmarks, slice(42, 48), POSE_IDS)
    return out


class Predictor:
    def __init__(self, ckpt_path=os.path.join(ROOT, "results", "models", "bilstm_step1.pt")):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        c = ck["cfg"]
        self.labels = [k for k, _ in sorted(ck["label_map"].items(), key=lambda kv: kv[1])]
        self.model = BiLSTM(n_classes=len(self.labels), hidden=c["hidden"], layers=c["layers"],
                            dropout=c["dropout"])
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()

    def preprocess(self, raw):
        """raw (T, 48, 3) pixel features -> (30, 144) model input, or None if unusable."""
        if len(raw) < 2:
            return None
        hands_seen = np.isfinite(raw[:, :42, 0]).any()
        if not hands_seen:
            return None
        norm = normalize(raw)
        if norm is None:
            return None
        filled, _ = fill_nan(resample(norm, SEQ_LEN))
        return filled.reshape(SEQ_LEN, N_FEAT)

    @torch.no_grad()
    def predict(self, raw):
        """Returns probability vector (n_classes,) or None."""
        x = self.preprocess(raw)
        if x is None:
            return None
        logits = self.model(torch.from_numpy(x[None].astype(np.float32)))
        return torch.softmax(logits, 1)[0].numpy()


class StabilityFilter:
    def __init__(self, threshold=0.7, n_consecutive=3, cooldown_s=2.0):
        self.threshold, self.n, self.cooldown_s = threshold, n_consecutive, cooldown_s
        self.candidate, self.streak = None, 0
        self.last_word, self.last_time = None, -1e9

    def update(self, probs, now):
        """Feed one prediction. Returns the newly confirmed word or None."""
        if probs is None:
            self.candidate, self.streak = None, 0
            return None
        top = int(np.argmax(probs))
        if probs[top] < self.threshold:
            self.candidate, self.streak = None, 0
            return None
        self.streak = self.streak + 1 if top == self.candidate else 1
        self.candidate = top
        if self.streak >= self.n:
            self.streak = 0
            if top == self.last_word and now - self.last_time < self.cooldown_s:
                return None
            self.last_word, self.last_time = top, now
            return top
        return None


class SignEndTracker:
    """Approximate 'sign end' for latency measurement: the first frame at which both pose wrists
    are back at rest (>= REST_Y shoulder-widths below the shoulders) after >= 0.3 s of activity."""

    def __init__(self):
        self.active_since, self.last_end = None, None

    def update(self, feat, now):
        ls, rs = feat[L_SHOULDER, :2], feat[R_SHOULDER, :2]
        if not (np.isfinite(ls).all() and np.isfinite(rs).all()):
            return
        mid, width = (ls + rs) / 2, np.linalg.norm(ls - rs)
        if width < 1e-6:
            return
        wy = (feat[[L_WRIST_POSE, R_WRIST_POSE], 1] - mid[1]) / width
        active = np.isfinite(wy).any() and np.nanmin(wy) < REST_Y
        if active and self.active_since is None:
            self.active_since = now
        elif not active and self.active_since is not None:
            if now - self.active_since >= 0.3:
                self.last_end = now
            self.active_since = None


class LiveEngine:
    def __init__(self, predictor, threshold=0.7, n_consecutive=3, cooldown_s=2.0,
                 window_s=2.0, stride=3):
        self.p = predictor
        self.window_s, self.stride = window_s, stride
        self.stab = StabilityFilter(threshold, n_consecutive, cooldown_s)
        self.ends = SignEndTracker()
        self.buf = deque()                     # (timestamp, (48, 3) features)
        self.n_frames = 0
        self.last_probs = None
        self.pred_ms = deque(maxlen=200)

    def push(self, feat, now):
        """Add one frame. Returns (confirmed_word_or_None, latency_s_or_None, predicted_now)."""
        self.buf.append((now, feat))
        while self.buf and now - self.buf[0][0] > self.window_s:
            self.buf.popleft()
        self.ends.update(feat, now)
        self.n_frames += 1
        if self.n_frames % self.stride:
            return None, None, False
        t0 = time.perf_counter()
        probs = self.p.predict(np.stack([f for _, f in self.buf]))
        self.pred_ms.append((time.perf_counter() - t0) * 1000)
        self.last_probs = probs
        word = self.stab.update(probs, now)
        if word is None:
            return None, None, True
        latency = None
        if self.ends.last_end is not None and now - self.ends.last_end < 3.0:
            latency = now - self.ends.last_end
        return self.p.labels[word], latency, True

    def top_k(self, k=3):
        if self.last_probs is None:
            return []
        idx = np.argsort(self.last_probs)[::-1][:k]
        return [(self.p.labels[i], float(self.last_probs[i])) for i in idx]

    def hands_missing(self):
        """(left_missing, right_missing) for the newest frame."""
        if not self.buf:
            return True, True
        f = self.buf[-1][1]
        return bool(np.isnan(f[0, 0])), bool(np.isnan(f[21, 0]))
