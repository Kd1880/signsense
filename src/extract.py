"""OpenHands INCLUDE pose file (.pkl) -> per-frame feature array (T, 48, 3) with NaN for missing.

File format (checked in step 1):
  keypoints   (T, 75, 3) float64  - MediaPipe Holistic: 33 pose + 21 left hand + 21 right hand
                                     x, y in "pixels" but with the scales SWAPPED: stored
                                     x = x_norm * 1080, y = y_norm * 1920 (fixed in load_clip);
                                     z is MediaPipe's unitless depth (same scale as x_norm)
  confidences (T, 75)     float64
  vid_shape   (1080, 1920)        - (height, width)
  A hand that MediaPipe did not detect is stored as all zeros with confidence 0.

Our 48 points per frame (order matters, used everywhere downstream):
  0-20  left hand  (file points 33-53)  - checked: its wrist sits on pose point 15 (left wrist)
  21-41 right hand (file points 54-74)  - checked: its wrist sits on pose point 16 (right wrist)
  42-47 pose 11,12,13,14,15,16 = L/R shoulder, L/R elbow, L/R wrist
48 points x 3 coords = 144 features per frame.
"""
import numpy as np

from safe_pickle import load_pose_pkl

POSE_IDS = [11, 12, 13, 14, 15, 16]
FILE_IDX = list(range(33, 54)) + list(range(54, 75)) + POSE_IDS
N_POINTS = len(FILE_IDX)          # 48
N_FEAT = N_POINTS * 3             # 144
LH = slice(0, 21)
RH = slice(21, 42)
POSE = slice(42, 48)
L_SHOULDER, R_SHOULDER = 42, 43


def load_clip(path):
    """Return (T, 48, 3) float32 array. Missing points are NaN (never 0)."""
    d = load_pose_pkl(path)
    kp = np.asarray(d["keypoints"], dtype=np.float64)[:, FILE_IDX, :].copy()
    height, width = (float(v) for v in d["vid_shape"])
    missing = (kp[..., 0] == 0) & (kp[..., 1] == 0)   # undetected points are exact zeros
    # The stored x was multiplied by the image HEIGHT and y by the WIDTH (swapped).
    # Evidence (step 1): read as stored, hand x never exceeds ~0.76*1080 while hand y reaches
    # ~1.08*1920, and body proportions are ~3x too narrow (shoulder width / torso height 0.20
    # instead of a human ~0.6-0.9). After un-swapping they are human (0.64).
    kp[..., 0] *= width / height
    kp[..., 1] *= height / width
    kp[..., 2] *= width                               # MediaPipe z uses the x (width) scale
    kp[missing] = np.nan
    return kp.astype(np.float32)
