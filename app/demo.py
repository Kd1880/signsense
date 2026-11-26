"""OpenCV-window fallback for the live demo (same engine as the Streamlit Translator page).

Run from the signsense folder:
    .venv\\Scripts\\python.exe app\\demo.py [--camera 0] [--threshold 0.7] [--n 3] [--no-speech]
    .venv\\Scripts\\python.exe app\\demo.py --video some_clip.mp4      (test on a video file)
Keys: q = quit, c = clear history.
"""
import argparse
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import LiveEngine, Predictor, features_from_results  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", default=None)
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--cooldown", type=float, default=2.0)
    ap.add_argument("--no-speech", action="store_true")
    ap.add_argument("--headless", action="store_true", help="no window (for testing)")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    import mediapipe as mp
    speaker = None
    if not args.no_speech:
        from tts import Speaker
        speaker = Speaker()
    engine = LiveEngine(Predictor(), args.threshold, args.n, args.cooldown, args.window, args.stride)
    if args.video:
        cap = cv2.VideoCapture(args.video)
    else:
        cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        sys.exit("Could not open the camera/video.")
    hol = mp.solutions.holistic.Holistic(model_complexity=1, min_detection_confidence=0.5,
                                         min_tracking_confidence=0.5)
    draw, mph = mp.solutions.drawing_utils, mp.solutions.holistic
    history, n, t0, fps = [], 0, time.time(), 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.time()
            res = hol.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))       # unmirrored
            word, _, _ = engine.push(features_from_results(res, frame.shape[1], frame.shape[0]), now)
            if word:
                history = (history + [word])[-6:]
                if speaker:
                    speaker.say(word)
            n += 1
            fps = n / (now - t0 + 1e-9)
            if args.max_frames and n >= args.max_frames:
                break
            if args.headless:
                continue
            for lm, con in ((res.left_hand_landmarks, mph.HAND_CONNECTIONS),
                            (res.right_hand_landmarks, mph.HAND_CONNECTIONS),
                            (res.pose_landmarks, mph.POSE_CONNECTIONS)):
                draw.draw_landmarks(frame, lm, con)
            disp = cv2.flip(frame, 1)
            w = disp.shape[1]
            cv2.rectangle(disp, (0, 0), (w, 44), (0, 0, 0), -1)
            cv2.putText(disp, " ".join(history), (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 136), 2)
            for i, (name, p) in enumerate(engine.top_k(3)):
                cv2.putText(disp, f"{name}: {p * 100:.0f}%", (8, 76 + 28 * i),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            lm_miss, rm_miss = engine.hands_missing()
            cv2.putText(disp, f"FPS {fps:.1f}  L:{'--' if lm_miss else 'ok'} R:{'--' if rm_miss else 'ok'}",
                        (8, disp.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 170, 255), 2)
            cv2.imshow("SignSense (q = quit, c = clear)", disp)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("c"):
                history = []
    finally:
        cap.release()
        hol.close()
        cv2.destroyAllWindows()
    print(f"frames {n}, mean FPS {fps:.1f}, history {history}")


if __name__ == "__main__":
    main()
