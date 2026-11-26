"""Page 1: live translator (webcam -> MediaPipe -> step-1 BiLSTM -> word + speech)."""
import html
import os
import time
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import data
from engine import LiveEngine, Predictor, features_from_results
from tts import Speaker
from ui_common import AMBER, GREEN, MUTED, RED, bars

LIVE_DIR = os.path.join(data.ROOT, "data", "live_tests")


@st.cache_resource
def get_predictor():
    return Predictor()


@st.cache_resource
def get_speaker():
    return Speaker()


def _init_state():
    for k, v in {"running": False, "history": [], "record_req": None, "last_word": None,
                 "last_record": None, "tester": ""}.items():
        st.session_state.setdefault(k, v)


def _start():
    st.session_state.running = True


def _stop():
    st.session_state.running = False


def _clear():
    st.session_state.history = []
    st.session_state.last_word = None


def _request_record(word, seconds):
    if not st.session_state.tester.strip():
        st.session_state.need_name = True
        return
    st.session_state.need_name = False
    st.session_state.record_req = {"word": word, "seconds": seconds}
    st.session_state.running = True


def _append_csv(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = pd.DataFrame([row])
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def _status_html(fps, left_missing, right_missing, mp_ms, pred_ms):
    def dot(missing, name):
        c = RED if missing else GREEN
        txt = "missing" if missing else "seen"
        return f"<span class='dot' style='background:{c}'></span>{name}: <b>{txt}</b>"
    return (f"<div class='card'><div class='label'>Status</div>"
            f"{dot(left_missing, 'Left hand')}&nbsp;&nbsp;&nbsp;{dot(right_missing, 'Right hand')}<br>"
            f"<span style='color:{MUTED}'>FPS <b style='color:#cdd9e5'>{fps:.1f}</b> · "
            f"MediaPipe {mp_ms:.0f} ms/frame · model {pred_ms:.0f} ms/prediction</span></div>")


def _history_html(hist):
    if not hist:
        return f"<span style='color:{MUTED}'>No words yet</span>"
    return "".join(f"<span class='word-pill'>{html.escape(w)}</span>" for w in hist[-20:])


def _live_test_table(tester):
    df = data.read_csv(data.live_path(tester, "tests")) if tester.strip() else pd.DataFrame()
    if df.empty:
        st.caption("No live test clips recorded yet for this tester.")
        return
    acc = df.correct.mean()
    st.markdown(f"**Live test, {html.escape(data.safe_name(tester))}:** {int(df.correct.sum())}/{len(df)} correct "
                f"({acc * 100:.1f}%). Small sample; see the Results page.")
    st.dataframe(df[["timestamp", "true_word", "predicted", "top1_prob", "correct", "frames"]]
                 .iloc[::-1], hide_index=True, width="stretch", height=200)


def render():
    _init_state()
    ss = st.session_state
    predictor = get_predictor()
    labels = predictor.labels

    st.markdown("<div class='hero-title'>Live ISL Translator</div>"
                "<div class='hero-sub'>Sign one INCLUDE-50 word at a time. Sit so that your upper "
                "body and both hands (resting at your waist) are in view.</div>",
                unsafe_allow_html=True)

    left, right = st.columns([3, 2])
    with right:
        st.markdown("<div class='label'>Confirmed word</div>", unsafe_allow_html=True)
        word_ph = st.empty()
        st.markdown("<div class='label'>Top-3 (latest prediction)</div>", unsafe_allow_html=True)
        top3_ph = st.empty()
        st.markdown("<div class='label'>Word history</div>", unsafe_allow_html=True)
        hist_ph = st.empty()
        status_ph = st.empty()

        b1, b2 = st.columns(2)
        if ss.running:
            b1.button("Stop camera", on_click=_stop, width="stretch")
        else:
            b1.button("Start camera", on_click=_start, type="primary", width="stretch")
        b2.button("Clear", on_click=_clear, width="stretch")

        thr = st.slider("Confidence threshold", 0.30, 0.99, 0.70, 0.01,
                        help="A prediction counts only if its top probability is at least this.")
        n_cons = st.slider("Consecutive predictions needed (N)", 1, 8, 3)
        speak_on = st.toggle("Speak confirmed words (pyttsx3)", value=True)
        with st.expander("Advanced"):
            window_s = st.slider("Window length (seconds)", 1.0, 4.0, 2.0, 0.1,
                                 help="How much recent video is classified each time.")
            stride = st.slider("Predict every k frames", 1, 10, 3)
            cooldown = st.slider("Cooldown before repeating the same word (s)", 0.0, 6.0, 2.0, 0.5)
            cam_index = st.number_input("Camera index", 0, 5, 0)

    with left:
        frame_ph = st.empty()
        rec_ph = st.empty()
        with st.container(border=True):
            st.markdown("**Record a test clip** (for an honest new-signer accuracy)")
            st.text_input("Tester name (each tester gets their own log file)", key="tester",
                          placeholder="e.g. Kriti")
            if st.session_state.get("need_name"):
                st.warning("Enter a tester name before recording.")
            r1, r2, r3 = st.columns([2, 1.3, 1.2])
            true_word = r1.selectbox("Word you will sign", labels, key="rec_word")
            rec_s = r2.slider("Clip length (s)", 1.5, 4.0, 2.5, 0.1, key="rec_len")
            r3.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            r3.button("Record", on_click=_request_record, args=(true_word, rec_s),
                      width="stretch")
            st.caption("After pressing Record: 3-second countdown, then sign the word once, "
                       "starting and ending with your hands at rest. Log: results/live/<name>_tests.csv; "
                       "landmarks only (no video): data/live_tests/<name>/.")
        _live_test_table(ss.tester)

    # ---- idle display -------------------------------------------------------------
    last = ss.last_word
    word_ph.markdown(f"<div class='card card-green'><div class='{'detected-word' if last else 'idle-word'}'>"
                     f"{html.escape(last) if last else '---'}</div></div>", unsafe_allow_html=True)
    top3_ph.markdown(f"<div class='card'>{bars([])}</div>", unsafe_allow_html=True)
    hist_ph.markdown(f"<div class='card'>{_history_html(ss.history)}</div>", unsafe_allow_html=True)
    if ss.last_record:
        r = ss.last_record
        ok = r["predicted"] == r["true_word"]
        rec_ph.markdown(f"<div class='card card-{'green' if ok else 'red'}'>Last test clip: signed "
                        f"<b>{html.escape(r['true_word'])}</b>, predicted <b>{html.escape(r['predicted'])}</b> "
                        f"({r['top1_prob'] * 100:.0f}%)</div>", unsafe_allow_html=True)
    if not ss.running:
        frame_ph.markdown(f"<div class='card' style='text-align:center;padding:120px 0;color:{MUTED}'>"
                          "Camera is off. Press <b>Start camera</b>.</div>", unsafe_allow_html=True)
        status_ph.markdown(_status_html(0, True, True, 0, 0), unsafe_allow_html=True)
        return

    _run_loop(predictor, frame_ph, word_ph, top3_ph, hist_ph, status_ph, rec_ph,
              thr, n_cons, cooldown, window_s, stride, speak_on, int(cam_index))


def _run_loop(predictor, frame_ph, word_ph, top3_ph, hist_ph, status_ph, rec_ph,
              thr, n_cons, cooldown, window_s, stride, speak_on, cam_index):
    import mediapipe as mp
    ss = st.session_state
    speaker = get_speaker() if speak_on else None
    engine = LiveEngine(predictor, thr, n_cons, cooldown, window_s, stride)
    holistic = mp.solutions.holistic.Holistic(model_complexity=1, min_detection_confidence=0.5,
                                              min_tracking_confidence=0.5)
    draw, mp_h = mp.solutions.drawing_utils, mp.solutions.holistic
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        ss.running = False
        frame_ph.error(f"Could not open camera {cam_index}. Try another index under Advanced, or "
                       "run the OpenCV fallback: .venv\\Scripts\\python.exe app\\demo.py")
        return

    session = {"start": datetime.now().isoformat(timespec="seconds"), "frames": 0}
    t_start = time.time()
    fps, t_prev, mp_ms_all = 0.0, time.time(), []
    rec = None                    # recording state
    max_frames = int(os.environ.get("SIGNSENSE_MAX_FRAMES", "0"))   # test hook only
    try:
        while ss.running and not (max_frames and session["frames"] >= max_frames):
            ok, frame = cap.read()
            if not ok:
                frame_ph.error("Camera stopped sending frames.")
                break
            now = time.time()
            h, w = frame.shape[:2]
            a = time.perf_counter()
            res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))   # UNMIRRORED frame
            mp_ms = (time.perf_counter() - a) * 1000
            mp_ms_all.append(mp_ms)
            feat = features_from_results(res, w, h)
            session["frames"] += 1
            dt = now - t_prev
            t_prev = now
            fps = 1 / dt if fps == 0 else 0.9 * fps + 0.1 / max(dt, 1e-3)

            # ---- recording a labelled test clip --------------------------------------
            if ss.record_req and rec is None:
                rec = {"req": ss.record_req, "t0": now, "frames": [], "times": []}
            overlay = None
            if rec is not None:
                el = now - rec["t0"]
                if el < 3.0:
                    overlay = f"Get ready: {3 - int(el)}"
                elif el < 3.0 + rec["req"]["seconds"]:
                    overlay = "REC - sign now"
                    rec["frames"].append(feat)
                    rec["times"].append(now)
                else:
                    _finish_recording(rec, predictor, fps, rec_ph)
                    rec, ss.record_req = None, None

            # ---- live recognition ----------------------------------------------------
            word, latency, predicted = (None, None, False) if rec is not None else engine.push(feat, now)
            if word:
                ss.history.append(word)
                ss.last_word = word
                if speaker:
                    speaker.say(word)
                _append_csv(data.live_path(ss.tester, "latency"), {"timestamp": datetime.now().isoformat(timespec="seconds"),
                                                "word": word,
                                                "latency_s": round(latency, 3) if latency is not None else "",
                                                "threshold": thr, "n_consecutive": n_cons,
                                                "window_s": window_s, "stride": stride})
                word_ph.markdown(f"<div class='card card-green'><div class='detected-word'>{html.escape(word)}"
                                 "</div></div>", unsafe_allow_html=True)
                hist_ph.markdown(f"<div class='card'>{_history_html(ss.history)}</div>", unsafe_allow_html=True)
            if predicted:
                top = engine.top_k(3)
                color = GREEN if top and top[0][1] >= thr else AMBER
                top3_ph.markdown(f"<div class='card'>{bars(top, color)}</div>", unsafe_allow_html=True)

            # ---- display (mirrored like a selfie camera) ----------------------------
            draw.draw_landmarks(frame, res.left_hand_landmarks, mp_h.HAND_CONNECTIONS)
            draw.draw_landmarks(frame, res.right_hand_landmarks, mp_h.HAND_CONNECTIONS)
            draw.draw_landmarks(frame, res.pose_landmarks, mp_h.POSE_CONNECTIONS)
            disp = cv2.flip(frame, 1)
            cv2.putText(disp, f"FPS {fps:.1f}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 136), 2)
            if overlay:
                cv2.putText(disp, overlay, (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
            frame_ph.image(disp, channels="BGR", width="stretch")

            if session["frames"] % 5 == 0:
                lm, rm = engine.hands_missing() if rec is None else (np.isnan(feat[0, 0]), np.isnan(feat[21, 0]))
                pm = float(np.median(engine.pred_ms)) if engine.pred_ms else 0.0
                status_ph.markdown(_status_html(fps, lm, rm, mp_ms, pm), unsafe_allow_html=True)
    finally:
        cap.release()
        holistic.close()
        dur = time.time() - t_start
        if session["frames"] > 30:
            _append_csv(data.live_path(ss.tester, "sessions"), {
                "start": session["start"], "seconds": round(dur, 1), "frames": session["frames"],
                "mean_fps": round(session["frames"] / dur, 2),
                "median_mediapipe_ms": round(float(np.median(mp_ms_all)), 1),
                "median_predict_ms": round(float(np.median(engine.pred_ms)), 2) if engine.pred_ms else "",
                "window_s": window_s, "stride": stride, "threshold": thr, "n_consecutive": n_cons})


def _finish_recording(rec, predictor, fps, rec_ph):
    ss = st.session_state
    raw = np.stack(rec["frames"]) if rec["frames"] else np.zeros((0, 48, 3), np.float32)
    probs = predictor.predict(raw) if len(raw) else None
    true_word = rec["req"]["word"]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = os.path.join(LIVE_DIR, data.safe_name(ss.tester))
    os.makedirs(folder, exist_ok=True)
    fname = os.path.join(folder, f"{stamp}_{true_word}.npz")
    np.savez_compressed(fname, raw=raw, times=np.array(rec["times"]), true_word=true_word)
    if probs is None:
        pred, p1, top3 = "(no hands / no shoulders)", 0.0, ""
    else:
        idx = np.argsort(probs)[::-1][:3]
        pred, p1 = predictor.labels[idx[0]], float(probs[idx[0]])
        top3 = "; ".join(f"{predictor.labels[i]}:{probs[i]:.2f}" for i in idx)
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "true_word": true_word,
           "predicted": pred, "correct": pred == true_word, "top1_prob": round(p1, 3), "top3": top3,
           "frames": len(raw), "seconds": rec["req"]["seconds"], "fps": round(fps, 1),
           "left_hand_missing_frac": round(float(np.isnan(raw[:, 0, 0]).mean()), 3) if len(raw) else "",
           "right_hand_missing_frac": round(float(np.isnan(raw[:, 21, 0]).mean()), 3) if len(raw) else "",
           "file": os.path.relpath(fname, data.ROOT)}
    _append_csv(data.live_path(ss.tester, "tests"), row)
    ss.last_record = row
    ok = pred == true_word
    rec_ph.markdown(f"<div class='card card-{'green' if ok else 'red'}'>Test clip saved: signed "
                    f"<b>{html.escape(true_word)}</b>, predicted <b>{html.escape(pred)}</b> "
                    f"({p1 * 100:.0f}%)</div>", unsafe_allow_html=True)
