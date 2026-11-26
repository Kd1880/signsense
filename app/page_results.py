"""Page 3: Results. Every number is read from results/*.json or results/*.csv."""
import pandas as pd
import streamlit as st

import data
from ui_common import AMBER, BLUE, GREEN, RED, card, pct, stat

METHOD_NAMES = {"zero": "Zero-fill", "hold": "Hold-last", "kalman": "Kalman CV",
                "linear": "Linear interp.", "rts": "RTS smoother"}


def _ms(r):
    return f"{r.acc_mean * 100:.1f} ± {r.acc_std * 100:.1f}"


def render():
    m1, m2, m3 = data.metrics(1), data.metrics(2), data.metrics(3)
    st.markdown("<div class='hero-title'>Results</div>"
                "<div class='hero-sub'>All numbers below are read from the saved result files "
                "(results/metrics_step1-3.json).</div>", unsafe_allow_html=True)

    _key_findings(m1, m2, m3)

    # ---------------------------------------------------------------- step 1
    st.markdown("## Step 1 · BiLSTM on INCLUDE-50")
    c = st.columns(4)
    with c[0]:
        stat(pct(m1["top1_accuracy"]), f"Top-1 accuracy (n={m1['n_test']})")
    with c[1]:
        stat(pct(m1["top5_accuracy"]), "Top-5 accuracy")
    with c[2]:
        stat(f"{m1['macro_f1']:.3f}", f"Macro F1 ({m1['n_classes_in_test']} words)")
    with c[3]:
        stat(str(m1["checkpoint_epoch"]), "Best epoch (validation)")
    a, b = st.columns([1.1, 1])
    with a:
        st.image(data.fig("step1_confusion_matrix.png"), caption="Confusion matrix (test)")
    with b:
        st.image(data.fig("step1_training_curves.png"), caption="Training curves")
        rows = []
        for p in m1["top5_confused_pairs"]:
            x, y = p["pair"]
            rows.append({"word pair": f"{x} / {y}", "total": p["total"],
                         f"true → predicted": ", ".join(f"{k}: {v}" for k, v in p.items()
                                                        if "->" in k and v)})
        st.markdown("**Most-confused word pairs (test)**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    # ---------------------------------------------------------------- step 2
    st.markdown("## Step 2 · HMM baseline vs BiLSTM")
    comp = pd.DataFrame(m2["comparison_with_bilstm"])
    comp["top-1 (95% range)"] = comp.apply(
        lambda r: f"{r.top1 * 100:.1f}% ({r.top1_95ci[0] * 100:.1f}-{r.top1_95ci[1] * 100:.1f})", axis=1)
    comp = comp.rename(columns={"top5": "top-5", "macro_f1": "macro F1", "train_seconds": "training (s)",
                                "inference_ms_per_clip": "ms per clip"})
    st.dataframe(comp[["model", "top-1 (95% range)", "top-5", "macro F1", "training (s)", "ms per clip"]],
                 hide_index=True, width="stretch")
    pt = m2["paired_test"]
    card(f"On the same {m2['n_test']} test clips the BiLSTM was right and the HMM wrong on "
         f"<b>{pt['lstm_right_hmm_wrong']}</b> clips; the reverse happened on "
         f"<b>{pt['hmm_right_lstm_wrong']}</b>. Exact McNemar test: p = {pt['exact_mcnemar_p']:.3f}. "
         "The 95% ranges are about ±3 points because the test set is small.",
         "Paired test", accent="blue", title_color=BLUE)
    a, b = st.columns(2)
    with a:
        st.image(data.fig("step2_val_grid.png"), caption="HMM settings chosen on validation only")
    with b:
        st.image(data.fig("step2_fan_vs_black.png"), caption="'fan' vs 'black' (training clips)")

    # ---------------------------------------------------------------- step 3
    st.markdown("## Step 3 · Robustness to missing hands")
    nat = m3["A_natural_gaps"]
    st.markdown("**A. Natural gaps only (test set, no extra dropout)**")
    st.dataframe(pd.DataFrame({"method": [METHOD_NAMES[k] for k in nat["lstm"]],
                               "BiLSTM": [pct(v) for v in nat["lstm"].values()],
                               "HMM": [pct(nat["hmm"][k]) for k in nat["lstm"]]}),
                 hide_index=True, width="stretch")
    st.markdown("**Key settings, both hands (accuracy %, mean ± SD over 5 seeds)**")
    rows = []
    for model in ("lstm", "hmm"):
        for kind, lv, name in (("random", 0.3, "30% random"), ("burst", 9, "9-frame burst")):
            row = {"model": "BiLSTM" if model == "lstm" else "HMM", "setting": name}
            for m, mn in METHOD_NAMES.items():
                r = data.step3_cell(model, kind, lv, "both", m)
                row[mn] = _ms(r) if r is not None else "-"
            rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.markdown("**Paired tests (bootstrap over clips, 5 seeds averaged)**")
    prow = []
    for p in m3["paired_comparisons"]:
        prow.append({"model": p["model"].upper() if p["model"] == "hmm" else "BiLSTM", "setting": p["setting"],
                     "comparison": f"{METHOD_NAMES[p['a']]} − {METHOD_NAMES[p['b']]}",
                     "accuracy difference (pts)": round(p["acc_diff_a_minus_b"] * 100, 1),
                     "95% CI (pts)": f"{p['bootstrap_95ci'][0] * 100:.1f} to {p['bootstrap_95ci'][1] * 100:.1f}",
                     "significant": "yes" if p["bootstrap_95ci"][0] > 0 or p["bootstrap_95ci"][1] < 0 else "no"})
    st.dataframe(pd.DataFrame(prow), hide_index=True, width="stretch", height=35 * (len(prow) + 1) + 3)
    a, b = st.columns(2)
    with a:
        st.image(data.fig("step3_acc_vs_p.png"), caption="Accuracy vs random dropout")
        st.image(data.fig("step3_rmse.png"), caption="Reconstruction error")
    with b:
        st.image(data.fig("step3_acc_vs_L.png"), caption="Accuracy vs burst length")
        st.image(data.fig("step3_example_gap.png"),
                 caption="Example 9-frame gap (illustrative: picked as the clip with the most movement "
                         "in the gap, a worst case for the Kalman filter)")

    # ---------------------------------------------------------------- live
    st.markdown("## Live test (new signer)")
    _live_section()

    card("<ul style='margin:0'>"
         "<li><b>Isolated words only</b>: one sign at a time, no sentences or grammar.</li>"
         "<li><b>50 words</b> (INCLUDE-50), not the full 263-word INCLUDE set.</li>"
         "<li><b>No facial features</b>: mouth shapes and expressions are ignored.</li>"
         "<li><b>No signer IDs</b>: train and test may share signers, so test accuracy can be optimistic "
         "for new people.</li>"
         f"<li><b>Small test set</b>: {m1['n_test']} clips, 1-9 per word; one clip ≈ "
         f"{100 / m1['n_test']:.1f} points, 95% ranges about ±3 points.</li></ul>",
         "Limitations", accent="red", title_color=RED)


def _key_findings(m1, m2, m3):
    nat = m3["A_natural_gaps"]
    cost = (nat["lstm"]["linear"] - nat["lstm"]["zero"]) * 100
    wins, total = data.kalman_vs_hold()
    lr = [data.paired("lstm", s, "linear", "rts") for s in ("random 0.3 both", "burst 9 both")]
    tie = all(p and p["bootstrap_95ci"][0] < 0 < p["bootstrap_95ci"][1] for p in lr)
    g = {}
    for model in ("lstm", "hmm"):
        for L in (9, 12):
            r = data.step3_cell(model, "burst", L, "both", "linear")
            g[(model, L)] = r.acc_mean if r is not None else float("nan")
    pt = m2["paired_test"]
    items = [
        f"<b>Zero-fill costs {cost:.1f} points.</b> With only the natural gaps, the BiLSTM scores "
        f"{pct(nat['lstm']['zero'])} when missing hands are set to zero (the original repo's approach) "
        f"vs {pct(nat['lstm']['linear'])} with interpolation.",
        f"<b>Constant-velocity Kalman lost to hold-last in {wins} of {total} settings.</b> Hands move in "
        "short strokes that start, stop and reverse, so 'keep the same speed' overshoots; the error "
        "grows with the gap length.",
        f"<b>Interpolation and RTS tie for best{'' if tie else ' (mostly)'}.</b> For the BiLSTM the "
        "differences at 30% random and 9-frame bursts are within the 95% CI of zero"
        f"{'' if tie else ' in some settings'}; for the HMM, interpolation was significantly better.",
        f"<b>The HMM degrades more gracefully under long bursts (with interpolation).</b> 9-frame bursts: "
        f"HMM {pct(g[('hmm', 9)])} vs BiLSTM {pct(g[('lstm', 9)])}; 12 frames: HMM {pct(g[('hmm', 12)])} "
        f"vs BiLSTM {pct(g[('lstm', 12)])} (consistent over 5 seeds; not a formal paired test).",
        f"<b>The BiLSTM is more accurate on clean data:</b> {pct(m1['top1_accuracy'])} vs "
        f"{pct(m2['top1_accuracy'])} top-1 (paired McNemar p = {pt['exact_mcnemar_p']:.3f}).",
    ]
    card("<ol style='margin:0;padding-left:1.2rem'>" + "".join(f"<li style='margin:6px 0'>{i}</li>"
                                                               for i in items) + "</ol>",
         "Key findings", accent="green")


def _live_section():
    tests = data.read_live("tests")
    sessions = data.read_live("sessions")
    lat = data.read_live("latency")
    if tests.empty:
        card("No live test clips have been recorded yet. Use <b>Record</b> on the Translator page: "
             "choose a word, sign it once, and the true and predicted words are logged here.",
             "Live test clips", accent="yellow", title_color=AMBER)
    else:
        n, k = len(tests), int(tests.correct.sum())
        card(f"<b>{k} / {n}</b> recorded clips correct ({k / n * 100:.1f}%). This is a <b>small "
             "new-signer test</b> recorded in this app, not comparable in size to the INCLUDE test set.",
             "Live test clips", accent="yellow", title_color=AMBER)
        st.dataframe(tests[["tester", "timestamp", "true_word", "predicted", "correct", "top1_prob", "top3", "frames"]],
                     hide_index=True, width="stretch")
    c = st.columns(3)
    with c[0]:
        stat(f"{sessions.mean_fps.mean():.1f}" if not sessions.empty else "-",
             f"Mean FPS ({len(sessions)} camera sessions)")
    with c[1]:
        stat(f"{sessions.median_predict_ms.mean():.1f} ms" if not sessions.empty else "-",
             "Model time per prediction")
    with c[2]:
        v = pd.to_numeric(lat.latency_s, errors="coerce").dropna() if not lat.empty else pd.Series(dtype=float)
        stat(f"{v.mean():.2f} s" if len(v) else "-",
             f"Sign end → word shown (n={len(v)})")
    st.caption("Sign end = both wrists back at rest after at least 0.3 s of signing (automatic, approximate).")
