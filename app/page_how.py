"""Page 2: How it works (pipeline diagram + one card per stage)."""
import streamlit as st

import data
from ui_common import AMBER, BLUE, GREEN, RED, card

DOT = """
digraph G {
  rankdir=TB; bgcolor="transparent"; pad=0.2; nodesep=0.45; ranksep=0.55; newrank=true;
  node [shape=box, style="rounded,filled", fillcolor="#161b22", color="#00aaff",
        fontcolor="#cdd9e5", fontname="Helvetica", fontsize=13, margin="0.20,0.12", width=2.3];
  edge [color="#8b949e", arrowsize=0.7];
  v [label="Webcam video\\n(unmirrored frames)"];
  m [label="MediaPipe Holistic\\n48 dots x (x, y, z)\\n= 144 numbers / frame", color="#00ff88"];
  n [label="Normalize\\nshoulder-centred,\\nshoulder-width scaled"];
  r [label="Resample\\nlast ~2 s -> 30 frames"];
  f [label="Fill missing hands\\nlinear inside window\\n+ hold-last at the end", color="#ffaa00"];
  c [label="BiLSTM classifier\\n(2 x 128, bidirectional)", color="#00ff88"];
  s [label="Stability rule\\nthreshold + N in a row"];
  o [label="Word on screen\\n+ speech (pyttsx3)", color="#00ff88"];
  {rank=same; v; m; n; r;}
  {rank=same; f; c; s; o;}
  v -> m -> n -> r;
  r -> f [constraint=true];
  f -> c -> s -> o;
  v -> f [style=invis];
}
"""


def render():
    s1 = data.metrics(1)
    sp = data.split_summary()["splits"]
    m3 = data.metrics(3)["A_natural_gaps"]["lstm"]

    st.markdown("<div class='hero-title'>How It Works</div>"
                "<div class='hero-sub'>From a webcam frame to a spoken word, in seven steps.</div>",
                unsafe_allow_html=True)
    st.graphviz_chart(DOT, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        card("We never feed raw video to the model. MediaPipe Holistic finds <b>21 points on each "
             "hand</b> and <b>6 arm points</b> (shoulders, elbows, wrists): 48 dots with x, y, z each, "
             "so <b>144 numbers per frame</b>. Dots are small and fast to process, and they ignore "
             "the background, clothes and lighting, which do not change the meaning of a sign. "
             "Faces are not used.", "1 · Why landmarks instead of video?", accent="green")
        card("Positions are measured from the <b>middle of the shoulders</b> and divided by the "
             "<b>shoulder width</b>. So a tall signer far from the camera and a short signer close "
             "to it give the same numbers for the same sign. A hand at y = 1.6 means "
             "'1.6 shoulder-widths below the shoulders'.", "2 · Why normalize?", accent="blue",
             title_color=BLUE)
        card("Every clip is stretched or squeezed to exactly <b>30 frames</b>, because the model "
             "always reads 30 steps. Training clips were 36-154 frames long; live, we take the last "
             "~2 seconds of video, however many frames the camera delivered.", "3 · Why resample?",
             accent="blue", title_color=BLUE)
        card("When MediaPipe loses a hand in a frame we store <b>NaN ('not seen')</b>, not 0. A zero "
             "would mean 'the hand is exactly at the shoulder midpoint', a fake position. NaN keeps "
             "'unknown' honest until we deliberately fill it. In our tests, filling those gaps with "
             f"zeros instead of interpolation lowered accuracy from {m3['linear'] * 100:.1f}% to "
             f"{m3['zero'] * 100:.1f}%.", "4 · Why NaN and not zero?", accent="yellow",
             title_color=AMBER)
    with c2:
        card("Missing hand frames are filled by drawing a <b>straight line</b> between the frames "
             "before and after the gap. If the gap is still open at the newest frame, the "
             "<b>last seen position is held</b>. Step 3 tested five methods; a constant-velocity "
             "Kalman filter did worse than simply holding the last value, so it is not used.",
             "5 · Filling gaps", accent="yellow", title_color=AMBER)
        card("The downloaded INCLUDE landmark files stored x scaled by the image <i>height</i> and "
             "y by the <i>width</i> (swapped). Read as-is, every signer looked about 3x too narrow "
             "(shoulder width / torso height 0.20 instead of a human ~0.6-0.9). We un-swapped "
             "them before training. Live MediaPipe output does not have this problem; it is "
             "converted with the frame's real width and height.", "6 · The coordinate bug we fixed",
             accent="red", title_color=RED)
        card(f"Official INCLUDE-50 split: <b>{sp['train']['clips_kept']} train</b> / "
             f"<b>{sp['val']['clips_kept']} validation</b> (taken from the official train list) / "
             f"<b>{sp['test']['clips_kept']} test</b> clips, 50 words. Code checks that no clip "
             "(by name or identical content) is in two sets. INCLUDE has <b>no signer IDs</b>, so "
             "the same person may appear in train and test: test accuracy may be optimistic for "
             "brand-new signers.", "7 · Data split", accent="green")

    st.markdown("### The two models")
    a, b = st.columns(2)
    with a:
        card("Reads the 30 frames <b>forwards and backwards</b> with two layers of 128 memory "
             "units, then picks one of 50 words. It is trained to tell all 50 words apart, with "
             "random rotations, size changes, shifts and speed changes so it learns the sign, not "
             f"the recording. Test top-1: <b>{s1['top1_accuracy'] * 100:.1f}%</b>.",
             "BiLSTM (main model)", accent="green")
    with b:
        m2 = data.metrics(2)
        card("One small <b>Hidden Markov Model per word</b>: a word is a chain of 8 phases "
             "(rest, rise, hold, lower...), each with a typical hand position. A new clip gets the "
             "word whose chain explains it best. Simple, fast to train and easy to inspect, but each "
             "model only ever sees its own word. Test top-1: "
             f"<b>{m2['top1_accuracy'] * 100:.1f}%</b>.", "HMM (baseline)", accent="blue",
             title_color=BLUE)
