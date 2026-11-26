"""Page 5: About (team, course, credits, future work). Team/course come from app/about.json."""
import html
import json
import os

import streamlit as st

from ui_common import AMBER, BLUE, RED, card

HERE = os.path.dirname(os.path.abspath(__file__))


def render():
    with open(os.path.join(HERE, "about.json")) as f:
        about = json.load(f)
    st.markdown("<div class='hero-title'>About SignSense</div>"
                "<div class='hero-sub'>Indian Sign Language to Text &amp; Speech</div>",
                unsafe_allow_html=True)
    a, b = st.columns(2)
    with a:
        team = "".join(f"<li>{html.escape(n)}</li>" for n in about["team"])
        card(f"<ul style='margin:0'>{team}</ul><br><b>Course:</b> {html.escape(about['course'])}<br>"
             f"<b>Institution:</b> {html.escape(about['institution'])}", "Team", accent="green")
        card("<ul style='margin:0'>"
             "<li><b>Base project:</b> <a href='https://github.com/aju22/Real-Time-ISL-Translation'>"
             "aju22/Real-Time-ISL-Translation</a>: MediaPipe keypoints + LSTM idea.</li>"
             "<li><b>UI design:</b> teammate's <a href='https://github.com/Devagg546/Sign-speak'>"
             "Devagg546/Sign-speak</a> (SignSpeakAI) Streamlit layout and styling.</li>"
             "<li><b>Dataset:</b> INCLUDE (Sridhar et al., ACM Multimedia 2020), "
             "<a href='https://zenodo.org/record/4010759'>zenodo.org/record/4010759</a>.</li>"
             "<li><b>Landmark files:</b> pre-extracted MediaPipe keypoints for INCLUDE from the "
             "OpenHands project (AI4Bharat).</li>"
             "<li><b>Tools:</b> Google MediaPipe Holistic, PyTorch, hmmlearn, scikit-learn, OpenCV, "
             "Streamlit, pyttsx3.</li></ul>", "Credits", accent="blue", title_color=BLUE)
    with b:
        card("<ul style='margin:0'>"
             "<li>Train on the <b>full INCLUDE</b> vocabulary (263 words), not just INCLUDE-50.</li>"
             "<li>Try a skeleton graph model (<b>ST-GCN</b>) that knows which dots are connected.</li>"
             "<li>Build a <b>signer-independent test</b> (new people only) for an honest real-world number.</li>"
             "<li>A <b>damped-velocity Kalman filter</b> for live gap filling, tuned on validation.</li>"
             "<li>Continuous signing: recognise <b>sentences</b>, not just single words.</li>"
             "<li>Add facial landmarks (mouth shapes and expressions carry meaning in ISL).</li></ul>",
             "Future work", accent="yellow", title_color=AMBER)
        card("This is a course prototype trained on a few hundred clips from a small group of "
             "signers. It is not a replacement for a human interpreter.", "Please note", accent="red",
             title_color=RED)
