"""SignSense - Indian Sign Language to Text & Speech.

Run from the signsense folder:
    .venv\\Scripts\\streamlit.exe run app\\app.py

Layout and styling adapted from the teammate's SignSpeakAI app
(https://github.com/Devagg546/Sign-speak); model, features and words are our ISL pipeline.
"""
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(page_title="SignSense - ISL to Text & Speech", page_icon="🤟", layout="wide",
                   initial_sidebar_state="expanded")

import data  # noqa: E402
import page_about  # noqa: E402
import page_dictionary  # noqa: E402
import page_how  # noqa: E402
import page_results  # noqa: E402
import page_translator  # noqa: E402
from ui_common import inject_css, pct  # noqa: E402

PAGES = {"Translator": ("🤟", page_translator), "How It Works": ("🧭", page_how),
         "Results": ("📊", page_results), "Dictionary": ("📚", page_dictionary),
         "About": ("ℹ️", page_about)}

inject_css()
st.session_state.setdefault("page", "Translator")
if not st.session_state.get("_qp_done"):            # allow links like ?page=Results
    qp = st.query_params.get("page")
    if qp in PAGES:
        st.session_state.page = qp
    st.session_state._qp_done = True


def _go(name):
    st.session_state.page = name
    st.session_state.running = False      # leaving a page always releases the camera


with st.sidebar:
    st.markdown("<div style='text-align:center;padding:16px 0'><div style='font-size:2.6rem'>🤟</div>"
                "<div style='font-size:1.35rem;font-weight:800;color:#00ff88;margin-top:6px'>SignSense</div>"
                "<div style='font-size:0.8rem;color:#8b949e'>Indian Sign Language to Text &amp; Speech</div>"
                "</div>", unsafe_allow_html=True)
    st.markdown("---")
    for name, (icon, _) in PAGES.items():
        st.button(f"{icon}  {name}", on_click=_go, args=(name,), width="stretch",
                  type="primary" if st.session_state.page == name else "secondary")
    st.markdown("---")
    m1 = data.metrics(1)
    sp = data.split_summary()["splits"]
    st.markdown(f"""
    <div class='card'><div class='label'>Model info</div>
    <div style='margin-top:8px;color:#cdd9e5;line-height:1.7'>
      {len(m1['confusion_matrix']['labels'])} ISL words (INCLUDE-50)<br>
      {pct(m1['top1_accuracy'])} test top-1 ({m1['n_test']} clips)<br>
      2-layer bidirectional LSTM<br>
      {sp['train']['clips_kept']} training clips
    </div></div>""", unsafe_allow_html=True)

PAGES[st.session_state.page][1].render()
