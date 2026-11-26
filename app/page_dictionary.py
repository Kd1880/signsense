"""Page 4: searchable dictionary of the 50 words with per-word test F1 from step 1."""
import html

import streamlit as st

import data
from ui_common import STATUS


def _status(f1):
    if f1 is None:
        return "untested", "no test clip"
    if f1 >= 0.9:
        return "strong", "works well"
    if f1 >= 0.75:
        return "ok", "mostly works"
    return "weak", "often confused"


def render():
    m1 = data.metrics(1)
    labels = m1["confusion_matrix"]["labels"]
    per = m1["per_class_f1"]
    pairs = m1["top5_confused_pairs"]
    st.markdown("<div class='hero-title'>Word Dictionary</div>"
                f"<div class='hero-sub'>All {len(labels)} INCLUDE-50 words the model knows, with each "
                "word's F1 score on the test set (step 1). Small samples: each word has only "
                "1-9 test clips.</div>", unsafe_allow_html=True)

    legend = " ".join(f"<span style='margin-right:16px'><span class='dot' style='background:{STATUS[k]}'></span>"
                      f"{t}</span>" for k, t in [("strong", "works well (F1 ≥ 0.90)"),
                                                 ("ok", "mostly works (0.75-0.90)"),
                                                 ("weak", "often confused (< 0.75)"),
                                                 ("untested", "no test clip")])
    st.markdown(f"<div class='card'>{legend}</div>", unsafe_allow_html=True)
    c1, c2 = st.columns([3, 1])
    q = c1.text_input("Search", placeholder="Type a word...")
    only_weak = c2.toggle("Show weak words only")

    confused = {}
    for p in pairs:
        a, b = p["pair"]
        confused.setdefault(a, set()).add(b)
        confused.setdefault(b, set()).add(a)

    words = [w for w in labels if q.lower() in w.lower()]
    if only_weak:
        words = [w for w in words if _status(per.get(w, {}).get("f1"))[0] == "weak"]
    st.caption(f"Showing {len(words)} of {len(labels)} words")
    cols = st.columns(5)
    for i, w in enumerate(words):
        info = per.get(w)
        f1 = info["f1"] if info else None
        key, txt = _status(f1)
        extra = ""
        if w in confused:
            extra = "<div class='m'>confused with: " + ", ".join(sorted(confused[w])) + "</div>"
        f1_txt = f"F1 {f1:.2f} · {info['test_support']} test clips" if info else "not in the test set"
        cols[i % 5].markdown(
            f"<div class='word-card' style='border-left:4px solid {STATUS[key]}'>"
            f"<div class='w'>{html.escape(w)}</div>"
            f"<div class='m'><span class='dot' style='background:{STATUS[key]}'></span>{txt}</div>"
            f"<div class='m'>{f1_txt}</div>{extra}</div>", unsafe_allow_html=True)
