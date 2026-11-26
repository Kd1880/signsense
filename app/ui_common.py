"""Shared styling. Layout/CSS adapted from the teammate's SignSpeakAI app
(https://github.com/Devagg546/Sign-speak, app.py): dark cards, accent borders, hero title."""
import html

import streamlit as st

GREEN, BLUE, AMBER, RED, MUTED, TEXT = "#00ff88", "#00aaff", "#ffaa00", "#ff6b6b", "#8b949e", "#cdd9e5"
# status steps for word quality (dark-mode status palette), always shown with a text label
STATUS = {"strong": "#0aac23", "ok": "#fbb315", "weak": "#dc3c3d", "untested": "#8b949e"}

CSS = """
<style>
  [data-testid="stSidebar"] { background: #0d1117; border-right: 1px solid #21262d; }
  .hero-title { font-size: 2.6rem; font-weight: 900;
      background: linear-gradient(135deg, #00ff88, #00aaff);
      -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
  .hero-sub { font-size: 1.05rem; color: #8b949e; margin-bottom: 1rem; }
  .card { background: #161b22; border: 1px solid #21262d; border-radius: 16px;
      padding: 18px 22px; margin: 10px 0; color: #cdd9e5; }
  .card h3, .card h4 { margin-top: 0; }
  .card-green { border-color: #00ff88; } .card-blue { border-color: #00aaff; }
  .card-yellow { border-color: #ffaa00; } .card-red { border-color: #ff6b6b; }
  .label { color: #8b949e; font-size: 0.78rem; letter-spacing: .06em; text-transform: uppercase; }
  .detected-word { font-size: 3rem; font-weight: 800; color: #00ff88; text-align: center; }
  .idle-word { font-size: 2.2rem; font-weight: 700; color: #3a3f47; text-align: center; }
  .stat-number { font-size: 1.9rem; font-weight: 800; color: #00ff88; text-align: center; }
  .stat-label { font-size: 0.82rem; color: #8b949e; text-align: center; }
  .word-pill { display: inline-block; background: #21262d; border: 1px solid #ffaa00;
      border-radius: 20px; padding: 4px 12px; margin: 3px; color: #ffaa00; font-weight: 600; }
  .bar-row { display: flex; align-items: center; gap: 10px; margin: 6px 0; color: #cdd9e5; }
  .bar-name { width: 110px; font-weight: 600; }
  .bar-track { flex: 1; height: 12px; background: #21262d; border-radius: 6px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 6px; }
  .bar-val { width: 48px; text-align: right; color: #8b949e; font-variant-numeric: tabular-nums; }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }
  .word-card { background: #161b22; border: 1px solid #21262d; border-radius: 12px;
      padding: 10px 12px; margin: 6px 0; }
  .word-card .w { font-weight: 700; color: #cdd9e5; font-size: 1.05rem; }
  .word-card .m { color: #8b949e; font-size: 0.8rem; }
  .instruction-step { background: #161b22; border-left: 4px solid #00ff88;
      border-radius: 0 12px 12px 0; padding: 12px 18px; margin: 10px 0; color: #cdd9e5; }
  .step-title { font-size: 1.1rem; font-weight: 800; color: #00ff88; }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def card(body_html, title=None, accent=None, title_color=GREEN):
    cls = f"card card-{accent}" if accent else "card"
    head = f"<h4 style='color:{title_color}'>{title}</h4>" if title else ""
    st.markdown(f"<div class='{cls}'>{head}{body_html}</div>", unsafe_allow_html=True)


def stat(value, label):
    st.markdown(f"<div class='card'><div class='stat-number'>{value}</div>"
                f"<div class='stat-label'>{html.escape(label)}</div></div>", unsafe_allow_html=True)


def bars(items, color=GREEN):
    """items: [(name, prob)] -> HTML probability bars."""
    rows = "".join(
        f"<div class='bar-row'><div class='bar-name'>{html.escape(n)}</div>"
        f"<div class='bar-track'><div class='bar-fill' style='width:{p * 100:.0f}%;background:{color}'></div></div>"
        f"<div class='bar-val'>{p * 100:.0f}%</div></div>" for n, p in items)
    return rows or f"<div style='color:{MUTED}'>No prediction yet</div>"


def pct(x, digits=1):
    return f"{x * 100:.{digits}f}%"
