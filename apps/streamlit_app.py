"""Browser GUI:  streamlit run apps/streamlit_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from hybrid_wsd import HybridWSD
from hybrid_wsd.integrations import expand_query, mt_sense_hints, route_intent

st.set_page_config(page_title="Hybrid WSD", page_icon="🔤", layout="wide")


@st.cache_resource(show_spinner="Loading models (first run downloads mBERT, ~714 MB)…")
def load(use_tr: bool, model_name: str):
    return HybridWSD.build("hi", use_transformer=use_tr, model_name=model_name or None)


with st.sidebar:
    st.header("Settings")
    use_tr = st.checkbox("Load transformer", value=True)
    model_name = st.selectbox("Transformer", ["bert-base-multilingual-cased", "google/muril-base-cased"],
                              disabled=not use_tr)
    system = load(use_tr, model_name)
    models = ["hybrid", "statistical", "transformer"] if system.tr else ["statistical"]
    model = st.radio("Model", models, horizontal=True)
    w_stat = st.slider("w_stat (w_tr = 1 − w_stat)", 0.0, 1.0, 0.4, 0.05, disabled=model != "hybrid")
    st.caption(f"Calibrated temperatures: " + ", ".join(f"{k}={v:.4f}" for k, v in system.temperature.items()))

st.title("Hybrid Word Sense Disambiguation — Hindi")
st.caption("TF-IDF character n-gram Lesk + multilingual BERT, weight-blended")

words = list(system.inv)
c1, c2 = st.columns([1, 3])
with c1:
    word = st.selectbox("Ambiguous word", ["(auto-detect)"] + words,
                        format_func=lambda w: w if w not in system.inv else
                        f"{w} — " + " / ".join(s.english.split('/')[0].strip() for s in system.inv[w].senses.values()))
with c2:
    sentence = st.text_area("Sentence", "काल ने उसका अंत कर दिया।", height=80)

try:
    p = system.disambiguate(sentence, None if word == "(auto-detect)" else word, model, w_stat=w_stat)
except Exception as e:
    st.error(str(e))
    st.stop()

s, e = p.span
st.markdown(f"#### {p.sentence[:s]}**:orange[{p.sentence[s:e]}]**{p.sentence[e:]}")
m1, m2, m3 = st.columns(3)
m1.metric("Predicted sense", p.sense, p.english, delta_color="off")
m2.metric("Confidence", f"{p.confidence:.2f}")
m3.metric("Latency", f"{sum(v for k, v in p.latency_ms.items() if k != 'hybrid'):.1f} ms")
st.caption("Gloss: " + system.inv[p.word].senses[p.sense].gloss)

series = dict(p.normalised)
if model == "hybrid" and len(series) == 2:
    series["hybrid"] = p.combined
chart_df = pd.DataFrame(series).rename(index=lambda l: f"{l} ({system.inv[p.word].senses[l].english})")
try:
    st.bar_chart(chart_df, horizontal=True, stack=False)
except TypeError:  # older streamlit
    st.bar_chart(chart_df)
with st.expander("Raw scores"):
    st.dataframe(pd.DataFrame(p.raw).style.format("{:.4f}"))

st.subheader("Integration demos")
t1, t2, t3 = st.tabs(["Machine translation", "Chatbot intent", "Search"])
with t1:
    st.json(mt_sense_hints(system, sentence, model))
with t2:
    st.json(route_intent(system, sentence, model=model))
with t3:
    st.json(expand_query(system, sentence, model))
