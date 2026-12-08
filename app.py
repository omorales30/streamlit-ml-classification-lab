"""Interactive learning lab with synthetic or user-provided numeric CSV data."""

import hashlib

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.csv_input import read_csv
from src.lab import run, synthetic
from src.locales import EXTRA, LABELS

st.set_page_config(
    page_title="Interactive ML Classification Lab", page_icon="🧪", layout="wide"
)
lang = st.sidebar.selectbox("Language / Idioma", ["English", "Español", "Português"])
text = LABELS[lang]
x = EXTRA[lang]
st.title(text[0])
st.caption("Omar Morales — Paraguay · Prototype 0.1.0")
st.info(x["notice"])
source = st.sidebar.radio(x["data"], [text[1], text[2]])
seed = st.sidebar.number_input(text[6], 0, 1000000, 42)
folds = st.sidebar.selectbox(text[5], [3, 2, 4, 5])
trees = st.sidebar.slider(x["trees"], 10, 300, 100, 10)
c = st.sidebar.slider("C", 0.01, 10.0, 1.0)
data = synthetic(seed)
if source == text[2]:
    data = None
    uploaded = st.sidebar.file_uploader(x["csv"], type="csv", max_upload_size=2)
    if uploaded:
        try:
            data = read_csv(uploaded.getvalue())
        except ValueError:
            st.error(x["invalid"])
fingerprint = None
if data is not None and len(data.columns):
    target = st.sidebar.selectbox(
        text[4], list(data.columns), index=len(data.columns) - 1
    )
    fingerprint = hashlib.sha256(
        (
            data.to_csv(index=False)
            + str(target)
            + str(seed)
            + str(folds)
            + str(trees)
            + str(c)
        ).encode("utf-8")
    ).hexdigest()
    if st.session_state.get("fingerprint") != fingerprint:
        st.session_state.pop("result", None)
        st.session_state["fingerprint"] = fingerprint
    a, b = st.columns(2)
    a.metric(x["rows"], len(data))
    b.metric(x["features"], len(data.columns) - 1)
    if st.sidebar.button(text[3], type="primary"):
        try:
            with st.spinner(text[3]):
                result = run(data, target, int(seed), folds, trees, c)
            st.session_state["result"] = result
        except ValueError:
            st.error(x["error"])
        except Exception:  # noqa: BLE001 - do not display potentially sensitive dataset errors
            st.error(x["error"])
if fingerprint is None:
    st.session_state.pop("result", None)
result = st.session_state.get("result")
if result:
    st.header(text[7])
    st.dataframe(result.table, width="stretch")
    st.caption(
        x["cv"].format(
            model=result.selected_model,
            zero=result.class_mapping[0],
            one=result.class_mapping[1],
        )
    )
    st.plotly_chart(
        px.imshow(
            result.matrix,
            text_auto=True,
            labels={"x": x["predicted"], "y": x["actual"]},
        ),
        width="stretch",
    )
    roc = go.Figure()
    pr = go.Figure()
    for name, curve in result.curves.items():
        roc.add_scatter(x=curve["fpr"], y=curve["tpr"], mode="lines", name=name)
        pr.add_scatter(x=curve["recall"], y=curve["precision"], mode="lines", name=name)
    roc.update_layout(title="ROC", xaxis_title=x["fpr"], yaxis_title=x["tpr"])
    pr.update_layout(
        title="Precision–Recall", xaxis_title=x["recall"], yaxis_title=x["precision"]
    )
    st.plotly_chart(roc, width="stretch")
    st.plotly_chart(pr, width="stretch")
    if result.importance is not None:
        st.subheader(text[9])
        st.plotly_chart(px.bar(x=result.features, y=result.importance), width="stretch")
    st.download_button(
        text[10],
        result.table.to_json(orient="records", indent=2),
        "metrics.json",
        "application/json",
    )
with st.expander(text[11]):
    st.write(x["learn"])
