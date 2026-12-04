import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, roc_curve

from coupon_utils import final_model, footer, metrics, profit

st.set_page_config(page_title="Evaluation", layout="wide")
st.title("Evaluation")
st.write("All scores here are on the test set: answers from people the model never saw while training "
         "(unless you picked the random split on the Preparation page).")

runs = {"final model (XGBoost, notebook settings)": final_model()}
runs.update(st.session_state.get("runs", {}))
if len(runs) == 1:
    st.info("Only the final model so far. Train more models on the 'Train and predict' page to compare them here.")

chosen = st.multiselect("models to compare", list(runs), default=list(runs))
if not chosen:
    st.stop()
# short names for the charts
short = {label: ("final XGBoost" if i == 0 else f"{i}. " + label.split(" | ")[0]) for i, label in enumerate(runs)}
cutoff = st.slider("cut-off: predict 'accepts' if probability is above", 0.05, 0.95, 0.5, 0.01)

rows = []
for label in chosen:
    r = runs[label]
    m = metrics(r["y_test"], r["p_test"], cutoff)
    m["split"] = r["choices"]["split"]
    m["new features"] = "on" if r["choices"]["engineered"] else "off"
    rows.append({"model": label, **m})
table = pd.DataFrame(rows).set_index("model")
st.dataframe(table.style.format({c: "{:.3f}" for c in ["ROC-AUC", "accuracy", "precision", "recall", "F1"]}),
             width="stretch")
if (table["split"] == "random rows").any():
    st.warning("Models trained with the random split are tested partly on people they already saw, "
               "so compare them with care.")

left, right = st.columns(2)

with left:
    st.subheader("ROC curves")
    fig = go.Figure()
    for label in chosen:
        r = runs[label]
        fpr, tpr, _ = roc_curve(r["y_test"], r["p_test"])
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{short[label]} ({table.loc[label, 'ROC-AUC']:.3f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="send to everyone (0.5)",
                             line={"dash": "dash", "color": "grey"}))
    fig.update_layout(xaxis_title="false positive rate", yaxis_title="true positive rate",
                      legend={"x": 0.45, "y": 0.05}, height=450)
    st.plotly_chart(fig, width="stretch")

with right:
    st.subheader("Confusion matrix")
    one = st.selectbox("model", chosen)
    r = runs[one]
    cm = confusion_matrix(r["y_test"], (r["p_test"] >= cutoff).astype(int))
    fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues", x=["predicted no", "predicted yes"],
                    y=["refused", "accepted"], aspect="auto")
    fig.update_layout(coloraxis_showscale=False, height=400)
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Cut-off {cutoff:.2f}. Bottom left = people who would have used the coupon but don't get one. "
               "Top right = coupons sent to people who won't use them.")

st.subheader("Profit by cut-off")
a, b = st.columns(2)
value = a.number_input("$ earned per used coupon", 0.1, 20.0, 2.0, 0.5)
cost = b.number_input("$ lost per wasted coupon", 0.1, 20.0, 1.0, 0.5)
cutoffs = np.round(np.arange(0.05, 0.96, 0.01), 2)
curves = []
for label in chosen:
    r = runs[label]
    for t in cutoffs:
        curves.append({"cut-off": t, "model": short[label],
                       "profit per 1000 answers": profit(r["y_test"], r["p_test"] > t, value, cost) / len(r["y_test"]) * 1000})
curves = pd.DataFrame(curves)
fig = px.line(curves, x="cut-off", y="profit per 1000 answers", color="model")
r0 = runs[chosen[0]]
send_all = profit(r0["y_test"], np.ones(len(r0["y_test"]), dtype=bool), value, cost) / len(r0["y_test"]) * 1000
fig.add_hline(y=send_all, line_dash="dash", line_color="grey", annotation_text="send to everyone")
fig.add_vline(x=cost / (value + cost), line_color="red", annotation_text="cost / (value + cost)")
st.plotly_chart(fig, width="stretch")
st.caption("The red line is the cut-off from the formula. If the curve peaks close to it, the model's probabilities "
           "are realistic enough to use the formula.")

footer()
