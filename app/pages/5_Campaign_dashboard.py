import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from coupon_utils import final_model, footer, profit

st.set_page_config(page_title="Campaign dashboard", layout="wide")
st.title("Campaign dashboard")

run = final_model()
test = run["test"].copy()
test["p"] = run["p_test"]

st.sidebar.header("Campaign settings")
value = st.sidebar.slider("$ earned when a coupon is used", 0.5, 10.0, 2.0, 0.5)
cost = st.sidebar.slider("$ lost when a coupon is wasted", 0.1, 5.0, 1.0, 0.1)
drivers = st.sidebar.number_input("drivers in the campaign", 1000, 1_000_000, 10_000, 1000)
coupon_types = sorted(test["coupon"].unique())
picked = st.sidebar.multiselect("coupon types", coupon_types, default=coupon_types)
manual = st.sidebar.checkbox("set the cut-off by hand")
formula_cutoff = cost / (value + cost)
cutoff = st.sidebar.slider("cut-off", 0.05, 0.95, round(formula_cutoff, 2), 0.01) if manual else formula_cutoff

st.write(f"Simulation on the test set: {test['person_id'].nunique()} people the model never saw, "
         f"{len(test):,} coupon scenarios. A coupon is sent if the chance of using it is above "
         f"**{cutoff:.0%}**" + ("" if manual else " (= cost / (value + cost))") + ".")

df = test[test["coupon"].isin(picked)]
if df.empty:
    st.warning("Pick at least one coupon type.")
    st.stop()

y = df["Y"].values
send = (df["p"] > cutoff).values
everyone = np.ones(len(df), dtype=bool)
scale = drivers / len(df)
p_model = profit(y, send, value, cost) * scale
p_all = profit(y, everyone, value, cost) * scale

k1, k2, k3, k4 = st.columns(4)
k1.metric("coupons sent", f"{send.mean():.0%}", f"{send.mean() - 1:.0%} vs everyone", delta_color="inverse")
k2.metric("used, of those sent", f"{y[send].mean():.0%}" if send.any() else "-",
          f"{y[send].mean() - y.mean():+.0%}" if send.any() else None)
k3.metric("profit with model", f"${p_model:,.0f}")
k4.metric("vs sending to everyone", f"{'+' if p_model >= p_all else '-'}${abs(p_model - p_all):,.0f}", f"{(p_model - p_all) / abs(p_all):+.1%}" if p_all else None)
st.caption(f"Profit scaled to {drivers:,} drivers. Sending to everyone would make ${p_all:,.0f}.")

left, right = st.columns(2)

with left:
    st.subheader("Profit for every cut-off")
    cutoffs = np.round(np.arange(0.05, 0.96, 0.01), 2)
    curve = [profit(y, df["p"].values > t, value, cost) * scale for t in cutoffs]
    fig = go.Figure(go.Scatter(x=cutoffs, y=curve, mode="lines", name="model"))
    fig.add_hline(y=p_all, line_dash="dash", line_color="grey", annotation_text="send to everyone")
    fig.add_vline(x=cutoff, line_color="red", annotation_text="current cut-off")
    fig.update_layout(xaxis_title="send if chance is above", yaxis_title="profit ($)", height=380,
                      margin={"t": 20})
    st.plotly_chart(fig, width="stretch")

with right:
    st.subheader("Extra profit by coupon type")
    rows = []
    for c, d in df.assign(send=send).groupby("coupon"):
        rows.append({"coupon": c, "answers": len(d), "share sent": d["send"].mean(),
                     "used if sent": d.loc[d["send"], "Y"].mean() if d["send"].any() else np.nan,
                     "extra profit": (profit(d["Y"], d["send"], value, cost)
                                      - profit(d["Y"], np.ones(len(d), dtype=bool), value, cost)) * scale})
    by_coupon = pd.DataFrame(rows).sort_values("extra profit")
    fig = px.bar(by_coupon, x="extra profit", y="coupon", orientation="h", text="share sent",
                 labels={"extra profit": "extra profit vs sending to everyone ($)", "coupon": ""})
    fig.update_traces(texttemplate="%{text:.0%} sent", textposition="outside", cliponaxis=False)
    lo, hi = min(by_coupon["extra profit"].min(), 0), max(by_coupon["extra profit"].max(), 0)
    fig.update_xaxes(range=[lo * 1.3, hi * 1.3 + 1])
    fig.update_layout(height=380, margin={"t": 20, "r": 70})
    st.plotly_chart(fig, width="stretch")

left, right = st.columns(2)

with left:
    st.subheader("What if a wasted coupon costs more or less?")
    rows = []
    for c in np.round(np.arange(0.1, 5.01, 0.1), 1):
        t = c / (value + c)
        rows.append({"cost of a wasted coupon": c, "model": profit(y, df["p"].values > t, value, c) * scale,
                     "send to everyone": profit(y, everyone, value, c) * scale})
    sens = pd.DataFrame(rows).melt("cost of a wasted coupon", var_name="strategy", value_name="profit ($)")
    fig = px.line(sens, x="cost of a wasted coupon", y="profit ($)", color="strategy",
                  color_discrete_map={"model": "#1f77b4", "send to everyone": "grey"})
    fig.add_vline(x=cost, line_color="red", annotation_text="current")
    fig.add_hline(y=0, line_color="black", line_width=1)
    fig.update_layout(height=380, margin={"t": 20}, legend={"title": "", "orientation": "h", "y": 1.12})
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Value of a used coupon kept at ${value}. The cut-off changes with the cost each time.")

with right:
    st.subheader("Who gets a coupon?")
    seg = st.selectbox("split by", ["destination", "time", "passenger", "weather", "expiration", "age", "coupon"])
    g = df.assign(send=send).groupby(seg).agg(share_sent=("send", "mean"), used=("Y", "mean")).reset_index()
    g[seg] = g[seg].astype(str)
    g = g.melt(seg, var_name="what", value_name="share")
    g["what"] = g["what"].map({"share_sent": "share of coupons sent", "used": "share that would use it"})
    fig = px.bar(g, x=seg, y="share", color="what", barmode="group",
                 color_discrete_map={"share of coupons sent": "#1f77b4", "share that would use it": "#aec7e8"})
    fig.update_yaxes(range=[0, 1])
    fig.update_layout(height=340, margin={"t": 20}, legend={"title": "", "orientation": "h", "y": 1.12})
    st.plotly_chart(fig, width="stretch")

with st.expander("Numbers by coupon type"):
    st.dataframe(by_coupon.sort_values("extra profit", ascending=False).style.format(
        {"share sent": "{:.0%}", "used if sent": "{:.0%}", "extra profit": "${:,.0f}"}), hide_index=True,
        width="stretch")

out = df[["coupon", "destination", "time", "passenger", "weather", "expiration", "Y", "p"]].copy()
out["send"] = send
out = out.rename(columns={"Y": "actually accepted", "p": "predicted chance"})
st.download_button("Download the send list (CSV)", out.to_csv(index=False), "coupon_send_list.csv", "text/csv")

st.caption("The $ values are assumptions, not from the data. The answers come from a 2017 survey, "
           "so real behaviour may be different.")
footer()
