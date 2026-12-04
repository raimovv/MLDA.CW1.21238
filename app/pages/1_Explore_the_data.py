import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.stats import chi2_contingency

from coupon_utils import AGE_MAP, EDU_MAP, FREQ_MAP, INCOME_MAP, footer, load_raw

st.set_page_config(page_title="Explore the data", layout="wide")
st.title("Explore the data")

raw = load_raw()

# order for the columns that have one, so the charts read left to right
ORDERS = {
    "age": list(AGE_MAP), "income": list(INCOME_MAP), "education": list(EDU_MAP),
    "time": ["7AM", "10AM", "2PM", "6PM", "10PM"], "expiration": ["2h", "1d"],
    "Bar": list(FREQ_MAP), "CoffeeHouse": list(FREQ_MAP), "CarryAway": list(FREQ_MAP),
    "RestaurantLessThan20": list(FREQ_MAP), "Restaurant20To50": list(FREQ_MAP),
}
COLUMNS = [c for c in raw.columns if c not in ["Y", "car"]]

st.sidebar.header("Filter the answers")
coupons = st.sidebar.multiselect("coupon type", sorted(raw["coupon"].unique()), default=sorted(raw["coupon"].unique()))
dests = st.sidebar.multiselect("destination", sorted(raw["destination"].unique()), default=sorted(raw["destination"].unique()))
df = raw[raw["coupon"].isin(coupons) & raw["destination"].isin(dests)]

if df.empty:
    st.warning("No answers left with these filters.")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("answers selected", f"{len(df):,}")
c2.metric("accepted", f"{df['Y'].mean():.1%}")
c3.metric("coupon types", len(coupons))

tab1, tab2, tab3, tab4 = st.tabs(["Acceptance by column", "Two columns together", "How columns are related",
                                  "Summary and missing values"])

with tab1:
    col = st.selectbox("column", COLUMNS, index=COLUMNS.index("coupon"))
    g = df.groupby(col, dropna=False)["Y"].agg(["mean", "count"]).reset_index()
    g[col] = g[col].astype(str)
    if col in ORDERS:
        order = [o for o in ORDERS[col] if o in set(g[col])] + [v for v in g[col] if v not in ORDERS[col]]
    else:
        order = list(g.sort_values("mean")[col])
    fig = px.bar(g, x=col, y="mean", text="count", category_orders={col: order},
                 labels={"mean": "share accepted", "count": "answers"})
    fig.add_hline(y=df["Y"].mean(), line_dash="dash", annotation_text="average")
    fig.update_traces(texttemplate="n=%{text}", textposition="outside")
    fig.update_yaxes(range=[0, 1])
    st.plotly_chart(fig, width="stretch")
    st.caption("Bar height = share of answers that accepted the coupon. n = number of answers in that group.")

with tab2:
    a, b = st.columns(2)
    col_x = a.selectbox("first column", COLUMNS, index=COLUMNS.index("coupon"))
    col_y = b.selectbox("second column", COLUMNS, index=COLUMNS.index("time"))
    if col_x == col_y:
        st.info("Pick two different columns.")
    else:
        pivot = df.pivot_table(index=col_y, columns=col_x, values="Y", aggfunc="mean")
        if col_x in ORDERS:
            pivot = pivot[[o for o in ORDERS[col_x] if o in pivot.columns]]
        if col_y in ORDERS:
            pivot = pivot.loc[[o for o in ORDERS[col_y] if o in pivot.index]]
        fig = px.imshow(pivot, text_auto=".2f", color_continuous_scale="RdYlGn", zmin=0, zmax=1, aspect="auto",
                        labels={"color": "share accepted"})
        st.plotly_chart(fig, width="stretch")
        st.caption("Each cell = share of answers that accepted, for that combination.")


@st.cache_data
def cramers_v_table(frame):
    cols = [c for c in frame.columns if c != "car" and frame[c].nunique() > 1]   # GEQ5min is always 1
    out = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            t = pd.crosstab(frame[a], frame[b])
            chi2 = chi2_contingency(t)[0]
            v = np.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1)))
            out.loc[a, b] = out.loc[b, a] = v
    return out


with tab3:
    st.write("Almost every column is a category, so instead of Pearson correlation this uses Cramér's V "
             "(0 = no relation, 1 = one column fully decides the other). Y is the target.")
    v = cramers_v_table(raw)
    fig = px.imshow(v.round(2), color_continuous_scale="Blues", zmin=0, zmax=1, aspect="auto")
    fig.update_layout(height=700)
    st.plotly_chart(fig, width="stretch")
    st.write("Strongest relations with Y:")
    st.dataframe(v["Y"].drop("Y").sort_values(ascending=False).head(8).round(3).to_frame("Cramér's V with Y"))

with tab4:
    a, b = st.columns(2)
    a.write("Number columns")
    a.dataframe(df.select_dtypes("number").describe().T.round(2), width="stretch")
    b.write("Missing values")
    miss = raw.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False).to_frame("missing")
    miss["%"] = (miss["missing"] / len(raw) * 100).round(2)
    b.dataframe(miss, width="stretch")
    st.caption("car is missing in 99% of the answers, so it is dropped. The 5 habit columns are missing in about 1% "
               "and get filled (see Preparation).")

footer()
