import pandas as pd
import plotly.express as px
import streamlit as st

from coupon_utils import (DEFAULT_CHOICES, footer, get_choices, load_prepared, load_raw,
                          make_model, split_data)

st.set_page_config(page_title="Preparation", layout="wide")
st.title("Preparation")

raw = load_raw()
data = load_prepared()
choices = get_choices()

st.subheader("1. Cleaning")
n_dup = raw.duplicated().sum()
steps = pd.DataFrame([
    ["fix the column name passanger -> passenger", "typo in the original file", "-"],
    ["remove exact duplicate rows", "same person, same scenario, same answer", f"{len(raw):,} -> {len(raw) - n_dup:,} rows"],
    ["drop car", "99% missing", "-1 column"],
    ["drop toCoupon_GEQ5min", "always 1, tells the model nothing", "-1 column"],
    ["drop direction_opp", "always the opposite of direction_same", "-1 column"],
    ["ordinal codes for age, income, education, habits, expiration", "these have a natural order", "same columns, now numbers"],
], columns=["step", "why", "effect"])
st.dataframe(steps, hide_index=True, width="stretch")
st.caption("Outliers: there are no real continuous columns (temperature only has 30, 55 and 80), so IQR / z-score "
           "outlier removal doesn't apply. I checked for impossible combinations instead (e.g. snow at 80F) and found none.")

st.subheader("2. New features")
feat = st.radio("feature", ["venue_freq", "distance_band", "occupation_group"], horizontal=True)
explain = {
    "venue_freq": "How often the person goes to the kind of place on the coupon (0 = never ... 4 = more than 8 times a month). "
                  "Taken from the habit column that matches the coupon type.",
    "distance_band": "The two distance flags as one ordered column: 0 = under 15 min, 1 = 15-25 min, 2 = over 25 min.",
    "occupation_group": "25 jobs grouped into 8 types of work, because some jobs have very few answers.",
}
st.write(explain[feat])
g = data.groupby(feat)["Y"].agg(["mean", "count"]).reset_index()
g[feat] = g[feat].astype(str)
fig = px.bar(g, x=feat, y="mean", text="count", labels={"mean": "share accepted"})
fig.update_traces(texttemplate="n=%{text}", textposition="outside")
fig.update_yaxes(range=[0, 1])
st.plotly_chart(fig, width="stretch")

st.subheader("3. Why the split is by person")
st.write(f"Each of the {data['person_id'].nunique()} people answered about 20 scenarios. If rows are split at random, "
         "the same person is in train and in test, so the test score is partly memory.")
rows = []
for how in ["by person", "random rows"]:
    tr, te = split_data(data, how)
    seen = te["person_id"].isin(tr["person_id"]).mean()
    rows.append({"split": how, "train rows": len(tr), "test rows": len(te),
                 "test rows from people also in train": f"{seen:.1%}"})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

st.subheader("4. Your choices")
st.write("These are used when you train a model on the next page. The defaults are what the notebook uses.")

split_opts = ["by person", "random rows"]
scaler_opts = ["standard", "min-max", "none"]
impute_opts = ["most frequent", "median"]

a, b = st.columns(2)
new_split = a.radio("train/test split", split_opts, index=split_opts.index(choices["split"]))
new_eng = a.checkbox("use the new features (venue_freq, distance_band, occupation_group)", value=choices["engineered"])
new_scaler = b.radio("scaling of number columns", scaler_opts, index=scaler_opts.index(choices["scaler"]),
                     help="Matters for logistic regression. Trees don't care, naive Bayes doesn't use it.")
new_impute = b.radio("fill missing habit values with", impute_opts, index=impute_opts.index(choices["impute"]))

choices.update({"split": new_split, "engineered": new_eng, "scaler": new_scaler, "impute": new_impute})
if choices != DEFAULT_CHOICES:
    st.info("You changed the defaults. Models trained on the next page will use these settings.")
    if st.button("back to defaults"):
        st.session_state["choices"] = dict(DEFAULT_CHOICES)
        st.rerun()

train, test = split_data(data, choices["split"])
pipe, cols = make_model("Logistic regression", {"C": 0.1}, choices, data)
prep = pipe.named_steps["prep"]
X_train = prep.fit_transform(train[cols])
c1, c2, c3 = st.columns(3)
c1.metric("train rows", f"{len(train):,}")
c2.metric("test rows", f"{len(test):,}")
c3.metric("columns after one-hot", X_train.shape[1])
with st.expander("First rows after preprocessing (fitted on train only)"):
    X_show = X_train.toarray() if hasattr(X_train, "toarray") else X_train
    names = [n.replace("num__", "").replace("cat__", "") for n in prep.get_feature_names_out()]
    st.dataframe(pd.DataFrame(X_show[:10], columns=names).round(3), width="stretch")

footer()
