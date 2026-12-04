import time

import pandas as pd
import streamlit as st

from coupon_utils import (BEST_PARAMS, OCCUPATION_GROUPS, final_model, footer, get_choices,
                          load_raw, metrics, prepare, train_and_test)

st.set_page_config(page_title="Train and predict", layout="wide")
st.title("Train and predict")

raw = load_raw()
choices = get_choices()
if "runs" not in st.session_state:
    st.session_state["runs"] = {}

st.subheader("Train a model")
st.write("Settings from the Preparation page: "
         f"split **{choices['split']}**, new features **{'on' if choices['engineered'] else 'off'}**, "
         f"scaling **{choices['scaler']}**, missing values **{choices['impute']}**.")
if choices["split"] == "random rows":
    st.warning("Random split: the same people are in train and test, so the test score will look better than it should.")

name = st.selectbox("model", list(BEST_PARAMS), index=3)
best = BEST_PARAMS[name]
st.caption("Sliders start at the values picked by the grid search in the notebook.")

if name == "Logistic regression":
    params = {"C": st.select_slider("C (smaller = stronger regularisation)", [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
                                    value=best["C"])}
elif name == "Naive Bayes":
    params = {"alpha": st.slider("alpha (smoothing)", 0.1, 10.0, best["alpha"], 0.1)}
elif name == "Random forest":
    a, b, c = st.columns(3)
    depth = b.selectbox("max_depth", ["None", 5, 10, 20], index=0)
    params = {"n_estimators": a.slider("n_estimators", 50, 500, best["n_estimators"], 50),
              "max_depth": None if depth == "None" else depth,
              "min_samples_leaf": c.slider("min_samples_leaf", 1, 20, best["min_samples_leaf"])}
else:
    a, b, c = st.columns(3)
    params = {"n_estimators": a.slider("n_estimators", 50, 600, best["n_estimators"], 50),
              "max_depth": b.slider("max_depth", 2, 8, best["max_depth"]),
              "learning_rate": c.select_slider("learning_rate", [0.01, 0.05, 0.1, 0.2, 0.3], value=best["learning_rate"])}

if st.button("Train", type="primary"):
    start = time.time()
    with st.spinner("training..."):
        run = train_and_test(name, params, choices)
    run["seconds"] = time.time() - start
    label = f"{name} | {choices['split']} | features {'on' if choices['engineered'] else 'off'} | {params}"
    st.session_state["runs"][label] = run
    st.session_state["last_run"] = label

if "last_run" in st.session_state:
    label = st.session_state["last_run"]
    run = st.session_state["runs"][label]
    st.success(f"Trained in {run['seconds']:.1f} s: {label}")
    m = metrics(run["y_test"], run["p_test"])
    cols = st.columns(5)
    for col, (k, v) in zip(cols, m.items()):
        col.metric(k + " (test)", f"{v:.3f}")
    st.caption("Cut-off 0.5. The Evaluation page compares all models you trained, the dashboard uses a cut-off based on money.")

st.divider()
st.subheader("Score one trip")
st.write("Describe a driver and a trip, and the model gives the chance that they would use the coupon.")

models = {"final model (XGBoost, notebook settings)": final_model()}
models.update(st.session_state["runs"])
which = st.selectbox("model to use", list(models))


def pick(col, label, container, default=None):
    options = sorted(raw[col].dropna().unique().tolist(), key=str)
    index = options.index(default) if default in options else 0
    return container.selectbox(label, options, index=index)


with st.form("one_trip"):
    st.markdown("**The trip and the coupon**")
    a, b, c, d = st.columns(4)
    trip = {
        "coupon": pick("coupon", "coupon", a, "Coffee House"),
        "expiration": pick("expiration", "valid for", b, "1d"),
        "destination": pick("destination", "going to", c, "No Urgent Place"),
        "passenger": pick("passenger", "passenger", d, "Alone"),
        "weather": pick("weather", "weather", a, "Sunny"),
        "temperature": pick("temperature", "temperature (F)", b, 80),
        "time": pick("time", "time", c, "2PM"),
    }
    dist = d.selectbox("distance to the place", ["under 15 min", "15-25 min", "over 25 min"])
    same = a.radio("place is in the same direction", ["no", "yes"], horizontal=True)

    st.markdown("**The driver**")
    a, b, c, d = st.columns(4)
    person = {
        "gender": pick("gender", "gender", a),
        "age": pick("age", "age", b, "26"),
        "maritalStatus": pick("maritalStatus", "marital status", c, "Single"),
        "has_children": pick("has_children", "has children (1 = yes)", d, 0),
        "education": pick("education", "education", a, "Bachelors degree"),
        "occupation": b.selectbox("occupation", sorted(OCCUPATION_GROUPS)),
        "income": pick("income", "income", c, "$37500 - $49999"),
    }
    st.markdown("**How often per month they go to...** (never, less1 = under once, 1~3, 4~8, gt8 = more than 8)")
    a, b, c, d, e = st.columns(5)
    habits = {
        "Bar": pick("Bar", "bars", a, "less1"),
        "CoffeeHouse": pick("CoffeeHouse", "coffee houses", b, "1~3"),
        "CarryAway": pick("CarryAway", "take-away", c, "1~3"),
        "RestaurantLessThan20": pick("RestaurantLessThan20", "cheap restaurants", d, "1~3"),
        "Restaurant20To50": pick("Restaurant20To50", "$20-50 restaurants", e, "less1"),
    }
    value = a.number_input("$ earned per used coupon", 0.1, 20.0, 2.0, 0.5)
    cost = b.number_input("$ lost per wasted coupon", 0.1, 20.0, 1.0, 0.5)
    submitted = st.form_submit_button("Score this trip", type="primary")

if submitted:
    row = {**trip, **person, **habits,
           "toCoupon_GEQ5min": 1,
           "toCoupon_GEQ15min": int(dist != "under 15 min"),
           "toCoupon_GEQ25min": int(dist == "over 25 min"),
           "direction_same": int(same == "yes"), "direction_opp": int(same == "no"), "car": None}
    one = prepare(pd.DataFrame([row]))
    run = models[which]
    p = run["model"].predict_proba(one[run["cols"]])[0, 1]
    cutoff = cost / (value + cost)
    a, b = st.columns(2)
    a.metric("chance of using the coupon", f"{p:.0%}")
    b.metric("send if above", f"{cutoff:.0%}")
    if p > cutoff:
        st.success(f"Send it: expected gain {p * value - (1 - p) * cost:+.2f} $ per coupon.")
    else:
        st.error(f"Don't send it: expected gain {p * value - (1 - p) * cost:+.2f} $ per coupon.")

footer()
