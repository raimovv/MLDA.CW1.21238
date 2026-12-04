"""Shared code for the Streamlit app.

Same cleaning, features and split as in notebooks/coupon_analysis.ipynb (section 3),
so the app and the notebook give the same numbers.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (MinMaxScaler, OneHotEncoder, OrdinalEncoder,
                                   StandardScaler)
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "in-vehicle-coupon-recommendation.csv"

PROFILE_COLS = ["gender", "age", "maritalStatus", "has_children", "education", "occupation", "income",
                "Bar", "CoffeeHouse", "CarryAway", "RestaurantLessThan20", "Restaurant20To50"]
HABIT_COLS = ["Bar", "CoffeeHouse", "CarryAway", "RestaurantLessThan20", "Restaurant20To50"]

AGE_MAP = {"below21": 0, "21": 1, "26": 2, "31": 3, "36": 4, "41": 5, "46": 6, "50plus": 7}
INCOME_MAP = {"Less than $12500": 0, "$12500 - $24999": 1, "$25000 - $37499": 2, "$37500 - $49999": 3,
              "$50000 - $62499": 4, "$62500 - $74999": 5, "$75000 - $87499": 6, "$87500 - $99999": 7,
              "$100000 or More": 8}
EDU_MAP = {"Some High School": 0, "High School Graduate": 1, "Some college - no degree": 2,
           "Associates degree": 3, "Bachelors degree": 4, "Graduate degree (Masters or Doctorate)": 5}
FREQ_MAP = {"never": 0, "less1": 1, "1~3": 2, "4~8": 3, "gt8": 4}
COUPON_TO_HABIT = {"Bar": "Bar", "Coffee House": "CoffeeHouse", "Carry out & Take away": "CarryAway",
                   "Restaurant(<20)": "RestaurantLessThan20", "Restaurant(20-50)": "Restaurant20To50"}
OCCUPATION_GROUPS = {
    "Student": "student",
    "Unemployed": "not working", "Retired": "not working",
    "Computer & Mathematical": "tech & science", "Architecture & Engineering": "tech & science",
    "Life Physical Social Science": "tech & science",
    "Management": "business & office", "Business & Financial": "business & office",
    "Sales & Related": "business & office", "Office & Administrative Support": "business & office",
    "Legal": "business & office",
    "Education&Training&Library": "education, social & arts", "Community & Social Services": "education, social & arts",
    "Arts Design Entertainment Sports & Media": "education, social & arts",
    "Healthcare Practitioners & Technical": "healthcare", "Healthcare Support": "healthcare",
    "Food Preparation & Serving Related": "services", "Personal Care & Service": "services",
    "Protective Service": "services", "Building & Grounds Cleaning & Maintenance": "services",
    "Construction & Extraction": "manual & transport", "Installation Maintenance & Repair": "manual & transport",
    "Production Occupations": "manual & transport", "Transportation & Material Moving": "manual & transport",
    "Farming Fishing & Forestry": "manual & transport",
}

# tuned in the notebook (section 4, folds by person, ROC-AUC)
BEST_PARAMS = {
    "Logistic regression": {"C": 0.1},
    "Naive Bayes": {"alpha": 5.0},
    "Random forest": {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 5},
    "XGBoost": {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.05},
}
FINAL_MODEL = "XGBoost"

DEFAULT_CHOICES = {"split": "by person", "engineered": True, "scaler": "standard", "impute": "most frequent"}


@st.cache_data
def load_raw():
    df = pd.read_csv(RAW_PATH)
    return df.rename(columns={"passanger": "passenger"})


def prepare(raw):
    """Cleaning + encoding + new features (notebook 3.1 - 3.5)."""
    data = raw.rename(columns={"passanger": "passenger"})
    data = data.drop_duplicates().reset_index(drop=True)
    data = data.drop(columns=["car", "toCoupon_GEQ5min", "direction_opp"], errors="ignore")
    data["person_id"] = data.groupby(PROFILE_COLS, dropna=False).ngroup()

    data["age"] = data["age"].map(AGE_MAP)
    data["income"] = data["income"].map(INCOME_MAP)
    data["education"] = data["education"].map(EDU_MAP)
    for col in HABIT_COLS:
        data[col] = data[col].map(FREQ_MAP)
    data["expiration"] = data["expiration"].map({"2h": 0, "1d": 1})

    data["venue_freq"] = np.nan
    for coupon, habit in COUPON_TO_HABIT.items():
        rows = data["coupon"] == coupon
        data.loc[rows, "venue_freq"] = data.loc[rows, habit]
    data["distance_band"] = data["toCoupon_GEQ15min"] + data["toCoupon_GEQ25min"]
    data["occupation_group"] = data["occupation"].map(OCCUPATION_GROUPS)
    return data


@st.cache_data
def load_prepared():
    return prepare(load_raw())


def feature_lists(engineered=True):
    num = ["temperature", "age", "income", "education", "has_children", "expiration", "direction_same"]
    cat = ["destination", "passenger", "weather", "time", "coupon", "gender", "maritalStatus"]
    if engineered:
        num = num + ["distance_band", "venue_freq"] + HABIT_COLS
        cat = cat + ["occupation_group"]
    else:
        num = num + ["toCoupon_GEQ15min", "toCoupon_GEQ25min"] + HABIT_COLS
        cat = cat + ["occupation"]
    return num, cat


def split_data(data, how="by person", test_share=0.2, seed=42):
    if how == "by person":
        rng = np.random.default_rng(seed)
        people = data["person_id"].unique()
        test_people = rng.choice(people, size=int(test_share * len(people)), replace=False)
        is_test = data["person_id"].isin(test_people)
        return data[~is_test].copy(), data[is_test].copy()
    # normal random split of rows (only here to show the leakage problem)
    train, test = train_test_split(data, test_size=test_share, stratify=data["Y"], random_state=seed)
    return train.copy(), test.copy()


def make_model(name, params, choices, data):
    num, cat = feature_lists(choices["engineered"])

    if name == "Naive Bayes":
        cols = num + cat
        levels = [sorted(data[c].dropna().unique()) for c in cols]
        steps = [("impute", SimpleImputer(strategy="most_frequent")),
                 ("codes", OrdinalEncoder(categories=levels)),
                 ("model", CategoricalNB(alpha=params["alpha"], min_categories=[len(l) for l in levels]))]
        return Pipeline(steps), cols

    num_steps = [("impute", SimpleImputer(strategy="median" if choices["impute"] == "median" else "most_frequent"))]
    if choices["scaler"] == "standard":
        num_steps.append(("scale", StandardScaler()))
    elif choices["scaler"] == "min-max":
        num_steps.append(("scale", MinMaxScaler()))
    preprocess = ColumnTransformer([
        ("num", Pipeline(num_steps), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])

    if name == "Logistic regression":
        model = LogisticRegression(C=params["C"], max_iter=2000)
    elif name == "Random forest":
        model = RandomForestClassifier(n_estimators=params["n_estimators"], max_depth=params["max_depth"],
                                       min_samples_leaf=params["min_samples_leaf"], random_state=42, n_jobs=-1)
    else:
        model = XGBClassifier(n_estimators=params["n_estimators"], max_depth=params["max_depth"],
                              learning_rate=params["learning_rate"], subsample=0.8,
                              eval_metric="logloss", random_state=42, n_jobs=-1)
    return Pipeline([("prep", preprocess), ("model", model)]), num + cat


def train_and_test(name, params, choices):
    """Fit on the train part and score the test part. Returns a dict with everything the pages need."""
    data = load_prepared()
    train, test = split_data(data, choices["split"])
    model, cols = make_model(name, params, choices, data)
    model.fit(train[cols], train["Y"])
    p_test = model.predict_proba(test[cols])[:, 1]
    return {"name": name, "params": params, "choices": dict(choices), "model": model, "cols": cols,
            "test": test, "y_test": test["Y"].values, "p_test": p_test}


@st.cache_resource
def final_model():
    """The model picked in the notebook: XGBoost with tuned settings, split by person."""
    return train_and_test(FINAL_MODEL, BEST_PARAMS[FINAL_MODEL], DEFAULT_CHOICES)


def metrics(y_true, p, cutoff=0.5):
    pred = (p >= cutoff).astype(int)
    return {"ROC-AUC": roc_auc_score(y_true, p), "accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred), "F1": f1_score(y_true, pred)}


def profit(y_true, send, value, cost):
    y_true = np.asarray(y_true)
    send = np.asarray(send)
    return value * np.sum(send & (y_true == 1)) - cost * np.sum(send & (y_true == 0))


def get_choices():
    if "choices" not in st.session_state:
        st.session_state["choices"] = dict(DEFAULT_CHOICES)
    return st.session_state["choices"]


def footer():
    st.caption("MLDA coursework 1, student 21238. Data: In-Vehicle Coupon Recommendation, UCI ML Repository (CC BY 4.0).")
