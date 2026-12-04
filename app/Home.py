import streamlit as st

from coupon_utils import FINAL_MODEL, footer, load_prepared, load_raw

st.set_page_config(page_title="Coupon campaign planner", layout="wide")

st.title("Who should get the coupon?")
st.write(
    "A car app can show drivers a coupon for a bar, coffee house, take-away or restaurant nearby. "
    "Sending it to everyone is easy, but every coupon that nobody uses has a cost. "
    "This app uses a survey of drivers to predict who will accept a coupon, and then works out "
    "who is worth sending one to."
)

raw = load_raw()
data = load_prepared()

c1, c2, c3, c4 = st.columns(4)
c1.metric("survey answers", f"{len(raw):,}")
c2.metric("after removing duplicates", f"{len(data):,}")
c3.metric("people (rebuilt from profiles)", f"{data['person_id'].nunique()}")
c4.metric("accepted the coupon", f"{data['Y'].mean():.1%}")

st.subheader("Pages")
st.markdown(
    """
- **Explore the data**: acceptance by coupon type, trip and person, and how the columns are related
- **Preparation**: the cleaning steps, the new features, and why the train/test split is done by person. You can change some of the choices here
- **Train and predict**: train any of the 4 models with your own settings, and score a single trip
- **Evaluation**: compare the models you trained (ROC curves, confusion matrix, profit)
- **Campaign dashboard**: set what a used coupon earns and what a wasted one costs, and see who should get coupons and how much money that makes
"""
)

st.subheader("Data")
st.write(
    "In-Vehicle Coupon Recommendation (Wang et al., 2017), UCI Machine Learning Repository, CC BY 4.0. "
    "Each row is one answer to a driving scenario: \"would you use this coupon?\". "
    "Every person answered about 20 different scenarios."
)
st.write(f"The dashboard uses the final model from the notebook: {FINAL_MODEL}, tuned with cross-validation "
         "where the folds are split by person.")

with st.expander("First rows of the raw file"):
    st.dataframe(raw.head(20), width="stretch")

footer()
