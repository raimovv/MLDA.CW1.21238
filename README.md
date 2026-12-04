# Who should get the coupon?

Coursework 1 for Machine Learning and Data Analytics (6COSC017C-n), student 21238.

A car app can show drivers a coupon for a bar, coffee house, take-away or restaurant nearby. Sending every coupon to everyone is easy, but a coupon that nobody uses still costs money. This project predicts which drivers will accept a coupon and then decides who is worth sending one to, when a used coupon earns money and a wasted one costs money.

Live app: https://ml-wiut-21238.streamlit.app/

## Data

In-Vehicle Coupon Recommendation, UCI Machine Learning Repository, CC BY 4.0.
https://archive.ics.uci.edu/dataset/603/in+vehicle+coupon+recommendation

12,684 survey answers, 25 columns + the target `Y` (1 = would use the coupon). Each person answered about 20 different driving scenarios. The original CSV is in `data/raw/` unchanged.

## What's in the repo

```
data/raw/            original CSV from UCI
data/processed/      cleaned data saved by the notebook
notebooks/           coupon_analysis.ipynb (EDA, preparation, models, evaluation)
app/                 Streamlit app: Home.py + pages/
requirements.txt     packages with pinned versions
pylock.toml          lock file with the exact version of every package
Dockerfile           runs the app in a container
```

## Setup

Python 3.12.

Windows:
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS / Linux:
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins the packages I use directly. `pylock.toml` is the full lock file (every package including dependencies, with exact versions). It was made with `pip lock -r requirements.txt -o pylock.toml` on Windows.

## Run the notebook

```
jupyter notebook notebooks/coupon_analysis.ipynb
```
Then Run All. It takes a few minutes because of the grid searches. Random seeds are fixed, so the numbers come out the same every time.

## Run the app

From the project folder:
```
streamlit run app/Home.py
```

Pages:
- Explore the data: acceptance by any column, two columns together, Cramér's V, summary and missing values
- Preparation: cleaning steps, new features, why the split is by person, and settings you can change
- Train and predict: train any of the 4 models with your own settings, and score one trip
- Evaluation: compare the trained models (metrics, ROC curves, confusion matrix, profit by cut-off)
- Campaign dashboard: set what a used coupon earns and a wasted one costs, and see who should get coupons and the profit

### With Docker

```
docker build -t coupon-app .
docker run -p 8501:8501 coupon-app
```
Then open http://localhost:8501

## Main results

- the train/test split is done by person (567 people), because with a random split 100% of the test rows belong to people who are also in train
- 4 models tuned with 5-fold CV (folds also by person): random forest 0.776, XGBoost 0.770, logistic regression 0.749, naive Bayes 0.729 ROC-AUC
- final model XGBoost, test ROC-AUC 0.775
- with $2 earned per used coupon and $1 lost per wasted one, sending only when P(accept) > 1/3 makes 13.5% more profit than sending to everyone, with 25% fewer coupons
- most of the gain comes from bar and coffee house coupons

## Licence

Code: MIT (see LICENSE). Data: CC BY 4.0.

## References

In-Vehicle Coupon Recommendation [Dataset] (2017) UCI Machine Learning Repository. https://doi.org/10.24432/C5GS4P

Wang, T., Rudin, C., Doshi-Velez, F., Liu, Y., Klampfl, E. and MacNeille, P. (2017) 'A Bayesian framework for learning rule sets for interpretable classification', Journal of Machine Learning Research, 18(1), pp. 2357-2393.
