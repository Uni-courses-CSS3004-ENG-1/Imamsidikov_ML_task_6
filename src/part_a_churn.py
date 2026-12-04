"""Part A - churn scores for the retention team (precision at 10 %)."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = "data/variant_0/"
CAT = ["city", "plan", "contract"]
NUM = ["age", "tenure_months", "monthly_fee_tg", "data_used_gb",
       "support_calls_90d", "late_payments_12m", "outages_90d"]
# Left out: customer_id (identifier), days_since_last_login (leakage: it is
# counted up to the export date, which for train is 15 Sep - after churners
# already left - while test was exported on the snapshot day).
LEAKY = ["days_since_last_login"]


def load():
    train = pd.read_csv(DATA + "churn_train.csv")
    test = pd.read_csv(DATA + "churn_test.csv")
    return train, test


def eda(train, test):
    print("churn rate:", round(train.churned.mean(), 3))
    print(train.groupby("churned")[NUM + LEAKY].mean().T.round(2))
    print("days_since_last_login median train/test:",
          train.days_since_last_login.median(), test.days_since_last_login.median())


if __name__ == "__main__":
    tr, te = load()
    eda(tr, te)
