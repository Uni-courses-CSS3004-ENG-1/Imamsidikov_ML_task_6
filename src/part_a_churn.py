"""Part A - churn scores for the retention team (precision at 10 %)."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = "data/variant_2/"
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


def precision_at_k(y, score, frac=0.10):
    k = int(round(len(y) * frac))
    top = np.argsort(-score)[:k]
    return np.asarray(y)[top].mean()


def models():
    pre_lin = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
        ("num", StandardScaler(), NUM)])
    pre_tree = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
        ("num", "passthrough", NUM)])
    return {
        "logreg": make_pipeline(pre_lin, LogisticRegression(max_iter=2000, C=1.0)),
        "hgb": make_pipeline(pre_tree, HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=150, max_depth=2, random_state=0)),
    }


def cv_score(model, X, y, seeds=(0, 1, 2)):
    res = []
    for seed in seeds:
        for tr_i, va_i in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            model.fit(X.iloc[tr_i], y.iloc[tr_i])
            p = model.predict_proba(X.iloc[va_i])[:, 1]
            res.append(precision_at_k(y.iloc[va_i], p))
    return np.mean(res), np.std(res)


if __name__ == "__main__":
    tr, te = load()
    eda(tr, te)
    X, y = tr[CAT + NUM], tr.churned
    for name, m in models().items():
        mean, sd = cv_score(m, X, y)
        print(f"{name}: precision@10% = {mean:.3f} +/- {sd:.3f}")
    # show what the leak would do (not used)
    leak = models()["hgb"]
    pre = leak.steps[0][1]
    pre.transformers[1] = ("num", "passthrough", NUM + LEAKY)
    print("with leaky column (NOT used): %.3f" % cv_score(leak, tr[CAT + NUM + LEAKY], y)[0])

    # which columns drive the model (permutation importance on a 25 % hold-out)
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
    imp = permutation_importance(models()["hgb"].fit(Xa, ya), Xb, yb, scoring="roc_auc",
                                 n_repeats=10, random_state=0)
    print(pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False).round(4))

    # final model: boosting on all training rows, scores for the 4,000 test customers
    final = models()["hgb"].fit(X, y)
    out = pd.DataFrame({"customer_id": te.customer_id,
                        "score": final.predict_proba(te[CAT + NUM])[:, 1].round(6)})
    out.to_csv("churn_scores.csv", index=False)
    print("wrote churn_scores.csv", out.shape)
