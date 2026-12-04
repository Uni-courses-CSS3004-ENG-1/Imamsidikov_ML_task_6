"""Part C - topic of support messages (macro-F1)."""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

DATA = "data/variant_0/"
# The helpdesk appends "Ref KZ-M2, desk M2". In train that desk code almost
# equals the topic (operators route by desk), so a model learns the code
# instead of the text - a shortcut that says nothing about a new ticket.
REF = re.compile(r"\s*Ref KZ-\w+, desk \w+\s*$")


def load():
    tr = pd.read_csv(DATA + "messages_train.csv")
    te = pd.read_csv(DATA + "messages_test.csv")
    return tr, te


def clean(text):
    return REF.sub("", text).lower()


def make_model(kind="logreg"):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    clf = (LogisticRegression(C=5, max_iter=3000) if kind == "logreg"
           else LinearSVC(C=0.5))
    return make_pipeline(vec, clf)


def cv_f1(model, X, y, seeds=(0, 1, 2)):
    out = []
    for s in seeds:
        p = cross_val_predict(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=s))
        out.append(f1_score(y, p, average="macro"))
    return np.mean(out), np.std(out)


if __name__ == "__main__":
    tr, te = load()
    print(tr.topic.value_counts())
    print(pd.crosstab(tr.text.str.extract(r"(desk \w+)")[0], tr.topic))
    print("test desk codes:", te.text.str.extract(r"(desk \w+)")[0].value_counts().to_dict())
    X = tr.text.map(clean)
    for kind in ["logreg", "svm"]:
        print(kind, "macro-F1 = %.3f +/- %.3f" % cv_f1(make_model(kind), X, tr.topic))
    print("with ref line kept (NOT used): %.3f" % cv_f1(make_model(), tr.text, tr.topic)[0])
