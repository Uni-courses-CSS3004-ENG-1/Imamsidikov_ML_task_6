"""Part C - topic of support messages (macro-F1)."""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

DATA = "data/variant_2/"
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
    vec = TfidfVectorizer(ngram_range=(1, 1), min_df=2, sublinear_tf=True)
    clf = (LogisticRegression(C=20, max_iter=3000) if kind == "logreg"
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
    oof = cross_val_predict(make_model(), X, tr.topic, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    print(classification_report(tr.topic, oof, digits=3))
    print("with ref line kept (NOT used): %.3f" % cv_f1(make_model(), tr.text, tr.topic)[0])

    # final model on all 1,600 cleaned tickets
    final = make_model("logreg").fit(X, tr.topic)
    vec, clf = final.steps[0][1], final.steps[1][1]
    words = np.array(vec.get_feature_names_out())
    for i, topic in enumerate(clf.classes_):
        top = words[np.argsort(-clf.coef_[i])[:10]]
        print(f"{topic:8s}", ", ".join(top))
    # for comparison: what a model trained on the raw text relies on
    raw = make_model("logreg").fit(tr.text.str.lower(), tr.topic)
    rw = np.array(raw.steps[0][1].get_feature_names_out())
    for i, topic in enumerate(raw.steps[1][1].classes_):
        print(f"raw-text {topic:8s}", ", ".join(rw[np.argsort(-raw.steps[1][1].coef_[i])[:5]]))
    pred = final.predict(te.text.map(clean))
    out = pd.DataFrame({"message_id": te.message_id, "topic": pred})
    out.to_csv("topics.csv", index=False)
    print("wrote topics.csv", out.shape, out.topic.value_counts().to_dict())
    # how often the test desk code agrees with my prediction (in train: ~98 %)
    tr_desk = tr.text.str.extract(r"desk (\w+)")[0]
    desk_topic = tr.groupby(tr_desk).topic.agg(lambda t: t.mode()[0])  # majority topic per desk in train
    desk = te.text.str.extract(r"desk (\w+)")[0].map(desk_topic)
    print("test: prediction == desk-code topic in %.0f %% of tickets" % (100 * (desk == pred).mean()))
