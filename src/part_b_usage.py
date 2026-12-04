"""Part B - customer types (clustering) and suspicious records (anomalies)."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

DATA = "data/variant_0/"
# account_number is a billing identifier, not behaviour -> never clustered on.
FEATS = ["monthly_spend_tg", "data_gb", "voice_min", "roaming_days", "topups_per_month"]


def load():
    return pd.read_csv(DATA + "usage.csv")


def prepare(df):
    """log1p tames the long right tails (roaming_days, voice_min, data_gb);
    StandardScaler puts tenge, GB, minutes and counts on one scale so no
    column dominates the Euclidean distance just because of its units."""
    scaler = StandardScaler().fit(np.log1p(df[FEATS]))
    return scaler, scaler.transform(np.log1p(df[FEATS]))


def choose_k(X, ks=range(2, 9)):
    rows = []
    for k in ks:
        km = KMeans(k, n_init=20, random_state=0).fit(X)
        gm = GaussianMixture(k, n_init=5, random_state=0).fit(X)
        rows.append((k, silhouette_score(X, km.labels_), gm.bic(X)))
    table = pd.DataFrame(rows, columns=["k", "silhouette", "gmm_bic"]).round(3)
    print(table.to_string(index=False))
    return int(table.loc[table.silhouette.idxmax(), "k"])


if __name__ == "__main__":
    u = load()
    print(u[FEATS].describe().T.round(1))
    scaler, X = prepare(u)
    k = choose_k(X)
    print("chosen k =", k)

    km = KMeans(k, n_init=20, random_state=0).fit(X)
    u["segment"] = km.labels_
    print(u.groupby("segment")[FEATS].median())
    print(u.segment.value_counts().sort_index())
    u[["customer_id", "segment"]].to_csv("segments.csv", index=False)
    print("wrote segments.csv")
