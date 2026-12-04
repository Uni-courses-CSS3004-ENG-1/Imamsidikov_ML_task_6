"""Part B - customer types (clustering) and suspicious records (anomalies)."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

DATA = "data/variant_2/"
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

    # --- suspicious records -------------------------------------------------
    # The bill (monthly_spend_tg) should follow from usage inside each type.
    # Predict it out-of-fold from usage + segment and rank by |residual|.
    usage = ["data_gb", "voice_min", "roaming_days", "topups_per_month"]
    Z = pd.concat([u[usage], pd.get_dummies(u.segment, prefix="seg").astype(float)], axis=1)
    u["spend_pred"] = cross_val_predict(LinearRegression(), Z, u.monthly_spend_tg, cv=10)
    u["resid"] = u.monthly_spend_tg - u.spend_pred
    u["z"] = (u.resid / u.resid.std()).abs()
    ranked = u.sort_values("z", ascending=False)
    print(ranked[FEATS + ["segment", "spend_pred", "resid"]].head(42).round(0).to_string())
    print("|residual| of #40 and #41:", ranked.resid.abs().iloc[39].round(), ranked.resid.abs().iloc[40].round())
    flagged = ranked.head(40)
    flagged[["customer_id"]].to_csv("unusual.csv", index=False)
    gap = ranked.resid.abs()
    assert gap.iloc[39] > 2 * gap.iloc[40], "no clear gap after 40 records - check the method"
    print("wrote unusual.csv")

    # A wrong bill can pull a record into the wrong group: re-assign the 40
    # flagged customers using their predicted (plausible) spend instead.
    fixed = u.copy()
    fixed["monthly_spend_tg"] = fixed["monthly_spend_tg"].astype(float)
    idx = flagged.index
    fixed.loc[idx, "monthly_spend_tg"] = fixed.loc[idx, "spend_pred"].clip(lower=0)
    new = km.predict(scaler.transform(np.log1p(fixed[FEATS])))
    print("segments changed after fixing bills:", int((new != u.segment).sum()))
    u["segment"] = new
    u[["customer_id", "segment"]].to_csv("segments.csv", index=False)
    print("wrote segments.csv")

    # name each group by the usage column where its median is highest vs the others
    med = u.groupby("segment")[FEATS].median()
    names = {}
    for seg, row in med.iterrows():
        if row.roaming_days == med.roaming_days.max():
            names[seg] = "travellers (roaming)"
        elif row.monthly_spend_tg == med.monthly_spend_tg.min():
            names[seg] = "light users (low spend)"
        elif row.data_gb == med.data_gb.max():
            names[seg] = "data-heavy"
        elif row.voice_min == med.voice_min.max():
            names[seg] = "voice callers"
    print(med.assign(name=pd.Series(names), size=u.segment.value_counts()))
    print("silhouette of final groups: %.3f" % silhouette_score(X, u.segment))

    # sanity check: a generic detector (IsolationForest on the scaled columns)
    # finds extreme customers, not wrong bills - compare overlap with my list
    iso = IsolationForest(n_estimators=500, random_state=0).fit(X)
    iso_top = u.index[np.argsort(iso.score_samples(X))[:40]]
    print("overlap IsolationForest top-40 vs residual top-40:", len(set(iso_top) & set(flagged.index)))
