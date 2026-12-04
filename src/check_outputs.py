"""Check that the four submission files follow the required format."""
import pandas as pd

D = "data/variant_0/"


def check():
    ok = True

    def need(cond, msg):
        nonlocal ok
        print(("OK   " if cond else "FAIL ") + msg)
        ok &= bool(cond)

    s = pd.read_csv("churn_scores.csv"); t = pd.read_csv(D + "churn_test.csv")
    need(list(s.columns) == ["customer_id", "score"], "churn_scores columns")
    need(len(s) == 4000 and set(s.customer_id) == set(t.customer_id) and s.customer_id.is_unique,
         "churn_scores: one row per test customer")
    need(s.score.notna().all(), "churn_scores: no missing scores")

    g = pd.read_csv("segments.csv"); u = pd.read_csv(D + "usage.csv")
    need(list(g.columns) == ["customer_id", "segment"], "segments columns")
    need(len(g) == 2000 and set(g.customer_id) == set(u.customer_id), "segments: one row per customer")
    need(2 <= g.segment.nunique() <= 8, "segments: 2-8 groups")

    a = pd.read_csv("unusual.csv")
    need(list(a.columns) == ["customer_id"], "unusual: single column customer_id")
    need(len(a) == 40 and a.customer_id.is_unique and a.customer_id.isin(u.customer_id).all(),
         "unusual: exactly 40 known customers")

    p = pd.read_csv("topics.csv"); m = pd.read_csv(D + "messages_test.csv")
    need(list(p.columns) == ["message_id", "topic"], "topics columns")
    need(len(p) == 1200 and set(p.message_id) == set(m.message_id), "topics: one row per ticket")
    need(set(p.topic) <= {"billing", "network", "device", "account"}, "topics: valid labels")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if check() else 1)
