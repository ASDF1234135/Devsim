"""§2.9 real-vs-real discriminator floor: how well can real messages from two DIFFERENT developers be told apart?
Surface baseline (char n-gram TF-IDF + logistic regression, §3.5 candidate C). Train/test split by session,
classes balanced. Uses train+dev developers only.
Length-matched (the §3.9 bar): both developers contribute the same number of messages in every half-octave length
bin, so length alone cannot tell them apart; `length_only_accuracy` checks that (about 0.5 when matched).
The unmatched floor is kept for comparison.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from anonymize import anon

D = Path(__file__).resolve().parents[2] / "data"
cp = pd.read_parquet(D / "processed/checkpoints.parquet", columns=["session_id", "user_id", "split", "real_message"])
cp = cp[cp.split.isin(["train", "dev"])].dropna(subset=["real_message", "user_id"])
ok = cp.groupby("user_id").agg(n=("real_message", "size"), s=("session_id", "nunique"))
users = ok[(ok.n >= 200) & (ok.s >= 10)].index.to_numpy()
by = {u: g for u, g in cp[cp.user_id.isin(users)].groupby("user_id")}

CAP, MIN_MATCHED = 1000, 100


def length_bin(msgs):
    return np.floor(2 * np.log2(msgs.str.len().to_numpy() + 1)).astype(int)


def matched_pair(ga, gb, seed):
    """Equal counts per length bin from each developer, at most CAP each in total."""
    ka, kb = length_bin(ga.real_message), length_bin(gb.real_message)
    m = {k: min((ka == k).sum(), (kb == k).sum()) for k in np.intersect1d(ka, kb)}
    total = sum(m.values())
    if total > CAP:
        m = {k: c * CAP // total for k, c in m.items()}
    pick = lambda g, kk: pd.concat([g[kk == k].sample(c, random_state=seed) for k, c in m.items() if c])
    return pick(ga, ka), pick(gb, kb)


def run(matched):
    rng = np.random.default_rng(0)
    res = []
    while len(res) < 50:
        a, b = rng.choice(users, 2, replace=False)
        if matched:
            da, db = matched_pair(by[a], by[b], seed=len(res))
            if len(da) < MIN_MATCHED: continue
        else:  # the original floor, unchanged
            n = min(len(by[a]), len(by[b]), CAP)
            da, db = by[a].sample(n, random_state=0), by[b].sample(n, random_state=0)
        d = pd.concat([da, db])
        y = np.r_[np.zeros(len(da)), np.ones(len(db))]
        tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=0).split(d, y, d.session_id))
        if len(set(y[tr])) < 2 or len(set(y[te])) < 2: continue
        text = d.real_message.map(anon).str[:2000].to_numpy()
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, max_features=50000)
        clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(v.fit_transform(text[tr]), y[tr])
        p = clf.predict_proba(v.transform(text[te]))[:, 1]
        L = np.log1p(d.real_message.str.len().to_numpy())[:, None]
        lp = LogisticRegression(class_weight="balanced").fit(L[tr], y[tr]).predict(L[te])
        res.append((accuracy_score(y[te], p > .5), roc_auc_score(y[te], p), accuracy_score(y[te], lp), len(da)))
    acc, auc, lacc, n = np.array(res).T
    return {"pairs": len(res), "accuracy_mean": float(acc.mean()),
            "accuracy_p10_p90": [float(np.percentile(acc, 10)), float(np.percentile(acc, 90))],
            "auc_mean": float(auc.mean()), "length_only_accuracy": float(lacc.mean()),
            "median_messages_per_developer": float(np.median(n))}


# self-check: matching evens out per-bin counts even when one developer writes much longer messages
fa = pd.DataFrame({"real_message": ["x" * k for k in np.r_[np.full(300, 5), np.full(300, 200)]]})
fb = pd.DataFrame({"real_message": ["y" * k for k in np.r_[np.full(500, 5), np.full(50, 200)]]})
ma, mb = matched_pair(fa, fb, 0)
assert len(ma) == len(mb) == 350 and (np.sort(length_bin(ma.real_message)) == np.sort(length_bin(mb.real_message))).all()

out = {"eligible_developers": len(users), "length_matched": run(True), "unmatched": run(False)}
(D / "reports").mkdir(exist_ok=True)
(D / "reports/disc_floor.json").write_text(json.dumps(out, indent=1))
print(out)
