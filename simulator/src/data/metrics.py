"""Shared behaviour scoring and the real-vs-real floor (plan §2.9 and Appendix E.2), so every baseline is
measured the same way.

Distribution gaps are computed within each agent turn type, in nats, with Laplace smoothing alpha = 1/|A|,
then summed with fixed weights (the test split's turn-type shares).
Intervals resample whole developer/repo groups (`comp`), because rows from one developer are correlated (§3.9).
"""
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

LABELS = ["completed", "short_reply", "external_setting", "new_requirement", "ask_question", "debug"]
K = len(LABELS)
# what models are asked: scored rows are never a session's last turn, so never `completed` (its probability is 0)
MESSAGE_LABELS = LABELS[1:]
GAPS = ("forward_kl", "backward_kl", "js", "tv")
INTERVAL_METRICS = ("accuracy", "logloss", "brier", "js")


def labelled(rows):
    """Rows scored on behaviour: a known label, and not a session's last turn (is_last)."""
    return rows[rows.behaviour.isin(LABELS) & ~rows.is_last]


def turn_weights(cp):
    """Fixed in advance from the test split's turn types only; no test behaviour is read (§E.2)."""
    return cp[cp.split == "test"].agent_turn_type.value_counts(normalize=True).to_dict()


def _gap(p_counts, q_counts):
    p, q = ((c + 1 / K) / (c.sum() + 1) for c in (p_counts, q_counts))
    m = (p + q) / 2
    kl = lambda a, b: float(np.sum(a * np.log(a / b)))
    return np.array([kl(p, q), kl(q, p), 0.5 * kl(p, m) + 0.5 * kl(q, m), 0.5 * float(np.abs(p - q).sum())])


def weighted_gaps(strata, weights):
    """strata: {turn type: (real counts, simulator counts)}. Weights are renormalised over the types present."""
    total = sum(w for t, w in weights.items() if t in strata)
    out = sum(w * _gap(*strata[t]) for t, w in weights.items() if t in strata) / total
    return dict(zip(GAPS, out.tolist()))


def score(types, truth, pred, weights):
    """pred is either n x K probabilities, or n hard labels (anything outside LABELS = unreadable reply).
    Hard labels have no probabilities, so their log loss, Brier and calibration error are None."""
    types, pred = np.asarray(types), np.asarray(pred)
    y = np.array([LABELS.index(t) for t in truth])
    n = len(y)
    hard = pred.ndim == 1
    if hard:
        choice = np.array([LABELS.index(p) if p in LABELS else -1 for p in pred])
        Q = np.where((choice >= 0)[:, None], np.eye(K)[choice], 0.0)  # unreadable: wrong, and left out of Q
    else:
        Q, choice = pred, pred.argmax(1)
    hit = choice == y
    out = {"accuracy": float(hit.mean()),
           "macro_f1": float(f1_score(y, choice, labels=range(K), average="macro", zero_division=0)),
           "logloss": None, "brier": None, "ece": None, "unreadable": int((choice < 0).sum())}
    if not hard:
        conf = pred.max(1)
        bins = np.minimum((conf * 10).astype(int), 9)
        out.update(logloss=float(-np.mean(np.log(np.clip(pred[np.arange(n), y], 1e-6, 1)))),
                   brier=float(np.mean(np.sum((pred - np.eye(K)[y]) ** 2, axis=1))),
                   ece=float(sum(abs(hit[bins == b].mean() - conf[bins == b].mean()) * (bins == b).mean()
                                 for b in np.unique(bins))))
    strata = {t: (np.bincount(y[types == t], minlength=K).astype(float), Q[types == t].sum(0)) for t in np.unique(types)}
    out.update(weighted_gaps(strata, weights))
    return out


def floor(pool, weights, n_by_type=None, repeats=100, seed=0):
    """Gap between real users in two random halves of the developer/repo groups. With n_by_type, each half is
    subsampled to the evaluated sample's per-turn-type sizes, because small samples inflate the gap (§E.2)."""
    pool = labelled(pool)
    comp, comps = pd.factorize(pool.comp)
    y = np.array([LABELS.index(b) for b in pool.behaviour])
    types = pool.agent_turn_type.to_numpy()
    rows_of = {t: np.flatnonzero(types == t) for t in weights}
    rng = np.random.default_rng(seed)
    runs = []
    for _ in range(repeats):
        first = np.zeros(len(comps), bool)
        first[rng.choice(len(comps), len(comps) // 2, replace=False)] = True
        strata = {}
        for t, rows in rows_of.items():
            if n_by_type is not None and not n_by_type.get(t):
                continue
            counts = []
            for half in (rows[first[comp[rows]]], rows[~first[comp[rows]]]):
                if n_by_type is not None and len(half):
                    half = rng.choice(half, n_by_type[t], replace=len(half) < n_by_type[t])
                counts.append(np.bincount(y[half], minlength=K).astype(float))
            strata[t] = tuple(counts)
        runs.append(weighted_gaps(strata, weights))
    return {g: {"mean": float(np.mean([r[g] for r in runs])),
                "ci95": [float(np.percentile([r[g] for r in runs], q)) for q in (2.5, 97.5)]} for g in GAPS}


def intervals(rows, preds, weights, ref="empirical_by_turn_type", B=1000, seed=0):
    """Developer-level bootstrap: resample `comp` groups with replacement, rescore every method, and record each
    score and its difference from `ref` (method minus ref; negative = better for log loss, Brier and gaps)."""
    groups = list(rows.groupby("comp", sort=False).indices.values())
    types, truth = rows.agent_turn_type.to_numpy(), rows.behaviour.to_numpy()
    rng = np.random.default_rng(seed)
    draws = {name: {m: [] for m in INTERVAL_METRICS} for name in preds}
    for _ in range(B):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        s = {name: score(types[idx], truth[idx], np.asarray(p)[idx], weights) for name, p in preds.items()}
        for name in preds:
            for m in INTERVAL_METRICS:
                draws[name][m].append((s[name][m], s[ref][m]))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out = {}
    for name, ms in draws.items():
        out[name] = {}
        for m, pairs in ms.items():
            if pairs[0][0] is None:  # hard labels have no log loss or Brier
                continue
            v, r = np.array(pairs, float).T
            out[name][m] = {"ci95": ci(v)}
            if name != ref and pairs[0][1] is not None:
                d = ci(v - r)
                out[name][m]["diff_vs_" + ref] = {"ci95": d, "excludes_zero": bool(d[0] > 0 or d[1] < 0)}
    return {"unit": "comp (developer/repo group)", "groups": len(groups), "B": B, "by_method": out}


def evaluate(cp, rows, models, B=1000):
    """Score the frequency baselines and any model predictions on the same labelled dev rows.
    cp needs split, comp, agent_turn_type, behaviour; models maps name -> predictions aligned with rows.
    B = 0 skips the developer-level intervals."""
    train = labelled(cp[cp.split == "train"])
    glob = train.behaviour.value_counts(normalize=True).reindex(LABELS, fill_value=0).to_numpy()
    by_type = pd.crosstab(train.agent_turn_type, train.behaviour, normalize="index").reindex(columns=LABELS, fill_value=0)
    P = by_type.reindex(rows.agent_turn_type).fillna(dict(zip(LABELS, glob))).to_numpy()
    everything = {"majority_label": np.full(len(rows), LABELS[int(glob.argmax())]),
                  "global_rate": np.tile(glob, (len(rows), 1)),
                  "empirical_by_turn_type": P / P.sum(1, keepdims=True), **models}
    weights = turn_weights(cp)
    matched = floor(cp[cp.split.isin(["train", "dev"])], weights, rows.agent_turn_type.value_counts().to_dict())
    results = {}
    for name, pred in everything.items():
        results[name] = score(rows.agent_turn_type, rows.behaviour, pred, weights)
        results[name]["js_excess_over_floor"] = results[name]["js"] - matched["js"]["mean"]
    out = {"n": len(rows), "units": "distribution gaps in nats, within turn type, test turn-type weights",
           "floor_at_same_n": matched, "results": results}
    if B:
        out["intervals"] = intervals(rows.reset_index(drop=True), everything, weights, B=B)
    return out


def table(report):
    cols = ["accuracy", "macro_f1", "logloss", "brier", "ece", "js", "js_excess_over_floor", "tv", "unreadable"]
    return pd.DataFrame(report["results"]).T[cols].astype(float).round(4).to_string(na_rep="-")


if __name__ == "__main__":
    types, y = ["a", "a", "b"], ["completed", "debug", "ask_question"]
    w = {"a": 0.5, "b": 0.5}
    perfect = score(types, y, np.eye(K)[[LABELS.index(v) for v in y]], w)
    assert perfect["logloss"] < 1e-5 and perfect["brier"] == 0 and perfect["accuracy"] == 1 and abs(perfect["js"]) < 1e-12
    uniform = score(types, y, np.full((3, K), 1 / K), w)
    assert abs(uniform["logloss"] - np.log(K)) < 1e-9 and abs(uniform["brier"] - (K - 1) / K) < 1e-9
    hard = score(types, y, ["completed", "parse_failed", "ask_question"], w)
    assert hard["logloss"] is None and hard["unreadable"] == 1 and abs(hard["accuracy"] - 2 / 3) < 1e-9
    # Appendix E worked example (3 categories, unsmoothed): forward .105, backward .092, JS .024, TV .20
    p, q = np.array([.6, .3, .1]), np.array([.8, .15, .05]); m = (p + q) / 2
    kl = lambda a, b: float(np.sum(a * np.log(a / b)))
    big = _gap(np.r_[p, np.zeros(K - 3)] * 1e9, np.r_[q, np.zeros(K - 3)] * 1e9)  # huge counts make smoothing vanish
    assert np.allclose(big, [kl(p, q), kl(q, p), (kl(p, m) + kl(q, m)) / 2, .2], atol=1e-6)
    assert np.allclose(big, [.1046, .0915, .0242, .2], atol=1e-4)
    pool = pd.DataFrame({"comp": np.repeat(range(20), 50), "agent_turn_type": "a",
                         "behaviour": np.tile(["completed", "debug"], 500), "is_last": False})
    f_full, f_small = floor(pool, {"a": 1.0}), floor(pool, {"a": 1.0}, {"a": 10})
    assert f_full["js"]["mean"] < 1e-9 < f_small["js"]["mean"]
    # intervals: a copy of the reference differs by exactly 0; a clearly better model's log-loss gap excludes 0;
    # groups that agree internally give wider intervals than the same rows treated as independent
    rng = np.random.default_rng(1)
    rows = pd.DataFrame({"comp": np.repeat(range(40), 25), "agent_turn_type": "a",
                         "behaviour": np.repeat(rng.choice(LABELS[1:3], 40), 25)})
    y = np.array([LABELS.index(v) for v in rows.behaviour])
    base = np.full((len(rows), K), 1 / K)
    good = np.full((len(rows), K), 0.02); good[np.arange(len(rows)), y] = 0.9
    iv = intervals(rows, {"ref": base, "copy": base.copy(), "good": good}, {"a": 1.0}, ref="ref", B=200)["by_method"]
    assert iv["copy"]["logloss"]["diff_vs_ref"]["ci95"] == [0.0, 0.0]
    assert iv["good"]["logloss"]["diff_vs_ref"]["excludes_zero"] and iv["good"]["logloss"]["diff_vs_ref"]["ci95"][1] < 0
    hard = intervals(rows, {"ref": base, "h": np.array(rows.behaviour)}, {"a": 1.0}, ref="ref", B=50)["by_method"]["h"]
    assert "logloss" not in hard and "diff_vs_ref" in hard["js"]
    width = lambda r: np.subtract(*intervals(r, {"ref": base, "g": good}, {"a": 1.0}, ref="ref", B=200)
                                  ["by_method"]["ref"]["js"]["ci95"][::-1])
    assert width(rows) > 2 * width(rows.assign(comp=range(len(rows))))
    print("ok")
