"""Rescore every saved baseline run with the shared metrics, without calling any model.

Reads checkpoints.parquet and the call logs in data/logs/; writes data/reports/baseline_comparison.json and
changes nothing else.   python simulator/src/data/compare_baselines.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from d3_baseline import read_answer
from llm_baselines import sampled_baseline
from metrics import evaluate, floor, labelled, table, turn_weights

D = Path(__file__).resolve().parents[2] / "data"


def read_log(name):
    path = D / "logs" / name
    return [json.loads(line) for line in path.open(encoding="utf8")] if path.exists() else []


def rows_for(by_id, ids):
    missing = [i for i in ids if i not in by_id.index]
    if missing:
        raise SystemExit(f"{len(missing)} logged checkpoints are not in checkpoints.parquet: the log is from another build")
    rows = by_id.loc[ids].reset_index()
    assert (rows.split == "dev").all(), "logged checkpoints are not all dev rows: the splits changed since the run"
    return rows


def main():
    cp = pd.read_parquet(D / "processed/checkpoints.parquet",
                         columns=["checkpoint_id", "split", "comp", "agent_turn_type", "behaviour", "is_last"])
    by_id = cp.set_index("checkpoint_id")
    train = labelled(cp[cp.split == "train"])
    reports = {"all_labelled_dev": evaluate(cp, labelled(cp[cp.split == "dev"]), {}),
               "real_vs_real_floor_full": floor(cp[cp.split.isin(["train", "dev"])], turn_weights(cp))}

    calls = read_log("llm_baselines_calls.jsonl")
    if calls:
        runs = {m: [c for c in calls if c["method"] == m] for m in ("persona_only", "prompt_based")}
        ids = [c["checkpoint_id"] for c in runs["prompt_based"]]
        assert ids == [c["checkpoint_id"] for c in runs["persona_only"]], "the two methods cover different rows (partial run?)"
        rows = rows_for(by_id, ids)
        assert list(rows.behaviour) == [c["truth"] for c in runs["prompt_based"]], "labels changed since the run"
        models = {m: np.array([c["pred"] for c in v]) for m, v in runs.items()}
        models = {"empirical_sample": np.array(sampled_baseline(rows, train)), **models}
        reports["llm_run"] = evaluate(cp, rows, models)

    answers = [(c["checkpoint_id"], read_answer({"answers": {"behaviour": c["answer"]}})[0], c["truth"])
               for c in read_log("d3_calls.jsonl")]
    answered = [a for a in answers if a[1] is not None]
    if answered:
        rows = rows_for(by_id, [a[0] for a in answered])
        assert list(rows.behaviour) == [a[2] for a in answered], "labels changed since the run"
        old = D / "reports/d3_baseline.json"
        reports["d3_run"] = {"model": json.loads(old.read_text())["model"] if old.exists() else None,
                             "requested": len(answers),
                             **evaluate(cp, rows, {"d3_zero_shot": np.array([a[1] for a in answered])})}

    (D / "reports").mkdir(exist_ok=True)
    (D / "reports/baseline_comparison.json").write_text(json.dumps(reports, indent=1))
    print("floor, full halves (js):", {k: reports["real_vs_real_floor_full"]["js"][k] for k in ("mean", "ci95")})
    for name, r in reports.items():
        if "results" in r:
            print(f"\n== {name}  n={r['n']}  floor js at same n: {r['floor_at_same_n']['js']['mean']:.4f} "
                  f"{[round(x, 4) for x in r['floor_at_same_n']['js']['ci95']]}\n{table(r)}")
            iv = r["intervals"]
            print(f"developer-level 95% intervals of (method - empirical_by_turn_type), {iv['groups']} groups, B={iv['B']}:")
            for name, ms in iv["by_method"].items():
                d = {m: v["diff_vs_empirical_by_turn_type"] for m, v in ms.items() if "diff_vs_empirical_by_turn_type" in v}
                if d:
                    print(f"  {name:24s}", "  ".join(f"{m} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]{'*' if x['excludes_zero'] else ''}"
                                                    for m, x in d.items()))


if __name__ == "__main__":
    main()
