"""§2.8 / §4.2: Axis A gold for the mapped tasks, plus the frozen live-dev / live-test split (by task).
SWE-Together already ships atomic intents: intent_kind is the intent type, source_turn the position.
Trigger condition: what the agent had just done when the user said it, i.e. the agent turn type of the checkpoint
whose user message holds the intent's verbatim excerpt ("session_start" for the opening prompt). source_turn
counts turns differently from our checkpoints, so the excerpt is matched instead. An excerpt from a row our
cleaning removed (slash command, harness notice) gets trigger None.
shortcut: no human spot check yet; needed before Axis A claims.
"""
import json, re
from pathlib import Path
import numpy as np, pandas as pd

D = Path(__file__).resolve().parents[2] / "data"
norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip() if isinstance(s, str) else ""  # missing text is NaN on newer pandas


def locate(excerpts, first, msgs):
    """Position of each excerpt: -1 = opening prompt, k = msgs[k], None = not found. Intents are in session
    order, so take the first match at or after the previous intent's position (several intents may share one)."""
    first, msgs, pos, out = norm(first), [norm(m) for m in msgs], -1, []
    for ex in map(norm, excerpts):
        cand = ([-1] if ex and ex in first else []) + [k for k, m in enumerate(msgs) if ex and ex in m]
        k = next((c for c in cand if c >= pos), cand[0] if cand else None)
        out.append(k)
        pos = pos if k is None else k
    return out


assert locate(["fix it", "ok go", "fix it", "nope"], "please FIX IT now", ["ok go", float("nan"), "fix it again"]) == [-1, 0, 2, None]

t = pd.read_parquet(D / "raw/swe_together/data/test-00000-of-00001.parquet").set_index("task_id")
m = pd.read_parquet(D / "swt/swt_mapping.parquet").dropna(subset=["session_id"]).sort_values("task_id")
order = np.random.default_rng(0).permutation(len(m))
live = np.where(order < len(m) // 2, "live-dev", "live-test")
cp = pd.read_parquet(D / "processed/checkpoints.parquet", columns=["checkpoint_id", "session_id", "idx", "first_prompt",
                                                                   "real_message", "agent_turn_type", "interrupted"])
cp = cp[cp.session_id.isin(m.session_id)].sort_values(["session_id", "idx"])
found = 0
with open(D / "swt/swt_gold.jsonl", "w", encoding="utf8") as f:
    for r, split in zip(m.itertuples(), live):
        intents = json.loads(t.loc[r.task_id].oracle_intents)
        s = cp[cp.session_id == r.session_id]
        first = next((p for p in s.first_prompt if isinstance(p, str) and p), "")
        for i, k in zip(intents, locate([i.get("verbatim_excerpt") for i in intents], first, s.real_message.tolist())):
            row = None if k is None or k < 0 else s.iloc[k]
            i["trigger"] = None if k is None else "session_start" if k < 0 else row.agent_turn_type
            i["trigger_interrupted"] = None if row is None else bool(row.interrupted)  # the user stopped the agent
            i["checkpoint_id"] = None if row is None else row.checkpoint_id
            found += k is not None
        f.write(json.dumps({"task_id": r.task_id, "session_id": r.session_id, "match_score": r.match_score,
                            "live_split": split, "intents": intents}, ensure_ascii=False) + "\n")
pd.DataFrame({"task_id": m.task_id, "live_split": live}).to_csv(D / "splits/live_split.csv", index=False)
print(len(m), "tasks;", pd.Series(live).value_counts().to_dict(), f"; trigger found for {found} intents")
