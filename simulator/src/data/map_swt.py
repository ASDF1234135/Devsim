"""§2.8: map SWE-Together tasks to SWE-chat sessions.
First by id: a task id ending in a hex run (cli-task-b3d2dd) names the session whose id starts with it; the
session's first prompt is then the task instruction. This also finds sessions under a renamed or forked repo.
Otherwise by text: repo alone is too coarse (entireio/cli has ~2.8k sessions), so score the repo's sessions by how
many of the task's oracle-intent verbatim excerpts appear in their user prompts; keep the best if >=50% match.
A different session that the text points to (a rerun of the same plan) is kept as dup_session_id and is also
left out of train/dev/test.
Needs checkpoints.parquet (real_message / first_prompt) from build_turns.py.
"""
import json, re
from pathlib import Path
import pandas as pd

D = Path(__file__).resolve().parents[2] / "data"
norm = lambda s: re.sub(r"\s+", " ", (s or "").lower()).strip()

t = pd.read_parquet(D / "raw/swe_together/data/test-00000-of-00001.parquet")
s = pd.read_parquet(D / "raw/SWE-chat/sessions.parquet", columns=["session_id", "repo_id", "user_id"])
cp = pd.read_parquet(D / "processed/checkpoints.parquet", columns=["session_id", "real_message", "first_prompt"])
# pandas 3 returns missing text as NaN, which is truthy: drop it, never test it with `if`
msgs = cp.groupby("session_id").real_message.apply(lambda x: norm(" || ".join(x.dropna()))).to_dict()
first = cp[cp.first_prompt != ""].groupby("session_id").first_prompt.first().map(norm).to_dict()
s["repo_l"] = s.repo_id.str.lower()
HEX = re.compile(r"-([0-9a-f]{6,})$")


def by_id(task_id, session_ids):
    h = HEX.search(task_id)
    hits = [x for x in session_ids if x.startswith(h.group(1))] if h else []
    return hits[0] if len(hits) == 1 else None


assert by_id("cli-task-b3d2dd", ["b3d2dd85-97f1", "fb42308e-354a"]) == "b3d2dd85-97f1"
assert by_id("cli-task-b3d2dd", ["b3d2dd85-1", "b3d2dd85-2"]) is None and by_id("hyperswitch-8008", ["80080000"]) is None

rows = []
for r in t.itertuples():
    ex = [norm(i["verbatim_excerpt"]) for i in json.loads(r.oracle_intents) if i.get("verbatim_excerpt")]
    cand = s[s.repo_l == (r.repo.lower() if isinstance(r.repo, str) else "")].session_id
    best = (0.0, None)
    for sid in cand:
        text = first.get(sid, "") + " || " + msgs.get(sid, "")
        score = sum(e in text for e in ex) / len(ex) if ex else 0.0
        if score > best[0]: best = (score, sid)
    text_sid = best[1] if best[0] >= 0.5 else None
    id_sid = by_id(r.task_id, s.session_id)
    sid = id_sid or text_sid
    rows.append({"task_id": r.task_id, "repo": r.repo, "n_excerpts": len(ex), "n_candidates": len(cand),
                 "match_score": best[0], "session_id": sid, "mapped_by": "id" if id_sid else "text" if sid else None,
                 "dup_session_id": text_sid if text_sid != sid else None})
m = pd.DataFrame(rows)
(D / "swt").mkdir(parents=True, exist_ok=True)
m.to_parquet(D / "swt/swt_mapping.parquet", index=False)
print("mapped:", m.session_id.notna().sum(), "of", len(m), m.mapped_by.value_counts().to_dict(),
      "| text-only duplicates also excluded:", m.dup_session_id.notna().sum())
