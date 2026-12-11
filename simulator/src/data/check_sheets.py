"""§2.11 hand checks: one CSV per check in data/checks/ (opens in Excel), plus session transcripts to read alongside.
Fill in the `ok` column (y / n) and a short `reason` for every n. Fixed seeds, so a rerun draws the same rows.
The sheets hold SWE-chat user text: they stay in data/, which git ignores.
  python simulator/src/data/check_sheets.py
"""
import json
from pathlib import Path
import pandas as pd
from anonymize import anon
from goal_cards import transcript

D = Path(__file__).resolve().parents[2] / "data"
OUT = D / "checks"
CELL = 4000  # Excel cells hold at most 32,767 characters; the transcript file has the rest
cut = lambda s: s if not isinstance(s, str) or len(s) <= CELL else s[:CELL] + " …[cut; see transcript]"


def users(g):
    """User messages in [U1], [U2], ... order, the same numbering the cards cite (see goal_cards.transcript)."""
    g = g.sort_values("idx")
    first = [g.first_prompt.iloc[0]] if g.first_prompt.iloc[0] else []
    return first + [m for m in g.real_message if isinstance(m, str)]


def save_transcript(g, sid):
    (OUT / "transcripts").mkdir(parents=True, exist_ok=True)
    (OUT / "transcripts" / f"{sid[:40]}.txt").write_text(transcript(g)[0], encoding="utf8")
    return f"transcripts/{sid[:40]}.txt"


def sheet(rows, name, checks):
    df = pd.DataFrame(rows)
    for c in checks:
        df[c] = ""
    df.map(cut).to_csv(OUT / name, index=False, encoding="utf-8-sig")
    print(name, len(df), "rows")


OUT.mkdir(parents=True, exist_ok=True)
cp = pd.read_parquet(D / "processed/checkpoints.parquet", columns=["checkpoint_id", "session_id", "split", "idx", "first_prompt",
                                                                   "agent_response", "real_message", "agent_turn_type", "interrupted"])
by_session = dict(tuple(cp.groupby("session_id")))

# ---- goal cards: 25 random passing cards + every failure, one row per card item
recs = [json.loads(l) for s in ("dev", "train") for l in open(D / f"cards/goal_cards_{s}.jsonl", encoding="utf8")]
recs = pd.DataFrame(recs)
picked = pd.concat([recs[recs.passed_audit].sample(25, random_state=0), recs[~recs.passed_audit]])
rows = []
for r in picked.itertuples():
    g = by_session[r.session_id]
    u = users(g)
    split = g.split.iloc[0]
    status = "pass" if r.passed_audit else f"FAIL: {r.error or 'leak'}"
    leaked = [x for a in r.attempt_log for x in a.get("leaked_spans", [])][-3:]
    base = {"session_id": r.session_id, "split": split, "audit": status, "transcript": save_transcript(g, r.session_id)}
    if r.card is None:  # no card: show the last reply so it can be judged
        raw = next((a["raw"] for a in reversed(r.attempt_log) if a.get("raw")), "")
        rows.append({**base, "item": "no card", "text": raw, "source": None, "cited_user_message": None, "leaked_spans": None})
        continue
    items = [("objective", r.card["objective"], 1)] + [("constraint", c["text"], c["source"]) for c in r.card["constraints"]] \
        + [("private_fact", f["fact"], f["source"]) for f in r.card["private_facts"]]
    for kind, text, src in items:
        rows.append({**base, "item": kind, "text": text, "source": src,
                     "cited_user_message": anon(u[src - 1]) if 1 <= src <= len(u) else "(no such message)",
                     "leaked_spans": " | ".join(leaked) if leaked else None})
sheet(rows, "cards.csv", ["ok", "reason"])

# ---- example bank masking: 100 random messages
bank = pd.read_parquet(D / "processed/example_bank_train.parquet", columns=["checkpoint_id", "behaviour", "agent_turn_type", "real_message"])
sheet(bank.sample(100, random_state=0).to_dict("records"), "masking.csv", ["ok", "reason", "label_looks_wrong"])

# ---- gold intents: whole tasks in random order until at least 50 intents
gold = [json.loads(l) for l in open(D / "swt/swt_gold.jsonl", encoding="utf8")]
order = pd.Series(range(len(gold))).sample(frac=1, random_state=0)
rows, at = [], cp.set_index("checkpoint_id")
for k in order:
    task = gold[k]
    g = by_session[task["session_id"]]
    tr = save_transcript(g, task["session_id"])
    for i in task["intents"]:
        row = at.loc[i["checkpoint_id"]] if i.get("checkpoint_id") else None
        rows.append({"task_id": task["task_id"], "intent_id": i["intent_id"], "intent_kind": i["intent_kind"],
                     "text": i["text"], "verbatim_excerpt": i["verbatim_excerpt"], "source_turn": i["source_turn"],
                     "trigger": i["trigger"], "trigger_interrupted": i["trigger_interrupted"],
                     "agent_turn_before (last 1500 chars)": None if row is None else (row.agent_response or "")[-1500:],
                     "matched_user_message": None if row is None else row.real_message, "transcript": tr})
    if len(rows) >= 50:
        break
sheet(rows, "gold_intents.csv", ["ok_atomic", "ok_kind", "ok_position", "ok_trigger", "reason"])

