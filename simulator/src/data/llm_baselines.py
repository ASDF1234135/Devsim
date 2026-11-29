"""§2.9 LLM baselines on a dev sample: persona-only and prompt-based chat model (local server or LLM API).
Uses the same local endpoint as the goal cards (.env). They emit one label, not probabilities,
so report accuracy and the label-distribution gap (JS, nats), next to empirical-frequency sampling.
  python simulator/src/data/llm_baselines.py --n 100
Every call (raw reply, finish_reason, parse error) goes to data/logs/llm_baselines_calls.jsonl.
"""
import argparse, json, os
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
from dotenv import load_dotenv
from anonymize import anon
from llm import chat, extract_json, make_client

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "simulator" / "data"
LABELS = ["no_op", "non_pushback", "correction", "failure_report", "rejection"]
ASK = ("You are a developer working with a coding agent. The agent just finished its turn. What do you do next? "
       "Answer with JSON {\"behaviour\": X}, X one of: no_op (send nothing), non_pushback (send a message without pushing back), "
       "correction (correct the agent), failure_report (report something failed), rejection (reject the work). "
       "Output only the behaviour key: no reasoning, no other keys.")
# far above the ~15-token answer: the model sometimes adds a "reasoning" field anyway, and cut JSON cannot be parsed
MAX_TOKENS = 512


def parse_label(text):
    """(label, None) or ("parse_failed", why)."""
    try: x = extract_json(text)["behaviour"]
    except (ValueError, KeyError, TypeError) as e: return "parse_failed", f"{type(e).__name__}: {e}"
    return (x, None) if x in LABELS else ("parse_failed", f"unknown label: {x!r}")


def state_of(r):
    """What a predictor may see at a checkpoint. Shared with the d3 baseline so they are comparable."""
    return anon(f"Task: {r.first_prompt[:800]}\nYour earlier messages: {r.prefix_user[-1000:]}\n"
                f"Agent turn type: {r.agent_turn_type}\nAgent's replies this turn (end): {r.agent_response[-1200:]}")


def sample(cp, n):
    """The dev checkpoints every model baseline is scored on, and the labelled train rows."""
    dv = cp[(cp.split == "dev") & (cp.behaviour != "unlabeled")].sample(n, random_state=0)
    return dv, cp[(cp.split == "train") & (cp.behaviour != "unlabeled")]


def js(a, b):
    p, q = (np.array([(x == l).sum() for l in LABELS], float) + 0.2 for x in (a, b))
    p, q = p / p.sum(), q / q.sum(); m = (p + q) / 2
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


if __name__ == "__main__":
    assert parse_label('{"behaviour": "no_op"}') == ("no_op", None)
    assert parse_label('```json {"behaviour": "rejection"} ```') == ("rejection", None)
    assert parse_label('{"behaviour": "correction", "reasoning": "extra keys are fine"}') == ("correction", None)
    assert all(parse_label(t)[0] == "parse_failed" for t in (None, '{"behaviour": "no', '{"x": 1}', '{"behaviour": "maybe"}', '[1]'))
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=100); a = ap.parse_args()
    load_dotenv(ROOT / ".env")
    model = os.environ["GOAL_CARD_MODEL"]
    client = make_client()
    cp = pd.read_parquet(D / "processed/checkpoints.parquet")
    persona = pd.read_parquet(D / "raw/SWE-chat/sessions.parquet", columns=["session_id", "user_persona"]).set_index("session_id").user_persona.fillna("Other").replace("", "Other")
    dv, tr = sample(cp, a.n)
    freq = pd.crosstab(tr.agent_turn_type, tr.behaviour, normalize="index").reindex(columns=LABELS, fill_value=0)
    rng = np.random.default_rng(0)
    preds = {"empirical_sample": [rng.choice(LABELS, p=freq.loc[t] / freq.loc[t].sum()) for t in dv.agent_turn_type]}

    (D / "logs").mkdir(exist_ok=True)
    log = (D / "logs/llm_baselines_calls.jsonl").open("w", encoding="utf8")  # one run per file
    failures = Counter()

    def ask(system, user, meta):
        r = chat(client, model=model, temperature=0.7, seed=0, max_tokens=MAX_TOKENS,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_object"})
        choice = r.choices[0]
        extra = choice.message.model_extra or {}  # servers that split off "thinking" return it here
        x, why = parse_label(choice.message.content)
        row = {**meta, "pred": x, "error": why, "finish_reason": choice.finish_reason,
               "completion_tokens": r.usage.completion_tokens if r.usage else None,
               "raw": choice.message.content, "reasoning": extra.get("reasoning_content") or extra.get("reasoning")}
        print(json.dumps(row, ensure_ascii=False), file=log, flush=True)
        if why:
            key = (meta["method"], choice.finish_reason, why.split(":")[0])
            failures[key] += 1
            if failures[key] <= 3:  # a few examples in the job log; all of them are in the jsonl
                print("PARSE FAIL", key, why[:150], "raw=", repr(choice.message.content)[:300], flush=True)
        return x

    for name in ("persona_only", "prompt_based"):
        preds[name] = []
        for i, r in enumerate(dv.itertuples(), 1):
            if name == "persona_only":  # persona is a hindsight session label from the dataset
                system, user = f"{ASK} Your persona: {persona.get(r.session_id, 'Other')}.", "Choose now."
            else:
                system, user = ASK, state_of(r)
            preds[name].append(ask(system, user, {"method": name, "checkpoint_id": r.checkpoint_id, "truth": r.behaviour}))
            if i % 10 == 0: print(name, i, flush=True)

    log.close()
    for (method, finish, kind), n in failures.most_common():
        print(f"failures: method={method} finish_reason={finish} kind={kind} count={n}")
    y = dv.behaviour.to_numpy()
    out = {"n": len(dv), "model": model, "majority_class_acc": float((y == tr.behaviour.mode()[0]).mean())}
    for k, v in preds.items():
        v = np.array(v)
        out[k] = {"accuracy": float((v == y).mean()), "js_to_real": js(y, v), "parse_failed": int((v == "parse_failed").sum())}
    (D / "splits/llm_baselines.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
