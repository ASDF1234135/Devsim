"""§2.9 / §3.1 S0: d3 zero-shot behaviour baseline on the same dev checkpoints and state as llm_baselines.py.

d3 answers one typed `choice` question and returns a probability per option.
  D3_ENDPOINT unset : load the model in this process with transformers (the model card's quickstart)
  D3_ENDPOINT set   : POST <endpoint> in the /v1/systemone format (vLLM, d3_server.py or Semantic Router)
  python simulator/src/data/d3_baseline.py --n 500
Every call goes to data/logs/d3_calls.jsonl; the report to data/reports/d3_baseline.json.
"""
import argparse, json, os, time, urllib.request
from pathlib import Path
import numpy as np, pandas as pd
from dotenv import load_dotenv
from llm import require_consent
from llm_baselines import sample, state_of
from metrics import LABELS, MESSAGE_LABELS, evaluate, table

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "simulator" / "data"
# loading in-process runs the repository's own Python (trust_remote_code), so only reviewed commits are pinned here
REVISIONS = {"vllm-sr/d3-lite": "6c01fba14e74f63b70e1ef442b0b6d1b934339d5",
             "vllm-sr/d3-mini": "df99bf4ca4418bc6908ee68e9b7479af1f3b8800",
             "vllm-sr/d3-flash": "67e03e1bc157961c582ee7c6a35d9b15fada3dec",
             "vllm-sr/d3": "62f07e54c6c3a5ff5f695107377edc43e1a86ea8"}
QUESTION = {"behaviour": {
    "type": "choice",
    "instructions": "The agent just finished its turn and the user replies. What kind of message is it most likely to be?",
    "criteria": {"short_reply": "Send a short reply or anything else",
                 "external_setting": "Ask for git, tests or connecting services",
                 "new_requirement": "Ask for new code or a refactor",
                 "ask_question": "Ask a question to understand something",
                 "debug": "Ask to debug a problem"}}}


def make_decider(model):
    """Returns (decide(state) -> raw response, description of the backend)."""
    url = os.environ.get("D3_ENDPOINT")
    if url:
        require_consent(url)

        def decide(state):
            headers = {"Content-Type": "application/json"}
            if os.environ.get("D3_API_KEY"):
                headers["Authorization"] = f"Bearer {os.environ['D3_API_KEY']}"
            body = json.dumps({"model": model, "state": state, "questions": QUESTION}).encode()
            with urllib.request.urlopen(urllib.request.Request(url, body, headers), timeout=600) as r:
                return json.load(r)
        return decide, {"backend": "http", "endpoint": url, "revision": "set by the server"}

    revision = os.environ.get("D3_REVISION") or REVISIONS.get(model)
    if not revision:
        raise SystemExit(f"no pinned revision for {model}: review its code, then set D3_REVISION to that commit")
    from transformers import AutoModel  # only this backend needs torch
    m = AutoModel.from_pretrained(model, revision=revision, trust_remote_code=True)
    return (lambda state: m.system_one(state=state, questions=QUESTION)), {"backend": "transformers", "revision": revision}


def read_answer(response):
    """(probabilities in LABELS order, None) or (None, why). `completed` is not asked, so it gets 0."""
    try:
        a = response["answers"]["behaviour"]
        if "error" in a:
            return None, f"{a['error']}: {a.get('message', '')}"
        p = np.array([a["probabilities"][label] if label in MESSAGE_LABELS else 0.0 for label in LABELS], float)
    except (KeyError, TypeError, ValueError) as e:
        return None, f"unexpected response: {type(e).__name__}: {e}"
    if not (np.isfinite(p).all() and (p >= 0).all() and p.sum() > 0):
        return None, f"invalid probabilities: {p.tolist()}"
    return p / p.sum(), None


def self_check():
    probs = {label: 1 / len(MESSAGE_LABELS) for label in MESSAGE_LABELS}
    p, why = read_answer({"answers": {"behaviour": {"probabilities": probs}}})
    assert why is None and p[LABELS.index("completed")] == 0 and abs(p.sum() - 1) < 1e-9
    assert read_answer({"answers": {"behaviour": {"error": "max_length_exceeded"}}})[0] is None
    assert read_answer({"answers": {"behaviour": {"probabilities": {"completed": 1.0}}}})[0] is None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500, help="same sample as llm_baselines.py for the same n")
    a = ap.parse_args()
    load_dotenv(ROOT / ".env")
    model = os.environ.get("D3_MODEL") or "vllm-sr/d3-mini"
    cp = pd.read_parquet(D / "processed/checkpoints.parquet")
    dv, _ = sample(cp, a.n)
    decide, backend = make_decider(model)

    (D / "logs").mkdir(exist_ok=True)
    P, kept, tokens, t0 = [], [], [], time.time()
    with (D / "logs/d3_calls.jsonl").open("w", encoding="utf8") as log:
        for i, r in enumerate(dv.itertuples(), 1):
            response = decide(state_of(r))  # transport and load errors abort the run on purpose
            p, why = read_answer(response)
            usage = response.get("usage") or {}
            print(json.dumps({"checkpoint_id": r.checkpoint_id, "truth": r.behaviour, "error": why, "usage": usage,
                              "answer": (response.get("answers") or {}).get("behaviour")}, ensure_ascii=False),
                  file=log, flush=True)
            kept.append(p is not None)
            if p is None:
                if len(kept) - sum(kept) <= 3:
                    print("NO ANSWER", r.checkpoint_id, why[:300], flush=True)
            else:
                P.append(p); tokens.append(usage.get("input_tokens", 0))
            if i % 50 == 0:
                print(f"{i}/{len(dv)} answered={sum(kept)} {time.time() - t0:.0f}s", flush=True)
    if not P:
        raise SystemExit("d3 answered nothing; see data/logs/d3_calls.jsonl")

    answered = dv[np.array(kept)]  # the frequency baselines are scored on these same rows
    out = {"model": model, **backend, "requested": len(dv), "answered": int(sum(kept)),
           "median_input_tokens": float(np.median(tokens)), "seconds": round(time.time() - t0, 1),
           **evaluate(cp, answered, {"d3_zero_shot": np.array(P)})}
    (D / "reports").mkdir(exist_ok=True)
    (D / "reports/d3_baseline.json").write_text(json.dumps(out, indent=1))
    print(table(out))


if __name__ == "__main__":
    self_check()
    main()
