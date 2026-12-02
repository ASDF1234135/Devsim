"""Pass 2 (§2.3, §2.6): one checkpoint per agent turn.

Segmentation: a segment is everything the agent did after user prompt k (or session start) up to the next
user_prompt. The checkpoint sits at the segment end; real_action = the next user prompt, or no_op when the
session ends (behaviour "completed", is_last = True; scoring leaves these out). A session's opening prompt
gets no checkpoint: it is only in prefix_user and first_prompt. Interruption markers are not turns: they set
interrupted on the checkpoint whose segment they fall in.
shortcut: no mid-segment checkpoints, so silence only appears at session end; upgrade when
queue-op/idle-gap based turn ends are needed for the silence rate.
"""
import json, re
from pathlib import Path
import pandas as pd

D = Path(__file__).resolve().parents[2] / "data"
EDIT = {"Edit", "Write", "MultiEdit", "NotebookEdit", "apply_patch", "str_replace_editor", "write", "edit"}
ERR = re.compile(r"\b(error|traceback|failed|exception|FAIL|not found)\b", re.I)
DONE = re.compile(r"\b(done|complete[d]?|implemented|finished|all set|ready for review)\b", re.I)
QUEUE_OPS = ("user_prompt_enqueued", "user_prompt_delivered", "user_prompt_discarded")
PREFIX_USER_N, PREFIX_CHARS = 6, 1500
# v1 behaviour label: SWE-chat's own prompt_intent, grouped; no tagger of ours
INTENT_TO_BEHAVIOUR = {"other": "short_reply", "git": "external_setting", "test": "external_setting",
                       "connect": "external_setting", "refactor": "new_requirement", "create new code": "new_requirement",
                       "understand": "ask_question", "debug": "debug"}

# Harness-written rows stored as user_prompt; they are not user behaviour (§2.5 cleaning).
INJECTED = re.compile(r"^\s*(<command-(name|message)>|<local-command|<environment_context>|"
                      r"<subagent_notification>|<task-notification>|<codex_internal_context|# AGENTS\.md instructions|"
                      r"Another Claude session se|This session is being continued|>>> |<system-reminder>)")
IMAGE_ONLY = re.compile(r"^(\s*\[Image[^\]]*\])+\s*$")
REVIEW_BOT = "The following is the Codex agent history"  # automated approval-review sessions: no human user
# The only interruption markers: whole-row matches, never substrings. Codex's <turn_aborted> is always a whole
# <turn_aborted>...</turn_aborted> block with a fixed sentence inside.
INTERRUPTS = {"[Request interrupted by user]", "[Request interrupted by user for tool use]"}
ABORTED = re.compile(r"^<turn_aborted>(?:(?!</?turn_aborted>).)*</turn_aborted>$", re.S)
AGENT_ROWS = {"tool_result", "assistant_response", "assistant_thinking", "tool_use"}


def is_interrupt(text):
    t = text.strip() if isinstance(text, str) else ""  # content can be None or NaN on non-text rows
    return t in INTERRUPTS or bool(ABORTED.match(t))


def is_injected(text):
    return (not text or not text.strip() or is_interrupt(text)
            or bool(INJECTED.match(text) or IMAGE_ONLY.match(text)))


def turn_type(f):  # priority order matters; mechanical per §2.6
    if f["plan_submitted"]: return "submits_plan"
    if f["ends_with_question"]: return "asks_question"
    if f["test_failed"]: return "reports_error"
    if f["claims_completion"]: return "claims_completion"
    if f["n_edits"] >= 5: return "large_edit"
    return "ordinary_progress"


def session_checkpoints(g):
    g = g.sort_values("turn_number")
    # a marker right after agent output = the user stopped the agent; after user_prompt/queue_operation = the
    # user stopped their own just-sent prompt
    marker = (g.turn_type == "user_prompt") & g.content.map(is_interrupt)
    cuts = g.turn_number[marker & g.turn_type.shift().isin(AGENT_ROWS)].to_numpy()
    qops = g[g.turn_type == "queue_operation"]
    g = g[g.turn_type != "queue_operation"]
    prompts = g[g.turn_type == "user_prompt"].content.fillna("")
    if prompts.str.lstrip().str.startswith(REVIEW_BOT).any(): return []
    g = g.drop(prompts.index[prompts.map(is_injected)])
    if g.empty: return []
    up = g.index[g.turn_type == "user_prompt"].tolist()
    pos = {i: k for k, i in enumerate(g.index)}
    rows, hist, edits_seen = [], [], 0
    bounds = [None] + up + [None]  # segment k: after bounds[k], before bounds[k+1]
    for k in range(len(bounds) - 1):
        lo = pos[bounds[k]] + 1 if bounds[k] is not None else 0
        hi = pos[bounds[k + 1]] if bounds[k + 1] is not None else len(g)
        seg = g.iloc[lo:hi]
        if bounds[k] is None and seg.empty:  # session opens with a prompt: no checkpoint, but keep the prompt
            if bounds[k + 1] is not None: hist.append(g.loc[bounds[k + 1], "content"] or "")
            continue
        asst = seg[seg.turn_type == "assistant_response"]
        last_resp = (asst.content.iloc[-1] or "") if len(asst) else ""
        tools = seg[seg.turn_type == "tool_use"]
        res = seg[seg.turn_type == "tool_result"]
        n_edits = int(tools.tool_name.isin(EDIT).sum())
        edits_seen += n_edits
        think = seg[seg.turn_type == "assistant_thinking"]
        f = {
            "ends_with_question": last_resp.rstrip().endswith("?") or last_resp.rstrip().endswith("？"),
            "wrote_files": n_edits > 0, "n_edits": n_edits, "n_tools": len(tools),
            "plan_submitted": bool((tools.tool_name == "ExitPlanMode").any()),
            "test_failed": bool(len(res) and res.content.fillna("").tail(3).map(lambda c: bool(ERR.search(c))).any()
                                 and tools.command.fillna("").str.contains("test|pytest|npm|cargo|go ", regex=True).any()),
            "claims_completion": bool(DONE.search(last_resp[-400:])),
            "diff_chars": int(tools[tools.tool_name.isin(EDIT)].input_chars.sum()),
        }
        nxt = g.loc[bounds[k + 1]] if bounds[k + 1] is not None else None
        t_end = seg.timestamp.dropna().max() if seg.timestamp.notna().any() else (
            g.loc[bounds[k], "timestamp"] if bounds[k] is not None else pd.NaT)
        t_start = g.loc[bounds[k], "timestamp"] if bounds[k] is not None else pd.NaT
        tn_lo = g.loc[bounds[k], "turn_number"] if bounds[k] is not None else -1
        tn_hi = nxt.turn_number if nxt is not None else 1e18
        q = qops[(qops.turn_number > tn_lo) & (qops.turn_number < tn_hi)]
        rows.append({
            "session_id": g.session_id.iloc[0], "idx": len(rows),
            "prefix_user": json.dumps([h[:PREFIX_CHARS] for h in hist[-PREFIX_USER_N:]], ensure_ascii=False),
            "agent_response": "\n\n".join(asst.content.dropna()),  # every reply in the turn, uncut
            "agent_thinking_snippet": (think.content.iloc[-1] or "")[:300] if len(think) else "",
            "tools_used": json.dumps(tools.tool_name.value_counts().to_dict()),
            "files_touched": json.dumps(sorted(set(tools.file_path.dropna()))[:20]),
            "first_write_seen": edits_seen > 0,
            **f, "agent_turn_type": turn_type(f),
            "real_action": "no_op" if nxt is None else "message",
            "is_last": nxt is None,
            "interrupted": bool(((cuts > tn_lo) & (cuts < tn_hi)).any()),
            "real_message": None if nxt is None else nxt.content,
            "behaviour": "completed" if nxt is None else INTENT_TO_BEHAVIOUR.get(nxt.prompt_intent, "unlabeled"),
            "prompt_intent": None if nxt is None else nxt.prompt_intent,
            "prompt_pushback": None if nxt is None else nxt.prompt_pushback,
            "agent_turn_s": (t_end - t_start).total_seconds() if pd.notna(t_end) and pd.notna(t_start) else None,
            "user_latency_s": (nxt.timestamp - t_end).total_seconds() if nxt is not None and pd.notna(nxt.timestamp) and pd.notna(t_end) else None,
            "queued_msgs": int((q.queue_op_subtype == "user_prompt_enqueued").sum()),
            "first_prompt": hist[0] if hist else "",  # never the reply being predicted
        })
        if nxt is not None: hist.append(nxt.content or "")
    return rows


if __name__ == "__main__":
    assert is_interrupt(" [Request interrupted by user for tool use]\n") and is_interrupt("<turn_aborted>\nThe user interrupted.\n</turn_aborted>")
    assert not is_interrupt("[Request interrupted by user] but also fix the tests") and not is_interrupt("<turn_aborted>")
    assert not is_interrupt("Exit code 137\n[Request interrupted by user for tool use]")
    assert is_injected("[Request interrupted by user]") and is_injected("[Image: image/png]") and is_injected("<command-name>/exit</command-name>")
    assert not is_injected("yes") and not is_injected("[Image: image/png] why is this broken?")
    def _check(kinds):  # rows are (turn_type, content)
        return session_checkpoints(pd.DataFrame([{"session_id": "s", "turn_number": i, "turn_type": k, "content": t,
            "tool_name": None, "file_path": None, "command": None, "input_chars": 0, "queue_op_subtype": None,
            "prompt_pushback": None, "prompt_intent": None, "timestamp": pd.NaT} for i, (k, t) in enumerate(kinds)]))
    one = _check([("user_prompt", "p1"), ("assistant_response", "a1")])
    assert len(one) == 1 and one[0]["first_prompt"] == "p1" and one[0]["real_action"] == "no_op"
    assert one[0]["behaviour"] == "completed" and one[0]["is_last"] and not one[0]["interrupted"]
    two = _check([("user_prompt", "p1"), ("assistant_response", "a1"), ("user_prompt", "p2")])
    assert two[0]["first_prompt"] == "p1" and two[0]["real_message"] == "p2" and json.loads(two[0]["prefix_user"]) == ["p1"]
    assert two[0]["behaviour"] == "unlabeled" and not two[0]["is_last"] and two[1]["is_last"]
    multi = _check([("user_prompt", "p1"), ("assistant_response", "a1?"), ("tool_use", None), ("assistant_response", "x" * 9000)])
    assert multi[0]["agent_response"] == "a1?\n\n" + "x" * 9000 and not multi[0]["ends_with_question"]
    pre = _check([("assistant_response", "a0"), ("user_prompt", "p1")])
    assert pre[0]["first_prompt"] == "" and pre[1]["first_prompt"] == "p1"
    # marker after agent output: folded into the next user action as interrupted, not a turn of its own
    cut = _check([("user_prompt", "p1"), ("tool_use", None), ("tool_result", "r"), ("user_prompt", "[Request interrupted by user for tool use]"),
                  ("user_prompt", "p2"), ("assistant_response", "a2")])
    assert len(cut) == 2 and cut[0]["interrupted"] and cut[0]["real_message"] == "p2" and not cut[1]["interrupted"]
    own = _check([("user_prompt", "p1"), ("user_prompt", "[Request interrupted by user]"), ("user_prompt", "p2"), ("assistant_response", "a2")])
    assert not any(r["interrupted"] for r in own) and own[0]["real_message"] == "p2"
    queued = _check([("user_prompt", "p1"), ("assistant_response", "a1"), ("queue_operation", None),
                     ("user_prompt", "<turn_aborted>\nstopped\n</turn_aborted>"), ("user_prompt", "p2")])
    assert not queued[0]["interrupted"] and queued[0]["real_message"] == "p2"
    c = pd.read_parquet(D / "interim/conv_slim.parquet")
    out = []
    for sid, g in c.groupby("session_id", sort=False):
        out += session_checkpoints(g)
    cp = pd.DataFrame(out)
    cp["checkpoint_id"] = cp.session_id + "#t" + cp.idx.astype(str)
    (D / "processed").mkdir(parents=True, exist_ok=True)
    cp.to_parquet(D / "processed/checkpoints.parquet", index=False)
    print(cp.shape, cp.agent_turn_type.value_counts().to_dict(), cp.real_action.value_counts().to_dict())
