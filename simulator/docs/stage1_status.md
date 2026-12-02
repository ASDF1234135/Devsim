# Stage 1 (data preparation): progress overview

As of 2026-12-02. Plan: `plan/simulator_plan.md` v0.8, pass criteria in §2.11.
Numbers come from the files currently in `simulator/data/` ([layout](data_layout.md)).

## Verdict

**Stage 1 has not passed yet.** The data pipeline and all behaviour baselines are in place, but on 2026-12-02 the
behaviour labels and the checkpoint definition changed (see below), so the turn database and every number on this
page must be regenerated. After that, what remains is mostly quality checks, full goal-card generation, the
reproduction run and a few decisions.

## Changed on 2026-12-02 (not yet re-run)

- **Labels:** `completed`, `short_reply`, `external_setting`, `new_requirement`, `ask_question`, `debug`, grouped
  from SWE-chat's `prompt_intent` (plan §2.2). They replace the `prompt_pushback` labels.
- **Turns:** a turn is one agent response plus the user action after it. The opening message has no checkpoint
  (it stays in the prefix and `first_prompt`).
- **Interruptions:** only the exact markers count (`[Request interrupted by user]`, `... for tool use]`, a whole
  `<turn_aborted>` block). They are not turns; they set `interrupted` on the next user action (true after agent
  output, false after the user's own prompt or queued message). 1,500-session sample: 455 of 12,477 checkpoints.
- **Last turn:** kept with `is_last = true` and label `completed`, but left out of behaviour scoring (`labelled()`).
  The no-reply baselines still use it.
- **Baselines:** models are asked only the five message labels, since scored rows are always replies;
  `completed` gets probability 0. `stage1_report.json` adds scored, unlabeled and interrupted counts per split.
- **Goal cards:** version 3. The transcript marks a user message that stopped the agent. The version-2 pilot
  files in `data/cards/` must be moved away before `goal_cards.py` will run.
- **To do:** re-run `hpc/stage1_data.sh` (from `build_turns.py` on), then `stage1_models.sh` and `stage1_d3.sh`.
  The baseline, label-coverage and goal-card numbers below are from the old version; the gold does not depend on them.

## Pass criteria (§2.11)

| Deliverable | Status | Where it stands |
|---|---|---|
| Behaviour labels | 🟡 recount | Harness-written rows removed. Coverage must be recounted for the new labels (local count: 1,269 of 188,908 real user messages, 0.7%, have no intent). The labels are SWE-chat's own LLM-made ones, unverified |
| Turn database and splits | 🟡 rebuild | Must be rebuilt for `interrupted` and `is_last`. Last build: no repo or developer spans splits; the mapped sessions are excluded; turn-type counts recorded. Splits are not yet frozen and versioned (§2.7) |
| Hidden-state goal cards | 🔴 not met | Pilot only; no human spot check of the new format |
| Example bank | 🟡 partly | Train only, deduplicated, regex-masked. Label quality not quantified; persona labels not spot-checked |
| Task mapping and gold | 🟡 partly | 41 tasks mapped (plan expects 48), 302 intents. No spot check, no trigger-condition field |
| Baselines and floor | 🔴 re-run | All baselines ran on the old labels and must be re-run. Discriminator floor is preliminary; no developer-level intervals |
| Reproduction check (3–5 tasks) | 🔴 not started | Needs a container runtime and agent API access |

The plan also asks for numeric pass thresholds to be set in advance. **None are set yet.**

## What is built

| Item | Current numbers |
|---|---|
| Data | SWE-chat and SWE-Together at pinned revisions |
| Turn database | 162,775 checkpoints from 17,658 sessions (before `interrupted` and `is_last`) |
| Splits (checkpoints) | train 113,336 · dev 24,286 · test 24,286 · SWE-Together overlap 867 |
| Example bank | 87,020 train rows, plus message-length statistics |
| SWE-Together gold | 41 tasks: 20 live-dev, 21 live-test |
| Time model v0 | Median user latency 84 s; median agent turn 82 s |
| Leave-one-agent-out | Row counts recorded for Claude Code, Codex and OpenCode; fold files not built |

## Baselines (old labels, superseded)

500 dev checkpoints, same rows for every method. Lower is better for log loss and JS gap (nats, within turn type).
Real-vs-real floor at this sample size: **JS 0.0123** (95% range 0.0068–0.0207).

| Method | Accuracy | Log loss | JS gap |
|---|---|---|---|
| Always the most common label | 0.436 | — | 0.2388 |
| Overall label frequencies | 0.436 | 1.300 | 0.0155 |
| **Label frequencies by turn type** | 0.428 | **1.281** | **0.0113** |
| Random sampling by turn type | 0.330 | — | 0.0180 |
| d3-mini, zero-shot | 0.386 | 1.448 | 0.0455 |
| Qwen3.5-9B, prompt-based | 0.314 | — | 0.0338 |
| Qwen3.5-9B, persona only | 0.160 | — | 0.3999 |

- **The bar for Stage 2 is turn-type frequency.** No model beats it on log loss or JS gap.
- **d3-mini** answered all 500, but picked `non_pushback` 416 times (true count 218) and `correction` 5 times
  (true count 155). Its calibration error is 0.125 against 0.037 for turn-type frequency, so calibration (S2) is
  worth testing. This does not show that calibration will close the gap.
- **All labelled dev (24,286):** turn-type frequency has log loss 1.263 and JS gap 0.0043 (floor 0.0024).
- **No-reply only:** log loss 0.436 by turn type, 0.446 at the overall rate.
- **Discriminator floor:** two developers' messages are told apart with accuracy 0.89, AUC 0.95. Character
  n-grams only, no length matching.

## Goal cards (new source-tagged format, Qwen3.5-9B)

| | dev | train |
|---|---|---|
| Sessions attempted | 50 | 50 |
| Card produced | 49 | 47 |
| Passed the leakage audit | 36 | 38 |
| Failed the leakage audit | 13 | 9 |
| Needed a retry | 17 | 20 |
| Too long for the context | 0 | 0 |
| Cards with no private facts | 14 | 20 |

- 74 of 100 pass, against 86 with the old format. The prompt, format and retry rules all changed, so the cause of
  the drop is not known.
- 83 of 260 private facts cite the first message, although the prompt says not to restate it.
- 245 facts are `in_head`, 15 `privately_retrievable`, none `in_repo`.
- **Quality has not been reviewed.** The old-format review found agent findings credited to the user in 9 of 14.
- Full train + dev is about 14,600 sessions.

## Known limitations

1. **Silence is under-counted:** checkpoints are cut at user prompts, so `completed` only happens at a session's end.
   This affects every no-reply number and baseline.
2. **451 sessions have no user prompt** and each still adds one `completed`.
3. **Slash-command entries are removed whole**, even when the user typed text with them.
4. **`no_op` rate differs by split:** dev 15.5%, train 9.9%, test 10.9%.
5. **Masking is regex only**; names in free text survive.
6. **Intervals:** model-score comparisons have no developer-level bootstrap.
7. **Labels lost pushback:** the new labels say what a message asks for, not whether the user corrected or
   rejected the agent. The `prompt_pushback` column is still kept in the checkpoints.
8. **Older report formats:** `stage1_report.json` and `d3_baseline.json` on disk predate the shared scoring.
   `reports/baseline_comparison.json` has the current numbers.

## Next steps, in order

0. Re-run the data, model and d3 jobs for the new labels and turn fields. 
1. Review a sample of the new goal cards by hand; check the audit failures and first-message facts.
2. Decide on limitations 1–3, then freeze and version the splits. Changing the turn database later means
   rebuilding the example bank, cards and baselines.
3. Set the pass thresholds before looking at any Stage 2 result.
4. Generate the full goal-card set.
5. Spot-check the gold intents and persona labels; look into the 7 unmapped tasks.
6. Run the 3–5 task SWE-Together reproduction.
7. Add developer-level intervals and a length-matched discriminator floor.
