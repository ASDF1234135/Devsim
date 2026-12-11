# Stage 1 (data preparation): progress overview

As of 2026-12-07. Plan: `plan/simulator_plan.md` v0.8; pass thresholds in §2.11 (set 2026-12-07, before any Stage 2
result). Numbers come from the files in `simulator/data/` ([layout](data_layout.md)), built from turn database v1.

## Verdict

**Stage 1 has not passed yet.** The turn database is frozen (v1), the baselines are re-run on the new labels with
developer-level intervals, and the length-matched discriminator floor is in. What remains: fix and scale the goal
cards, three hand checks, and the reproduction run.

## Pass thresholds (§2.11)

Scored rows are checkpoints with one of the five message labels that are not a session's last turn.

| Deliverable | Threshold | Now | Status |
|---|---|---|---|
| Behaviour labels | Unlabeled under 2% of scored rows in every split; labels used as given, not hand-checked | train 1.1%, dev and test about 0% | ✅ met |
| Turn database and splits | No developer or repo shared between splits | None shared; frozen as v1 ([versions](turn_db_versions.json)) | ✅ met |
| | ≥ 300 scored rows per turn type in dev and test, else merge or mark | `submits_plan` has 207 (dev) and 358 (test): **marked too little data** (§2.6) | ✅ met by marking |
| Goal cards | ≥ 90% pass the leakage audit; ≤ 10% of 25 hand-checked cards (plus every failure) have a wrongly credited or leaked fact | Version-5 pilot: 91 of 100 pass the audit, but the hand check found a wrong item in 13 of 25 passing cards (unsupported facts, wrong sources). Re-pilot with Qwen3.5-27B | 🔴 not met |
| Example bank | No names, keys or private paths in 100 hand-checked messages | Round 1: 4 of 100 had a name or handle; four masking patterns added and the bank rebuilt. Round 2 (new 100) pending | 🟡 round 2 |
| Task mapping and gold | 45 tasks mapped; ≥ 90% of about 50 hand-checked intents correct | Round 1: 46 of 67 intents fully right (50 without the type column, which coverage does not use). Most errors are agent turn types, e.g. "all tests pass" typed as `reports_error` | 🔴 not met |
| Baselines and floor | Same rows for every baseline, developer-level intervals, length-matched discriminator floor | All done | ✅ met |
| Reproduction | ≥ 3 SWE-Together tasks run end to end, scores in its reported range | Not started; needs a container runtime and agent API access | 🔴 not started |

## Decisions (2026-12-07, recorded in plan §2.3, §2.5, §2.6)

1. `completed` (`no_op`) is a session's last agent response. Silence mid-session cannot be observed, so these
   rows are left out of scoring, the few-shot banks and fine-tuning data; only the no-reply baselines use them.
2. The 451 sessions with no user prompt each give one such last turn, handled the same way.
3. Slash-command rows are removed whole; interruptions are kept only as the `interrupted` flag.
4. The labels say what a message asks for, not whether the user pushed back; accepted for v1.
5. Dev/test evaluation uses the dataset labels as given; there is no hand-checked label subset.
6. `submits_plan` is marked too little data rather than merged: kept in the weighted totals, its own results
   reported without a pass/fail verdict.
7. Only 45 SWE-Together tasks overlap with SWE-chat; the 3 more expected earlier were not found.

## What is built (turn database v1)

| Item | Numbers |
|---|---|
| Data | SWE-chat and SWE-Together at pinned revisions (in [turn_db_versions.json](turn_db_versions.json)) |
| Turn database | 162,775 checkpoints from 17,968 sessions |
| Splits (checkpoints) | train 113,318 · dev 24,283 · test 24,282 · SWE-Together overlap 892 |
| Scored rows | train 101,401 · dev 20,651 · test 21,074 · overlap 845 |
| Interrupted share | train 3.3% · dev 4.3% · test 2.8% |
| Example bank | 76,212 train messages: non-last turns only, deduplicated, regex-masked; plus length statistics |
| SWE-Together gold | 45 tasks (22 live-dev, 23 live-test), 312 intents |
| Time model v0 | Median user latency 84 s; median agent turn 82 s |
| Leave-one-agent-out | Row counts for Claude Code, Codex and OpenCode; fold files not built |

## Baselines (new labels)

Lower is better for log loss and JS gap (nats, within turn type). Intervals resample whole developer/repo groups
(1,000 times); "vs best" is the 95% interval of (method − label frequencies by turn type).

**All scored dev rows (20,651; 163 groups).** Real-vs-real JS floor at this size: 0.0031 (0.0010–0.0063).

| Method | Accuracy | Log loss | JS gap | Log loss vs best |
|---|---|---|---|---|
| **Label frequencies by turn type** | 0.252 | **1.576** | **0.0033** | — |
| Overall label frequencies | 0.243 | 1.590 | 0.0066 | +0.009 to +0.019 |
| Always the most common label | 0.243 | — | 0.3891 | — |

**500 dev rows, same rows for every model (105 groups).** JS floor at this size: 0.0169 (0.0081–0.0281).

| Method | Accuracy | Log loss | JS gap | JS gap vs best |
|---|---|---|---|---|
| **Label frequencies by turn type** | 0.276 | **1.557** | **0.0051** | — |
| Random sampling by turn type | 0.204 | — | 0.0108 | +0.002 to +0.023 |
| d3-mini, zero-shot | 0.256 | 1.943 | 0.0591 | +0.036 to +0.075 |
| Qwen3.5-9B, prompt-based | 0.222 | — | 0.1074 | +0.078 to +0.143 |
| Qwen3.5-9B, persona only | 0.268 | — | 0.3506 | +0.306 to +0.377 |

- **The bar for Stage 2 is label frequencies by turn type.** Every model is reliably worse: all intervals vs best
  exclude zero, on the worse side.
- d3-mini's calibration error is 0.31, so calibration (S2) is worth testing; this does not show it will close the gap.
- **No-reply (last turn) on dev:** log loss 0.425 by turn type, 0.437 at the overall rate.

**Discriminator floor** (two developers' messages, character n-grams, 50 pairs of 80 eligible developers):

| | Accuracy | AUC | Length-only accuracy |
|---|---|---|---|
| **Length-matched (the §3.9 bar)** | **0.885** (p10–p90 0.81–0.97) | 0.955 | 0.47 |
| Unmatched | 0.890 | 0.953 | 0.61 |

Matching length removes the length signal (0.61 → 0.47) but barely moves the floor, so developers differ in style,
not just length.

## Goal cards (version 3 pilot, Qwen3.5-9B)

| | dev | train |
|---|---|---|
| Sessions attempted | 50 | 50 |
| Card produced | 45 | 47 |
| Passed the leakage audit | 35 | 41 |

76 of 100 pass, under the 90% threshold. The earlier format review found agent findings credited to the user in 9
of 14 cards. Full train + dev is about 14,600 sessions.

**Version 4 (2026-12-07, pilot run 2026-12-08):** no fact holder and no intervention conditions; identifiers
(backtick spans, paths, file names, code tokens) are exempt from the leak check; the prompt forbids copying wording
from later messages. Result: 91 cards made, 80 of 100 pass. No card for 9: 5 put a later requirement in the
constraints, 3 overflowed the 65,536-token context, 1 returned broken JSON.

**Version 5 (2026-12-08):** the leak window is 50 characters (30 flagged common short phrases such as
"commit and push"); a constraint the model attributes to a later message is moved to the private facts instead of
rejecting the card; the context window is 131,072 tokens (one pilot session, about 243k tokens, still will not fit).
Pilot: 97 cards made, 91 of 100 pass (dev 46, train 45). Of the 9 failures, 6 still copy a later message after 3
tries and 3 overflowed, because the job still used a 65,536-token window; rerunning with 131,072 retries only those
3. 77 of 368 private facts cite the first message, which the prompt forbids; the hand check should look at these.

## Hand checks, round 1 (2026-12-10)

Filled sheets: `data/checks/round1_2026-12-10/`.

- **Goal cards:** 13 of 25 passing cards have at least one wrong item: facts the cited message does not support,
  questions written as preferences, agent proposals credited to the user, constraints not in the first message. The
  leak audit cannot see these. The 32 first-message facts were all judged fine. Next: a larger model (Qwen3.5-27B).
- **Masking:** 4 of 100 failed: a dash-encoded home path (`-Users-alex-`), an Apple signing identity with a full
  name, a handle inside a home path, a `user@Name-MacBook-Pro` shell prompt. All four patterns are now masked, and a
  home path keeps only its last two parts. Round 2 uses 100 new messages.
- **Gold intents:** 14 of 60 judged triggers are wrong, mostly turns where the agent reports success ("all tests
  pass", "Committed!") typed as `reports_error` or `ordinary_progress`. The cause is our turn-type rules
  (`build_turns.py`), which every behaviour score is grouped by. 10 intent types (SWE-Together's) and 3 atomic or
  position errors are SWE-Together's own. 7 triggers could not be judged: 3 slash commands, 1 skill-injected text, 2
  non-verbatim excerpts, 1 agent turn with tools but no text.
- **`interrupted`:** not hand-checked; it comes from the harness's own exact markers.

## Known limitations

1. **Masking is regex only**; a name inside ordinary text still survives.
2. **Labels are unverified**: SWE-chat's own LLM-made labels, used as given; label noise cannot be estimated.
3. **`completed` rate differs by split:** dev 15.0%, test 13.2%, train 9.5%.
4. **755 `unlabeled` messages** remain in the example bank.
5. **Leave-one-agent-out fold files** are not built.

## Next steps, in order

1. Decide the agent turn types (proposal: `asks_question` from an ask tool or a closing "?", plan submissions
   included; `large_edit`; everything else `ordinary_progress`), then rebuild the turn database as v2.
2. Round-2 masking check on 100 new messages.
3. Goal-card pilot with Qwen3.5-27B, then a second card hand check.
4. Re-check the gold triggers after the turn-type change.
5. Generate the full goal-card set.
6. Run the 3–5 task SWE-Together reproduction.
