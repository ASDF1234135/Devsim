# Running Stage 1 on a Slurm HPC

Data comes from Hugging Face at pinned revisions (`src/data/fetch.py`). Code travels by git or copy
(`simulator/src`, `simulator/hpc`, `simulator/requirements.txt`, `.env.example`). Never copy `.env` into git.

## Setup (login node, repo root)

```bash
python3 -m venv .venv && source .venv/bin/activate     # Python 3.10+
pip install -r simulator/requirements.txt
export HF_TOKEN=...                                    # account that accepted the SWE-chat terms
cp .env.example .env
```

- **Storage:** raw data plus outputs take about 8 GB. If home is small, put the data on scratch first:
  `mkdir -p $SCRATCH/sim_data && ln -s $SCRATCH/sim_data simulator/data`.
  Do the same for the model cache with `export HF_HOME=$SCRATCH/hf`.
- **Privacy:** SWE-chat is gated and contains user-written text. Keep the data directory readable only by you
  (`chmod 700`).
- **Slurm:** add your `--partition` / `--account` lines to both job scripts.

## 1. Data steps (CPU)

```bash
sbatch simulator/hpc/stage1_data.sh
```

## 2. Model steps (GPU)

Install vLLM (`pip install vllm`, matching your cluster's CUDA). In `.env` set:

- `GOAL_CARD_MODEL`: the Hugging Face id of the model to serve (an Ollama tag such as `qwen3.5:latest` will not work).
- `VLLM_MAX_LEN=131072` and `CARD_WORKERS=8` (see `.env.example`). Goal cards read the whole conversation, uncut.
  Estimated share of sessions that fit (about 3.5 chars per token): 16k 88%, 32k 95%, 64k 98%, 128k 99%.
  Longer windows need more GPU memory; lower either value if the server runs out. Sessions that do not fit are
  logged as `context_overflow` and retried on the next run, e.g. with a larger window. Remove the old
  `GOAL_CARD_MAX_INPUT_CHARS` line; it is no longer read.
- `GOAL_CARD_REASONING_EFFORT=` (empty). If the model "thinks" by default, turn that off with the server flag your
  vLLM version supports, via `VLLM_EXTRA_ARGS`; otherwise cards fail to parse.

```bash
sbatch simulator/hpc/stage1_models.sh                   # pilot: 50 cards per split
```

Check the pass and parse-failure counts in the log and read some cards before the full run:

```bash
CARD_LIMIT=0 sbatch simulator/hpc/stage1_models.sh      # all dev + train; rerun to resume
```

Delete `simulator/data/cards/goal_cards_*.jsonl` after changing model or prompt: resume skips existing sessions.
Cards made with an older prompt version stop the script, so move or delete them first. Keep
`GOAL_CARD_MAX_TOKENS=1500` in `.env`: the source-tagged format is longer.

### Using a hosted LLM API instead of vLLM

No GPU job is needed; run the scripts directly. In `.env` set `GOAL_CARD_BASE_URL` (an OpenAI-compatible
endpoint), `GOAL_CARD_MODEL`, `GOAL_CARD_API_KEY` and `ALLOW_REMOTE_DATA=1`, leaving
`GOAL_CARD_REASONING_EFFORT` empty unless the API supports it.

```bash
python simulator/src/data/goal_cards.py --split dev --limit 50 --workers 8
python simulator/src/data/llm_baselines.py --n 500
```

**Before setting `ALLOW_REMOTE_DATA=1`:** this sends gated SWE-chat conversations (masked by regex only) to the
provider. Check the dataset's access terms and the provider's retention policy. Full-conversation cards over all
dev and train sessions are also a large paid-token bill; estimate it from the pilot's `prompt_tokens`.

Parameters an API rejects (`temperature`, `seed`, `response_format`, `reasoning_effort`, or `max_tokens` in
favour of `max_completion_tokens`) are adjusted automatically and recorded in each card's `endpoint_adjustments`.

## 3. d3 zero-shot baseline (GPU)

One-time setup on the login node, then pre-download the pinned model if compute nodes are offline:

```bash
module load miniforge3
conda create -y -n devsim-d3 python=3.12
conda activate devsim-d3
pip install -r simulator/requirements-d3.txt
HF_HOME=/path/to/your/scratch/huggingface hf download vllm-sr/d3-mini --revision df99bf4ca4418bc6908ee68e9b7479af1f3b8800
```

```bash
D3_MODEL=vllm-sr/d3-lite BASELINE_N=50 sbatch simulator/hpc/stage1_d3.sh    # smoke test first
sbatch simulator/hpc/stage1_d3.sh                                          # d3-mini, 500 checkpoints
```

- It uses the same dev checkpoints and the same state text as the prompt-based LLM baseline for equal `--n`.
- Report: `simulator/data/reports/d3_baseline.json` (log loss, Brier, accuracy, macro-F1, ECE, distribution gap,
  next to the empirical-frequency baseline on the same rows). Each run overwrites it, so copy it before running
  another size. Calls: `simulator/data/logs/d3_calls.jsonl`.
- Loading in-process runs Python code from the model repository (`trust_remote_code`). Revisions are pinned in
  `d3_baseline.py`; review the code before moving a pin.
- The d3 pages report no test on NVIDIA GPUs for the vLLM path, and their published measurements are on AMD. This
  job is the first check on your hardware. To use a `/v1/systemone` server instead, set `D3_ENDPOINT` to its full
  URL (and `D3_API_KEY` if it needs one).

## 4. Results

All baselines and the real-vs-real floor use the same scoring (`src/data/metrics.py`): distribution gaps in nats,
within turn type, smoothed. Compare a model with `floor_at_same_n`, not the full-data floor: small samples
inflate the gap. To rescore saved runs into one table without calling a model (writes only
`reports/baseline_comparison.json`):

```bash
python simulator/src/data/compare_baselines.py
```

`simulator/data/reports/` has the reports (folder guide: `simulator/docs/data_layout.md`). Data from before
the current layout is moved by `python simulator/src/data/migrate_data.py`, which the job scripts run first.
To send results through Hugging Face (private dataset repo, needs a
write token):

```bash
python simulator/src/data/push_results.py <user-or-org>/<repo>
```

Not covered here: the SWE-Together reproduction run (needs a container runtime and agent API access).
