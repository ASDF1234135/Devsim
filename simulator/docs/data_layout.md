# `simulator/data/` layout

The whole folder is gitignored. It holds gated SWE-chat data: keep it private.
**Anonymized** below means regex masking only (emails, tokens, home paths, URLs); names and other text remain.

| Folder | Contents | Made by | Notes |
|---|---|---|---|
| `raw/` | `SWE-chat/`, `swe_together/`, `manifest.json` | `fetch.py` | Pinned downloads, never edited. Not anonymized |
| `interim/` | `conv_slim.parquet` | `slim.py` | Rebuildable from `raw/`; only tool results are cut. Not anonymized |
| `processed/` | `checkpoints.parquet` (turn database) | `build_turns.py`, then `splits_baselines.py` adds split columns | Not anonymized |
| | `example_bank_train.parquet`, `length_stats_train.json` | `example_bank.py` | Train only; the bank is anonymized |
| `splits/` | `splits.parquet` (sessions), `live_split.csv` (tasks) | `splits_baselines.py`, `swt_gold.py` | Split definitions only |
| `swt/` | `swt_mapping.parquet`, `swt_gold.jsonl` | `map_swt.py`, `swt_gold.py` | SWE-Together mapping and Axis A gold |
| `cards/` | `goal_cards_{train,dev,test}.jsonl` | `goal_cards.py` | Resumable: moving or deleting a file regenerates its cards |
| `reports/` | `stage1_report.json`, `disc_floor.json`, `llm_baselines.json`, `d3_baseline.json`, `baseline_comparison.json` | the matching script | Aggregates only; each run overwrites its file |
| `logs/` | `llm_baselines_calls.jsonl`, `d3_calls.jsonl` | model baselines | One run per file; may contain user text |

Order of the data steps: `fetch → slim → build_turns → map_swt → splits_baselines → example_bank → swt_gold → disc_floor`
(`simulator/hpc/stage1_data.sh`).

**Frozen versions (§2.7):** `freeze.py` records content hashes and counts of the checkpoints, session splits, task
mapping and live split in `simulator/docs/turn_db_versions.json` (in git; no data). `freeze.py --check` ends the
data job and starts the model jobs, so cards and baselines only run on the frozen build. To change the turn
database on purpose, rebuild and run `freeze.py` to record the next version; everything downstream must be rerun. `push_results.py` uploads `splits/`, `reports/`, `cards/`, `swt/` and the two
`processed/` example-bank files, to a private repo only.

**Older layout:** run `python simulator/src/data/migrate_data.py`. It only moves files and never overwrites; the
HPC job scripts run it first.
