"""§2.7: freeze and version the turn database, the splits and the SWE-Together mapping.
  python simulator/src/data/freeze.py           record the current build as a new version (if it differs)
  python simulator/src/data/freeze.py --check   exit 1 unless the current build equals the latest version
The record holds content hashes and counts only (no data), so it can live in git: simulator/docs/turn_db_versions.json.
"""
import argparse, hashlib, json, subprocess, sys
from datetime import date
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "simulator" / "data"
RECORD = ROOT / "simulator" / "docs" / "turn_db_versions.json"
# what a version pins: who is in which split, and every scored field of every checkpoint
CP_COLS = ["checkpoint_id", "split", "agent_turn_type", "real_action", "behaviour", "is_last", "interrupted"]


def digest(df, cols):
    """Hash of the rows' text, independent of row order and file format."""
    # missing values are None or NaN depending on the pandas version: hash both as ""
    text = df[cols].astype(object).where(df[cols].notna(), "").astype(str).sort_values(cols).to_csv(index=False, header=True, lineterminator="\n")  # default is the OS's: \r\n on Windows
    return hashlib.sha256(text.encode()).hexdigest()


def current():
    cp = pd.read_parquet(D / "processed/checkpoints.parquet", columns=CP_COLS)
    s = pd.read_parquet(D / "splits/splits.parquet", columns=["session_id", "split"])
    swt = pd.read_parquet(D / "swt/swt_mapping.parquet", columns=["task_id", "session_id", "dup_session_id"])
    live = pd.read_csv(D / "splits/live_split.csv")
    return {
        "hashes": {"checkpoints": digest(cp, CP_COLS), "session_splits": digest(s, ["session_id", "split"]),
                   "swt_mapping": digest(swt, ["task_id", "session_id", "dup_session_id"]),
                   "live_split": digest(live, ["task_id", "live_split"])},
        "counts": {"sessions": s.split.value_counts().to_dict(), "checkpoints": cp.split.value_counts().to_dict(),
                   "scored_checkpoints": cp[~cp.is_last & (cp.behaviour != "unlabeled")].split.value_counts().to_dict(),
                   "swt_tasks_mapped": int(swt.session_id.notna().sum()), "live_split": live.live_split.value_counts().to_dict()},
    }


if __name__ == "__main__":
    a = pd.DataFrame({"x": ["b", "a"], "y": [True, False]})
    assert digest(a, ["x", "y"]) == digest(a.iloc[::-1], ["x", "y"]) != digest(a.assign(y=[True, True]), ["x", "y"])
    assert digest(pd.DataFrame({"x": [None, "a"]}), ["x"]) == digest(pd.DataFrame({"x": [float("nan"), "a"]}), ["x"])
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); args = ap.parse_args()
    versions = json.loads(RECORD.read_text()) if RECORD.exists() else []
    now = current()
    latest = versions[-1] if versions else None
    if args.check:
        if latest is None: sys.exit("no frozen version yet: run freeze.py without --check")
        bad = [k for k, h in now["hashes"].items() if latest["hashes"].get(k) != h]
        if bad: sys.exit(f"current build differs from frozen v{latest['version']} in: {bad}. "
                         "Rebuilding on purpose? Run freeze.py to record a new version.")
        print(f"matches frozen v{latest['version']}"); sys.exit(0)
    if latest and latest["hashes"] == now["hashes"]:
        print(f"already frozen as v{latest['version']}"); sys.exit(0)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    raw = json.loads((D / "raw/manifest.json").read_text())
    versions.append({"version": len(versions) + 1, "date": str(date.today()), "code_commit": commit,
                     "data_revisions": raw, **now})
    RECORD.write_text(json.dumps(versions, indent=1) + "\n")
    print(f"frozen as v{len(versions)}:", json.dumps(now["counts"]))
