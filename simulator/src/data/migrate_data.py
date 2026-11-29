"""Move data files from the old flat layout to the current one (simulator/docs/data_layout.md).
Safe to run repeatedly: it only moves, and never overwrites an existing file.
  python simulator/src/data/migrate_data.py
"""
import sys, tempfile
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "data"
MOVES = [("processed/conv_slim.parquet", "interim"),
         ("processed/swt_mapping.parquet", "swt"), ("processed/swt_gold.jsonl", "swt"),
         ("processed/goal_cards_*.jsonl", "cards"),
         *[(f"splits/{name}.json", "reports") for name in
           ("stage1_report", "disc_floor", "llm_baselines", "d3_baseline", "baseline_comparison")]]


def migrate(root):
    """Returns (files moved, files left because the new location already has one)."""
    moved, clashes = [], []
    for pattern, folder in MOVES:
        for old in sorted(root.glob(pattern)):
            new = root / folder / old.name
            if new.exists():
                clashes.append((old, new))
                continue
            new.parent.mkdir(parents=True, exist_ok=True)
            old.rename(new)
            moved.append((old, new))
    return moved, clashes


def self_check():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        for rel, text in [("processed/goal_cards_dev.jsonl", "old"), ("splits/disc_floor.json", "old"),
                          ("splits/splits.parquet", "keep"), ("reports/disc_floor.json", "new")]:
            (root / rel).parent.mkdir(exist_ok=True)
            (root / rel).write_text(text)
        moved, clashes = migrate(root)
        assert [n.relative_to(root).as_posix() for _, n in moved] == ["cards/goal_cards_dev.jsonl"]
        assert len(clashes) == 1 and (root / "reports/disc_floor.json").read_text() == "new"
        assert (root / "splits/disc_floor.json").read_text() == "old" and (root / "splits/splits.parquet").exists()
        assert migrate(root)[0] == []


if __name__ == "__main__":
    self_check()
    moved, clashes = migrate(D)
    for old, new in moved:
        print("moved", old.relative_to(D).as_posix(), "->", new.relative_to(D).as_posix())
    for old, new in clashes:
        print("NOT moved (target exists):", old.relative_to(D).as_posix(), "vs", new.relative_to(D).as_posix())
    print(f"{len(moved)} moved, {len(clashes)} left in place")
    if clashes:
        sys.exit("resolve the files above by hand, so no script reads a stale copy")
