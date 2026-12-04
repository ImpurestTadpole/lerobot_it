"""Check a pairs export: every instance's task on >= 2 nominal episodes; recoveries point at parents.

    uv run python scripts/check_pairs_export.py data/scratch/pairs_*
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

bad = 0
for root in map(Path, sys.argv[1:]):
    frames = pd.concat(pd.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet")))
    eps = frames.groupby("episode_index").first()
    tasks = pd.read_parquet(root / "meta/tasks.parquet")
    task_of = {int(i): t for t, i in zip(tasks.index, tasks["task_index"])}
    nominal = eps[eps["is_recovery"] == 0]
    counts = nominal["task_index"].map(task_of).value_counts()
    instances = json.loads((root / "meta/instances.json").read_text())
    short = [t for t in instances if counts.get(t, 0) < 2]
    rec = eps[eps["is_recovery"] == 1]
    parents_ok = all(int(p) in set(nominal.index) for p in rec["parent_episode_index"])
    same_task = all(task_of[int(eps.loc[int(p), "task_index"])] == task_of[int(t)]
                    for p, t in zip(rec["parent_episode_index"], rec["task_index"]))
    ok = not short and parents_ok and same_task
    bad += not ok
    print(f"{root.name:28s} {len(eps):3d} episodes ({len(nominal)} nominal, {len(rec)} recoveries), "
          f"{len(instances)} instances, nominal episodes per instance {counts.min()}-{counts.max()}; "
          f"recovery parents nominal: {parents_ok}, same task: {same_task}  {'OK' if ok else 'FAIL ' + str(short)}")
sys.exit(bad)
