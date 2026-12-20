#!/usr/bin/env python
"""What recording the raw fingertip readings costs: loop time per frame and dataset size per minute.

No hardware: nothing is opened and nothing moves. Run it on the machine that records (the Jetson):

    python tools/tactile/raw_cost.py [--press LOG.npz] [--minutes 1]

--press takes a log with real readings (``v``: N x 30 x/y/z at ~260 records/s, as in press_data/*.npz)
so the size reflects real noise; without it the readings are synthetic. The chip temperature (t) is
always synthetic. It compares two otherwise identical datasets, with and without the raw columns.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.robots.ob15.gripper_tactile import (
    LeftGripperTactileConfig,
    OB15Tactile,
    OB15TactileConfig,
    RightGripperTactileConfig,
    raw_feature_names,
    raw_sync_names,
)
from lerobot.utils.feature_utils import build_dataset_frame

FPS = 30
STATE = 83  # observation.state of ob15_arms with tactile "all"


def readings(minutes: float, press: str | None, rng: np.random.Generator) -> np.ndarray:
    """(frames, 10, 4) records at 30 per second: t, x, y, z per chip."""
    n = int(minutes * 60 * FPS)
    if press:
        v = np.load(press)["v"].astype(float).reshape(-1, 10, 3)
        v = v[np.linspace(0, len(v) - 1, n).astype(int)]  # one record per frame, spread over the log
    else:
        v = np.array([45.0, -55.0, -3130.0]) + rng.normal(0, 4, (n, 10, 3))
    t = 33.0 + np.cumsum(rng.normal(0, 0.002, (n, 10)), 0) + rng.normal(0, 0.05, (n, 10))
    return np.concatenate([t[..., None], v], -1).astype(np.float32).astype(float)


def tactile() -> OB15Tactile:
    """Both grippers, without boards or tables."""
    cfg = OB15TactileConfig(
        enabled=True,
        left=LeftGripperTactileConfig(enabled=True, table_path="", port="none-left", baseline_dir=""),
        right=RightGripperTactileConfig(enabled=True, table_path="", port="none-right", baseline_dir=""),
    )
    return OB15Tactile(cfg)


def features(raw: dict) -> dict:
    """A dataset like the OB15 one: state, action and the given raw columns."""
    f = {
        "observation.state": {
            "dtype": "float32",
            "shape": (STATE,),
            "names": [f"s{i}" for i in range(STATE)],
        },
        "action": {"dtype": "float32", "shape": (12,), "names": [f"a{i}" for i in range(12)]},
    }
    return {**f, **raw}


def main() -> None:  # noqa: D103
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--press", help="npz log with real readings (v: N x 30)")
    p.add_argument("--minutes", type=float, default=1.0)
    args = p.parse_args()
    rng = np.random.default_rng(0)
    rec = {"left": readings(args.minutes, args.press, rng), "right": readings(args.minutes, args.press, rng)}
    n = len(rec["left"])
    tac = tactile()
    raw_feats = {
        k: {kk: vv for kk, vv in v.items() if kk != "info"} for k, v in tac.dataset_features({}).items()
    }

    def observe(i: int) -> dict:
        """What the robot adds per frame: the raw values of both boards."""
        out = {}
        for arm in tac._arms:
            arm.sensor.last_snapshot = (rec[arm.name][i], time.time() - 0.002, i + 1)
            out.update(tac._raw_values(arm, True, 1500.0))
        return out

    tmp = Path(tempfile.mkdtemp(prefix="raw_cost_"))
    results = {}
    try:
        for name, extra in (("without", {}), ("with", raw_feats)):
            ds = LeRobotDataset.create(
                f"local/{name}", FPS, root=tmp / name, features=features(extra), use_videos=False
            )
            state = rng.normal(0, 50, (n, STATE)).astype(np.float32)
            action = rng.normal(0, 50, (n, 12)).astype(np.float32)
            per_frame = []
            for i in range(n):
                t0 = time.perf_counter()
                frame = {"observation.state": state[i], "action": action[i], "task": "t"}
                if extra:
                    frame.update(build_dataset_frame(raw_feats, observe(i), prefix="observation"))
                ds.add_frame(frame)
                per_frame.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            ds.save_episode()
            ds.finalize()
            save_s = time.perf_counter() - t0
            size = sum(f.stat().st_size for f in (tmp / name / "data").rglob("*.parquet"))
            results[name] = (np.array(per_frame) * 1e3, save_s, size)
        back = LeRobotDataset("local/with", root=tmp / "with")
        got = back[n // 2]["observation.tactile.left"].numpy().astype(float)
        assert np.array_equal(got, rec["left"][n // 2].reshape(-1)), "raw values changed on the way"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    (w, ws, wsize), (o, os_, osize) = results["with"], results["without"]
    print(f"{n} frames ({args.minutes:g} min at {FPS} fps), readings: {args.press or 'synthetic'}")
    print(
        f"per frame, observe + add_frame: without {np.median(o):.2f} ms, with {np.median(w):.2f} ms "
        f"(median); extra {np.median(w) - np.median(o):.2f} ms median, "
        f"{np.percentile(w, 99) - np.percentile(o, 99):.2f} ms at p99. Loop budget {1000 / FPS:.1f} ms."
    )
    print(f"save_episode: without {os_:.2f} s, with {ws:.2f} s (after the episode, not in the loop)")
    per_min = (wsize - osize) / args.minutes / 1e6
    print(
        f"parquet: without {osize / 1e6:.2f} MB, with {wsize / 1e6:.2f} MB -> raw columns add "
        f"{per_min:.2f} MB per minute ({len(raw_sync_names()) * 2 + len(raw_feature_names()) * 2} float32 per frame)"
    )
    print("read back with LeRobotDataset: raw values identical")


if __name__ == "__main__":
    main()
