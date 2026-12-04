"""Steps 5-6 test: template instances in K worlds, keep >= 2 successes, add recoveries and flips.

    uv run python scripts/run_pairs.py [n_instances] [template ...] [--k 5] [--lift-mm 3] [--export]

OB15 with the config's placeholders (gripper gap stand-in, provisional head). Exports go to
data/scratch/pairs_<template> only (a test, not OB15 training data): the kept instances'
episodes, recoveries (about 30%, Origin.Recovery of their parent) and gripper flips (about 10% of
nominal episodes, in place), plus instances.json (task string -> template, parameters, the
instruction in each world).
"""

import collections
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

import batchplan as bp
from icl_taskgen.augment import build_demo, gripper_flip, recoveries
from icl_taskgen.pairs import language, run_template
from icl_taskgen.robot import load, load_config
from icl_taskgen.sampling import ALL, LOADED_GAP, REACH_HEIGHTS, TABLE
from icl_taskgen.scenes import cached_reach_map

RECOVERY_FRAC, FLIP_FRAC = 0.30, 0.10


def opt(name: str, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def main() -> None:
    args = [a for k, a in enumerate(sys.argv[1:]) if not a.startswith("--") and not (k > 0 and sys.argv[k].startswith("--"))]
    n = int(args[0]) if args and args[0].isdigit() else 8
    chosen = [a for a in args if a in ALL] or ALL
    k = opt("--k", 5)
    cfg = load_config("configs/ob15_right_arm.yaml")
    lift = opt("--lift-mm", float(cfg["hold"]["task_lifts_mm"]["mix"]))
    arm = load(cfg, lift_mm=lift)
    device, motion = arm.device(), arm.motion
    g = cfg["gripper"]
    hand = arm.robot.gripper(0, bp.GripperCalibration(LOADED_GAP if g["open_mm"] is None else g["open_mm"] / 1000,
                                                      0.0 if g["closed_mm"] is None else g["closed_mm"] / 1000,
                                                      {f"{arm.arm}_pinc_open_gripper": g["urdf_closed"]}))
    reach = cached_reach_map(arm, TABLE, heights=REACH_HEIGHTS, yaws=8, ik=motion.goal_ik, device=device,
                             pitches=motion.grasp_pitches)
    print(f"lift {lift:.0f} mm, K = {k} worlds an instance, reach map {reach.area_m2():.3f} m2")
    rng = np.random.default_rng(1)
    for ti, tpl in enumerate(chosen):
        t = time.perf_counter()
        pairs, worlds, scenes, per_world = run_template(tpl, n, k, arm, device, motion, hand, reach, rng, first_id=ti * 100000)
        kept = [p for p in pairs if p.successes >= 2]
        # Nominal demos of kept instances, in instance order (pairs share their task string).
        demos, items, instances = [], [], {}
        for p in kept:
            langs = []
            for w, r in zip(p.world_indices, p.results):
                if r.demo is None:
                    continue
                spec = r.spec
                box = getattr(spec, "box", None)
                rest = worlds[w].obstacles[box].pose if box is not None else None
                items.append((len(demos), w, r, spec, box, rest))
                demos.append(r.demo)
                langs.append(language(p.instance, scenes[w]))
            instances[p.instance.task] = {"template": tpl, "params": p.instance.params, "language": langs}
        # Gripper flips: about 10% of nominal episodes, replaced in place.
        flips = 0
        for idx, w, r, spec, box, rest in items:
            if rng.random() < FLIP_FRAC:
                f = gripper_flip(r, spec, w, 1 / 30, rng, box, rest)
                if f is not None:
                    demos[idx] = f
                    flips += 1
        uploaded = device.upload(worlds) if worlds else None
        rec = recoveries(device, arm.robot, uploaded, items, RECOVERY_FRAC, rng, motion) if items else []
        demos += [d for _, d in rec]
        took = time.perf_counter() - t
        realized = sum(len(p.results) for p in pairs)
        ok = sum(p.successes for p in pairs)
        stages = collections.Counter(r.stage.split(" ")[0] for p in pairs for r in p.results if r.demo is None)
        print(f"{tpl:17s} {n} instances, {realized}/{n * k} worlds realised, {ok} successes; "
              f"{len(kept)} instances kept (>= 2), {sum(p.successes for p in kept)} episodes + {len(rec)} recoveries, "
              f"{flips} flipped; {took:.1f} s; failures {dict(stages)}")
        if "--export" in sys.argv and demos:
            out = Path(f"data/scratch/pairs_{tpl}")
            if out.exists():
                shutil.rmtree(out)
            bp.lerobot.export(str(out), arm.robot, worlds, demos, bp.lerobot.ExportOptions(robot_type="ob15"))
            (out / "meta/instances.json").write_text(json.dumps(instances, indent=1, default=float))
            (out / "meta/ob15_hold.json").write_text(json.dumps({"lift_mm": lift, "template": tpl, "scratch": True}))
            print(f"    exported {len(demos)} episodes to {out}")


if __name__ == "__main__":
    main()
