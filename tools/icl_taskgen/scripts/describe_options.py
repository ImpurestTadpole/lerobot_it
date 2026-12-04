"""Static direction check: where does each direction option put the right arm, in plain words?

    uv run python scripts/describe_options.py J1 J2 J3 J4 J5 [GANTRY_M] [--left]

J1..J5 are right_arm_joint_1..5 as /joint_states publishes them (the driver's mapping, all +1, so
they equal radians(LeRobot degrees)). For each option the URDF angles are dir * those values;
the elbow and fingertips are reported relative to the shoulder (base_link axes: forward = +x,
left = +y, up = +z) with the fingers' pointing direction, to compare with the real arm by eye.
"""

import sys

import numpy as np

from icl_taskgen.robot import load, load_config

OPTIONS = {
    "A: as published": [1, 1, 1, 1, 1],
    "B: joint 4 flipped": [1, 1, 1, -1, 1],
    "C: joints 3+4 flipped": [1, 1, -1, -1, 1],
    "D: joint 3 flipped": [1, 1, -1, 1, 1],
}


def words(v: np.ndarray) -> str:
    parts = []
    for value, pos, neg in zip(v, ("forward", "left", "up"), ("back", "right", "down")):
        if abs(value) >= 0.02:
            parts.append(f"{abs(value) * 100:.0f} cm {pos if value > 0 else neg}")
    return ", ".join(parts) or "at the shoulder"


def pointing(d: np.ndarray) -> str:
    names = [("forward", "back"), ("left", "right"), ("up", "down")]
    order = np.argsort(-np.abs(d))
    main = [names[k][0 if d[k] > 0 else 1] for k in order if abs(d[k]) > 0.35]
    return "-".join(main[:2]) or "level"


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    side = "left" if "--left" in sys.argv else "right"
    values = [float(v) for v in args[:5]]
    gantry = float(args[5]) if len(args) > 5 else 0.003
    cfg = load_config("configs/ob15_right_arm.yaml")
    cfg["robot"]["arm"] = side
    cfg["mapping"][side]["limits_deg"] = None  # describe any pose, inside the limits or not
    arm = load(cfg, lift_mm=gantry * 1000)
    r = arm.robot
    # Options flip joints relative to what /joint_states publishes (the driver's current dirs).
    print(f"published {side} arm (rad): {np.round(values, 3).tolist()}, gantry {gantry:.3f} m\n")
    for label, dirs in OPTIONS.items():
        q = (np.asarray(values) * dirs).astype(np.float32)
        shoulder = np.asarray(r.link_pose(q, f"{side}_arm_link_2").position)
        elbow = np.asarray(r.link_pose(q, f"{side}_arm_link_3").position) - shoulder
        wrist = np.asarray(r.link_pose(q, f"{side}_arm_link_5").position) - shoulder
        tcp = r.ee_pose(q, 0)
        tip = np.asarray(tcp.position) - shoulder
        fingers = np.asarray(tcp.mul_pose(type(tcp)((0, 0, 1), (0, 0, 0, 1))).position) - np.asarray(tcp.position)
        print(f"{label}")
        print(f"   elbow:      {words(elbow)}")
        print(f"   wrist:      {words(wrist)}")
        print(f"   fingertips: {words(tip)}; fingers point {pointing(fingers)}")
        print(f"   fingertips {np.asarray(tcp.position)[2]:.2f} m above base_link origin\n")


if __name__ == "__main__":
    main()
