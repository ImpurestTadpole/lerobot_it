"""Find the ignored link pairs whose meshes can meet, and check them (config robot.check_pairs).

    uv run python scripts/unignore_meeting_pairs.py [--write]

qualify(pair_meshes=True) says, for every pair the collision model never checks (adjacent links
excepted), whether its meshes can meet within the joint limits. Those that can are listed; with
--write they go into configs/ob15_right_arm.yaml as robot.check_pairs, and the robot is reloaded
and qualified again to confirm none of them is still ignored. The robot's other arm is locked at
its rest pose, so pairs between the two arms count already.
"""

import sys

import yaml

from icl_taskgen.robot import load, load_config

CONFIG = "configs/ob15_right_arm.yaml"


def meeting(robot):
    qual = robot.qualify(pair_meshes=True)
    keep = {frozenset(p) for p in (load_config(CONFIG)["robot"].get("keep_ignored") or [])}
    out = []
    for p in qual.ignored:
        if p.meshes is not None and type(p.meshes).__name__ == "Meet" and frozenset(p.links) not in keep:
            out.append((tuple(p.links), type(p.reason).__name__))
    return qual, out


def main() -> None:
    cfg = load_config(CONFIG)
    cfg["robot"]["check_pairs"] = []
    arm = load(cfg)
    qual, pairs = meeting(arm.robot)
    print(f"{len(qual.ignored)} ignored pairs; {len(pairs)} can meet within the joint limits:")
    for (a, b), reason in pairs:
        print(f"  {a} - {b}  ({reason})")
    if "--write" not in sys.argv or not pairs:
        return
    text = open(CONFIG).read()
    block = "  # Ignored pairs whose meshes can meet within the limits (scripts/unignore_meeting_pairs.py):\n" \
            "  # checked, so planning keeps them apart (needed before any two-arm work).\n" \
            "  check_pairs:\n" + "".join(f"    - [{a}, {b}]\n" for (a, b), _ in pairs)
    if "  check_pairs:" in text:
        start = text.index("  # Ignored pairs whose meshes can meet")
        end = text.index("\n", text.index("  check_pairs:"))
        while text[end + 1:].startswith("    - ["):
            end = text.index("\n", end + 1)
        text = text[:start] + block.rstrip("\n") + text[end:]
    else:
        anchor = "  arm: right"
        text = text.replace(anchor, block + anchor, 1)
    open(CONFIG, "w").write(text)
    yaml.safe_load(open(CONFIG))
    print(f"wrote {len(pairs)} pairs to {CONFIG} robot.check_pairs")
    arm = load(load_config(CONFIG))
    _, still = meeting(arm.robot)
    wanted = {frozenset(p) for p, _ in pairs}
    left = [p for p, _ in still if frozenset(p) in wanted]
    print(f"after reload: {len(left)} of them still ignored; {len(still)} meeting pairs ignored in all")


if __name__ == "__main__":
    main()
