"""Why do SO-101 pick-and-place tasks fail? Hand frame at default, and top-down IK over the table."""

import sys
from pathlib import Path

import numpy as np

import batchplan as bp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke_so101 import FINGERS, GRIPPER_OPEN, HAND, IK5, URDF  # noqa: E402

robot = bp.Robot.load(
    str(URDF), bp.RobotOptions(ee_links=[HAND], finger_links={HAND: FINGERS}, lock_joints={"gripper": GRIPPER_OPEN})
)
device = bp.Device.cpu(robot)
q0 = robot.default_q
p = robot.ee_pose(q0, 0)
print("default q", np.round(q0, 2), "hand at", np.round(p.position, 3), "rot xyzw", np.round(p.rotation, 3))
print("base_link at", robot.link_pose(q0, "base_link").position if "base_link" in robot.link_names else "?")
print("links", robot.link_names)

table = bp.Obstacle.cuboid((0.2, 0.0, -0.02), (0.4, 0.4, 0.02))
worlds = device.upload([bp.World(), bp.World([table])])
print("default q contacts with table:", device.contacts(worlds, [1], [q0], 0.0)[0])

# Top-down: hand z pointing down (-z world). Try yaws 0..pi.
for z in (0.02, 0.05, 0.10):
    for x, y in [(0.15, 0.0), (0.2, 0.0), (0.25, 0.0), (0.2, 0.1), (0.3, 0.0)]:
        row = []
        for yaw in np.linspace(0, np.pi, 4, endpoint=False):
            # down = half turn about x, then yaw about world z
            qd = np.array([np.cos(yaw / 2), np.sin(yaw / 2), 0.0, 0.0])  # (x,y,z,w) of Rz(yaw)*Rx(pi)
            r = bp.solve_ik(device, worlds, [bp.IkProblem(0, bp.Pose((x, y, z), tuple(qd)))], IK5)
            row.append("#" if np.asarray(r.success)[0].any() else ".")
        print(f"z={z:.2f} x={x:.2f} y={y:+.2f} yaws 0/45/90/135: {' '.join(row)}")

# Explain pick failures with bp.pick (it needs a calibration: try a few loaded gaps, report errors).
box = bp.Obstacle.cuboid((0.0, 0.0, 0.0), (0.015, 0.015, 0.02)).placed(bp.Pose((0.2, 0.05, 0.02), (0, 0, 0, 1)))
pick_worlds = device.upload([bp.World([table, box])])
for gap in (0.03, 0.05, 0.08):
    try:
        hand = robot.gripper(0, bp.GripperCalibration(gap, 0.0, {"gripper": -0.17}))
    except bp.Error as e:
        print(f"gap {gap}: {type(e).__name__}: {e}")
        continue
    grasps = bp.grasps(box, hand, bp.ShapeGraspOptions(floor=0.005))
    print(f"gap {gap}: {len(grasps)} grasps; opening {hand.opening:.3f}")
    # Each grasp's hand pose in the world, its approach direction, and IK on it in an empty world.
    for i, g in enumerate(grasps):
        hp = box.pose.mul_pose(g)
        r = bp.solve_ik(device, worlds, [bp.IkProblem(0, hp)], IK5)
        zaxis = bp.Pose((0, 0, 0), hp.rotation).mul_pose(bp.Pose((0, 0, 1), (0, 0, 0, 1))).position
        best = int(np.argmin(np.asarray(r.position_error)[0]))
        print(
            f"  grasp {i}: at {np.round(hp.position, 3)} z-axis {np.round(zaxis, 2)} IK "
            f"{'ok' if np.asarray(r.success)[0].any() else 'no'} "
            f"({np.asarray(r.position_error)[0][best] * 1e3:.1f} mm, {np.degrees(np.asarray(r.rotation_error)[0][best]):.1f} deg)"
        )
    for name, opts in [
        ("default", bp.TaskOptions()),
        ("IK5", bp.TaskOptions(ik=IK5, plan=bp.PlanOptions(goal_ik=IK5))),
        (
            "IK5 + tool path 0.3 rad",
            bp.TaskOptions(
                ik=IK5,
                plan=bp.PlanOptions(goal_ik=IK5),
                tool_path=bp.TaskOptions().tool_path.replace(rotation_precision=0.3),
            ),
        ),
    ]:
        out = bp.pick(device, pick_worlds, [bp.Pick(0, q0, 1, grasps, support=[0])], opts).outcomes[0]
        print(f"  pick [{name}]:", "OK" if not isinstance(out, bp.TaskFailure) else str(out)[:700])
    pass
