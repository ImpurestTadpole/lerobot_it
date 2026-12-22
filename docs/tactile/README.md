# OB15 tactile project

Fingertip tactile sensing on the OB15 grippers: the sensors, their gate, the grip limiter and the recorder integration. This is its own project within OB15, separate from PSV (the model).

| File | Content |
|---|---|
| `TACTILE_GATE.md` | The gate in force (5 checks), the old gate and its result, known issues |
| `TACTILE_SESSION_LOG.md` | Session template for the gate: 20 grasps, 20 handover approaches, 30 min drift |
| `STATUS_2026-12-21.md` | Status from the PC2 report of 21 Dec |

What the PSV model needs from this project (data format, Verify signals, "gate passed or not") is in the private `psv` repository, file `docs/TACTILE_INTERFACE.md`.

These files were written on PC1 from reports of the PC2 sessions. PC1 has not seen the robot or the sensors. The code of the tactile work is not on this branch.
