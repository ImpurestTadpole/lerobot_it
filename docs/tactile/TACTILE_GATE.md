# Tactile gate

The robot moves only with Owen present.

## Gate in force (accepted by Owen, 21 Dec 2026)

It tests the two jobs tactile has now: the grip, and the "block held" signal.

| # | Check | Pass |
|---|---|---|
| 1 | Onset in 20 grasps, measured from each pad's open reading | 20 of 20 |
| 2 | Touch flag on for the full hold, with lift and shake | 20 of 20 |
| 3 | Time the flag stays on after each of 20 releases | Reported, not judged. The longest is the time for which a done-check must ignore tactile (now 4 s); the release is checked by aperture |
| 4 | 20 approaches to handover distance with one gripper empty | 0 false both-pad contacts, 0 false grip stops |
| 5 | Drift after 30 min | Each pad under 30 from its open reading |

Log sheet: `TACTILE_SESSION_LOG.md`.

## Old gate

Its limits stay for tactile as a policy input (later stage). Result on 21 Dec (from the PC2 report, not checked on PC1):
- Residual after release: 60 to 120 for 2 to 4 s, which is 25 to 50 % (limit 20 %). Fail.
- Cross-talk at handover distance: 300 to 357.

## Known issues (from the PC2 report, not checked on PC1)

- A hard block is squeezed to about 580 at first touch. Contact is detected one frame late. Fix planned in work with Ringo.
- The 20-grasp count and the drift test are not done.
- Recordings in `~/tactile_tests` on PC2 are for diagnosis only, not training data.

## Order (21 Dec)

Drift test, then the gate counts. The PSV block B recording (empty closes and drops) comes before them and is described in the `psv` repository.
