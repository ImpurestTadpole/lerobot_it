#!/usr/bin/env python
# ruff: noqa: D102, D103, D107
"""Stage 1 bench test of the eFlesh fingertips. Reads the sensor boards only; moves nothing.

    python tools/tactile/bench.py stream --side left              # rate + 15 values per finger
    python tools/tactile/bench.py noise  --side left --seconds 60 # hands off: rate, jitter, std, drift
    python tools/tactile/bench.py log    --side left --out left.csv   # guided presses, both fingers
    python tools/tactile/bench.py report left.csv                 # Gate 1 result + plots

Values are raw, in microtesla, exactly as the board sends them: no tare, no correction.
Needs numpy and pyserial; `report` also draws plots if matplotlib is installed.
"""

import argparse
import csv
import os
import sys
import time

import numpy as np

PORTS = {
    "left": "/dev/serial/by-id/usb-Adafruit_QT_Py_RP2040_DF63B83123410F2B-if00",
    "right": "/dev/serial/by-id/usb-Adafruit_QT_Py_RP2040_DF63B831239D442D-if00",
}
PAYLOAD, RECORD = 160, 162  # 10 chips x (t, x, y, z) float32, then CRLF
AXES = [f"f{f}_chip{c}_{a}" for f in (1, 2) for c in range(5) for a in "xyz"]
# Raw counts are 16 bit; uT per count at the firmware's gain 1 / resolution 2 (MLX90393 library)
FULL_SCALE = np.tile([2.4 * 32768, 2.4 * 32768, 3.872 * 32768], 10)
CLIP_FRACTION = 0.95
MIN_RATE_HZ, MAX_JITTER, MIN_SNR = 100.0, 0.20, 10.0
MAX_NOISE = 5.0  # uT, std within 1 s, so that slow shifts are not counted as noise
CORNERS = ("corner 1", "corner 2", "corner 3", "corner 4")
PRESSES = [("light", "LIGHT touch, centre"), ("centre", "press the CENTRE")]
PRESSES += [(c.replace(" ", ""), f"press {c.upper()} (go round clockwise)") for c in CORNERS]
PRESSES += [("shear", "press and push SIDEWAYS, then along"), ("hard", "HARD press, centre")]


class Board:
    """Parses the byte stream; a record is accepted only if CRLF and all temperatures/fields are sane."""

    def __init__(self, port):
        import serial

        self.s = serial.Serial(port, 115200, timeout=0.2)
        self.s.reset_input_buffer()
        self.buf, self.skipped, self.synced = b"", 0, False
        self.temps = []  # chip temperatures (deg C) of every record

    def records(self):
        """New (host time, 30 raw values) since the last call; waits for at least some bytes."""
        chunk = self.s.read(max(1, self.s.in_waiting))
        now, out = time.monotonic(), []
        self.buf += chunk
        i = 0
        while i + RECORD <= len(self.buf):
            if self.buf[i + PAYLOAD : i + RECORD] == b"\r\n":
                v = np.frombuffer(self.buf[i : i + PAYLOAD], "<f4").reshape(10, 4)
                if np.isfinite(v).all() and (np.abs(v) < 2e5).all():
                    out.append((now, v[:, 1:].ravel().astype(float)))
                    self.temps.append(v[:, 0].astype(float))
                    self.synced = True
                    i += RECORD
                    continue
            i += 1
            self.skipped += self.synced
        self.buf = self.buf[i:]
        return out

    def capture(self, seconds, on_record=None):
        t, v = [], []
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            for when, vals in self.records():
                t.append(when)
                v.append(vals)
                if on_record:
                    on_record(when, vals)
        if len(t) < 2:
            sys.exit("No records. Is another program using this board, or does it need a reset?")
        return np.array(t), np.array(v)


def timing(t):
    """Rate, and jitter = spread of the gap between records as a fraction of the mean gap."""
    dt = np.diff(t)
    return len(dt) / (t[-1] - t[0]), dt.std() / dt.mean(), dt.max()


def fresh_rate(t, v):
    """Per chip: how often the values actually change (a board can repeat old readings)."""
    changed = (np.diff(v.reshape(-1, 10, 3), axis=0) != 0).any(axis=2).sum(axis=0)
    return changed / (t[-1] - t[0])


def verdict(ok):
    return "PASS" if ok else "FAIL"


def undetected(v):
    return [f + 1 for f in (0, 1) if not v[:, f * 15 : f * 15 + 15].any()]


def print_timing(t, v):
    rate, jitter, gap = timing(t)
    print(f"rate {rate:.1f} Hz (need >= {MIN_RATE_HZ:.0f}): {verdict(rate >= MIN_RATE_HZ)}")
    print(f"jitter {100 * jitter:.0f} % (need < {100 * MAX_JITTER:.0f}): {verdict(jitter < MAX_JITTER)}")
    print(f"longest gap {1000 * gap:.0f} ms; slowest chip gives {fresh_rate(t, v).min():.0f} new readings/s")
    for f in undetected(v):
        print(f"FINGER {f} NOT DETECTED (all zeros): check its cable, then reset the board")


def cmd_stream(board, args):
    while True:
        t, v = board.capture(0.5)
        print(f"\n{timing(t)[0]:.1f} Hz, {board.skipped} bad bytes")
        for f in (0, 1):
            chips = v[-1][f * 15 : f * 15 + 15].reshape(5, 3)
            print(f"  finger {f + 1}: " + "  ".join("{:6.0f}{:6.0f}{:6.0f}".format(*c) for c in chips))


def cmd_noise(board, args):
    print(f"Hands off both fingertips for {args.seconds:.0f} s ...")
    board.capture(0.5)  # discard what was queued
    board.skipped, board.temps = 0, []
    t, v = board.capture(args.seconds)
    print_timing(t, v)
    print(f"bad bytes: {board.skipped}")
    n = max(1, len(v) // 10)
    drift = v[-n:].mean(axis=0) - v[:n].mean(axis=0)  # last tenth minus first tenth
    print(f"\n{'axis':>14} {'mean':>9} {'std':>7} {'drift':>7}   (uT)")
    for name, m, s, d in zip(AXES, v.mean(axis=0), v.std(axis=0), drift, strict=True):
        print(f"{name:>14} {m:9.1f} {s:7.2f} {d:7.1f}")
    seconds = np.array([w.std(axis=0) for w in np.array_split(v, max(1, round(t[-1] - t[0])))])
    noise = np.median(seconds, axis=0).max()
    print(
        f"\nnoise within 1 s, worst axis: {noise:.2f} uT (need <= {MAX_NOISE:.0f}): {verdict(noise <= MAX_NOISE)}"
    )
    print(
        f"slow shift over the run, worst axis: {np.abs(drift).max():.1f} uT (std over the whole run {v.std(axis=0).max():.1f})"
    )
    temps = np.array(board.temps)
    for f in (0, 1):
        chips = temps[:, f * 5 : f * 5 + 5].mean(axis=1)
        print(f"finger {f + 1} chip temperature: {chips[:n].mean():.1f} -> {chips[-n:].mean():.1f} C")


def cmd_log(board, args):
    if os.path.exists(args.out) and not args.force:
        sys.exit(f"{args.out} already exists (use --force to overwrite)")
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "phase", *AXES])

        def run(phase, seconds, text):
            print(f"  {text}  ({seconds:.0f} s)", flush=True)
            board.capture(seconds, lambda t, v: w.writerow([f"{t:.4f}", phase, *(f"{x:.2f}" for x in v)]))

        for finger in args.finger or (1, 2):
            input(f"\nFINGER {finger}: hands off, gripper still. Press Enter to start... ")
            board.capture(0.3)
            run(f"f{finger}:rest", 5, "hands OFF")
            for key, text in PRESSES:
                run(f"f{finger}:get-ready", 2, f"... next: {text}")
                run(f"f{finger}:{key}", args.press_seconds, f">>> {text} NOW")
                run(f"f{finger}:release", 2, "let go")
    print(f"\nSaved {args.out}. Next: python {sys.argv[0]} report {args.out}")


def cmd_report(args):
    with open(args.file, newline="") as fh:
        rows = list(csv.reader(fh))
    if rows[0][2:] != AXES or len(rows) < 3:
        sys.exit("Not a log made by this script, or it is empty")
    t = np.array([float(r[0]) for r in rows[1:]])
    phase = np.array([r[1] for r in rows[1:]])
    v = np.array([[float(x) for x in r[2:]] for r in rows[1:]])
    ok = True

    # Rate within phases only: the log pauses while waiting for Enter
    runs = np.split(np.arange(len(t)), np.flatnonzero(phase[1:] != phase[:-1]) + 1)
    dt = np.concatenate([np.diff(t[r]) for r in runs if len(r) > 1])
    rate, jitter = 1 / dt.mean(), dt.std() / dt.mean()
    print(
        f"rate {rate:.1f} Hz: {verdict(rate >= MIN_RATE_HZ)}    jitter {100 * jitter:.0f} %: {verdict(jitter < MAX_JITTER)}"
    )
    ok &= rate >= MIN_RATE_HZ and jitter < MAX_JITTER

    used = np.abs(v).max(axis=0) / FULL_SCALE
    clipped = [AXES[i] for i in np.flatnonzero(used >= CLIP_FRACTION)]
    print(
        f"range: most-used axis {AXES[used.argmax()]} at {100 * used.max():.0f} % of full scale: {verdict(not clipped)}"
    )
    for name in clipped:
        print(f"  CLIPPING: {name}")
    ok &= not clipped

    tested = [f for f in (1, 2) if (phase == f"f{f}:rest").any()]
    for f in tested:
        cols = slice((f - 1) * 15, f * 15)
        rest = v[phase == f"f{f}:rest"][:, cols]
        zero, noise = rest.mean(axis=0), np.maximum(rest.std(axis=0), 1e-6)
        if not rest.any():
            print(f"\nfinger {f}: NOT DETECTED (all zeros)")
            ok = False
            continue
        print(f"\nfinger {f}: noise std median {np.median(noise):.1f}, worst {noise.max():.1f} uT")
        for key, _ in PRESSES:
            sel = v[phase == f"f{f}:{key}"][:, cols]
            if not len(sel):
                print(f"  {key:>8}: MISSING")
                ok = False
                continue
            # 95th percentile over the press, so one odd sample doesn't decide it
            signal = np.percentile(np.abs(sel - zero), 95, axis=0)
            best = (signal / noise).argmax()
            line = f"  {key:>8}: {signal.max():6.0f} uT, best {signal[best] / noise[best]:5.0f} x noise on {AXES[cols][best]}"
            if key == "light":
                passed = signal[best] / noise[best] > MIN_SNR
                ok &= passed
                line += f"  (need > {MIN_SNR:.0f} x): {verdict(passed)}"
            print(line)
    complete = tested == [1, 2]
    print(f"\nGATE 1: {verdict(ok) if complete else 'INCOMPLETE (only finger ' + str(tested) + ' logged)'}")
    plot(args, t, phase, v, tested)


def plot(args, t, phase, v, tested):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(no plot: matplotlib is not installed)")
        return
    for f in tested:
        sel = np.char.startswith(phase, f"f{f}:")
        x, ph = t[sel] - t[sel][0], phase[sel]
        d = v[sel][:, (f - 1) * 15 : f * 15]
        d = d - d[ph == f"f{f}:rest"].mean(axis=0)
        fig, axs = plt.subplots(5, 1, figsize=(13, 11), sharex=True, sharey=True, layout="constrained")
        for c, ax in enumerate(axs):
            for a in range(3):
                ax.plot(x, d[:, 3 * c + a], lw=0.9, label="xyz"[a])
            ax.set_ylabel(f"chip {c} (uT)")
            ax.grid(alpha=0.3)
            for key, _ in PRESSES:
                w = x[ph == f"f{f}:{key}"]
                if len(w):
                    ax.axvspan(w[0], w[-1], color="0.9", zorder=0)
                    if c == 0:
                        ax.text(
                            (w[0] + w[-1]) / 2,
                            1.02,
                            key,
                            transform=ax.get_xaxis_transform(),
                            ha="center",
                            fontsize=8,
                        )
        axs[0].legend(loc="upper left", ncols=3, fontsize=8)
        axs[-1].set_xlabel("time (s)")
        fig.suptitle(f"Finger {f}: change from rest, raw values")
        out = f"{os.path.splitext(args.file)[0]}_f{f}.png"
        fig.savefig(out, dpi=110)
        plt.close(fig)
        print(f"plot: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("stream", "noise", "log"):
        p = sub.add_parser(name)
        which = p.add_mutually_exclusive_group(required=True)
        which.add_argument("--side", choices=PORTS)
        which.add_argument("--port")
        if name == "noise":
            p.add_argument("--seconds", type=float, default=60)
        if name == "log":
            p.add_argument("--out", required=True)
            p.add_argument("--finger", type=int, choices=(1, 2), action="append", help="default: both")
            p.add_argument("--press-seconds", type=float, default=4)
            p.add_argument("--force", action="store_true")
    sub.add_parser("report").add_argument("file")
    args = ap.parse_args()
    if args.cmd == "report":
        return cmd_report(args)
    try:
        {"stream": cmd_stream, "noise": cmd_noise, "log": cmd_log}[args.cmd](
            Board(args.port or PORTS[args.side]), args
        )
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
