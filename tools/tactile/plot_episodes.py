#!/usr/bin/env python
"""Viewer for the fingertip signals of recorded OB15 episodes, with the cameras and a frame scrubber.

    python tools/tactile/plot_episodes.py RECORDING_DIR [RECORDING_DIR ...] [--index OUT.html]

For each recording (a LeRobot dataset folder; ``<dir>.log`` next to it is read if present) it writes
``<dir>_tactile.html`` next to the folder: one self-contained page per recording, opened in a browser.
Per episode and gripper it shows the position and command with the touch flags, both fingers' force with
the contact stop limit, every chip's corrected change, a per-chip view of the current frame, and the raw
readings and their timing if the dataset has them. The camera videos (``<dir>/videos/...``) play in step
with the scrubber when they are there; the page says so when they are not. ``--index`` writes a page
linking all of them with the findings.

Findings per episode: the real loop rate against the labelled fps (LeRobot labels frame k as k / fps), a
sensor that sent nothing (all its values zero), a chip whose corrected values are exactly zero for a while
(frozen chip), frames that repeat the previous reading exactly (stale board), the raw record count and age
when recorded, and contact stops from the log compared with the force crossing the limit in the data.
Reads only; nothing is opened or moved.
"""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ("left", "right")
FINGERS = (1, 2)
CAMERAS = ("left_wrist", "right_wrist", "head")
FROZEN_FRAMES = 15  # 0.5 s at 30 fps


def load(root: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """info.json, all frames, and the episode table."""
    info = json.loads((root / "meta" / "info.json").read_text())
    data = pd.concat([pd.read_parquet(f) for f in sorted((root / "data").rglob("*.parquet"))])
    episodes = pd.concat(
        [pd.read_parquet(f) for f in sorted((root / "meta" / "episodes").rglob("*.parquet"))]
    )
    return info, data.sort_values("index").reset_index(drop=True), episodes.set_index("episode_index")


def column(data: pd.DataFrame, info: dict, key: str, name: str) -> np.ndarray | None:
    """One named value of a vector feature, per frame; None if the dataset does not have it."""
    names = info["features"].get(key, {}).get("names")
    if not names or name not in names:
        return None
    return np.stack(data[key].to_numpy())[:, names.index(name)].astype(float)


def parse_log(log: Path) -> dict:
    """Contact stop settings, per-episode loop rate and contact stops, and warnings worth showing."""
    out = {"limit": None, "release": None, "cadence": {}, "stops": {}, "notes": []}
    if not log.is_file():
        out["notes"].append(f"no log ({log.name}): loop rate and contact stop lines unknown")
        return out
    lines = log.read_text(errors="replace").splitlines()
    text = "\n".join(lines)
    for what in ("limit", "release"):
        if m := re.search(rf"contact_stop_{what}'?[:=]\s*([0-9.]+)", text):
            out[what] = float(m.group(1))

    # Split into attempts: from the start (the VR "gate open" if there is one) to the end of recording.
    # Re-recorded attempts are dropped; the rest are the saved episodes, in order.
    def clock(line: str) -> float | None:
        m = re.search(r"\d{4}-\d\d-\d\d (\d\d):(\d\d):(\d\d)", line)
        return None if m is None else int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))

    attempts, cur = [], None
    for line in lines:
        if "Starting Episode" in line:
            cur = {"start": clock(line), "events": [], "ended": False, "discarded": False}
            attempts.append(cur)
        elif cur is None:
            continue
        elif "Recording gate open" in line:  # frames are saved from here; before it the robot only moves
            cur.update(start=clock(line), events=[], ended=False)
        elif (m := re.search(r"Contact stop: (\w+) fingertip force ([0-9.]+)", line)) and not cur["ended"]:
            cur["events"].append({"arm": m.group(1), "force": float(m.group(2)), "s": clock(line) - cur["start"],
                                  "clock": re.search(r"\d\d:\d\d:\d\d", line).group(0)})  # fmt: skip
        elif "record_loop breaking on exit_early" in line:
            cur["ended"] = True
            cur["discarded"] |= "rerecord_episode=True" in line
        elif "Re-record episode" in line:
            cur["discarded"] = True
        if m := re.search(r"Cadence \(episode (\d+)\): ([0-9.]+) Hz", line):
            out["cadence"][int(m.group(1))] = float(m.group(2))
    saved = [a for a in attempts if not a["discarded"]]
    if len(saved) < len(out["cadence"]):
        out["notes"].append("log: could not tell which contact stop lines belong to which episode")
    else:
        out["stops"] = {k: a["events"] for k, a in enumerate(saved)}
    for label, pat in {
        "frozen chip": r"frozen - output zeroed",
        "tactile readings lost": r"no readings, sending zeros",
        "eFlesh serial read failed": r"eFlesh serial read failed",
        "head/wrist camera frame too old": r"latest frame is too old",
        "camera delivered no new frame": r"delivered no new frame",
    }.items():
        if n := len(re.findall(pat, text)):
            out["notes"].append(f"log, whole session: {label} x{n}")
    return out


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) of each run of True."""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist(), strict=True))


def arm_data(ep: pd.DataFrame, info: dict, arm: str) -> dict | None:
    """Everything the page shows for one gripper in one episode, as plain lists."""
    s = "observation.state"
    pos = column(ep, info, s, f"{arm}_arm_gripper.pos")
    force = [column(ep, info, s, f"{arm}_tactile_f{f}.force") for f in FINGERS]
    if pos is None or force[0] is None:
        return None
    chips = []
    for f in FINGERS:
        for c in range(5):
            xyz = [column(ep, info, s, f"{arm}_tactile_f{f}c{c}.{a}") for a in "xyz"]
            chips.append(np.stack(xyz, 1) if xyz[0] is not None else np.zeros((len(pos), 3)))
    chips = np.stack(chips, 1)  # (frames, 10, 3)
    raw = (
        np.stack(ep[f"observation.tactile.{arm}"].to_numpy()).astype(float)
        if f"observation.tactile.{arm}" in ep
        else None
    )
    sync = (
        np.stack(ep[f"observation.tactile.{arm}_sync"].to_numpy()).astype(float)
        if f"observation.tactile.{arm}_sync" in ep
        else None
    )
    cmd = column(ep, info, "action", f"{arm}_arm_gripper.pos")
    touch = [column(ep, info, s, f"{arm}_tactile_f{f}.touch") for f in FINGERS]
    r1 = lambda a: np.round(a, 1).tolist()  # noqa: E731
    return {
        "pos": r1(pos), "cmd": None if cmd is None else r1(cmd), "force": [r1(f) for f in force],
        "touch": [None if t is None else t.astype(int).tolist() for t in touch],
        "chips": r1(chips.reshape(len(pos), -1)),  # per frame: 10 chips x (x, y, z)
        "raw": None if raw is None else np.round(raw, 3).tolist(),
        "sync": None if sync is None else np.round(sync, 2).tolist(),
        "_chips": chips, "_force": force, "_sync": sync,
    }  # fmt: skip


def findings(d: dict, arm: str, fps: float, limit: float | None) -> tuple[list[str], list[int]]:
    """Problems found in one gripper's data, and the frames where the force went over the limit."""
    out, t = [], (lambda i: f"frame {i} ({i / fps:.1f} s)")
    chips, force = d["_chips"], np.stack(d["_force"], 1)
    dead = np.all(chips == 0, (1, 2)) & np.all(force == 0, 1)
    for a, b in runs(dead):
        if b - a >= 2:
            out.append(
                f"{arm}: all tactile values zero from {t(a)} for {b - a} frames: no readings from the board"
            )
    for k in range(10):
        zero = np.all(chips[:, k] == 0, 1) & ~dead
        for a, b in runs(zero):
            if b - a >= FROZEN_FRAMES:
                out.append(
                    f"{arm} f{k // 5 + 1} chip {k % 5}: exactly zero from {t(a)} for {b - a} frames: frozen chip"
                )
    same = np.r_[False, np.all(chips[1:] == chips[:-1], (1, 2))] & ~dead
    for a, b in runs(same):
        if b - a >= 2:
            out.append(f"{arm}: the same reading in {b - a + 1} frames in a row from {t(a - 1)}: stale board")
    if d["_sync"] is not None:
        valid, age, count = d["_sync"][:, 0], d["_sync"][:, 1], d["_sync"][:, 2]
        if (valid == 0).any():
            out.append(f"{arm}: no raw reading in {int((valid == 0).sum())} frames")
        if (valid == 1).sum() > 1:
            steps = np.diff(count[valid == 1])
            out.append(f"{arm}: raw records per frame median {np.median(steps):.1f} (min {steps.min():.0f}); "
                       f"reading age median {np.median(age[valid == 1]):.1f} ms, max {age[valid == 1].max():.1f} ms")  # fmt: skip
            if (steps <= 0).any():
                out.append(f"{arm}: the same raw record in {int((steps <= 0).sum())} consecutive frames")
    over = []
    if limit:
        strongest = force.max(1)
        over = (np.flatnonzero((strongest[1:] > limit) & (strongest[:-1] <= limit)) + 1).tolist()
    return out, over


def episode_page_data(  # noqa: D103
    root: Path, info: dict, ep: pd.DataFrame, meta: pd.Series, log: dict
) -> dict:
    fps = float(info["fps"])
    idx = int(ep["episode_index"].iloc[0])
    arms, notes, over = {}, [], {}
    for arm in ARMS:
        d = arm_data(ep, info, arm)
        if d is None:
            continue
        n, o = findings(d, arm, fps, log["limit"])
        notes += n
        over[arm] = o
        arms[arm] = {k: v for k, v in d.items() if not k.startswith("_")}
    real = log["cadence"].get(idx)
    if real is not None and abs(real - fps) > 0.5:
        notes.insert(0, f"loop ran at {real:.2f} Hz, labelled {fps:.0f} fps: real time is {fps / real:.2f} x the "
                        f"labelled time, and the video plays {fps / real:.2f} x too fast")  # fmt: skip
    elif real is None:
        notes.insert(0, "real loop rate for this episode not in the log")
    rate = real or fps
    for arm in arms:
        logged = [e for e in log["stops"].get(idx, []) if e["arm"] == arm]
        if logged or over.get(arm):
            near = ", ".join(
                f"{e['force']:.0f} at {e['clock']} (about frame {e['s'] * rate:.0f})" for e in logged
            )
            notes.append(f"{arm}: contact stops in the log: {len(logged)} ({near or 'none'}; log times are whole "
                         f"seconds, so within about +-{2 * rate:.0f} frames); force crossing the {log['limit']:.0f} limit in the "
                         f"data: {len(over[arm])} (frames {', '.join(map(str, over[arm])) or 'none'}). A stop is logged "
                         "once until the gripper opens; crossing again while held is not logged.")  # fmt: skip
    videos = {}
    for cam in CAMERAS:
        key = f"observation.images.{cam}"
        if key in info["features"] and f"videos/{key}/from_timestamp" in meta:
            rel = info["video_path"].format(
                video_key=key, chunk_index=int(meta[f"videos/{key}/chunk_index"]), file_index=int(meta[f"videos/{key}/file_index"])
            )  # fmt: skip
            videos[cam] = {"src": f"{root.name}/{rel}", "from": float(meta[f"videos/{key}/from_timestamp"]),
                           "here": (root / rel).is_file()}  # fmt: skip
    return {
        "index": idx, "frames": len(ep), "fps": fps, "real_hz": real, "arms": arms, "over": over,
        "notes": notes or ["no problems found"], "videos": videos,
    }  # fmt: skip


PAGE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
body{font-family:system-ui,sans-serif;margin:10px;background:#fafafa;color:#222}
h1{font-size:18px;margin:4px 0}
#bar{position:sticky;top:0;background:#fafafa;padding:6px 0;z-index:2;border-bottom:1px solid #ddd}
#bar input[type=range]{width:60%;vertical-align:middle}
#vids{display:flex;gap:8px;flex-wrap:wrap;margin:6px 0}
.vid{flex:1;min-width:260px;max-width:480px;font-size:12px}
.vid video{width:100%;background:#000;display:block}
.missing{background:#eee;color:#666;padding:30px 8px;text-align:center}
#cols{display:flex;gap:12px}
.col{flex:1;min-width:0}
canvas.plot{width:100%;height:120px;display:block;cursor:crosshair;background:#fff;border:1px solid #ddd;margin-bottom:3px}
canvas.chipv{width:100%;height:170px;display:block;background:#fff;border:1px solid #ddd}
.lab{font-size:12px;color:#555;margin:6px 0 1px}
#notes li{font-size:13px}
.key{font-size:12px;color:#666}
</style></head><body>
<h1>__TITLE__</h1>
<div id="bar">
 <select id="ep"></select>
 <button id="play">play</button>
 <select id="speed"><option value="1">labelled speed</option><option value="real">real speed</option><option value="0.25">0.25x</option></select>
 <input id="slider" type="range" min="0" value="0">
 <span id="readout"></span>
 <div class="key">Arrows: 1 frame, shift+arrows: 10 frames, space: play. Click or drag in any plot to jump. The address
 (#ep=..&amp;frame=..) opens this frame again.</div>
</div>
<ul id="notes"></ul>
<div id="vids"></div>
<div id="cols"></div>
<script>
const DATA = __DATA__;
const C1 = "#1f77b4", C2 = "#ff7f0e", CHIP = ["#440154", "#3b528b", "#21918c", "#5ec962", "#c8a800"];
let E = null, frame = 0, playing = false, last = 0, acc = 0;
const plots = [];
const $ = (id) => document.getElementById(id);

DATA.episodes.forEach((e, i) => { const o = document.createElement("option"); o.value = i;
  o.textContent = `episode ${e.index} (${e.frames} frames)`; $("ep").appendChild(o); });
$("ep").onchange = () => load(+$("ep").value);
$("slider").oninput = () => setFrame(+$("slider").value);
$("play").onclick = () => { playing = !playing; $("play").textContent = playing ? "pause" : "play";
  for (const v of document.querySelectorAll("video")) playing ? 0 : v.pause(); last = performance.now(); acc = 0; };
document.onkeydown = (ev) => {
  if (ev.target.tagName === "SELECT") return;
  if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") { setFrame(frame + (ev.key === "ArrowRight" ? 1 : -1) * (ev.shiftKey ? 10 : 1)); ev.preventDefault(); }
  if (ev.key === " ") { $("play").click(); ev.preventDefault(); }
};

function col(arr, k) { return arr.map((r) => r[k]); }
function mag(e, arm, chip) { return e.arms[arm].chips.map((r) => Math.hypot(r[chip * 3], r[chip * 3 + 1], r[chip * 3 + 2])); }

function load(i) {
  E = DATA.episodes[i]; frame = 0; plots.length = 0;
  $("slider").max = E.frames - 1;
  $("notes").innerHTML = E.notes.concat(DATA.notes).map((n) => `<li>${n.replace(/&/g, "&amp;").replace(/</g, "&lt;")}</li>`).join("");
  const vids = $("vids"); vids.innerHTML = "";
  for (const [cam, v] of Object.entries(E.videos)) {
    const d = document.createElement("div"); d.className = "vid";
    d.innerHTML = `<div>${cam}</div>` + (v.here === false
      ? `<div class="missing">video not next to this page:<br>${v.src}</div>`
      : `<video muted preload="auto" src="${v.src}"></video>`);
    vids.appendChild(d);
    const el = d.querySelector("video");
    if (el) { el.dataset.from = v.from; el.onerror = () => { d.innerHTML = `<div>${cam}</div><div class="missing">cannot play ${v.src}</div>`; }; }
  }
  const cols = $("cols"); cols.innerHTML = "";
  for (const arm of ["left", "right"]) {
    const c = document.createElement("div"); c.className = "col"; cols.appendChild(c);
    const a = E.arms[arm];
    if (!a) { c.innerHTML = `<div class="lab">${arm}: no tactile data</div>`; continue; }
    const add = (label, spec) => {
      const l = document.createElement("div"); l.className = "lab"; l.textContent = label; c.appendChild(l);
      const cv = document.createElement("canvas"); cv.className = "plot"; c.appendChild(cv);
      plots.push(Object.assign({ cv }, spec));
      const jump = (ev) => { const r = cv.getBoundingClientRect(); setFrame(Math.round((ev.clientX - r.left) / r.width * (E.frames - 1))); };
      cv.onmousedown = (ev) => { jump(ev); cv.onmousemove = jump; };
      window.addEventListener("mouseup", () => { cv.onmousemove = null; });
    };
    const bands = [];
    a.touch.forEach((t, f) => t && bands.push({ data: t, color: f ? C2 : C1, row: f }));
    add(`${arm} gripper: position (black), command (dotted); bars: touch, finger 1 blue, finger 2 orange`,
      { series: [{ d: a.pos, c: "#000" }].concat(a.cmd ? [{ d: a.cmd, c: "#000", dash: [3, 3] }] : []), y: [-5, 105], bands });
    const lines = [];
    if (DATA.limit) lines.push({ y: DATA.limit, c: "red", label: `stop limit ${DATA.limit}` });
    if (DATA.release) lines.push({ y: DATA.release, c: "#c66", dash: [2, 3], label: `release ${DATA.release}` });
    add(`${arm} force: finger 1 blue, finger 2 orange; red triangles: force crossed the limit`,
      { series: [{ d: a.force[0], c: C1 }, { d: a.force[1], c: C2 }], lines, marks: E.over[arm] || [] });
    for (const f of [0, 1]) add(`${arm} finger ${f + 1}: each chip's corrected |change| (chips 0-4: dark to yellow)`,
      { series: [0, 1, 2, 3, 4].map((k) => ({ d: mag(E, arm, f * 5 + k), c: CHIP[k] })) });
    if (a.raw) {
      add(`${arm} raw: chip temperature (deg C)`, { series: [...Array(10).keys()].map((k) => ({ d: col(a.raw, k * 4), c: CHIP[k % 5], dash: k >= 5 ? [4, 2] : null })) });
      add(`${arm} raw: reading age (ms, red) and records since the previous frame (grey)`,
        { series: [{ d: col(a.sync, 1), c: "red" }, { d: col(a.sync, 2).map((x, i, s) => (i ? x - s[i - 1] : null)), c: "#888" }] });
    }
    const l = document.createElement("div"); l.className = "lab";
    l.textContent = `${arm} chips at this frame: circle = |change| (red at the stop limit), arrow = x/y, bar = z (up +)`;
    c.appendChild(l);
    const cv = document.createElement("canvas"); cv.className = "chipv"; c.appendChild(cv);
    plots.push({ cv, chipview: arm });
  }
  for (const p of plots) prepare(p);
  setFrame(0);
}

function prepare(p) {
  const cv = p.cv, dpr = window.devicePixelRatio || 1;
  cv.width = cv.clientWidth * dpr; cv.height = cv.clientHeight * dpr;
  if (p.chipview) return;
  const W = cv.width, H = cv.height, n = E.frames, g = cv.getContext("2d");
  let lo = Infinity, hi = -Infinity;
  for (const s of p.series) for (const v of s.d) if (v !== null && isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  for (const l of p.lines || []) hi = Math.max(hi, l.y * 1.05);
  if (p.y) [lo, hi] = p.y;
  if (!(hi > lo)) { lo -= 1; hi += 1; }
  const pad = (hi - lo) * 0.05; lo -= p.y ? 0 : pad; hi += p.y ? 0 : pad;
  const X = (i) => (i / Math.max(n - 1, 1)) * W, Y = (v) => H - ((v - lo) / (hi - lo)) * H;
  p.X = X; p.Y = Y;
  const off = document.createElement("canvas"); off.width = W; off.height = H;
  const o = off.getContext("2d");
  o.font = `${10 * dpr}px sans-serif`; o.fillStyle = "#999";
  o.fillText(hi.toFixed(0), 2, 10 * dpr); o.fillText(lo.toFixed(0), 2, H - 2);
  for (const b of p.bands || []) { o.fillStyle = b.color; o.globalAlpha = 0.5;
    b.data.forEach((v, i) => v && o.fillRect(X(i), b.row * 6 * dpr, Math.max(W / n, 1), 6 * dpr)); o.globalAlpha = 1; }
  for (const l of p.lines || []) { o.strokeStyle = l.c; o.setLineDash(l.dash || [6, 4]); o.beginPath(); o.moveTo(0, Y(l.y)); o.lineTo(W, Y(l.y)); o.stroke(); }
  o.setLineDash([]);
  for (const s of p.series) {
    o.strokeStyle = s.c; o.lineWidth = dpr; o.setLineDash(s.dash || []); o.beginPath(); let pen = false;
    s.d.forEach((v, i) => { if (v === null) { pen = false; return; } pen ? o.lineTo(X(i), Y(v)) : o.moveTo(X(i), Y(v)); pen = true; });
    o.stroke();
  }
  o.setLineDash([]); o.fillStyle = "red";
  for (const m of p.marks || []) { const x = X(m); o.beginPath(); o.moveTo(x - 5 * dpr, 2); o.lineTo(x + 5 * dpr, 2); o.lineTo(x, 10 * dpr); o.fill(); }
  p.off = off;
}

function draw(p) {
  const g = p.cv.getContext("2d"), W = p.cv.width, H = p.cv.height, dpr = window.devicePixelRatio || 1;
  g.clearRect(0, 0, W, H);
  if (p.chipview) return drawChips(p, g, W, H, dpr);
  g.drawImage(p.off, 0, 0);
  const x = p.X(frame); g.strokeStyle = "rgba(0,0,0,.5)"; g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke();
  g.font = `${10 * dpr}px sans-serif`; g.fillStyle = "#000";
  const vals = p.series.map((s) => s.d[frame]).filter((v) => v !== null && v !== undefined).map((v) => v.toFixed(1)).join(" / ");
  g.fillText(vals, Math.min(x + 4, W - 120 * dpr), H - 4 * dpr);
}

function drawChips(p, g, W, H, dpr) {
  const a = E.arms[p.chipview], r = a.chips[frame], lim = DATA.limit || 600;
  const cw = W / 5, ch = H / 2;
  g.font = `${10 * dpr}px sans-serif`; g.textAlign = "center";
  for (let k = 0; k < 10; k++) {
    const cx = (k % 5 + 0.5) * cw, cy = (Math.floor(k / 5) + 0.5) * ch, x = r[k * 3], y = r[k * 3 + 1], z = r[k * 3 + 2];
    const m = Math.hypot(x, y, z), t = Math.min(m / lim, 1), rad = Math.min(cw, ch) * 0.3;
    g.fillStyle = `rgb(${Math.round(255 * t)},${Math.round(200 * (1 - t))},${Math.round(80 * (1 - t))})`;
    g.globalAlpha = 0.25 + 0.75 * t; g.beginPath(); g.arc(cx, cy, rad * (0.35 + 0.65 * t), 0, 7); g.fill(); g.globalAlpha = 1;
    const s = rad / Math.max(lim / 2, 1);
    g.strokeStyle = "#000"; g.lineWidth = 1.5 * dpr; g.beginPath(); g.moveTo(cx, cy); g.lineTo(cx + x * s, cy - y * s); g.stroke();
    g.fillStyle = z >= 0 ? "#2a7" : "#a27"; const zh = Math.max(-rad, Math.min(rad, z * s));
    g.fillRect(cx + rad + 4 * dpr, cy - Math.max(zh, 0), 5 * dpr, Math.abs(zh));
    g.fillStyle = "#000"; g.fillText(`f${Math.floor(k / 5) + 1} c${k % 5}: ${m.toFixed(0)}`, cx, cy + rad + 12 * dpr);
    if (a.raw) { g.fillStyle = "#666"; g.fillText(`${a.raw[frame][k * 4].toFixed(1)} C`, cx, cy - rad - 3 * dpr); }
  }
}

function setFrame(f) {
  frame = Math.max(0, Math.min(E.frames - 1, f)); $("slider").value = frame;
  const lab = frame / E.fps, real = E.real_hz ? frame / E.real_hz : null;
  $("readout").textContent = `frame ${frame} / ${E.frames - 1} · ${lab.toFixed(2)} s labelled` +
    (real !== null ? ` · about ${real.toFixed(2)} s real (loop ${E.real_hz.toFixed(1)} Hz)` : "");
  for (const p of plots) draw(p);
  history.replaceState(null, "", `#ep=${$("ep").value}&frame=${frame}`);
  if (!playing) for (const v of document.querySelectorAll("video")) {
    const t = +v.dataset.from + (frame + 0.5) / E.fps;
    if (Math.abs(v.currentTime - t) > 0.001) v.currentTime = t;
  }
}

function tick(now) {
  if (playing && E) {
    const sp = $("speed").value, rate = sp === "real" ? (E.real_hz || E.fps) : E.fps * +sp;
    acc += (now - last) / 1000 * rate; last = now;
    const step = Math.floor(acc);
    if (step > 0) { acc -= step;
      if (frame + step >= E.frames - 1) { setFrame(E.frames - 1); $("play").click(); }
      else { setFrame(frame + step);
        for (const v of document.querySelectorAll("video")) {
          const t = +v.dataset.from + (frame + 0.5) / E.fps;
          v.playbackRate = rate / E.fps;
          if (v.paused) v.play().catch(() => {});
          if (Math.abs(v.currentTime - t) > 0.15) v.currentTime = t;
        } } }
  } else last = now;
  requestAnimationFrame(tick);
}
window.onresize = () => { for (const p of plots) prepare(p); setFrame(frame); };
const H = Object.fromEntries(location.hash.slice(1).split("&").map((x) => x.split("=")));
$("ep").value = Math.min(+H.ep || 0, DATA.episodes.length - 1); load(+$("ep").value);
if (H.frame) setFrame(+H.frame);
requestAnimationFrame(tick);
</script></body></html>
"""


def main() -> None:  # noqa: D103
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recordings", nargs="+", type=Path)
    p.add_argument(
        "--index", type=Path, help="also write a page linking every recording's page, with the findings"
    )
    args = p.parse_args()
    summary = []
    for root in args.recordings:
        root = root.resolve()
        if not (root / "meta" / "info.json").is_file():
            continue
        info, data, episodes = load(root)
        log = parse_log(root.parent / f"{root.name}.log")
        eps = [
            episode_page_data(root, info, ep.reset_index(drop=True), episodes.loc[i], log)
            for i, ep in data.groupby("episode_index")
        ]
        eps = [e for e in eps if e["arms"]]
        if not eps:
            print(f"{root.name}: no tactile values in this dataset, skipped")
            continue
        page = root.parent / f"{root.name}_tactile.html"
        payload = {"limit": log["limit"], "release": log["release"], "notes": log["notes"], "episodes": eps}
        title = html.escape(f"{root.name}: fingertips")
        page.write_text(
            PAGE.replace("__TITLE__", title).replace("__DATA__", json.dumps(payload, separators=(",", ":")))
        )
        print(f"{page}  ({page.stat().st_size / 1e6:.1f} MB)")
        for e in eps:
            missing = [c for c, v in e["videos"].items() if not v["here"]]
            print(
                f"  episode {e['index']}: "
                + "; ".join(e["notes"])
                + (f"; videos not here: {', '.join(missing)}" if missing else "")
            )
        for n in log["notes"]:
            print(f"  {n}")
        summary.append((page, eps, log["notes"]))
    if args.index:
        out = ["<!DOCTYPE html><html><head><meta charset='utf-8'><title>OB15 fingertip recordings</title>",
               "<style>body{font-family:system-ui,sans-serif;margin:16px}li{font-size:13px}</style></head><body>",
               "<h1>OB15 fingertip recordings</h1>"]  # fmt: skip
        for page, eps, notes in summary:
            out.append(f"<h2><a href='{html.escape(page.name)}'>{html.escape(page.stem)}</a></h2>")
            for e in eps:
                out.append(f"<b>episode {e['index']}</b> ({e['frames']} frames)<ul>")
                out += [f"<li>{html.escape(n)}</li>" for n in e["notes"]]
                out.append("</ul>")
            out += [f"<div>{html.escape(n)}</div>" for n in notes]
        args.index.write_text("\n".join(out + ["</body></html>"]))
        print(f"index: {args.index}")


if __name__ == "__main__":
    main()
