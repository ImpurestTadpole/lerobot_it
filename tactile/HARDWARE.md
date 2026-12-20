# OB15 tactile hardware (Stage 0)

Checked 19 Dec 2026. Sources: device listing on the Jetson, the firmware source, and the tests of 18-19 Dec.

| | Left gripper (G1) | Right gripper (G2) |
|---|---|---|
| Computer | Jetson (`jetson`) | Jetson (`jetson`) |
| Microcontroller | 1x Adafruit QT Py RP2040 | 1x Adafruit QT Py RP2040 |
| USB serial number | `DF63B83123410F2B` | `DF63B831239D442D` |
| USB vendor:product | `239a:80f7` | `239a:80f7` |
| Finger 1 (chips 0-4) | STEMMA QT socket, `Wire1` (GP22/GP23) | same |
| Finger 2 (chips 5-9) | SDA/SCL pads, `Wire` (GP24/GP25) | same |
| Resting magnet direction | finger 1 z negative, finger 2 z positive | both z positive |
| Gripper homing offset | 477 | -1307 |
| Interference table (`~/eFlesh/tools`) | `gripper_xtalk_table_new_tips.npz` | `gripper_xtalk_table_gripper2.npz` |

Always open a board by `/dev/ob15_tactile_*` or `/dev/serial/by-id/...`; `ttyACM` numbers change.

## Firmware

- Loaded on both since 19 Dec 2026: `~/eFlesh/arduino/10X_eflesh_stream_rp2040_400k` (.uf2 sha256 `eea742f5...`). It reads both I2C buses, so two stock boards with
  the same addresses work on one QT Py. The stock `5X_eflesh_stream` reads one board only and is not used.
- Fingertips are detected at start-up only. After plugging one in, press RESET once.
- Chip settings: gain 1, resolution 2, digital filter 4, burst mode. I2C clock 400 kHz.
- Rollback: `10X_eflesh_stream_rp2040` (100 kHz, about 80 Hz, sha256 `68220be6...`). Both .uf2 files and `flash_side.sh`
  are in `~/eFlesh/firmware` on the Jetson.

## Data

- USB serial, opened at 115200 baud (the baud rate has no effect on a USB port).
- One record = 162 bytes: 10 chips x (t, x, y, z) as little-endian float32, then CR LF.
- 30 magnetic values per gripper: 15 per finger. Units: x, y, z in microtesla, t in degrees C.
- Smallest step: 2.4 uT (x, y), 3.9 uT (z). Full scale: about +/-78,600 uT (x, y) and +/-126,900 uT (z).
- A fingertip that was not detected sends zeros. Text lines starting with `#` can appear between records.
- Rate: 257 Hz left, 261 Hz right.

## Stable device names (installed 19 Dec 2026)

`tactile/udev/99-ob15-tactile.rules` gives `/dev/ob15_tactile_left` and `/dev/ob15_tactile_right`. They survive a reboot.
The code still uses the by-id paths by default. To install again on the Jetson:

    sudo cp tactile/udev/99-ob15-tactile.rules /etc/udev/rules.d/
    sudo udevadm control --reload && sudo udevadm trigger --subsystem-match=tty

## Not known

- Which jaw is finger 1. Probably finger 1 = left pad and finger 2 = right pad on both grippers, seen from the arm with
  the camera on top. This assumes the pads were pressed in the requested order; not confirmed separately.
