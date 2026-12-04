"""Calibrate a wrist camera's lens from checkerboard photos (OpenCV fisheye model).

    uv run python scripts/calibrate_wrist.py PHOTOS_DIR --cols 9 --rows 6 --square-mm 25 [--model pinhole]

PHOTOS_DIR holds images from the wrist camera at the resolution the robot records (640 x 360),
showing a printed checkerboard: --cols and --rows count its INNER corners, --square-mm is the side
of one square. Take 15-30 photos: the board near and far, tilted, and in every part of the image,
the corners and edges especially (that is where a 130 deg lens distorts most).

Prints the RMS reprojection error, K and D, and the `lens:` block for configs/ob15_right_arm.yaml
(cameras.right_wrist and cameras.left_wrist, if both cameras share the lens). Writes
PHOTOS_DIR/undistorted_preview.png: one photo straightened, to check the board's lines come out
straight.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", type=Path)
    ap.add_argument("--cols", type=int, required=True, help="inner corners along the board's width")
    ap.add_argument("--rows", type=int, required=True, help="inner corners along its height")
    ap.add_argument("--square-mm", type=float, required=True)
    ap.add_argument("--model", choices=["fisheye", "pinhole"], default="fisheye")
    args = ap.parse_args()

    files = sorted(p for p in args.photos.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"))
    if not files:
        sys.exit(f"no images in {args.photos}")
    pattern = (args.cols, args.rows)
    board = np.zeros((1, args.cols * args.rows, 3), np.float64)
    board[0, :, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square_mm / 1000.0
    obj, img, size, used = [], [], None, []
    for f in files:
        gray = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        if size is None:
            size = gray.shape[::-1]
        elif gray.shape[::-1] != size:
            print(f"skip {f.name}: {gray.shape[::-1]} != {size}")
            continue
        found, corners = cv2.findChessboardCornersSB(gray, pattern, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        if not found:
            print(f"no board in {f.name}")
            continue
        obj.append(board.copy())
        img.append(corners.reshape(1, -1, 2).astype(np.float64))
        used.append(f)
    print(f"{len(used)}/{len(files)} photos with the board found, image size {size}")
    if size != (640, 360):
        print("WARNING: the robot records 640 x 360; calibrate at that resolution (or scale K to it)")
    if len(used) < 8:
        sys.exit("need at least 8 photos with the board found")

    if args.model == "fisheye":
        K, D = np.eye(3), np.zeros((4, 1))
        flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW | cv2.fisheye.CALIB_CHECK_COND
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-7)
        try:
            rms, K, D, _, _ = cv2.fisheye.calibrate(obj, img, size, K, D, flags=flags, criteria=criteria)
        except cv2.error as e:
            sys.exit(f"fisheye calibration failed ({e}); drop photos where the board is tiny or edge-on, or retry")
        D = D.ravel()
        new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, size, np.eye(3), balance=0.5)
        m1, m2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), new_K, size, cv2.CV_16SC2)
    else:
        obj32 = [o.reshape(-1, 3).astype(np.float32) for o in obj]
        img32 = [i.reshape(-1, 2).astype(np.float32) for i in img]
        rms, K, D, _, _ = cv2.calibrateCamera(obj32, img32, size, None, None, flags=cv2.CALIB_RATIONAL_MODEL)
        D = D.ravel()
        new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, size, 0.5)
        m1, m2 = cv2.initUndistortRectifyMap(K, D, None, new_K, size, cv2.CV_16SC2)

    fov_h = 2 * np.degrees(np.arctan2(size[0] / 2, K[0, 0])) if args.model == "pinhole" else np.degrees(size[0] / 2 / K[0, 0]) * 2
    print(f"RMS reprojection error {rms:.3f} px (good: < 0.5)")
    print(f"K =\n{np.round(K, 2)}\nD = {np.round(D, 5).tolist()}")
    print(f"horizontal field of view ~{fov_h:.0f} deg")
    print("\nconfig block:\n    lens:")
    print(f"      model: {args.model}")
    print(f"      K: {np.round(K, 3).tolist()}")
    print(f"      D: {np.round(D, 6).tolist()}")
    preview = cv2.remap(cv2.imread(str(used[0])), m1, m2, cv2.INTER_LINEAR)
    cv2.imwrite(str(args.photos / "undistorted_preview.png"), preview)
    print(f"\nwrote {args.photos / 'undistorted_preview.png'} ({used[0].name} straightened)")


if __name__ == "__main__":
    main()
