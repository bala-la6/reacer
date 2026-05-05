#!/usr/bin/env python3
"""Fit a 4x4 world correction from AprilTag CSV logs (least-squares affine or rigid).

Prefers columns pre_corr_* -> gt_* when present (correct for refining ~world_correction).
If only legacy det_* is present, fits det -> gt (interpret as residual if det already
included an old world_correction — useful but stacked).

Usage:
  rosrun exploration_manager fit_apriltag_world_correction.py /tmp/apriltag_detections.csv
  rosrun exploration_manager fit_apriltag_world_correction.py '/tmp/apriltag_detections*.csv' --mode both
  rosrun exploration_manager fit_apriltag_world_correction.py '/tmp/apriltag_detections_*.csv' --recent-files 5
"""

from __future__ import print_function

import argparse
import glob
import os
import sys

import numpy as np

try:
    import pandas as pd
except ImportError:
    print("fit_apriltag_world_correction: needs pandas (`pip install pandas`)", file=sys.stderr)
    sys.exit(1)


def load_frames(paths):
    frames = []
    for p in paths:
        frames.append(pd.read_csv(p))
    return pd.concat(frames, ignore_index=True)


def pick_src_xyz(df):
    if {"pre_corr_x", "pre_corr_y", "pre_corr_z"}.issubset(df.columns):
        src = df[["pre_corr_x", "pre_corr_y", "pre_corr_z"]].astype(np.float64)
        note = "pre_corr -> gt (refine world_correction_matrix_4x4)"
        return src, note
    src = df[["det_x", "det_y", "det_z"]].astype(np.float64)
    note = "det -> gt (legacy CSV: det includes prior world_correction if any)"
    return src, note


def fit_affine(src, gt):
    """Return 4x4 W with last row 0,0,0,1 such that W @ [x,y,z,1] ~= [gx,gy,gz,1]."""
    n = src.shape[0]
    H = np.hstack([src.values, np.ones((n, 1))])
    W = np.eye(4, dtype=np.float64)
    for i in range(3):
        beta, _, _, _ = np.linalg.lstsq(H, gt.values[:, i], rcond=None)
        W[i, :] = beta
    W[3, :] = np.array([0.0, 0.0, 0.0, 1.0])
    return W


def fit_rigid(src, gt):
    """Kabsch: R, t minimizing ||R src + t - gt||."""
    D = src.values.T
    G = gt.values.T
    mu_d = D.mean(1, keepdims=True)
    mu_g = G.mean(1, keepdims=True)
    Dc = D - mu_d
    Gc = G - mu_g
    Hm = Dc @ Gc.T
    U, _, Vt = np.linalg.svd(Hm)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = (mu_g - R @ mu_d).flatten()
    return R, t


def rmse(pred, gt):
    return float(np.sqrt(np.mean(np.sum((pred - gt.values) ** 2, axis=1))))


def parse_compose_matrix(s):
    if not s:
        return None
    parts = [float(x.strip()) for x in s.replace("[", "").replace("]", "").split(",")]
    if len(parts) != 16:
        raise ValueError("compose_prev needs 16 floats row-major")
    return np.array(parts, dtype=np.float64).reshape(4, 4, order="C")


def main():
    ap = argparse.ArgumentParser(description="Fit world correction from AprilTag CSV logs.")
    ap.add_argument("csv", nargs="+", help="CSV path(s) or glob pattern")
    ap.add_argument("--mode", choices=("affine", "rigid", "both"), default="both")
    ap.add_argument(
        "--compose-with-prev",
        default="",
        help="Row-major 16 floats: previous ~world_correction_matrix_4x4 W_old. "
        "When fitting legacy det -> gt (det already equals W_old @ pre_corr), set new param to A @ W_old.",
    )
    ap.add_argument(
        "--recent-files",
        type=int,
        default=0,
        metavar="N",
        help="After glob expansion, use only the N most recently modified CSV files (mtime). "
        "0 means use all matches — use this when older logs are bad quality.",
    )
    args = ap.parse_args()

    paths = []
    for pat in args.csv:
        paths.extend(sorted(glob.glob(pat)))
    paths = sorted(set(paths))
    if not paths:
        print("No CSV files matched.", file=sys.stderr)
        sys.exit(1)

    total_matched = len(paths)
    if args.recent_files and args.recent_files > 0:
        paths = sorted(paths, key=lambda p: os.path.getmtime(p), reverse=True)[: args.recent_files]
        print(
            "# --recent-files %d: using %d newest of %d matched file(s) (by mtime)"
            % (args.recent_files, len(paths), total_matched),
            file=sys.stderr,
        )
        for p in sorted(paths, key=lambda x: os.path.getmtime(x), reverse=True):
            print("#   %s" % p, file=sys.stderr)

    df = load_frames(paths)
    req = {"gt_x", "gt_y", "gt_z"}
    if not req.issubset(df.columns):
        print("CSV missing gt_* columns.", file=sys.stderr)
        sys.exit(1)

    df = df.dropna(subset=list(req))
    src, note = pick_src_xyz(df)
    df = df.loc[src.index].reset_index(drop=True)
    src = src.reset_index(drop=True)
    gt = df[["gt_x", "gt_y", "gt_z"]].astype(np.float64)

    mask = np.isfinite(src.values).all(axis=1) & np.isfinite(gt.values).all(axis=1)
    src = src.loc[mask].reset_index(drop=True)
    gt = gt.loc[mask].reset_index(drop=True)
    if len(src) < 12:
        print("Too few valid samples: %d" % len(src), file=sys.stderr)
        sys.exit(1)

    print("Loaded %d rows from %d file(s). %s" % (len(src), len(paths), note))

    baseline = rmse(src, gt)
    print("Baseline mean XYZ RMSE (src vs gt): %.4f m" % baseline)

    flat_param = None
    if args.mode in ("affine", "both"):
        A = fit_affine(src, gt)
        hom = np.hstack([src.values, np.ones((len(src), 1))])
        pred_a = (hom @ A.T)[:, :3]
        print("Affine mean XYZ RMSE: %.4f m" % rmse(pd.DataFrame(pred_a, columns=["x", "y", "z"]), gt))
        W_out = A
        if args.compose_with_prev.strip():
            W_out = A @ parse_compose_matrix(args.compose_with_prev)
            print("Composed W_new = A @ W_old for ROS param (legacy det fit).")
        elif "pre_corr" not in note:
            print(
                "\nNote: legacy det_* already includes prior world_correction. "
                "Either pass --compose-with-prev W_old, or record new CSV with pre_corr_* and fit without compose."
            )
        flat_param = W_out.flatten(order="C").tolist()
        print("\n# world_correction_matrix_4x4 (row-major 16 floats, for ROS param ~world_correction_matrix_4x4):")
        print("[%s]" % ", ".join("%.16g" % v for v in flat_param))

    if args.mode in ("rigid", "both"):
        R, t = fit_rigid(src, gt)
        pred_r = (R @ src.values.T).T + t
        print("Rigid mean XYZ RMSE: %.4f m" % rmse(pd.DataFrame(pred_r, columns=["x", "y", "z"]), gt))
        print("\nRigid R:\n%s" % R)
        print("Rigid t (m): %s" % t)
        q_xyzw = None
        try:
            from scipy.spatial.transform import Rotation as SciR

            q_xyzw = SciR.from_matrix(R).as_quat()
        except Exception:
            pass
        if q_xyzw is not None:
            qx, qy, qz, qw = q_xyzw
            print("# If you approximate correction as pure rigid offset on src:")
            print("# (apply as separate step — node expects full 4x4 world_correction)")
            print("# quat_wxyz approx: [%.12g, %.12g, %.12g, %.12g]" % (qw, qx, qy, qz))


if __name__ == "__main__":
    main()
