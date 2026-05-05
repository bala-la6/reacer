#!/usr/bin/env python3
"""Nonlinear refinement of LiDAR–camera extrinsics from extended AprilTag CSV logs.

Requires columns: cam_x,y,z, odom_x,y,z, odom_qw,qx,qy,qz, gt_x,y,z (and finite GT).

Optimizes the same chain as apriltag_point_detector **before** ~world_correction:
  p_w_pre = R_wl @ (R_lc @ (p_cam - t_lc)) + t_odom - world_bias
Set ~world_correction to identity while collecting data if you want pre_corr to reflect
only extrinsic error; otherwise world_correction absorbs some misalignment.

Usage (identical airframes — pool all rows, default):
  rosrun exploration_manager optimize_lidar2cam_extrinsics.py '/tmp/apriltag_detections*.csv'

Optional — only if mounts differ (filter CSV ``node``):
  rosrun exploration_manager optimize_lidar2cam_extrinsics.py '/tmp/apriltag_*.csv' \\
      --node-substring apriltag_detector_1 --recent-files 8

Needs scipy (`pip install scipy`).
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
    print("optimize_lidar2cam_extrinsics: needs pandas", file=sys.stderr)
    sys.exit(1)

try:
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation as SciR
except ImportError:
    print("optimize_lidar2cam_extrinsics: needs scipy", file=sys.stderr)
    sys.exit(1)


def quat_wxyz_to_rot(q_wxyz):
    w, x, y, z = q_wxyz
    n = np.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rot_to_quat_wxyz(Rm):
    qx, qy, qz, qw = SciR.from_matrix(Rm).as_quat()
    return np.array([qw, qx, qy, qz], dtype=np.float64)


def predict_world(p_c, odom_pos, odom_q_wxyz, t_lc, r_l_c, world_bias):
    """Match apriltag_point_detector image_cb (before world_correction)."""
    r_w_l = quat_wxyz_to_rot(odom_q_wxyz)
    r_c_l = r_l_c.T
    p_l = r_c_l.dot(p_c - t_lc)
    return r_w_l.dot(p_l) + odom_pos - world_bias


def main():
    ap = argparse.ArgumentParser(description="Optimize lidar_to_camera extrinsics from CSV.")
    ap.add_argument("csv", nargs="+", help="CSV path(s) or glob")
    ap.add_argument("--init-trans", nargs=3, type=float, default=[0.033, -0.010, -0.100])
    ap.add_argument("--init-quat-wxyz", nargs=4, type=float, default=[0.5, 0.5, -0.5, 0.5])
    ap.add_argument("--world-bias", nargs=3, type=float, default=[0.0, 0.0, 0.0])
    ap.add_argument(
        "--node-substring",
        default="",
        help="If set, keep only rows where CSV column ``node`` contains this text "
        "(e.g. apriltag_detector_1 for UAV 1 only).",
    )
    ap.add_argument(
        "--recent-files",
        type=int,
        default=0,
        metavar="N",
        help="After glob, use only the N newest CSV files by mtime (0 = all).",
    )
    ap.add_argument("--verbose-opt", action="store_true", help="Print scipy least_squares diagnostics.")
    args = ap.parse_args()

    paths = []
    for pat in args.csv:
        paths.extend(sorted(glob.glob(pat)))
    paths = sorted(set(paths))
    if not paths:
        print("No CSV files matched.", file=sys.stderr)
        sys.exit(1)

    total = len(paths)
    if args.recent_files and args.recent_files > 0:
        paths = sorted(paths, key=lambda p: os.path.getmtime(p), reverse=True)[: args.recent_files]
        print(
            "# --recent-files %d: using %d newest of %d matched CSV(s)"
            % (args.recent_files, len(paths), total),
            file=sys.stderr,
        )

    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)

    if args.node_substring.strip():
        sub = args.node_substring.strip()
        if "node" not in df.columns:
            print("CSV has no ``node`` column; cannot filter.", file=sys.stderr)
            sys.exit(1)
        df = df[df["node"].astype(str).str.contains(sub, regex=False)].reset_index(drop=True)
        print("# --node-substring %r -> %d rows" % (sub, len(df)), file=sys.stderr)
        if len(df) < 20:
            print("Too few rows after node filter: %d" % len(df), file=sys.stderr)
            sys.exit(1)
    need = [
        "cam_x",
        "cam_y",
        "cam_z",
        "odom_x",
        "odom_y",
        "odom_z",
        "odom_qw",
        "odom_qx",
        "odom_qy",
        "odom_qz",
        "gt_x",
        "gt_y",
        "gt_z",
    ]
    if not set(need).issubset(df.columns):
        print(
            "CSV missing extended columns (cam_*, odom_*, gt_*). "
            "Record new logs with the updated apriltag_point_detector.",
            file=sys.stderr,
        )
        sys.exit(1)

    df = df.dropna(subset=need)
    if len(df) < 20:
        print("Too few rows with full calibration columns: %d" % len(df), file=sys.stderr)
        sys.exit(1)

    world_bias = np.array(args.world_bias, dtype=np.float64)
    p_c = df[["cam_x", "cam_y", "cam_z"]].values
    odom_p = df[["odom_x", "odom_y", "odom_z"]].values
    odom_q = df[["odom_qw", "odom_qx", "odom_qy", "odom_qz"]].values
    gt = df[["gt_x", "gt_y", "gt_z"]].values

    t0 = np.array(args.init_trans, dtype=np.float64)
    r_l_c0 = quat_wxyz_to_rot(np.array(args.init_quat_wxyz, dtype=np.float64))
    rv0 = SciR.from_matrix(r_l_c0).as_rotvec()

    def pack(t_lc, rotvec):
        return np.concatenate([t_lc, rotvec])

    x0 = pack(t0, rv0)

    def residuals(x):
        t_lc = x[:3]
        r_l_c = SciR.from_rotvec(x[3:6]).as_matrix()
        out = []
        for i in range(len(df)):
            pw = predict_world(p_c[i], odom_p[i], odom_q[i], t_lc, r_l_c, world_bias)
            out.append(pw - gt[i])
        return np.concatenate(out)

    r0 = residuals(x0)
    print("Initial RMSE (m): %.4f" % float(np.sqrt(np.mean(r0 ** 2))))

    res = least_squares(
        residuals,
        x0,
        method="lm",
        verbose=2 if args.verbose_opt else 0,
        max_nfev=400,
    )

    t_opt = res.x[:3]
    r_l_c_opt = SciR.from_rotvec(res.x[3:6]).as_matrix()
    q_wxyz = rot_to_quat_wxyz(r_l_c_opt)
    r1 = residuals(res.x)
    print("\nOptimized RMSE (m): %.4f" % float(np.sqrt(np.mean(r1 ** 2))))
    print("# Rows used: %d | After optimization: refit world_correction with identity during logging," % len(df))
    print("# or keep current world_correction knowing it partly absorbs extrinsic error.\n")
    print("# ROS params (apriltag_detection.launch: lidar_to_camera_translation / lidar_to_camera_quat_wxyz):")
    print(
        "lidar_to_camera_translation: [%s]"
        % ", ".join("%.8g" % v for v in t_opt)
    )
    print(
        "lidar_to_camera_quat_wxyz: [%s]"
        % ", ".join("%.12g" % v for v in q_wxyz)
    )


if __name__ == "__main__":
    main()
