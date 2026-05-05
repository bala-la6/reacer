#!/usr/bin/env python3
import ast
import csv
import datetime
import json
import math
import os
import threading
from collections import deque

import cv2
import numpy as np
import rospy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image
from visualization_msgs.msg import Marker


class AprilTagPointDetector(object):
    @staticmethod
    def parse_float_list(value, expected_len, fallback):
        try:
            if isinstance(value, str):
                value = ast.literal_eval(value)
            arr = [float(v) for v in value]
            return arr if len(arr) == expected_len else fallback
        except Exception:
            return fallback

    @staticmethod
    def load_tag_gt_json(json_path):
        """tag_id -> [x,y,z] from JSON object {\"0\":[x,y,z], ...}."""
        with open(json_path, "r") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            raise ValueError("tag GT json must be an object")
        out = {}
        for k, v in raw.items():
            tid = int(k)
            if isinstance(v, (list, tuple)) and len(v) >= 3:
                out[tid] = np.array([float(v[0]), float(v[1]), float(v[2])], dtype=np.float64)
        if not out:
            raise ValueError("no tag entries in json")
        return out

    @staticmethod
    def quat_wxyz_to_rot(q_wxyz):
        w, x, y, z = q_wxyz
        n = math.sqrt(w * w + x * x + y * y + z * z)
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

    @staticmethod
    def quat_normalize(q):
        n = np.linalg.norm(q)
        if n < 1e-12:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        return q / n

    @staticmethod
    def quat_slerp(q0, q1, alpha):
        q0 = AprilTagPointDetector.quat_normalize(np.asarray(q0, dtype=np.float64))
        q1 = AprilTagPointDetector.quat_normalize(np.asarray(q1, dtype=np.float64))
        dot = float(np.dot(q0, q1))
        if dot < 0.0:
            q1 = -q1
            dot = -dot
        if dot > 0.9995:
            q = q0 + alpha * (q1 - q0)
            return AprilTagPointDetector.quat_normalize(q)
        theta_0 = math.acos(max(-1.0, min(1.0, dot)))
        sin_theta_0 = math.sin(theta_0)
        theta = theta_0 * alpha
        s0 = math.sin(theta_0 - theta) / sin_theta_0
        s1 = math.sin(theta) / sin_theta_0
        return s0 * q0 + s1 * q1

    def __init__(self):
        self.bridge = CvBridge()
        self.lock = threading.Lock()

        self.frame_id = rospy.get_param("~frame_id", "world")
        self.tag_size = float(rospy.get_param("~tag_size", 0.6))
        self.process_hz = float(rospy.get_param("~process_hz", 10.0))
        self.max_detections = int(rospy.get_param("~max_detections", 20))
        self.marker_scale = float(rospy.get_param("~marker_scale", 0.38))
        self.det_min_dist = float(rospy.get_param("~det_min_dist", 0.2))
        self.det_max_dist = float(rospy.get_param("~det_max_dist", 6.5))
        self.det_max_view_angle_deg = float(rospy.get_param("~det_max_view_angle_deg", 68.0))
        self.det_max_reproj_error_px = float(rospy.get_param("~det_max_reproj_error_px", 5.0))
        self.min_view_cos = math.cos(math.radians(self.det_max_view_angle_deg))
        self.aruco_family = str(rospy.get_param("~aruco_family", "DICT_4X4_250"))
        self.odom_sync_tolerance_sec = float(rospy.get_param("~odom_sync_tolerance_sec", 0.08))
        self.odom_buffer_size = int(rospy.get_param("~odom_buffer_size", 200))

        self.world_bias = np.array(
            self.parse_float_list(rospy.get_param("~world_bias_xyz", [0.0, 0.0, 0.0]), 3, [0.0, 0.0, 0.0]),
            dtype=np.float64,
        )
        corr_default = [1.0, 0.0, 0.0, 0.0,
                        0.0, 1.0, 0.0, 0.0,
                        0.0, 0.0, 1.0, 0.0,
                        0.0, 0.0, 0.0, 1.0]
        corr_flat = self.parse_float_list(
            rospy.get_param("~world_correction_matrix_4x4", corr_default), 16, corr_default
        )
        self.world_correction = np.array(corr_flat, dtype=np.float64).reshape(4, 4)

        self.log_csv_enable = bool(rospy.get_param("~log_csv_enable", False))
        self.log_csv_path = str(rospy.get_param("~log_csv_path", "/tmp/apriltag_detections.csv"))
        self.debug_gate_rejections = bool(rospy.get_param("~debug_gate_rejections", False))

        self.tag_gt_xyz = {}
        tag_gt_json = str(rospy.get_param("~tag_gt_json", "")).strip()
        if tag_gt_json:
            jp = os.path.expanduser(tag_gt_json)
            if os.path.isfile(jp):
                try:
                    self.tag_gt_xyz = self.load_tag_gt_json(jp)
                    rospy.loginfo(
                        "apriltag_point_detector: loaded %d tag GT from %s",
                        len(self.tag_gt_xyz),
                        jp,
                    )
                except Exception as e:
                    rospy.logwarn("apriltag_point_detector: tag_gt_json failed: %s", str(e))
            else:
                rospy.logwarn("apriltag_point_detector: tag_gt_json not found: %s", jp)

        self.fx = float(rospy.get_param("~fx", 462.0))
        self.fy = float(rospy.get_param("~fy", 462.0))
        self.cx = float(rospy.get_param("~cx", 320.0))
        self.cy = float(rospy.get_param("~cy", 240.0))
        self.camera_matrix = np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        self.dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        t_l_c_default = self.parse_float_list(
            rospy.get_param("/map_ros/lidar2cam_trans", [0.033, -0.010, -0.100]), 3, [0.033, -0.010, -0.100]
        )
        self.t_l_c = np.array(
            self.parse_float_list(rospy.get_param("~lidar_to_camera_translation", t_l_c_default), 3, t_l_c_default),
            dtype=np.float64,
        )
        q_l_c_default = self.parse_float_list(
            rospy.get_param("/map_ros/lidar2cam_quat_wxyz", [0.500, 0.500, -0.500, 0.500]), 4, [0.500, 0.500, -0.500, 0.500]
        )
        q_l_c = self.parse_float_list(rospy.get_param("~lidar_to_camera_quat_wxyz", q_l_c_default), 4, q_l_c_default)
        self.r_l_c = self.quat_wxyz_to_rot(q_l_c)

        self.odom_buffer = deque(maxlen=max(10, self.odom_buffer_size))
        self.last_processed = rospy.Time(0)
        self.cached_tag_points = {}

        image_topic = rospy.get_param("~image_topic", "/uav_1/color/image_raw")
        odom_topic = rospy.get_param("~odom_topic", "/uav_1/state_ukf/odom_1")
        marker_topic = rospy.get_param("~marker_topic", "~points")

        self.marker_pub = rospy.Publisher(marker_topic, Marker, queue_size=1, latch=True)
        self.image_sub = rospy.Subscriber(image_topic, Image, self.image_cb, queue_size=1)
        self.odom_sub = rospy.Subscriber(odom_topic, Odometry, self.odom_cb, queue_size=20)

        self.aruco_params = cv2.aruco.DetectorParameters() if hasattr(cv2.aruco, "DetectorParameters") else cv2.aruco.DetectorParameters_create()
        if hasattr(cv2.aruco, "CORNER_REFINE_APRILTAG"):
            self.aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        elif hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX"):
            self.aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        else:
            self.aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
        self.aruco_family_detectors = self.init_detectors()
        if not self.aruco_family_detectors:
            rospy.logerr("apriltag_point_detector: no valid aruco family available.")
        else:
            rospy.loginfo("apriltag_point_detector ready on %s, family=%s", image_topic, self.aruco_family)

        if self.log_csv_enable:
            self.init_csv_logger()

    def init_detectors(self):
        if not hasattr(cv2, "aruco"):
            return []
        fam = self.aruco_family
        if not hasattr(cv2.aruco, fam):
            return []
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, fam))
        if hasattr(cv2.aruco, "ArucoDetector"):
            det = cv2.aruco.ArucoDetector(d, self.aruco_params)
            return [(det, d)]
        return [(None, d)]

    def init_csv_logger(self):
        try:
            parent = os.path.dirname(self.log_csv_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            if os.path.exists(self.log_csv_path) and os.path.getsize(self.log_csv_path) > 0:
                base, ext = os.path.splitext(self.log_csv_path)
                if not ext:
                    ext = ".csv"
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                self.log_csv_path = "%s_%s%s" % (base, ts, ext)
                rospy.loginfo("apriltag csv path exists, writing to new file: %s", self.log_csv_path)

            with open(self.log_csv_path, "w", newline="") as f:
                csv.writer(f).writerow(
                    [
                        "stamp_sec",
                        "node",
                        "tag_id",
                        "gt_model",
                        "cam_x",
                        "cam_y",
                        "cam_z",
                        "pre_corr_x",
                        "pre_corr_y",
                        "pre_corr_z",
                        "odom_x",
                        "odom_y",
                        "odom_z",
                        "odom_qw",
                        "odom_qx",
                        "odom_qy",
                        "odom_qz",
                        "det_x",
                        "det_y",
                        "det_z",
                        "gt_x",
                        "gt_y",
                        "gt_z",
                        "err_x",
                        "err_y",
                        "err_z",
                        "err_norm",
                    ]
                )
        except Exception as e:
            rospy.logwarn("apriltag csv init failed: %s", str(e))
            self.log_csv_enable = False

    def odom_cb(self, msg):
        with self.lock:
            self.odom_buffer.append(msg)

    def detect(self, gray):
        if not self.aruco_family_detectors:
            return [], None
        detector, fam_dict = self.aruco_family_detectors[0]
        if detector is not None:
            corners, ids, _ = detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, fam_dict, parameters=self.aruco_params)
        return corners, ids

    def estimate_tag_pose_camera(self, image_points):
        s = self.tag_size * 0.5
        obj_pts = np.array([[-s, s, 0.0], [s, s, 0.0], [s, -s, 0.0], [-s, -s, 0.0]], dtype=np.float64)
        img_pts = np.array(image_points, dtype=np.float64).reshape(4, 2)
        pnp_flag = cv2.SOLVEPNP_IPPE_SQUARE if hasattr(cv2, "SOLVEPNP_IPPE_SQUARE") else cv2.SOLVEPNP_ITERATIVE
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, self.camera_matrix, self.dist_coeffs, flags=pnp_flag)
        if not ok:
            return None
        projected, _ = cv2.projectPoints(obj_pts, rvec, tvec, self.camera_matrix, self.dist_coeffs)
        proj_pts = projected.reshape(4, 2)
        reproj_rmse = float(np.sqrt(np.mean(np.sum((proj_pts - img_pts) ** 2, axis=1))))
        rot, _ = cv2.Rodrigues(rvec)
        normal_c = rot.dot(np.array([0.0, 0.0, 1.0], dtype=np.float64))
        return tvec.reshape(3), normal_c, reproj_rmse

    def gate_failure_reason(self, p_c, normal_c, reproj_rmse):
        """None if passes all gates; else short reason string for logging."""
        dist = float(np.linalg.norm(p_c))
        if dist < self.det_min_dist:
            return "dist<min(%.2f)" % self.det_min_dist
        if dist > self.det_max_dist:
            return "dist>max(%.2f)" % self.det_max_dist
        if reproj_rmse > self.det_max_reproj_error_px:
            return "reproj>%.2fpx" % self.det_max_reproj_error_px
        view_dir = -p_c / max(dist, 1e-9)
        facing_cos = float(np.dot(normal_c, view_dir))
        if facing_cos < self.min_view_cos:
            return "view_angle(cos=%.3f<%.3f)" % (facing_cos, self.min_view_cos)
        return None

    def passes_gates(self, p_c, normal_c, reproj_rmse):
        return self.gate_failure_reason(p_c, normal_c, reproj_rmse) is None

    def append_csv_row(self, stamp_sec, tag_id, p_w_corr, p_w_pre, p_c, odom_pos, odom_quat_wxyz):
        if not self.log_csv_enable:
            return
        gt = None
        model_name = ""
        if tag_id in self.tag_gt_xyz:
            gt = self.tag_gt_xyz[tag_id]
            model_name = "static_apriltag_%d" % int(tag_id)

        err = None if gt is None else (p_w_corr - gt)
        row = [
            float(stamp_sec),
            rospy.get_name(),
            int(tag_id),
            model_name,
            float(p_c[0]),
            float(p_c[1]),
            float(p_c[2]),
            float(p_w_pre[0]),
            float(p_w_pre[1]),
            float(p_w_pre[2]),
            float(odom_pos[0]),
            float(odom_pos[1]),
            float(odom_pos[2]),
            float(odom_quat_wxyz[0]),
            float(odom_quat_wxyz[1]),
            float(odom_quat_wxyz[2]),
            float(odom_quat_wxyz[3]),
            float(p_w_corr[0]),
            float(p_w_corr[1]),
            float(p_w_corr[2]),
            "" if gt is None else float(gt[0]),
            "" if gt is None else float(gt[1]),
            "" if gt is None else float(gt[2]),
            "" if err is None else float(err[0]),
            "" if err is None else float(err[1]),
            "" if err is None else float(err[2]),
            "" if err is None else float(np.linalg.norm(err)),
        ]
        try:
            with open(self.log_csv_path, "a", newline="") as f:
                csv.writer(f).writerow(row)
        except Exception as e:
            rospy.logwarn_throttle(2.0, "apriltag csv append failed: %s", str(e))

    def apply_world_correction(self, p_w):
        ph = np.array([p_w[0], p_w[1], p_w[2], 1.0], dtype=np.float64)
        out = self.world_correction.dot(ph)
        return out[:3]

    def get_aligned_odom(self, stamp):
        with self.lock:
            if not self.odom_buffer:
                return None
            odoms = list(self.odom_buffer)

        target = stamp.to_sec()
        ts = [m.header.stamp.to_sec() for m in odoms]
        if len(ts) == 1:
            if abs(ts[0] - target) > self.odom_sync_tolerance_sec:
                return None
            m = odoms[0]
            p = m.pose.pose.position
            q = m.pose.pose.orientation
            return np.array([p.x, p.y, p.z], dtype=np.float64), np.array([q.w, q.x, q.y, q.z], dtype=np.float64)

        best_idx = int(np.argmin([abs(t - target) for t in ts]))
        if abs(ts[best_idx] - target) <= self.odom_sync_tolerance_sec:
            m = odoms[best_idx]
            p = m.pose.pose.position
            q = m.pose.pose.orientation
            return np.array([p.x, p.y, p.z], dtype=np.float64), np.array([q.w, q.x, q.y, q.z], dtype=np.float64)

        # Try interpolation between surrounding odometry messages.
        left = None
        right = None
        for i in range(len(ts) - 1):
            if ts[i] <= target <= ts[i + 1]:
                left = odoms[i]
                right = odoms[i + 1]
                break
        if left is None or right is None:
            return None

        t0 = left.header.stamp.to_sec()
        t1 = right.header.stamp.to_sec()
        if (target - t0) > self.odom_sync_tolerance_sec or (t1 - target) > self.odom_sync_tolerance_sec:
            return None
        if t1 <= t0 + 1e-9:
            p = left.pose.pose.position
            q = left.pose.pose.orientation
            return np.array([p.x, p.y, p.z], dtype=np.float64), np.array([q.w, q.x, q.y, q.z], dtype=np.float64)

        a = (target - t0) / (t1 - t0)
        p0 = left.pose.pose.position
        p1 = right.pose.pose.position
        q0m = left.pose.pose.orientation
        q1m = right.pose.pose.orientation
        q0 = np.array([q0m.w, q0m.x, q0m.y, q0m.z], dtype=np.float64)
        q1 = np.array([q1m.w, q1m.x, q1m.y, q1m.z], dtype=np.float64)
        qi = self.quat_slerp(q0, q1, a)

        # Return lightweight tuple to avoid deep-copy ROS message.
        pos = np.array(
            [
                (1.0 - a) * p0.x + a * p1.x,
                (1.0 - a) * p0.y + a * p1.y,
                (1.0 - a) * p0.z + a * p1.z,
            ],
            dtype=np.float64,
        )
        return pos, qi

    def publish_marker(self, points_world, stamp):
        marker = Marker()
        marker.header.frame_id = self.frame_id
        marker.header.stamp = stamp
        marker.ns = "apriltag_points"
        marker.id = 0
        marker.type = Marker.SPHERE_LIST
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = self.marker_scale
        marker.scale.y = self.marker_scale
        marker.scale.z = self.marker_scale
        marker.color.a = 0.95
        marker.color.r = 1.0
        marker.color.g = 0.15
        marker.color.b = 0.15
        for p in points_world:
            pt = Point()
            pt.x, pt.y, pt.z = float(p[0]), float(p[1]), float(p[2])
            marker.points.append(pt)
        self.marker_pub.publish(marker)

    def _cached_marker_points(self):
        return [self.cached_tag_points[k] for k in sorted(self.cached_tag_points.keys())]

    def image_cb(self, msg):
        if not self.aruco_family_detectors:
            return
        dt_min = 1.0 / max(self.process_hz, 1e-3)
        if (msg.header.stamp - self.last_processed).to_sec() < dt_min:
            return
        odom_aligned = self.get_aligned_odom(msg.header.stamp)
        if odom_aligned is None:
            if self.debug_gate_rejections:
                rospy.logwarn_throttle(2.0, "%s: odom/image time sync failed (tol=%.3fs)",
                    rospy.get_name(), self.odom_sync_tolerance_sec)
            return
        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        except CvBridgeError:
            return
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids = self.detect(gray)
        if ids is None or len(ids) == 0:
            self.publish_marker(self._cached_marker_points(), msg.header.stamp)
            self.last_processed = msg.header.stamp
            return

        t_w_l, q_wxyz = odom_aligned
        r_w_l = self.quat_wxyz_to_rot(q_wxyz)
        r_c_l = self.r_l_c.T

        n_ids = len(ids)
        if n_ids > self.max_detections and self.debug_gate_rejections:
            rospy.logwarn_throttle(5.0, "%s: %d markers in frame, only first %d processed",
                rospy.get_name(), n_ids, self.max_detections)
        count = min(n_ids, self.max_detections)
        for i in range(count):
            tag_id = int(ids[i][0])
            est = self.estimate_tag_pose_camera(corners[i].reshape(-1, 2))
            if est is None:
                if self.debug_gate_rejections:
                    rospy.logwarn_throttle(2.0, "%s: tag %d solvePnP failed", rospy.get_name(), tag_id)
                continue
            p_c, normal_c, reproj_rmse = est
            if p_c[2] <= 0.0:
                if self.debug_gate_rejections:
                    rospy.logwarn_throttle(2.0, "%s: tag %d behind camera (z_c=%.3f)", rospy.get_name(), tag_id, p_c[2])
                continue
            reason = self.gate_failure_reason(p_c, normal_c, reproj_rmse)
            if reason is not None:
                if self.debug_gate_rejections:
                    rospy.logwarn_throttle(2.0, "%s: tag %d gated: %s | dist=%.2f reproj=%.2fpx z_c=%.2f",
                        rospy.get_name(), tag_id, reason, float(np.linalg.norm(p_c)), reproj_rmse, p_c[2])
                continue
            p_l = r_c_l.dot(p_c - self.t_l_c)
            p_w_pre = r_w_l.dot(p_l) + t_w_l - self.world_bias
            p_w = self.apply_world_correction(p_w_pre)
            self.cached_tag_points[tag_id] = p_w
            self.append_csv_row(msg.header.stamp.to_sec(), tag_id, p_w, p_w_pre, p_c, t_w_l, q_wxyz)

        self.publish_marker(self._cached_marker_points(), msg.header.stamp)
        self.last_processed = msg.header.stamp


if __name__ == "__main__":
    rospy.init_node("apriltag_point_detector")
    AprilTagPointDetector()
    rospy.spin()
