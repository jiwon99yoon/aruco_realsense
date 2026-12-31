#!/usr/bin/env python3
"""
Automatic eye-to-hand calibration of the fixed Azure Kinect (mobile_base -> camera)
with the ArUco marker on the left plate EE. Same result and YAML format as
3_calculate_tf_base2cam.py, without pressing 's' by hand.

Modes
  teach  Once per setup. Turns on gravity compensation (/fr3_gravity_compensation,
         use_qp=false); you move the left arm by hand. A sample is taken by itself
         when the arm and the marker have been still for --hold s and the pose is far
         enough from every earlier sample (--min-rot-deg / --min-trans). The joint
         angles of the samples go to --poses; with >= --min-samples it also solves.
  run    Every time the camera moved. The left arm visits every pose in --poses with
         /fr3_move_to_joint (MoveIt, collision-checked), waits until the trajectory has
         finished and the joints are still, averages --frames images, then solves and
         writes --output. Finally it goes back to the pose it started from.
  solve  Solve again from a finished run directory (no robot, no camera).

Robot PC (T1, USAGE.md 3, torque mode, MoveIt on):
  ros2 launch fr3_husky_controller fr3_action_controller.launch.py \
    robot_side:=dual load_gripper:=true command_interface:=effort launch_move_group:=true

This PC (fr3_husky_msgs is built in ~/jw_ws; only one process can open the camera,
so stop 6_/7_ first):
  source ~/jw_ws/install/setup.bash
  python3 99_auto_calibrate_base2cam.py teach                 # build calib_poses.yaml
  python3 99_auto_calibrate_base2cam.py run --confirm-each    # first robot test: n = move
  python3 99_auto_calibrate_base2cam.py run                   # normal use
  python3 99_auto_calibrate_base2cam.py solve calib_runs/<stamp>_run

Controller facts this script depends on (fr3_husky_controller, dual_fr3_action_controller):
  * One action server drives the arms at a time; a request with a lower priority than
    the running one is dropped silently. Gravity compensation (10) > MoveToJoint (9) >
    trajectory (8): run refuses to start while a gravity-compensation goal is active,
    and teach cancels its own gravity-compensation goal on exit (idle control then
    holds the arm where it is).
  * MoveToJoint SUCCEEDED means "planned and handed to /fr3_joint_trajectory_controller",
    not "arrived". run therefore waits for that trajectory goal to finish and for the
    joints to be still before it takes a picture.
  * Quitting (q / ESC / Ctrl+C) cancels the MoveToJoint goal and every
    /fr3_joint_trajectory_controller goal; idle control then holds the arm.
  MoveIt does not know the desk, the cube or the box: clear the area and keep the
  emergency stop in hand. load_gripper:=true models a Franka Hand on the left plate,
  which only makes MoveIt more cautious; link8 TF is the same either way.

Frames: --base-frame mobile_base and the YAML mounting are explained in
3_calculate_tf_base2cam.py. --ee-frame is the link the marker is rigidly fixed to
(the plate is on left_fr3_link8). The marker pose on the plate does not have to be known:
it is solved together with the camera (printed as ee->marker, a sanity check).

Solver: OpenCV calibrateRobotWorldHandEye (Shah) as the start, then a robust least-squares
refinement of both transforms over the marker corner reprojection error of all samples.
Samples far worse than the rest are dropped once. --output is written only when the
RMS reprojection error is <= --max-rms-px and >= --min-samples samples are left;
otherwise the result stays in the run directory. The previous --output is backed up there.
"""

import argparse
import datetime
import importlib.util
import os
import shutil
import sys
import threading
import time
from collections import Counter, deque

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # azure_kinect_camera, also when started from another directory
_spec = importlib.util.spec_from_file_location(
    "calib3", os.path.join(HERE, "3_calculate_tf_base2cam.py"))
calib3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(calib3)

JOINTS_PER_ARM = 7
ACTIVE_STATUS = (1, 2, 3)  # action_msgs GoalStatus ACCEPTED, EXECUTING, CANCELING


# ------------------------------------------------
# Math
# ------------------------------------------------
def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t).reshape(3)
    return T


def inv_T(T):
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def rot_deg(R):
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def T_to_vec(T):
    return np.concatenate([Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]])


def vec_to_T(v):
    return make_T(Rotation.from_rotvec(v[:3]).as_matrix(), v[3:6])


def marker_object_points(length):
    # Corner order of cv2.aruco (TL, TR, BR, BL), as SOLVEPNP_IPPE_SQUARE requires.
    h = length / 2.0
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)


# ------------------------------------------------
# Solver
# ------------------------------------------------
def initial_guess(T_base_ee, T_cam_marker):
    """
    base->ee_i * ee->marker = base->cam * cam->marker_i, written in OpenCV's form
    cTw_i * wTb = cTg * gTb_i with cTw_i = marker->cam_i, gTb_i = ee->base_i:
    OpenCV's 'base2world' is then cam->base and 'gripper2cam' is marker->ee.
    """
    A = [inv_T(T) for T in T_cam_marker]
    B = [inv_T(T) for T in T_base_ee]
    R_cb, t_cb, R_me, t_me = cv2.calibrateRobotWorldHandEye(
        [a[:3, :3] for a in A], [a[:3, 3] for a in A],
        [b[:3, :3] for b in B], [b[:3, 3] for b in B],
        method=cv2.CALIB_ROBOT_WORLD_HAND_EYE_SHAH)
    return inv_T(make_T(R_cb, t_cb)), inv_T(make_T(R_me, t_me))


def project(T_cam_marker, obj, K, dist):
    rvec, _ = cv2.Rodrigues(T_cam_marker[:3, :3])
    pts, _ = cv2.projectPoints(obj, rvec, T_cam_marker[:3, 3], K, dist)
    return pts.reshape(-1, 2)


def refine(X0, Y0, T_base_ee, corners, obj, K, dist):
    """X = base->cam, Y = ee->marker; minimise corner reprojection error (px)."""
    def residual(p):
        X, Y = vec_to_T(p[:6]), vec_to_T(p[6:])
        X_inv = inv_T(X)
        return np.concatenate([
            (project(X_inv @ Tb @ Y, obj, K, dist) - c).ravel()
            for Tb, c in zip(T_base_ee, corners)])

    sol = least_squares(residual, np.concatenate([T_to_vec(X0), T_to_vec(Y0)]),
                        loss='huber', f_scale=1.0, x_scale='jac')
    return vec_to_T(sol.x[:6]), vec_to_T(sol.x[6:])


def per_sample_errors(X, Y, T_base_ee, T_cam_marker, corners, obj, K, dist):
    X_inv = inv_T(X)
    rows = []
    for Tb, Tm, c in zip(T_base_ee, T_cam_marker, corners):
        pred = X_inv @ Tb @ Y
        px = np.sqrt(np.mean(np.sum((project(pred, obj, K, dist) - c) ** 2, axis=1)))
        mm = 1000.0 * np.linalg.norm(pred[:3, 3] - Tm[:3, 3])
        deg = rot_deg(pred[:3, :3].T @ Tm[:3, :3])
        rows.append((float(px), float(mm), float(deg)))
    return np.array(rows)


def solve(samples, K, dist, marker_length, min_samples):
    obj = marker_object_points(marker_length)
    idx = list(range(len(samples['T_base_ee'])))
    dropped = []
    for attempt in range(2):
        Tb = [samples['T_base_ee'][i] for i in idx]
        Tm = [samples['T_cam_marker'][i] for i in idx]
        cs = [samples['corners'][i] for i in idx]
        X0, Y0 = initial_guess(Tb, Tm)
        X, Y = refine(X0, Y0, Tb, cs, obj, K, dist)
        err = per_sample_errors(X, Y, Tb, Tm, cs, obj, K, dist)
        if attempt == 1:
            break
        limit = max(3.0 * float(np.median(err[:, 0])), 1.0)
        bad = [idx[k] for k in range(len(idx)) if err[k, 0] > limit]
        if not bad or len(idx) - len(bad) < min_samples:
            break
        dropped = bad
        idx = [i for i in idx if i not in bad]
    return {
        'X': X, 'Y': Y, 'X0': X0, 'used': idx, 'dropped': dropped, 'errors': err,
        'rms_px': float(np.sqrt(np.mean(err[:, 0] ** 2))),
    }


def yaml_dict(T):
    return {
        'rotation_matrix': T[:3, :3].tolist(),
        'quaternion': calib3.rot_to_quat(T[:3, :3]),
        'euler_zyx': calib3.rot_to_euler_zyx(T[:3, :3]),
        'translation': [float(v) for v in T[:3, 3]],
    }


def load_yaml_T(path):
    with open(path) as f:
        d = yaml.safe_load(f)
    return make_T(np.array(d['rotation_matrix']), d['translation'])


def report_and_write(res, samples, cfg, run_dir):
    X, Y, err = res['X'], res['Y'], res['errors']
    n_used = len(res['used'])
    print("\n================ calibration ================")
    print(f"samples used {n_used} / {len(samples['T_base_ee'])}"
          + (f", dropped as outliers: {res['dropped']}" if res['dropped'] else ""))
    print(f"reprojection RMS {res['rms_px']:.3f} px   "
          f"(per sample max {err[:, 0].max():.3f} px)")
    print(f"marker pose residual: median {np.median(err[:, 1]):.1f} mm, "
          f"{np.median(err[:, 2]):.2f} deg   max {err[:, 1].max():.1f} mm, {err[:, 2].max():.2f} deg")
    d0 = X[:3, 3] - res['X0'][:3, 3]
    print(f"refinement moved the OpenCV start by {1000 * np.linalg.norm(d0):.1f} mm, "
          f"{rot_deg(X[:3, :3].T @ res['X0'][:3, :3]):.2f} deg")
    print(f"{cfg.base_frame} -> camera  t = {np.round(X[:3, 3], 4).tolist()}  "
          f"rpy(zyx) = {np.round(calib3.rot_to_euler_zyx(X[:3, :3]), 4).tolist()}")
    print(f"{cfg.ee_frame} -> marker  t = {np.round(Y[:3, 3], 4).tolist()} "
          f"(|t| {100 * np.linalg.norm(Y[:3, 3]):.1f} cm; should match where the marker sits)")

    report = {
        'stamp': datetime.datetime.now().isoformat(timespec='seconds'),
        'base_frame': cfg.base_frame, 'ee_frame': cfg.ee_frame,
        'marker_length': cfg.marker_length,
        'n_samples': len(samples['T_base_ee']), 'used': res['used'], 'dropped': res['dropped'],
        'rms_px': res['rms_px'],
        'per_sample_px_mm_deg': err.round(4).tolist(),
        'base2cam': yaml_dict(X), 'ee2marker': yaml_dict(Y),
    }

    if os.path.isfile(cfg.output):
        try:
            X_old = load_yaml_T(cfg.output)
            dt = 1000 * np.linalg.norm(X[:3, 3] - X_old[:3, 3])
            dr = rot_deg(X[:3, :3].T @ X_old[:3, :3])
            print(f"change from current {cfg.output}: {dt:.1f} mm, {dr:.2f} deg")
            report['change_from_previous_mm_deg'] = [float(dt), float(dr)]
        except Exception as e:  # unreadable or other format: just report
            print(f"could not compare with {cfg.output}: {e}")

    with open(os.path.join(run_dir, 'TF_base2cam.yaml'), 'w') as f:
        yaml.dump(yaml_dict(X), f)
    with open(os.path.join(run_dir, 'report.yaml'), 'w') as f:
        yaml.dump(report, f)

    ok = res['rms_px'] <= cfg.max_rms_px and n_used >= cfg.min_samples
    if ok:
        if os.path.isfile(cfg.output):
            shutil.copy2(cfg.output, os.path.join(run_dir, 'previous_' + os.path.basename(cfg.output)))
        with open(cfg.output, 'w') as f:
            yaml.dump(yaml_dict(X), f)
        print(f"wrote {cfg.output} (previous copy and report in {run_dir})")
        print("copy it to fr3_husky_description/config/TF_base2cam.yaml on the robot PC "
              "and restart T1 to use it.")
    else:
        why = []
        if res['rms_px'] > cfg.max_rms_px:
            why.append(f"RMS {res['rms_px']:.2f} px > --max-rms-px {cfg.max_rms_px}")
        if n_used < cfg.min_samples:
            why.append(f"{n_used} samples < --min-samples {cfg.min_samples}")
        print(f"NOT written to {cfg.output}: {', '.join(why)}. Result is in {run_dir}")
    print("=============================================\n")
    return ok


# ------------------------------------------------
# Samples on disk
# ------------------------------------------------
def empty_samples():
    return {k: [] for k in ('T_base_ee', 'T_cam_marker', 'corners', 'corner_std', 'joints', 'ids')}


def save_samples(run_dir, samples, K, dist, cfg):
    np.savez(os.path.join(run_dir, 'samples.npz'),
             T_base_ee=np.array(samples['T_base_ee']), T_cam_marker=np.array(samples['T_cam_marker']),
             corners=np.array(samples['corners']), corner_std=np.array(samples['corner_std']),
             joints=np.array(samples['joints']), ids=np.array(samples['ids']),
             K=K, dist=dist, marker_length=cfg.marker_length,
             base_frame=cfg.base_frame, ee_frame=cfg.ee_frame)


def load_samples(run_dir):
    d = np.load(os.path.join(run_dir, 'samples.npz'))
    samples = {k: list(d[k]) for k in ('T_base_ee', 'T_cam_marker', 'corners', 'corner_std',
                                       'joints', 'ids')}
    return samples, d['K'], d['dist'], float(d['marker_length']), str(d['base_frame']), str(d['ee_frame'])


def save_poses(path, joint_names, poses, cfg):
    data = {
        'note': 'left-arm joint angles [rad] for 99_auto_calibrate_base2cam.py run',
        'ee_frame': cfg.ee_frame, 'base_frame': cfg.base_frame,
        'joint_names': joint_names,
        'poses': [[round(float(v), 5) for v in q] for q in poses],
    }
    with open(path, 'w') as f:
        yaml.dump(data, f, sort_keys=False)


def load_poses(path, joint_names):
    with open(path) as f:
        d = yaml.safe_load(f)
    if list(d['joint_names']) != list(joint_names):
        sys.exit(f"{path} is for joints {d['joint_names']}, not {joint_names}")
    poses = [np.array(q, dtype=float) for q in d['poses']]
    for q in poses:
        if q.shape != (JOINTS_PER_ARM,):
            sys.exit(f"{path}: every pose needs {JOINTS_PER_ARM} values")
    return poses


# ------------------------------------------------
# Camera + marker
# ------------------------------------------------
class MarkerCamera:
    def __init__(self, cfg):
        from azure_kinect_camera import get_camera_intrinsics, select_azure_kinect_device, start_azure_kinect
        dev = select_azure_kinect_device(cfg.camera_serial)
        self.cam = start_azure_kinect(dev['device_id'], cfg.width, cfg.height, cfg.fps,
                                      exposure=cfg.exposure, gain=cfg.gain, powerline_hz=cfg.powerline)
        if cfg.intrinsics:
            self.K, self.dist = calib3.load_yaml_intrinsics(cfg.intrinsics)
        else:
            self.K, self.dist = get_camera_intrinsics(self.cam)
        self.K = np.asarray(self.K, np.float64)
        self.dist = np.asarray(self.dist, np.float64).reshape(-1)
        self.dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, 'DICT_' + cfg.dictionary))
        self.params = cv2.aruco.DetectorParameters_create()
        self.params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.obj = marker_object_points(cfg.marker_length)
        self.marker_id = cfg.marker_id
        self.length = cfg.marker_length

    def grab(self):
        from azure_kinect_camera import get_bgr_frame
        return get_bgr_frame(self.cam)

    def detect(self, img):
        """-> (corners 4x2 or None, id or None, message)"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = cv2.aruco.detectMarkers(gray, self.dict, parameters=self.params)
        if ids is None:
            return None, None, "marker not visible"
        ids = ids.flatten()
        if self.marker_id is None:
            if len(ids) != 1:
                return None, None, f"{len(ids)} markers visible {ids.tolist()}: pass --marker-id"
            k = 0
        else:
            hits = np.flatnonzero(ids == self.marker_id)
            if len(hits) != 1:
                return None, None, f"marker {self.marker_id} seen {len(hits)} times (visible {ids.tolist()})"
            k = int(hits[0])
        return corners[k].reshape(4, 2).astype(np.float64), int(ids[k]), "ok"

    def pose(self, corners):
        ok, rvec, tvec = cv2.solvePnP(self.obj, corners, self.K, self.dist,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            return None
        return make_T(cv2.Rodrigues(rvec)[0], tvec)

    def draw(self, img, corners, T):
        cv2.polylines(img, [corners.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 2)
        if T is not None:
            rvec, _ = cv2.Rodrigues(T[:3, :3])
            cv2.drawFrameAxes(img, self.K, self.dist, rvec, T[:3, 3], self.length * 0.5)

    def stop(self):
        try:
            self.cam.stop()
        except Exception:
            pass


# ------------------------------------------------
# Robot (ROS 2)
# ------------------------------------------------
class Robot:
    def __init__(self, cfg):
        import rclpy
        import tf2_ros
        from action_msgs.msg import GoalStatusArray
        from rclpy.action import ActionClient
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import JointState
        try:
            from fr3_husky_msgs.action import GravityCompensation, MoveToJoint
        except ImportError:
            sys.exit("fr3_husky_msgs not found: source ~/jw_ws/install/setup.bash first")
        self.rclpy = rclpy
        self.MoveToJoint, self.GravityCompensation = MoveToJoint, GravityCompensation
        self.cfg = cfg
        self.joint_names = [f"{cfg.arm}_fr3_joint{i}" for i in range(1, JOINTS_PER_ARM + 1)]

        rclpy.init(args=None)
        self.node = Node('auto_calibrate_base2cam')
        self.tf_buf = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buf, self.node)

        self._lock = threading.Lock()
        self._hist = deque()  # (wall time, q)
        self.node.create_subscription(JointState, cfg.joint_states_topic, self._on_joints, 50)

        status_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._status = {}
        for key, name in (('jtc', cfg.jtc_action), ('gc', cfg.gc_action)):
            self._status[key] = []
            self.node.create_subscription(
                GoalStatusArray, name + '/_action/status',
                lambda m, key=key: self._status.__setitem__(key, [s.status for s in m.status_list]),
                status_qos)

        self.move_client = ActionClient(self.node, MoveToJoint, cfg.move_action)
        self.gc_client = ActionClient(self.node, GravityCompensation, cfg.gc_action)
        from action_msgs.srv import CancelGoal
        self.CancelGoal = CancelGoal
        self.jtc_cancel = self.node.create_client(CancelGoal, cfg.jtc_action + '/_action/cancel_goal')

        self.executor = MultiThreadedExecutor()
        self.executor.add_node(self.node)
        threading.Thread(target=self.executor.spin, daemon=True).start()
        self.move_handle = None
        self.gc_handle = None

    def _on_joints(self, msg):
        idx = {n: i for i, n in enumerate(msg.name)}
        if not all(n in idx for n in self.joint_names):
            return
        q = np.array([msg.position[idx[n]] for n in self.joint_names])
        now = time.monotonic()
        with self._lock:
            self._hist.append((now, q))
            while self._hist and now - self._hist[0][0] > 5.0:
                self._hist.popleft()

    def q(self):
        with self._lock:
            if not self._hist or time.monotonic() - self._hist[-1][0] > 0.5:
                return None
            return self._hist[-1][1].copy()

    def joint_ptp(self, window):
        """Largest joint peak-to-peak [rad] over the last window s (None until window is filled)."""
        now = time.monotonic()
        with self._lock:
            pts = [q for t, q in self._hist if now - t <= window]
            span = now - self._hist[0][0] if self._hist else 0.0
        if span < window or len(pts) < 3:
            return None
        return float(np.ptp(np.array(pts), axis=0).max())

    def still(self, window, tol):
        """True when every joint stayed within tol [rad] (peak to peak) for the last window s."""
        now = time.monotonic()
        with self._lock:
            pts = [q for t, q in self._hist if now - t <= window]
            span = now - self._hist[0][0] if self._hist else 0.0
        if span < window or len(pts) < 3:
            return False
        return bool(np.ptp(np.array(pts), axis=0).max() <= tol)

    def busy(self, key):
        return any(s in ACTIVE_STATUS for s in self._status[key])

    def base2ee(self):
        from rclpy.duration import Duration
        try:
            tfm = self.tf_buf.lookup_transform(self.cfg.base_frame, self.cfg.ee_frame,
                                               self.rclpy.time.Time(), timeout=Duration(seconds=0.2))
        except Exception:
            return None
        t, r = tfm.transform.translation, tfm.transform.rotation
        return make_T(Rotation.from_quat([r.x, r.y, r.z, r.w]).as_matrix(), [t.x, t.y, t.z])

    def wait_ready(self, timeout=10.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self.q() is not None and self.base2ee() is not None:
                return True
            time.sleep(0.1)
        return False

    # -- actions --
    def start_gravity_comp(self):
        if not self.gc_client.wait_for_server(timeout_sec=5.0):
            sys.exit(f"{self.cfg.gc_action} not available: is T1 (fr3_action_controller) running?")
        goal = self.GravityCompensation.Goal()
        goal.use_qp = self.cfg.use_qp
        fut = self.gc_client.send_goal_async(goal)
        if not wait_future(fut, 5.0) or not fut.result().accepted:
            sys.exit("gravity compensation goal was not accepted")
        self.gc_handle = fut.result()

    def stop_gravity_comp(self):
        if self.gc_handle is not None:
            wait_future(self.gc_handle.cancel_goal_async(), 3.0)
            self.gc_handle = None

    def send_move(self, q_target):
        goal = self.MoveToJoint.Goal()
        goal.joint_names = self.joint_names
        goal.target_positions = [float(v) for v in q_target]
        goal.max_velocity_scaling_factor = self.cfg.vel_scale
        goal.max_acceleration_scaling_factor = self.cfg.acc_scale
        fut = self.move_client.send_goal_async(goal)
        if not wait_future(fut, 5.0):
            return None, "no answer to MoveToJoint goal"
        gh = fut.result()
        if not gh.accepted:
            return None, "MoveToJoint goal rejected (another motion running?)"
        self.move_handle = gh
        return gh.get_result_async(), "accepted"

    def cancel_motion(self):
        if self.move_handle is not None:
            try:
                wait_future(self.move_handle.cancel_goal_async(), 2.0)
            except Exception:
                pass
            self.move_handle = None
        if self.jtc_cancel.wait_for_service(timeout_sec=1.0):
            # zero goal id and zero stamp = cancel every goal of the trajectory server
            wait_future(self.jtc_cancel.call_async(self.CancelGoal.Request()), 2.0)

    def shutdown(self):
        try:
            self.executor.shutdown(timeout_sec=1.0)
            self.node.destroy_node()
            self.rclpy.shutdown()
        except Exception:
            pass


def wait_future(fut, timeout):
    t0 = time.monotonic()
    while not fut.done():
        if time.monotonic() - t0 > timeout:
            return False
        time.sleep(0.01)
    return True


# ------------------------------------------------
# Shared UI + capture
# ------------------------------------------------
class Abort(Exception):
    pass


class Session:
    def __init__(self, cfg, mode):
        self.cfg = cfg
        self.robot = Robot(cfg)
        self.camera = MarkerCamera(cfg)
        stamp = datetime.datetime.now().strftime('%y%m%d_%H%M%S')
        self.run_dir = os.path.join(cfg.runs_dir, f"{stamp}_{mode}")
        os.makedirs(self.run_dir, exist_ok=True)
        self.samples = empty_samples()
        self.status = ""
        self.last_key = -1
        self.recent_corners = deque(maxlen=cfg.frames)  # live jitter, same measure as capture()
        if not cfg.no_display:
            cv2.namedWindow('auto calib', cv2.WINDOW_NORMAL)
            cv2.namedWindow('TF Info', cv2.WINDOW_NORMAL)
        if not self.robot.wait_ready():
            sys.exit(f"no {cfg.joint_states_topic} for {self.robot.joint_names} or no TF "
                     f"{cfg.base_frame} -> {cfg.ee_frame}: is T1 running, same ROS_DOMAIN_ID?")

    def pump(self, extra=()):
        """Grab one frame, detect, show. Returns (img, corners, T_cam_marker)."""
        img = self.camera.grab()
        if img is None:
            return None, None, None
        self.last_raw = img.copy()  # saved with a sample: no drawing, detectable again
        corners, _, msg = self.camera.detect(img)
        self.last_msg = msg
        T = self.camera.pose(corners) if corners is not None else None
        if corners is not None:
            self.camera.draw(img, corners, T)
            self.recent_corners.append(corners)
        else:
            self.recent_corners.clear()
        if not self.cfg.no_display:
            cv2.imshow('TF Info', self.info_image(T))
            view = img.copy()
            lines = [f"samples {len(self.samples['T_base_ee'])}   marker: {msg}", self.status, *extra]
            calib3.overlay_help(view, [l for l in lines if l])
            cv2.imshow('auto calib', view)
            self.last_key = cv2.waitKey(1) & 0xFF
            if self.last_key in (ord('q'), 27):
                raise Abort("quit key")
        return img, corners, T

    def info_image(self, T_cam_marker):
        """3_calculate_tf_base2cam.py's TF Info (Base->EE, Cam->QR) + the live sample criteria."""
        cfg = self.cfg
        T_be = self.robot.base2ee()
        info = np.full((340, 640, 3), 255, np.uint8)
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.5
        y = 22

        def put(text, color=(0, 0, 0)):
            nonlocal y
            cv2.putText(info, text, (10, y), font, scale, color, 1, cv2.LINE_AA)
            y += 20

        for title, M in (("Base->EE", T_be), ("Cam->QR", T_cam_marker)):
            put(f"{title}:")
            if M is None:
                put("  None")
            else:
                for row in M[:3]:
                    put("  " + "  ".join(f"{v:7.3f}" for v in row))
                put("  rpy(zyx) [deg] " + "  ".join(
                    f"{np.degrees(v):7.2f}" for v in calib3.rot_to_euler_zyx(M[:3, :3])))
            y += 6

        green, red, grey = (0, 140, 0), (0, 0, 210), (120, 120, 120)
        put("sample criteria (all OK -> sample):")

        def crit(label, value, limit, ok_if_ge=False, unit=""):
            if value is None:
                put(f"  {label}: --", grey)
                return
            ok = value >= limit if ok_if_ge else value <= limit
            put(f"  {label}: {value:.4f}{unit}  ({'>=' if ok_if_ge else '<='} {limit}{unit})  "
                f"{'OK' if ok else 'NG'}", green if ok else red)

        window = getattr(cfg, 'hold', None) or getattr(cfg, 'settle', 1.0)
        put(f"  marker visible: {'yes' if T_cam_marker is not None else 'no'}",
            green if T_cam_marker is not None else red)
        crit(f"joint peak-to-peak over {window:.1f} s", self.robot.joint_ptp(window),
             cfg.still_tol, unit=" rad")
        jitter = (float(np.array(self.recent_corners).std(axis=0).max())
                  if len(self.recent_corners) >= 3 else None)
        crit(f"corner jitter, last {len(self.recent_corners)} frames", jitter,
             cfg.max_corner_std, unit=" px")
        if hasattr(cfg, 'min_rot_deg'):
            prev = self.samples['T_base_ee']
            if T_be is None or not prev:
                put("  nearest sample: none yet (first sample: no distance rule)", grey)
            else:
                rots = [rot_deg(T_be[:3, :3].T @ O[:3, :3]) for O in prev]
                trans = [np.linalg.norm(T_be[:3, 3] - O[:3, 3]) for O in prev]
                k = int(np.argmin([max(r / cfg.min_rot_deg, t / cfg.min_trans)
                                   for r, t in zip(rots, trans)]))
                ok = rots[k] >= cfg.min_rot_deg or trans[k] >= cfg.min_trans
                put(f"  nearest sample #{k}: {rots[k]:.1f} deg (>= {cfg.min_rot_deg}) or "
                    f"{100 * trans[k]:.1f} cm (>= {100 * cfg.min_trans:.0f})  {'OK' if ok else 'NG'}",
                    green if ok else red)
        return info

    def capture(self, still_tol):
        """Average --frames detections while the arm stays still -> sample dict or reason."""
        q0 = self.robot.q()
        pts, img_last, misses = [], None, Counter()
        t0 = time.monotonic()
        while len(pts) < self.cfg.frames and time.monotonic() - t0 < 5.0:
            _, corners, _ = self.pump()
            q = self.robot.q()
            if q0 is None or q is None or np.abs(q - q0).max() > still_tol:
                return None, (f"arm moved during capture (after {len(pts)} frames, "
                              f"joint change > {still_tol} rad)")
            if corners is not None:
                pts.append(corners)
                img_last = self.last_raw
            else:
                misses[self.last_msg] += 1
        q1 = self.robot.q()
        if len(pts) < self.cfg.frames:
            why = ", ".join(f"{m} x{n}" for m, n in misses.most_common(2))
            return None, f"marker seen in only {len(pts)}/{self.cfg.frames} frames in 5 s ({why})"
        pts = np.array(pts)
        std = float(pts.std(axis=0).max())
        if std > self.cfg.max_corner_std:
            return None, f"corners jitter {std:.2f} px > --max-corner-std {self.cfg.max_corner_std}"
        corners = pts.mean(axis=0)
        T_cm = self.camera.pose(corners)
        T_be = self.robot.base2ee()
        if T_cm is None or T_be is None:
            return None, "pose or TF lookup failed"
        return {'T_base_ee': T_be, 'T_cam_marker': T_cm, 'corners': corners,
                'corner_std': std, 'joints': q1, 'ids': -1 if self.camera.marker_id is None
                else self.camera.marker_id, 'img': img_last}, "ok"

    def add(self, s):
        n = len(self.samples['T_base_ee'])
        for k in self.samples:
            self.samples[k].append(s[k])
        cv2.imwrite(os.path.join(self.run_dir, f"sample_{n:02d}.jpg"), s['img'])
        save_samples(self.run_dir, self.samples, self.camera.K, self.camera.dist, self.cfg)
        print(f"sample #{n}: marker at {np.round(s['T_cam_marker'][:3, 3], 3).tolist()} m, "
              f"corner jitter {s['corner_std']:.2f} px")

    def finish(self):
        n = len(self.samples['T_base_ee'])
        if n >= 3:
            res = solve(self.samples, self.camera.K, self.camera.dist,
                        self.cfg.marker_length, self.cfg.min_samples)
            report_and_write(res, self.samples, self.cfg, self.run_dir)
        else:
            print(f"only {n} samples, nothing solved. Samples in {self.run_dir}")

    def close(self):
        self.camera.stop()
        if not self.cfg.no_display:
            cv2.destroyAllWindows()
        self.robot.shutdown()


def far_from_all(T, others, min_rot_deg, min_trans):
    for O in others:
        if (rot_deg(T[:3, :3].T @ O[:3, :3]) < min_rot_deg
                and np.linalg.norm(T[:3, 3] - O[:3, 3]) < min_trans):
            return False
    return True


# ------------------------------------------------
# Modes
# ------------------------------------------------
def run_teach(cfg):
    s = Session(cfg, 'teach')
    r = s.robot
    if cfg.resume:
        prev, K, _, length, base, ee = load_samples(cfg.resume)
        if (base, ee, length) != (cfg.base_frame, cfg.ee_frame, cfg.marker_length) or \
                not np.allclose(K, s.camera.K, rtol=1e-3):
            s.close()
            sys.exit(f"{cfg.resume} was taken with other frames, marker length or camera settings")
        s.samples = prev
        save_samples(s.run_dir, s.samples, s.camera.K, s.camera.dist, cfg)
        print(f"continuing with {len(prev['T_base_ee'])} samples from {cfg.resume}")
    if r.busy('gc'):
        print("gravity compensation is already running (another client); using it.")
    else:
        r.start_gravity_comp()
        print("gravity compensation ON: move the left arm by hand.")
    print("A sample is taken when arm + marker are still for "
          f"{cfg.hold} s and the pose differs by >= {cfg.min_rot_deg} deg or {cfg.min_trans} m.\n"
          "Keys (image window): u = undo last, q / ESC = finish and solve. Ctrl+C also finishes.")
    try:
        while True:
            s.status = "hold still to sample  |  u undo  q finish"
            _, corners, _ = s.pump()
            if s.last_key == ord('u') and s.samples['T_base_ee']:
                for k in s.samples:
                    s.samples[k].pop()
                save_samples(s.run_dir, s.samples, s.camera.K, s.camera.dist, cfg)
                print(f"removed last sample, {len(s.samples['T_base_ee'])} left")
                continue
            if corners is None or not r.still(cfg.hold, cfg.still_tol):
                continue
            T_be = r.base2ee()
            if T_be is None or not far_from_all(T_be, s.samples['T_base_ee'],
                                                cfg.min_rot_deg, cfg.min_trans):
                continue
            sample, why = s.capture(cfg.still_tol)
            if sample is None:
                print(f"skipped: {why}")
                continue
            s.add(sample)
    except (Abort, KeyboardInterrupt):
        pass
    finally:
        r.stop_gravity_comp()
        print("gravity compensation OFF (idle control holds the arm).")
    poses = s.samples['joints']
    if poses:
        save_poses(cfg.poses, r.joint_names, poses, cfg)
        shutil.copy2(cfg.poses, os.path.join(s.run_dir, os.path.basename(cfg.poses)))
        print(f"saved {len(poses)} poses to {cfg.poses}")
    s.finish()
    s.close()


def wait_arrival(s, q_target):
    """After MoveToJoint SUCCEEDED: wait for the trajectory goal to end and the arm to settle."""
    r, cfg = s.robot, s.cfg
    t0 = time.monotonic()
    saw_busy = False
    while time.monotonic() - t0 < cfg.move_timeout:
        s.pump()
        busy = r.busy('jtc')
        saw_busy |= busy
        q = r.q()
        if q is None or busy:
            continue
        near = np.abs(q - q_target).max() <= cfg.arrive_tol
        if (saw_busy or near) and r.still(cfg.settle, cfg.still_tol):
            if not near:
                return False, f"stopped {np.abs(q - q_target).max():.3f} rad from target"
            return True, "arrived"
    return False, f"not settled within {cfg.move_timeout} s"


def move_to(s, q_target, label):
    s.status = f"{label}: planning"
    res_fut, why = s.robot.send_move(q_target)
    if res_fut is None:
        return False, why
    t0 = time.monotonic()
    while not res_fut.done():
        s.pump()
        if time.monotonic() - t0 > 30.0:
            return False, "MoveToJoint gave no result in 30 s"
    s.robot.move_handle = None
    result = res_fut.result().result
    if not result.success:
        return False, f"MoveToJoint failed ({result.error_code}): {result.message}"
    s.status = f"{label}: moving"
    return wait_arrival(s, q_target)


def run_run(cfg):
    if not os.path.isfile(cfg.poses):
        sys.exit(f"{cfg.poses} not found: make it with 'teach' first")
    joint_names = [f"{cfg.arm}_fr3_joint{i}" for i in range(1, JOINTS_PER_ARM + 1)]
    poses = load_poses(cfg.poses, joint_names)
    s = Session(cfg, 'run')
    r = s.robot
    time.sleep(0.5)  # let the latched action status arrive
    if r.busy('gc'):
        s.close()
        sys.exit("gravity compensation is running: it outranks MoveToJoint, so every move would be "
                 "dropped. Stop it (Ctrl+C its client) and run again.")
    if not r.move_client.wait_for_server(timeout_sec=5.0):
        s.close()
        sys.exit(f"{cfg.move_action} not available: T1 needs launch_move_group:=true")
    q_start = r.q()
    print(f"{len(poses)} poses from {cfg.poses}, velocity scale {cfg.vel_scale}, "
          f"acceleration scale {cfg.acc_scale}. MoveIt does not know objects on the desk.")
    try:
        input("Clear the area, hold the emergency stop, then press Enter to start (Ctrl+C to quit) ")
    except (KeyboardInterrupt, EOFError):
        s.close()
        return
    try:
        for i, q_target in enumerate(poses):
            label = f"pose {i + 1}/{len(poses)}"
            if cfg.confirm_each:
                s.status = f"{label}: n = move, s = skip, q = quit"
                while True:
                    s.pump()
                    if s.last_key in (ord('n'), ord('s')):
                        break
                if s.last_key == ord('s'):
                    continue
            ok, why = move_to(s, q_target, label)
            if not ok:
                print(f"{label}: skipped, {why}")
                if r.busy('jtc'):
                    r.cancel_motion()
                continue
            s.status = f"{label}: capturing"
            sample, why = s.capture(cfg.still_tol)
            if sample is None:
                print(f"{label}: no sample, {why}")
                continue
            s.add(sample)
        if not cfg.no_return and q_start is not None:
            ok, why = move_to(s, q_start, "back to start")
            print(f"back to start pose: {why}")
    except (Abort, KeyboardInterrupt):
        print("\naborted: cancelling motion (idle control holds the arm)")
        r.cancel_motion()
    s.finish()
    s.close()


def run_solve(cfg):
    samples, K, dist, length, base, ee = load_samples(cfg.run_dir)
    cfg.marker_length, cfg.base_frame, cfg.ee_frame = length, base, ee
    res = solve(samples, K, dist, length, cfg.min_samples)
    report_and_write(res, samples, cfg, cfg.run_dir)


# ------------------------------------------------
# CLI
# ------------------------------------------------
def parse_args():
    common = argparse.ArgumentParser(add_help=False)
    g = common.add_argument_group('output / quality')
    g.add_argument('--output', default=os.path.join(HERE, 'TF_base2cam.yaml'),
                   help='YAML written on success (same format as 3_)')
    g.add_argument('--min-samples', type=int, default=10)
    g.add_argument('--max-rms-px', type=float, default=2.0,
                   help='write --output only below this reprojection RMS')

    live = argparse.ArgumentParser(add_help=False)
    g = live.add_argument_group('camera / marker')
    g.add_argument('--camera-serial', default=None)
    g.add_argument('--width', type=int, default=1920)
    g.add_argument('--height', type=int, default=1080)
    g.add_argument('--fps', type=int, default=30)
    g.add_argument('--intrinsics', default=None, help='YAML with camera_matrix, dist_coeff (default: factory)')
    from azure_kinect_camera import add_exposure_args
    add_exposure_args(g)
    g.add_argument('--dictionary', choices=['4X4_50', '5X5_100', '6X6_250', '7X7_1000'], default='6X6_250')
    g.add_argument('--marker-length', type=float, default=0.08, help='black square side [m]')
    g.add_argument('--marker-id', type=int, default=None,
                   help='ID of the plate marker (default: the only marker in view)')
    g.add_argument('--frames', type=int, default=15, help='images averaged per sample')
    g.add_argument('--max-corner-std', type=float, default=1.0, help='max corner jitter [px]')
    g = live.add_argument_group('robot')
    g.add_argument('--arm', choices=['left', 'right'], default='left')
    g.add_argument('--base-frame', default='mobile_base')
    g.add_argument('--ee-frame', default=None, help='default <arm>_fr3_link8 (plate)')
    g.add_argument('--joint-states-topic', default='/dual_fr3/joint_states')
    g.add_argument('--move-action', default='/fr3_move_to_joint')
    g.add_argument('--gc-action', default='/fr3_gravity_compensation')
    g.add_argument('--jtc-action', default='/fr3_joint_trajectory_controller')
    g.add_argument('--poses', default=os.path.join(HERE, 'calib_poses.yaml'))
    g.add_argument('--runs-dir', default=os.path.join(HERE, 'calib_runs'))
    g.add_argument('--no-display', action='store_true')

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    t = sub.add_parser('teach', parents=[common, live], help='gravity comp + auto sampling, saves poses')
    t.add_argument('--hold', type=float, default=0.8, help='still time before a sample [s]')
    t.add_argument('--still-tol', type=float, default=0.003, help='joint peak-to-peak while still [rad]')
    t.add_argument('--resume', default=None, metavar='RUN_DIR',
                   help='keep the samples of an earlier teach run (calib_runs/<stamp>_teach) and add to them')
    t.add_argument('--min-rot-deg', type=float, default=10.0)
    t.add_argument('--min-trans', type=float, default=0.05)
    t.add_argument('--use-qp', action='store_true', help='gravity comp with QPID (default: plain)')
    r = sub.add_parser('run', parents=[common, live], help='visit saved poses and calibrate')
    r.add_argument('--vel-scale', type=float, default=0.1)
    r.add_argument('--acc-scale', type=float, default=0.1)
    r.add_argument('--settle', type=float, default=1.0, help='still time after arrival [s]')
    r.add_argument('--still-tol', type=float, default=0.001)
    r.add_argument('--arrive-tol', type=float, default=0.02, help='max joint error at the pose [rad]')
    r.add_argument('--move-timeout', type=float, default=60.0)
    r.add_argument('--confirm-each', action='store_true', help='press n in the window before each move')
    r.add_argument('--no-return', action='store_true', help='stay at the last pose')
    sv = sub.add_parser('solve', parents=[common], help='solve again from a run directory')
    sv.add_argument('run_dir')
    cfg = p.parse_args()
    if cfg.mode != 'solve':
        cfg.ee_frame = cfg.ee_frame or f"{cfg.arm}_fr3_link8"
        cfg.vel_scale = getattr(cfg, 'vel_scale', 0.1)
        cfg.acc_scale = getattr(cfg, 'acc_scale', 0.1)
        cfg.use_qp = getattr(cfg, 'use_qp', False)
    return cfg


if __name__ == '__main__':
    cfg = parse_args()
    {'teach': run_teach, 'run': run_run, 'solve': run_solve}[cfg.mode](cfg)
