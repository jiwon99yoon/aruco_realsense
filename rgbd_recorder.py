"""
Record what the ArUco node sees: color + depth images and the per-frame pose, for offline work
(mask / depth based pose estimation compared against the ArUco pose).

Used by 6_publish_box_tf.py and 7_publish_cube_tf.py (same --record options; the cube node
inherits them from the box node). The camera can be opened by one process only, so the
recording lives inside the node that owns it. Images are written by a background thread, so
the published pose (/box_tf or /cube_tf) keeps its timing; if the disk falls behind, frames are
dropped from the recording (never from the topic) and counted.

Layout of one run, DIR/<yymmdd_HHMMSS>/:
  meta.json         script, topic, object (frame name, size, marker length), args, color K /
                    dist, image sizes, depth mode, git commit,
                    cam_to_map (map-frame <- camera, filled once the TF is seen)
  calibration.json  Azure Kinect factory calibration (camera.calibration_raw). Holds the depth
                    intrinsics and depth -> color extrinsics, so raw depth can be registered to
                    the color image offline (pyk4a Calibration.from_raw + transformation).
  frames.csv        one row per camera frame (all frames, not only the saved ones):
                    frame, stamp_ns (= header stamp of /box_tf or /cube_tf), saved,
                    published, predicted,
                    kf_* (filtered pose, camera frame), meas_* (raw ArUco measurement,
                    camera frame), n_ids, rms_px, n_depth, color_dev_us, depth_dev_us
                    position in m, quaternion xyzw; NaN when not available
  color/000123.jpg  color image as the node saw it (no overlay)
  depth/000123.png  16-bit depth [mm]: raw depth camera image (--record-depth raw) or depth
                    registered to the color image (--record-depth registered)

Disk (estimate, check with du after the first real run): 1280x720 JPEG q95 + raw NFOV depth PNG
is roughly 0.5-0.8 MB per saved frame, so ~10 MB/s at --record-every 2 (15 fps), ~0.6 GB/min.
"""

import csv
import datetime
import json
import os
import queue
import shutil
import subprocess
import sys
import threading

import cv2
import numpy as np

CSV_FIELDS = (
    ["frame", "stamp_ns", "saved", "published", "predicted"]
    + [f"kf_{k}" for k in ("x", "y", "z", "qx", "qy", "qz", "qw")]
    + [f"meas_{k}" for k in ("x", "y", "z", "qx", "qy", "qz", "qw")]
    + ["n_ids", "rms_px", "n_depth", "color_dev_us", "depth_dev_us"]
)


def add_record_args(ap):
    g = ap.add_argument_group("recording (color + depth + pose for offline analysis)")
    g.add_argument("--record", default="",
                   help="save color/depth/pose under DIR/<yymmdd_HHMMSS>/ (off when empty). "
                        "For depth also pass --depth-mode NFOV_UNBINNED; add --no-depth-fusion "
                        "to keep the published pose RGB-only as in the experiments so far")
    g.add_argument("--record-every", type=int, default=2,
                   help="save every N-th frame (2 = 15 fps at 30 fps); frames.csv keeps all frames")
    g.add_argument("--record-depth", choices=["raw", "registered", "none"], default="raw",
                   help="raw: depth camera image (lossless, cheap, register offline with "
                        "calibration.json); registered: depth in the color image geometry "
                        "(costs a transformation per saved frame)")
    g.add_argument("--record-color", choices=["jpg", "png"], default="jpg",
                   help="jpg (quality 95) or lossless png (several times larger)")
    g.add_argument("--record-queue", type=int, default=60,
                   help="max frames waiting for the writer thread; beyond this frames are dropped "
                        "from the recording only")
    return g


def _git_commit(path):
    try:
        out = subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=2.0)
        dirty = subprocess.run(["git", "-C", path, "status", "--porcelain"],
                               capture_output=True, text=True, timeout=2.0)
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:
        return ""


def _jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


class RgbdRecorder:
    def __init__(self, out_root, *, every=2, depth="raw", color_format="jpg", max_queue=60,
                 meta=None, calibration_raw=None, logger=None):
        self.every = max(1, int(every))
        self.depth_kind = depth
        self.color_ext = color_format
        self.log = logger
        stamp = datetime.datetime.now().strftime("%y%m%d_%H%M%S")
        self.dir = os.path.join(os.path.expanduser(out_root), stamp)
        os.makedirs(os.path.join(self.dir, "color"), exist_ok=True)
        if depth != "none":
            os.makedirs(os.path.join(self.dir, "depth"), exist_ok=True)

        self.meta = dict(meta or {})
        self.meta.update(created=datetime.datetime.now().isoformat(timespec="seconds"),
                         record_every=self.every, record_depth=depth, record_color=color_format,
                         cam_to_map=None)
        self._write_meta()
        if calibration_raw:
            with open(os.path.join(self.dir, "calibration.json"), "w") as f:
                f.write(calibration_raw)

        self._csv_file = open(os.path.join(self.dir, "frames.csv"), "w", newline="")
        self._csv = csv.writer(self._csv_file)
        self._csv.writerow(CSV_FIELDS)
        self._rows_since_flush = 0

        self.n_frames = 0      # frames seen
        self.n_queued = 0
        self.n_saved = 0       # written by the thread
        self.n_drop = 0        # wanted but the queue was full
        self.n_err = 0
        self._q = queue.Queue(maxsize=max(1, int(max_queue)))
        self._thread = threading.Thread(target=self._writer, name="rgbd_recorder", daemon=True)
        self._thread.start()

        free_gb = shutil.disk_usage(self.dir).free / 1e9
        self._info(f"recording to {self.dir} (every {self.every}, depth {depth}, "
                   f"color {color_format}, disk free {free_gb:.0f} GB)")
        if free_gb < 20:
            self._warn(f"only {free_gb:.0f} GB free on the recording disk")

    # -- logging ----------------------------------------------------------------
    def _info(self, msg):
        (self.log.info if self.log else print)(msg)

    def _warn(self, msg):
        (self.log.warn if self.log else print)(msg)

    # -- meta -------------------------------------------------------------------
    def _write_meta(self):
        tmp = os.path.join(self.dir, "meta.json.tmp")
        with open(tmp, "w") as f:
            json.dump(self.meta, f, indent=2, default=_jsonable)
        os.replace(tmp, os.path.join(self.dir, "meta.json"))

    def set_cam_to_map(self, frame, quat_xyzw, trans):
        """Store map-frame <- camera once (static TF base -> camera)."""
        if self.meta.get("cam_to_map") is not None:
            return
        self.meta["cam_to_map"] = dict(map_frame=frame, quat_xyzw=list(map(float, quat_xyzw)),
                                       trans=list(map(float, trans)))
        self._write_meta()

    # -- per frame --------------------------------------------------------------
    def wants_next(self):
        """True if the next frame (the one about to be processed) will be saved."""
        return self.n_frames % self.every == 0

    def add(self, stamp_ns, color, capture, row):
        """
        color: BGR image copied before any overlay was drawn (None if not wanted).
        capture: the pyk4a capture of this frame (depth is copied from it).
        row: dict with CSV_FIELDS keys except frame / stamp_ns / saved.
        """
        idx = self.n_frames
        self.n_frames += 1
        saved = 0
        if color is not None:
            depth = self._depth(capture)
            try:
                self._q.put_nowait((idx, color, depth))
                saved = 1
                self.n_queued += 1
            except queue.Full:
                self.n_drop += 1
        r = dict(row, frame=idx, stamp_ns=int(stamp_ns), saved=saved)
        self._csv.writerow([_fmt(r.get(k)) for k in CSV_FIELDS])
        self._rows_since_flush += 1
        if self._rows_since_flush >= 30:
            self._csv_file.flush()
            self._rows_since_flush = 0

    def _depth(self, capture):
        if self.depth_kind == "none" or capture is None:
            return None
        d = capture.depth if self.depth_kind == "raw" else capture.transformed_depth
        return None if d is None else np.array(d, dtype=np.uint16, copy=True)

    def _writer(self):
        params = [cv2.IMWRITE_JPEG_QUALITY, 95] if self.color_ext == "jpg" else \
                 [cv2.IMWRITE_PNG_COMPRESSION, 1]
        while True:
            item = self._q.get()
            if item is None:
                break
            idx, color, depth = item
            try:
                ok = cv2.imwrite(os.path.join(self.dir, "color", f"{idx:06d}.{self.color_ext}"),
                                 color, params)
                if depth is not None:
                    ok &= cv2.imwrite(os.path.join(self.dir, "depth", f"{idx:06d}.png"), depth,
                                      [cv2.IMWRITE_PNG_COMPRESSION, 1])
                if ok:
                    self.n_saved += 1
                else:
                    self.n_err += 1
            except Exception as e:      # keep the node alive; the CSV still has the row
                self.n_err += 1
                self._warn(f"recorder: frame {idx} not written: {e}")

    def stats_text(self):
        return (f"rec saved={self.n_saved} queued={self._q.qsize()} drop={self.n_drop}"
                + (f" err={self.n_err}" if self.n_err else ""))

    def close(self, timeout=30.0):
        self._csv_file.flush()
        self._q.put(None)
        self._thread.join(timeout)
        self._csv_file.close()
        self._info(f"recording closed: {self.dir} | frames {self.n_frames}, saved {self.n_saved}, "
                   f"dropped {self.n_drop}, errors {self.n_err}"
                   + ("" if not self._thread.is_alive() else " (writer still busy at exit)"))


def _fmt(v):
    if v is None:
        return "nan"
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return "nan" if not np.isfinite(v) else f"{float(v):.6f}"
    return v


def pose_fields(prefix, p, R):
    """{prefix_x..prefix_qw} from a position and a scipy Rotation (NaN if missing)."""
    keys = [f"{prefix}_{k}" for k in ("x", "y", "z", "qx", "qy", "qz", "qw")]
    if p is None or R is None:
        return dict.fromkeys(keys, float("nan"))
    return dict(zip(keys, list(map(float, p)) + list(map(float, R.as_quat()))))


def recorder_from_args(args, camera, K, dist, logger=None, script=None):
    """RgbdRecorder for the node's args, or None when --record is empty."""
    if not args.record:
        return None
    depth = args.record_depth
    if args.depth_mode == "OFF" and depth != "none":
        msg = ("--record: depth is off (--depth-mode OFF), recording color only. "
               "For depth use --depth-mode NFOV_UNBINNED --no-depth-fusion")
        (logger.warn if logger else print)(msg)
        depth = "none"
    calib_raw = getattr(camera, "calibration_raw", None)
    script = os.path.abspath(script or sys.argv[0] or __file__)   # the node actually run (6 or 7)
    meta = dict(
        script=os.path.basename(script),
        git=_git_commit(os.path.dirname(script)),
        topic=getattr(args, "topic", None),
        object=dict(frame=getattr(args, "box_frame", None),
                    size_xyz=[getattr(args, k, None) for k in ("box_x", "box_y", "box_z")],
                    marker_length=getattr(args, "marker_length", None)),
        map_frame=getattr(args, "map_frame", None),
        cam_frame=getattr(args, "cam_frame", None),
        args=vars(args),
        color_size=[args.width, args.height],
        color_K=np.asarray(K).tolist(),
        color_dist=np.asarray(dist).ravel().tolist(),
        depth_mode=args.depth_mode,
        depth_units="mm",
        serial=getattr(camera, "serial", None),
        stamp_note="stamp_ns = color exposure time on the wall clock, same as the topic header",
    )
    return RgbdRecorder(args.record, every=args.record_every, depth=depth,
                        color_format=args.record_color, max_queue=args.record_queue,
                        meta=meta, calibration_raw=calib_raw, logger=logger)


def capture_dev_timestamps(capture):
    """(color_dev_us, depth_dev_us) device timestamps, None when not available."""
    out = []
    for name in ("color_timestamp_usec", "depth_timestamp_usec"):
        try:
            v = getattr(capture, name)
            out.append(int(v) if v else None)
        except Exception:
            out.append(None)
    return tuple(out)


def iter_recording(run_dir, saved_only=True):
    """
    Offline reader: yields (row dict, color BGR or None, depth uint16 or None) per frame.
    Rows keep their CSV strings converted to float/int where possible.
    """
    with open(os.path.join(run_dir, "meta.json")) as f:
        meta = json.load(f)
    ext = meta.get("record_color", "jpg")
    with open(os.path.join(run_dir, "frames.csv")) as f:
        for raw in csv.DictReader(f):
            row = {}
            for k, v in raw.items():
                try:
                    row[k] = int(v)
                except ValueError:
                    try:
                        row[k] = float(v)
                    except ValueError:
                        row[k] = v
            if saved_only and not row["saved"]:
                continue
            idx = row["frame"]
            cpath = os.path.join(run_dir, "color", f"{idx:06d}.{ext}")
            dpath = os.path.join(run_dir, "depth", f"{idx:06d}.png")
            color = cv2.imread(cpath) if os.path.exists(cpath) else None
            depth = cv2.imread(dpath, cv2.IMREAD_UNCHANGED) if os.path.exists(dpath) else None
            yield row, color, depth


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Summarize a recording made with --record")
    ap.add_argument("run_dir")
    a = ap.parse_args()
    n = n_saved = n_pub = n_pred = 0
    t0 = t1 = None
    with open(os.path.join(a.run_dir, "frames.csv")) as f:
        for r in csv.DictReader(f):
            n += 1
            n_saved += int(r["saved"])
            n_pub += int(r["published"])
            n_pred += int(r["predicted"]) if int(r["published"]) else 0
            t = int(r["stamp_ns"])
            t0 = t if t0 is None else t0
            t1 = t
    dur = (t1 - t0) * 1e-9 if n > 1 else 0.0
    print(f"{a.run_dir}: {n} frames over {dur:.1f} s ({n / max(dur, 1e-9):.1f} fps), "
          f"saved {n_saved}, published {n_pub} (predicted {n_pred})")
    with open(os.path.join(a.run_dir, "meta.json")) as f:
        m = json.load(f)
    print(f"depth {m.get('record_depth')} ({m.get('depth_mode')}), every {m.get('record_every')}, "
          f"cam_to_map {'set' if m.get('cam_to_map') else 'missing'}, git {m.get('git')}")
