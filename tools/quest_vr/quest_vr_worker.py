#!/usr/bin/env python3
"""Stereoscopic 6-DoF First-Person Free-Roam + Dual-Arm Meta Quest 3S WebXR Worker.

Standalone script (lives outside RoboRookie/main so the benchmark repo stays untouched).
Runs Isaac Sim 5.1 + RoboRookieAgentEnv on the main thread, rendering a 6.4 cm IPD parallel
stereo pair driven in real time by:
  - 6-DoF Meta Quest 3S head tracking (physical room-scale walking, crouching, leaning, looking)
  - Thumbstick smooth locomotion (left stick walk/strafe, right stick yaw turn & eye elevation)
  - Simultaneous dual-hand 6-DoF Touch Plus controller / hand-tracking teleop via cuRobo IK

Each SBS stereo frame is stamped with a 32-byte binary header containing the exact WebXR
head quaternion used to render it + exact camera half-FOV tangents from Isaac Sim's intrinsic
matrix, enabling native 90 Hz Asynchronous Timewarp (ATW) reprojection inside Quest 3S Browser.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import queue
import shutil
import signal
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="RoboRookie Meta Quest 3S 6-DoF FPV Stereo WebXR Worker")
parser.add_argument("--task", required=True, choices=["cabinet_gold", "cat_litter", "foam_parcel", "valet_tokens", "fruit_basket"])
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--host", type=str, default="127.0.0.1")
parser.add_argument("--port", type=int, default=18961)
parser.add_argument("--out_dir", type=str, default="/tmp/mb_quest_vr_runs")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app
print("[STAGE] 38 Isaac Sim 5.1 引擎已启动，正在加载任务场景与资产...", flush=True)

import carb.settings
import cv2
import numpy as np
import torch

settings = carb.settings.get_settings()
settings.set("/rtx/rendermode", "RayTracedLighting")
settings.set("/rtx/ambientOcclusion/enabled", True)
settings.set("/rtx/reflections/enabled", True)
settings.set("/rtx/directLighting/sampledLighting/enabled", True)

ROBOROOKIE_ROOT = Path(os.environ.get("ROBOROOKIE_ROOT", str(Path(__file__).resolve().parents[2])))
if str(ROBOROOKIE_ROOT) not in sys.path:
    sys.path.insert(0, str(ROBOROOKIE_ROOT))

# Runtime-only camera hook (zero changes to RoboRookie repo):
# Repurpose CamHero -> Left Eye (720x600) and CamCloseup -> Right Eye (720x600)
# with wide VR-matched pinhole lens (~100.4 deg H x 90.0 deg V FOV) for comfortable
# first-person immersion + 90 Hz ATW peripheral margin; shrink unused CamHead to 32x32.
import isaaclab.sim as _sim_utils
import roborookie.domestic_env as _denv

EYE_W = 720
EYE_H = 600
WRIST_W = 320
WRIST_H = 240
_OrigCameraCfg = _denv.CameraCfg
_STEREO_PINHOLE = _sim_utils.PinholeCameraCfg(
    focal_length=10.0,
    horizontal_aperture=24.0,
    vertical_aperture=20.0,
    clipping_range=(0.02, 20.0),
)


def _StereoCameraCfg(*args, **kwargs):
    pp = kwargs.get("prim_path", "")
    if pp in ("/World/CamHero", "/World/CamCloseup"):
        kwargs["width"] = EYE_W
        kwargs["height"] = EYE_H
        kwargs["data_types"] = ["rgb"]
        kwargs["spawn"] = _STEREO_PINHOLE
    elif pp == "/World/CamHead":
        kwargs["width"] = 32
        kwargs["height"] = 32
    elif pp in ("/World/CamLeftWrist", "/World/CamRightWrist"):
        kwargs["width"] = WRIST_W
        kwargs["height"] = WRIST_H
    return _OrigCameraCfg(*args, **kwargs)


_denv.CameraCfg = _StereoCameraCfg

from roborookie.agent_env import (
    BudgetCfg,
    RoboRookieAgentEnv,
    rpy_deg_to_quat_wxyz,
)
from tools.quest_vr.teleop_control import gripper_command, pose_candidates, tick_budget
from roborookie.core import PHYSICS_DT, REST_Q, TABLE_Z
from roborookie.x5_ik import make_x5_planner, solve_tip

# Right-handed rotation mapping WebXR (+X right, +Y up, -Z forward)
# -> RoboRookie world (+X right, +Y forward, +Z up).
M_W_XR = np.array([
    [1.0,  0.0,  0.0],
    [0.0,  0.0, -1.0],
    [0.0,  1.0,  0.0],
], dtype=np.float64)

IPD_HALF = 0.032  # 6.4 cm human IPD
SPAWN_EYE_W = np.array([0.0, -0.78, float(TABLE_Z) + 0.62], dtype=np.float64)
FIXED_TGT_W = np.array([0.0, -0.05, float(TABLE_Z) + 0.05], dtype=np.float64)

# Room walkable bounds (stays inside domestic_env walls: X in ±2.44, back wall Y=+1.54)
ROOM_X_MIN, ROOM_X_MAX = -2.20, 2.20
ROOM_Y_MIN, ROOM_Y_MAX = -2.30, 1.32
ROOM_Z_MIN, ROOM_Z_MAX = 0.22, 2.55

FRAME_MAGIC = b"MBV3"


def _rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([
        [c, 0.0, s],
        [0.0, 1.0, 0.0],
        [-s, 0.0, c],
    ], dtype=np.float64)


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([
        [c, -s, 0.0],
        [s, c, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def _quat_xyzw_to_rotmat(q_xyzw: list[float] | np.ndarray) -> np.ndarray:
    x, y, z, w = [float(v) for v in q_xyzw]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _quat_wxyz_to_rotmat(q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in q_wxyz]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / max(float(np.linalg.norm(q)), 1e-12)


class VRFlightRecorder:
    """Zero-stall rolling flight recorder: saves ~5 Hz FPV+Wrist JPEGs & gripper/penetration telemetry."""

    MAX_FRAMES = 400  # ~80 s of active teleop (~32 MB rolling cap)
    SAMPLE_INTERVAL_S = 0.20

    def __init__(self, out_dir: Path, env, arm_state: dict[str, dict[str, Any]]):
        self.rec_dir = out_dir / "latest_recording"
        self.frames_dir = self.rec_dir / "frames"
        self.tel_path = self.rec_dir / "telemetry.jsonl"
        self.env = env
        self.arm_state = arm_state
        self._q: queue.Queue[tuple[bytes, dict[str, Any]]] = queue.Queue(maxsize=24)
        self._ring: collections.deque[Path] = collections.deque()
        self._lock = threading.Lock()
        self._count = 0
        self._last_t = 0.0
        self._last_active_t = 0.0
        self._latest_frame: str | None = None
        self._peak_pen_mm = 0.0
        self._peak_pen_frame: str | None = None

        # Clean previous run dir & expose stable symlink <out_dir.parent>/latest_recording
        try:
            if self.rec_dir.exists():
                shutil.rmtree(self.rec_dir, ignore_errors=True)
            self.frames_dir.mkdir(parents=True, exist_ok=True)
            link = out_dir.parent / "latest_recording"
            if link.is_symlink() or link.exists():
                try:
                    link.unlink()
                except OSError:
                    pass
            try:
                link.symlink_to(self.rec_dir)
            except OSError:
                pass
        except Exception as e:
            print(f"[VR RECORDER WARN] init dir failed: {e}", flush=True)

        # Optional cat_litter scoop penetration sensor (fast subsampled visual vertices, <0.15 ms/sample)
        self._scoop_view = None
        self._finger_verts: dict[str, np.ndarray] = {}
        self._arm_body_ids: dict[str, dict[str, int]] = {}
        if getattr(env, "task_id", "") == "cat_litter":
            try:
                from pxr import Gf, Usd, UsdGeom
                from isaacsim.core.prims import RigidPrim

                self._scoop_view = RigidPrim("/World/Task/LitterScoop")
                self._scoop_view.initialize()
                stage = env.env.stage
                xc = UsdGeom.XformCache(Usd.TimeCode.Default())
                for ln in ("link7", "link8"):
                    lprim = stage.GetPrimAtPath(f"/World/RightArm/{ln}")
                    pts_list = []
                    if lprim.IsValid():
                        for p in Usd.PrimRange(lprim):
                            if p.IsA(UsdGeom.Mesh) and "visuals" in str(p.GetPath()):
                                pts = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), dtype=np.float64)
                                M_rel = xc.GetLocalToWorldTransform(p) * xc.GetLocalToWorldTransform(lprim).GetInverse()
                                pts_l = np.array([[M_rel.Transform(Gf.Vec3d(*pt))[k] for k in range(3)] for pt in pts])
                                pts_list.append(pts_l)
                    if pts_list:
                        arr = np.concatenate(pts_list, axis=0)
                        step = max(1, len(arr) // 300)
                        self._finger_verts[ln] = arr[::step].copy()
                for side, arm in (("left", env.env.left_arm), ("right", env.env.right_arm)):
                    self._arm_body_ids[side] = {
                        "link7": int(arm.find_bodies("link7")[0][0]),
                        "link8": int(arm.find_bodies("link8")[0][0]),
                    }
            except Exception as e:
                print(f"[VR RECORDER WARN] scoop sensor disabled: {e}", flush=True)
                self._scoop_view = None

        threading.Thread(target=self._writer_loop, daemon=True).start()

    def _measure_scoop_pen(self) -> dict[str, Any] | None:
        if self._scoop_view is None or not self._finger_verts:
            return None
        try:
            pos_t, quat_t = self._scoop_view.get_world_poses()
            sp = np.asarray(pos_t[0].tolist(), dtype=np.float64)
            sq = np.asarray(quat_t[0].tolist(), dtype=np.float64)
            sR = _quat_wxyz_to_rotmat(sq)
            hc = np.array([0.0, -0.07103, 0.09114], dtype=np.float64)
            hh = np.array([0.014, 0.064, 0.0125], dtype=np.float64)
            ct, st = math.cos(math.radians(-40.0)), math.sin(math.radians(-40.0))
            R_h = np.array([[1.0, 0.0, 0.0], [0.0, ct, -st], [0.0, st, ct]], dtype=np.float64)
            pens: dict[str, list[float]] = {}
            for side, arm in (("left", self.env.env.left_arm), ("right", self.env.env.right_arm)):
                side_p = []
                for ln in ("link7", "link8"):
                    idx = self._arm_body_ids[side][ln]
                    pose = arm.data.body_pose_w[0, idx].detach().cpu().numpy().astype(np.float64)
                    fR = _quat_wxyz_to_rotmat(pose[3:7])
                    pts_w = (self._finger_verts[ln] @ fR.T) + pose[:3]
                    pts_h = ((pts_w - sp) @ sR - hc) @ R_h
                    margin = hh - np.abs(pts_h)
                    inside = np.all(margin > 0.0, axis=1)
                    d_mm = float(np.max(np.min(margin[inside], axis=1)) * 1e3) if np.any(inside) else 0.0
                    side_p.append(round(d_mm, 2))
                pens[side] = side_p
            fwd = sR[:, 1]
            pitch_deg = round(math.degrees(math.asin(max(-1.0, min(1.0, float(fwd[2]))))), 1)
            yaw_deg = round(math.degrees(math.atan2(-float(fwd[0]), float(fwd[1]))), 1)
            return {
                "pos": [round(float(v), 4) for v in sp.tolist()],
                "pitch_deg": pitch_deg,
                "yaw_deg": yaw_deg,
                "pen_mm": pens,
            }
        except Exception:
            return None

    def maybe_capture(self, mono_jpg: bytes, active: bool, force: bool = False) -> None:
        now = time.time()
        if active:
            self._last_active_t = now
        if not force:
            if (now - self._last_active_t) > 2.5:
                return
            if (now - self._last_t) < self.SAMPLE_INTERVAL_S:
                return
        self._last_t = now

        arms_info: dict[str, Any] = {}
        for side, arm, ik in (("left", self.env.env.left_arm, self.env.env.ik_l), ("right", self.env.env.right_arm, self.env.env.ik_r)):
            q78 = arm.data.joint_pos[0, ik.grip_ids].detach().cpu().numpy() * 1e3
            eff78 = arm.data.applied_torque[0, ik.grip_ids].detach().cpu().numpy()
            tip_p, tip_q, _ = ik.tip_pose_w()
            st = self.arm_state[side]
            arms_info[side] = {
                "clutched": bool(st["clutched"]),
                "ik_ok": bool(st["ik_ok"]),
                "tracking": st["tracking"],
                "tip_quat_wxyz": [round(float(v), 5) for v in tip_q.detach().cpu().tolist()],
                "cmd_grip_mm": round(float(st["cmd_grip"]) * 1e3, 2),
                "q7_mm": round(float(q78[0]), 2),
                "q8_mm": round(float(q78[1]), 2),
                "gap_mm": round(float(q78[0] + q78[1]), 2),
                "eff7_N": round(float(eff78[0]), 1),
                "eff8_N": round(float(eff78[1]), 1),
                "tip_xyz": [round(float(v), 4) for v in tip_p.detach().cpu().tolist()],
            }

        rec: dict[str, Any] = {
            "wall_ts": round(now, 3),
            "sim_time_s": round(float(self.env.sim_time_s), 3),
            "task_id": self.env.task_id,
            "seed": int(self.env.seed),
            "arms": arms_info,
        }
        sc = self._measure_scoop_pen()
        if sc is not None:
            rec["scoop"] = sc
        try:
            self._q.put_nowait((mono_jpg, rec))
        except queue.Full:
            pass

    def _writer_loop(self) -> None:
        while True:
            mono_jpg, rec = self._q.get()
            try:
                idx = self._count + 1
                rel = f"frames/f_{idx:06d}.jpg"
                fpath = self.rec_dir / rel
                fpath.write_bytes(mono_jpg)
                self._ring.append(fpath)
                while len(self._ring) > self.MAX_FRAMES:
                    old = self._ring.popleft()
                    try:
                        old.unlink()
                    except OSError:
                        pass
                rec["idx"] = idx
                rec["frame"] = rel
                with self.tel_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                pen_now = 0.0
                if "scoop" in rec:
                    pm = rec["scoop"].get("pen_mm", {})
                    for vals in pm.values():
                        if vals:
                            pen_now = max(pen_now, max(vals))
                with self._lock:
                    self._count = idx
                    self._latest_frame = rel
                    if pen_now > self._peak_pen_mm:
                        self._peak_pen_mm = pen_now
                        self._peak_pen_frame = rel
            except Exception:
                pass

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "dir": str(self.rec_dir),
                "count": self._count,
                "max_frames": self.MAX_FRAMES,
                "latest_frame": self._latest_frame,
                "peak_pen_mm": round(self._peak_pen_mm, 2),
                "peak_pen_frame": self._peak_pen_frame,
            }


class StereoFrameHub:
    def __init__(self):
        self.cond = threading.Condition()
        self.seq = 0
        self.sbs_pkt: bytes = b""   # 32-byte MBV2 header + SBS JPEG bytes
        self.sbs_jpg: bytes = b""   # raw SBS JPEG bytes
        self.mono_jpg: bytes = b""  # left eye mono JPEG bytes
        self.hud: dict[str, Any] = {}

    def publish(self, sbs_pkt: bytes, sbs_jpg: bytes, mono_jpg: bytes, hud: dict[str, Any]) -> None:
        with self.cond:
            self.sbs_pkt = sbs_pkt
            self.sbs_jpg = sbs_jpg
            self.mono_jpg = mono_jpg
            self.hud = hud
            self.seq += 1
            self.cond.notify_all()

    def wait_sbs_pkt(self, last_seq: int, timeout: float = 1.5) -> tuple[int, bytes]:
        with self.cond:
            if self.seq == last_seq:
                self.cond.wait(timeout=timeout)
            return self.seq, self.sbs_pkt

    def wait_sbs(self, last_seq: int, timeout: float = 1.5) -> tuple[int, bytes]:
        with self.cond:
            if self.seq == last_seq:
                self.cond.wait(timeout=timeout)
            return self.seq, self.sbs_jpg

    def wait_mono(self, last_seq: int, timeout: float = 1.5) -> tuple[int, bytes]:
        with self.cond:
            if self.seq == last_seq:
                self.cond.wait(timeout=timeout)
            return self.seq, self.mono_jpg

    def latest_hud(self) -> dict[str, Any]:
        with self.cond:
            return self.hud


class QuestStereoTeleopEngine:
    """Continuous 6-DoF First-Person Free-Roam + Dual-Arm VR Teleop Engine."""

    XR_TIMEOUT_S = 0.25
    MAX_TARGET_LEAD_RAD = 0.16
    HOLD_TARGET_LEAD_RAD = 0.055
    WALK_SPEED_MPS = 0.90
    TURN_SPEED_RPS = 1.75
    ELEV_SPEED_MPS = 0.50
    STICK_DEADZONE = 0.14

    def __init__(self, task_id: str, seed: int, out_dir: Path, hub: StereoFrameHub):
        self.hub = hub
        self.xr_lock = threading.Lock()
        self.latest_xr: dict[str, Any] = {}
        self.cmd_q: queue.Queue[tuple[str, dict[str, Any], threading.Event | None, dict[str, Any] | None]] = queue.Queue()

        self.env = RoboRookieAgentEnv(
            task_id=task_id,
            seed=seed,
            out_dir=out_dir,
            action_mode="both",
            budget=BudgetCfg(),
            record_video=False,
            track="privileged",
        )
        self.cam_eye_l = self.env.env.cam_hero
        self.cam_eye_r = self.env.env.cam_closeup
        self._set_fixed_stereo_pose()

        # Warm up cuRobo planner
        print("[STAGE] 78 场景与物理加载完成，正在预热双臂 cuRobo IK...", flush=True)
        base_h = float(self.env.env.ik_l.arm.data.root_link_pose_w[0, 2])
        self.env._ee_planner = make_x5_planner(base_h)
        pl, ql, _ = self.env.env.ik_l.tip_pose_w()
        _ = solve_tip(self.env._ee_planner, self.env.env.ik_l, pl, ql)
        print("[STAGE] 92 双臂 IK 就绪，正在渲染首帧 RTX 双目画面...", flush=True)

        # First-person head-tracking + room-scale + thumbstick locomotion state
        self.view_mode = "fpv"          # "fpv" (6-DoF first person)
        self.show_fpv_overlay = True    # Always pin Left/Right wrist camera PiPs in FPV corners
        self.head_calibrated = False
        self.head_xr_p0 = np.zeros(3, dtype=np.float64)
        self.head_R_cal = np.eye(3, dtype=np.float64)
        self.loco_pos_w = np.zeros(3, dtype=np.float64)
        self.loco_yaw_w = 0.0
        self.last_loco_t = time.time()
        self.cur_eye_w = SPAWN_EYE_W.copy()
        self.cur_R_head_w = M_W_XR.copy()
        self.cur_R_w_from_xr = M_W_XR.copy()
        self.last_rendered_xr_quat = [0.0, 0.0, 0.0, 1.0]
        # Isaac Sim Replicator annotator reads back 1 frame behind set_world_poses(),
        # so stamp each output frame with the previous step's (flags, quat) for exact 90Hz ATW!
        self._pipe_prev_flags = 0
        self._pipe_prev_quat = [0.0, 0.0, 0.0, 1.0]
        self._pipe_prev_xw = self._world_to_xr_12()

        self.jpeg_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="preview")
        self.scale = 1.0
        self.show_verifier_hud = True
        self.done_banner: dict[str, Any] | None = None
        self.done_banner_until = 0.0

        self.arm_state: dict[str, dict[str, Any]] = {}
        self._init_arm_state("both")
        self.recorder = VRFlightRecorder(out_dir, self.env, self.arm_state)
        self._last_active = False

        self._fps_ema = 28.0
        self._last_t = time.time()
        self._last_ver_t = 0.0
        self._cached_ver: dict[str, Any] = {}
        self._status_msg = f"{task_id} (seed={seed}) 6-DoF FPV Ready"

        # Warm render 2 frames and read exact camera intrinsics for ATW FOV matching
        for _ in range(2):
            self.env.env.sim.render()
        self.cam_eye_l.update(dt=PHYSICS_DT)
        self.tan_half_x = 1.20
        self.tan_half_y = 1.00
        try:
            K = self.cam_eye_l.data.intrinsic_matrices[0].detach().cpu().numpy()
            fx, fy = float(K[0, 0]), float(K[1, 1])
            if fx > 10.0 and fy > 10.0:
                self.tan_half_x = (EYE_W * 0.5) / fx
                self.tan_half_y = (EYE_H * 0.5) / fy
            print(
                f"[QUEST VR WORKER] Stereo intrinsics fx={fx:.1f} fy={fy:.1f} -> "
                f"HFOV={math.degrees(2*math.atan(self.tan_half_x)):.1f}deg "
                f"VFOV={math.degrees(2*math.atan(self.tan_half_y)):.1f}deg",
                flush=True,
            )
        except Exception as e:
            print(f"[QUEST VR WORKER] Intrinsic fallback ({e}): tan=({self.tan_half_x}, {self.tan_half_y})", flush=True)

        self._render_and_publish(steps=1, force_ver=True)

    def _set_fixed_stereo_pose(self) -> None:
        self.cam_eye_l.set_world_poses_from_view(
            torch.tensor([[-IPD_HALF, float(SPAWN_EYE_W[1]), float(SPAWN_EYE_W[2])]], device="cuda:0"),
            torch.tensor([[-IPD_HALF, float(FIXED_TGT_W[1]), float(FIXED_TGT_W[2])]], device="cuda:0"),
        )
        self.cam_eye_r.set_world_poses_from_view(
            torch.tensor([[+IPD_HALF, float(SPAWN_EYE_W[1]), float(SPAWN_EYE_W[2])]], device="cuda:0"),
            torch.tensor([[+IPD_HALF, float(FIXED_TGT_W[1]), float(FIXED_TGT_W[2])]], device="cuda:0"),
        )
        self.cur_eye_w = SPAWN_EYE_W.copy()
        self.cur_R_w_from_xr = M_W_XR.copy()

    def _ik_for(self, side: str):
        return self.env.env.ik_l if side == "left" else self.env.env.ik_r

    def _init_arm_state(self, side: str = "both") -> None:
        sides = ("left", "right") if side == "both" else (side,)
        for s in sides:
            ik = self._ik_for(s)
            p, q, _ = ik.tip_pose_w()
            j = ik.arm.data.joint_pos[0, ik.arm_ids].clone()
            pn = p.detach().cpu().numpy().astype(np.float64)
            qn = q.detach().cpu().numpy().astype(np.float64)
            self.arm_state[s] = {
                "cmd_xyz": pn.copy(),
                "cmd_R": _quat_wxyz_to_rotmat(qn),
                "cmd_q": j.clone(),
                "cmd_grip": float(np.clip(float(ik.last_cmd_8[6]), 0.0, 0.044)),
                "clutched": False,
                "trigger_engaged": False,
                "xr_p0": None,
                "xr_R0": None,
                "arm_p0": None,
                "arm_R0": None,
                "ik_ok": True,
                "tracking": {},
                "override_ticks": 0,
                "override_q0": None,
                "override_q1": None,
                "override_tick": 0,
            }

    def update_xr_packet(self, pkt: dict[str, Any]) -> None:
        with self.xr_lock:
            self.latest_xr = pkt
            self.latest_xr["_rx_ts"] = time.time()

    def submit_cmd(self, kind: str, body: dict[str, Any], wait: bool = False, timeout: float = 8.0) -> dict[str, Any]:
        if not wait:
            self.cmd_q.put((kind, body, None, None))
            return {"ok": True}
        ev = threading.Event()
        box: dict[str, Any] = {}
        self.cmd_q.put((kind, body, ev, box))
        if not ev.wait(timeout=timeout):
            return {"ok": False, "error": "timeout"}
        return box.get("result", {"ok": True})

    def _start_joint_ramp(self, side: str, q_target: torch.Tensor, duration_s: float = 0.55) -> None:
        ik = self._ik_for(side)
        st = self.arm_state[side]
        st["tracking"] = {}
        st["trigger_engaged"] = False
        st["override_q0"] = ik.arm.data.joint_pos[0, ik.arm_ids].clone()
        st["override_q1"] = q_target.clone()
        st["override_ticks"] = max(6, int(round(duration_s / PHYSICS_DT)))
        st["override_tick"] = 0
        st["clutched"] = False

    def _calibrate_head_from(self, p_xr: np.ndarray, R_xr: np.ndarray) -> None:
        self.head_xr_p0 = p_xr.copy()
        fwd_xr = R_xr @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        horiz = math.hypot(float(fwd_xr[0]), float(fwd_xr[2]))
        yaw0 = math.atan2(float(fwd_xr[0]), float(-fwd_xr[2])) if horiz > 0.10 else 0.0
        self.head_R_cal = _rot_y(yaw0)
        self.loco_pos_w = np.zeros(3, dtype=np.float64)
        self.loco_yaw_w = 0.0
        self.head_calibrated = True

    def _handle_cmd(self, kind: str, body: dict[str, Any]) -> dict[str, Any]:
        if kind == "recenter":
            self.head_calibrated = False
            self.loco_pos_w = np.zeros(3, dtype=np.float64)
            self.loco_yaw_w = 0.0
            self._status_msg = "View recentered to front of table"
            return {"ok": True}

        if kind == "view_mode":
            m = str(body.get("mode", "fpv"))
            if m in ("fpv", "fixed"):
                self.view_mode = m
                if m == "fixed":
                    self._set_fixed_stereo_pose()
                else:
                    self.head_calibrated = False
                self._status_msg = f"View mode: {m}"
                return {"ok": True, "view_mode": self.view_mode}
            return {"ok": False}

        if kind == "toggle_overlay":
            self.show_fpv_overlay = not self.show_fpv_overlay
            self._status_msg = f"FPV HUD overlay: {'ON' if self.show_fpv_overlay else 'OFF'}"
            return {"ok": True, "show_fpv_overlay": self.show_fpv_overlay}

        if kind == "home":
            q_rest = torch.tensor(REST_Q, device="cuda:0", dtype=torch.float32)
            for s in ("left", "right"):
                self._start_joint_ramp(s, q_rest, 0.55)
            self._status_msg = "Both arms returning Home"
            return {"ok": True}

        if kind == "preset":
            preset = str(body.get("preset", "top_down_x"))
            rpy_map = {
                "top_down_x": (0.0, 90.0, -90.0),
                "top_down_y": (0.0, 90.0, 0.0),
                "forward_h": (0.0, 0.0, 90.0),
                "forward_v": (90.0, 0.0, 90.0),
            }
            if preset not in rpy_map:
                return {"ok": False}
            q_t = rpy_deg_to_quat_wxyz(*rpy_map[preset])
            side_req = body.get("arm", "both")
            sides = ("left", "right") if side_req == "both" else (side_req,)
            for s in sides:
                ik = self._ik_for(s)
                p_cur, _, _ = ik.tip_pose_w()
                j1 = solve_tip(self.env._ee_planner, ik, p_cur, q_t)
                if j1 is None:
                    p_hi = p_cur.clone()
                    p_hi[2] = min(self.env.Z_MAX, float(p_hi[2]) + 0.07)
                    j1 = solve_tip(self.env._ee_planner, ik, p_hi, q_t)
                if j1 is not None:
                    self._start_joint_ramp(s, j1, 0.40)
            self._status_msg = f"Pose snap: {preset}"
            return {"ok": True}

        if kind == "scale":
            self.scale = float(np.clip(float(body.get("scale", 1.0)), 0.4, 2.0))
            self._status_msg = f"Motion scale = {self.scale:.1f}x"
            return {"ok": True, "scale": self.scale}

        if kind == "toggle_hud":
            self.show_verifier_hud = not self.show_verifier_hud
            return {"ok": True, "show_verifier_hud": self.show_verifier_hud}

        if kind == "done":
            score = self.env.verifier.finalize(
                called_done=True,
                sim_time_s=self.env.sim_time_s,
                calls_used=self.env.action_calls,
                termination_reason="quest_vr_done",
                grip=self.env._gripper_state(),
            )
            score["seed"] = self.env.seed
            score["sim_time_s"] = round(self.env.sim_time_s, 2)
            self.done_banner = score
            self.done_banner_until = time.time() + 8.0
            self._status_msg = f"VERDICT: {score['outcome']} ({score['recovered']}/{score['K_total']})"
            print(
                f"[QUEST VR DONE] task={self.env.task_id} seed={self.env.seed} "
                f"outcome={score['outcome']} recovered={score['recovered']}/{score['K_total']} "
                f"W={score['W_world_complete']} false_discard={score.get('false_discard', 0)}",
                flush=True,
            )
            return {"ok": True, "score": score}

        return {"ok": False}

    def _update_fpv_camera(self, pkt: dict[str, Any]) -> bool:
        """Update stereo eyes from Quest 3S 6-DoF head pose + thumbstick locomotion."""
        mode_req = pkt.get("mode")
        if mode_req in ("fpv", "fixed") and mode_req != self.view_mode:
            self.view_mode = mode_req
            if mode_req == "fixed":
                self._set_fixed_stereo_pose()
            else:
                self.head_calibrated = False

        if self.view_mode != "fpv":
            self.last_rendered_xr_quat = [0.0, 0.0, 0.0, 1.0]
            return False

        head = pkt.get("head")
        if not isinstance(head, dict):
            return False
        hpos = head.get("pos")
        hquat = head.get("quat")
        if not (isinstance(hpos, list) and len(hpos) == 3 and isinstance(hquat, list) and len(hquat) == 4):
            return False

        p_xr = np.array([float(v) for v in hpos], dtype=np.float64)
        q_xr = [float(v) for v in hquat]
        R_xr = _quat_xyzw_to_rotmat(q_xr)

        if not self.head_calibrated:
            self._calibrate_head_from(p_xr, R_xr)

        now = time.time()
        dt_loco = min(0.10, max(0.0, now - self.last_loco_t))
        self.last_loco_t = now

        # Thumbstick locomotion (left: walk/strafe, right: smooth yaw & vertical elevation)
        stick = pkt.get("stick")
        moved = False
        if isinstance(stick, dict) and dt_loco > 0.0:
            lx = float(stick.get("lx", 0.0))
            ly = float(stick.get("ly", 0.0))
            rx = float(stick.get("rx", 0.0))
            ry = float(stick.get("ry", 0.0))
            dz = self.STICK_DEADZONE
            lx = 0.0 if abs(lx) < dz else lx
            ly = 0.0 if abs(ly) < dz else ly
            rx = 0.0 if abs(rx) < dz else rx
            ry = 0.0 if abs(ry) < dz else ry

            if rx != 0.0:
                moved = True
                # Pivot smoothly around the user's current eye position
                R_old = _rot_z(self.loco_yaw_w) @ M_W_XR @ self.head_R_cal
                eye_now = SPAWN_EYE_W + self.loco_pos_w + R_old @ (p_xr - self.head_xr_p0)
                self.loco_yaw_w -= rx * self.TURN_SPEED_RPS * dt_loco
                R_new = _rot_z(self.loco_yaw_w) @ M_W_XR @ self.head_R_cal
                self.loco_pos_w = eye_now - SPAWN_EYE_W - R_new @ (p_xr - self.head_xr_p0)

            R_w_from_xr = _rot_z(self.loco_yaw_w) @ M_W_XR @ self.head_R_cal
            R_head_w = R_w_from_xr @ R_xr

            if lx != 0.0 or ly != 0.0:
                moved = True
                fwd_w = -R_head_w[:, 2]
                fwd_xy = np.array([fwd_w[0], fwd_w[1], 0.0], dtype=np.float64)
                fn = float(np.linalg.norm(fwd_xy))
                if fn < 0.05:
                    f_fallback = R_w_from_xr @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
                    fwd_xy = np.array([f_fallback[0], f_fallback[1], 0.0], dtype=np.float64)
                    fn = max(float(np.linalg.norm(fwd_xy)), 1e-6)
                fwd_xy /= fn
                right_xy = np.array([fwd_xy[1], -fwd_xy[0], 0.0], dtype=np.float64)
                self.loco_pos_w += ((-ly) * fwd_xy + lx * right_xy) * (self.WALK_SPEED_MPS * dt_loco)

            if ry != 0.0:
                moved = True
                self.loco_pos_w[2] += (-ry) * self.ELEV_SPEED_MPS * dt_loco

        R_w_from_xr = _rot_z(self.loco_yaw_w) @ M_W_XR @ self.head_R_cal
        dp_head_w = R_w_from_xr @ (p_xr - self.head_xr_p0)
        eye_w = SPAWN_EYE_W + self.loco_pos_w + dp_head_w

        # Clamp inside room walls & sync loco_pos_w so pushing against a wall never builds drift
        eye_clamped = np.array([
            float(np.clip(eye_w[0], ROOM_X_MIN, ROOM_X_MAX)),
            float(np.clip(eye_w[1], ROOM_Y_MIN, ROOM_Y_MAX)),
            float(np.clip(eye_w[2], ROOM_Z_MIN, ROOM_Z_MAX)),
        ], dtype=np.float64)
        if not np.allclose(eye_w, eye_clamped):
            self.loco_pos_w = eye_clamped - SPAWN_EYE_W - dp_head_w
            eye_w = eye_clamped

        R_head_w = R_w_from_xr @ R_xr
        q_head_wxyz = _rotmat_to_quat_wxyz(R_head_w)
        right_w = R_head_w[:, 0]
        eye_l_w = eye_w - IPD_HALF * right_w
        eye_r_w = eye_w + IPD_HALF * right_w

        q_t = torch.tensor([q_head_wxyz.tolist()], device="cuda:0", dtype=torch.float32)
        self.cam_eye_l.set_world_poses(
            torch.tensor([eye_l_w.tolist()], device="cuda:0", dtype=torch.float32),
            q_t,
            convention="opengl",
        )
        self.cam_eye_r.set_world_poses(
            torch.tensor([eye_r_w.tolist()], device="cuda:0", dtype=torch.float32),
            q_t,
            convention="opengl",
        )

        self.cur_eye_w = eye_w
        self.cur_R_head_w = R_head_w
        self.cur_R_w_from_xr = R_w_from_xr
        self.last_rendered_xr_quat = q_xr
        return True or moved

    def _release(self, side: str) -> None:
        """Hold the measured arm pose and preserve the last gripper command."""
        st = self.arm_state[side]
        if st["clutched"]:
            ik = self._ik_for(side)
            st["cmd_q"] = ik.arm.data.joint_pos[0, ik.arm_ids].clone()
            p, q, _ = ik.tip_pose_w()
            st["cmd_xyz"] = p.detach().cpu().numpy().astype(np.float64)
            st["cmd_R"] = _quat_wxyz_to_rotmat(q.detach().cpu().numpy())
            st["clutched"] = False
            st["ik_ok"] = True
        st["tracking"] = {}
        st["trigger_engaged"] = False

    def _process_xr_inputs(self, dt: float) -> bool:
        with self.xr_lock:
            pkt = dict(self.latest_xr) if self.latest_xr else {}
        age = time.time() - pkt.get("_rx_ts", 0.0)
        if not pkt or age > self.XR_TIMEOUT_S:
            for side in ("left", "right"):
                self._release(side)
            return False

        # 1. Update 6-DoF first-person head cameras first so hand frames align to current heading
        head_active = self._update_fpv_camera(pkt)
        R_map = self.cur_R_w_from_xr
        R_map_T = R_map.T

        # 2. Dual-arm 6-DoF teleop (aligned to user's current walking/facing frame!)
        any_active = head_active
        for side in ("left", "right"):
            c = pkt.get(side)
            st = self.arm_state[side]
            if not isinstance(c, dict):
                self._release(side)
                continue

            pos = c.get("pos")
            quat = c.get("quat")
            held = (
                bool(c.get("grip"))
                and isinstance(pos, list) and len(pos) == 3
                and isinstance(quat, list) and len(quat) == 4
            )
            st["cmd_grip"], st["trigger_engaged"] = gripper_command(
                held, c.get("trigger"), st["cmd_grip"], st["trigger_engaged"]
            )
            if held:
                any_active = True
                st["override_ticks"] = 0
                xr_p = np.array([float(v) for v in pos], dtype=np.float64)
                xr_R = _quat_xyzw_to_rotmat(quat)

                if not st["clutched"]:
                    ik = self._ik_for(side)
                    p_a, q_a, _ = ik.tip_pose_w()
                    st["arm_p0"] = p_a.detach().cpu().numpy().astype(np.float64)
                    st["arm_R0"] = _quat_wxyz_to_rotmat(q_a.detach().cpu().numpy())
                    st["cmd_xyz"] = st["arm_p0"].copy()
                    st["cmd_R"] = st["arm_R0"].copy()
                    st["cmd_q"] = ik.arm.data.joint_pos[0, ik.arm_ids].clone()
                    st["xr_p0"] = xr_p.copy()
                    st["xr_R0"] = xr_R.copy()
                    st["clutched"] = True
                    self.env.action_calls += 1

                dp_xr = xr_p - st["xr_p0"]
                dp_w = self.scale * (R_map @ dp_xr)
                target_xyz = st["arm_p0"] + dp_w

                clamped_xyz, _ = self.env._clamp_xyz(*target_xyz.tolist())
                target_xyz = np.asarray(clamped_xyz, dtype=np.float64)
                target_R = R_map @ (xr_R @ st["xr_R0"].T) @ R_map_T @ st["arm_R0"]

                ik = self._ik_for(side)
                for result, p, R in pose_candidates(
                    st["cmd_xyz"], st["cmd_R"], target_xyz, target_R, dt
                ):
                    p_t = torch.tensor(p, device="cuda:0", dtype=torch.float32)
                    q_t = torch.tensor(_rotmat_to_quat_wxyz(R), device="cuda:0", dtype=torch.float32)
                    solution = solve_tip(self.env._ee_planner, ik, p_t, q_t)
                    if solution is not None:
                        st.update(cmd_q=solution, cmd_xyz=p, cmd_R=R)
                        break
                else:
                    result = "blocked"
                st["ik_ok"] = result != "blocked"
                st["tracking"] = {
                    "ik": result,
                    "packet_age_ms": round(age * 1000, 1),
                    "xr_xyzw": quat, "xr_xyz": pos,
                    "goal_xyz": target_xyz.tolist(),
                    "goal_wxyz": _rotmat_to_quat_wxyz(target_R).tolist(),
                    "cmd_xyz": st["cmd_xyz"].tolist(),
                    "cmd_wxyz": _rotmat_to_quat_wxyz(st["cmd_R"]).tolist(),
                }
            else:
                self._release(side)
        return any_active

    def _step_physics_chunk(self, n_ticks: int = 2) -> None:
        for _ in range(n_ticks):
            for side in ("left", "right"):
                ik = self._ik_for(side)
                st = self.arm_state[side]
                if st["override_ticks"] > 0:
                    st["override_tick"] += 1
                    alpha = (1.0 - math.cos(math.pi * min(1.0, st["override_tick"] / st["override_ticks"]))) * 0.5
                    q_cmd = torch.lerp(st["override_q0"], st["override_q1"], alpha)
                    ik.hold_joint_target(q_cmd, st["cmd_grip"])
                    if st["override_tick"] >= st["override_ticks"]:
                        st["override_ticks"] = 0
                        st["cmd_q"] = st["override_q1"].clone()
                        p_a, q_a, _ = ik.tip_pose_w()
                        st["cmd_xyz"] = p_a.detach().cpu().numpy().astype(np.float64)
                        st["cmd_R"] = _quat_wxyz_to_rotmat(q_a.detach().cpu().numpy())
                else:
                    q_cur = ik.arm.data.joint_pos[0, ik.arm_ids]
                    # Scale together so large joint errors retain their ratios.
                    dq = st["cmd_q"] - q_cur
                    lead = self.MAX_TARGET_LEAD_RAD if st["clutched"] else self.HOLD_TARGET_LEAD_RAD
                    dq = dq * (lead / dq.abs().amax().clamp_min(lead))
                    q_cmd = torch.clamp(q_cur + dq, ik.low, ik.high)
                    ik.hold_joint_target(q_cmd, st["cmd_grip"])
            self.env._step_physics(1)

    def _world_to_xr_12(self) -> list[float]:
        """Return 12 floats [R_00..R_22, tx, ty, tz] mapping RoboRookie world point P_w -> WebXR refSpace P_xr."""
        R_xw = self.cur_R_w_from_xr.T
        t_xw = self.head_xr_p0 - (R_xw @ (SPAWN_EYE_W + self.loco_pos_w))
        return [float(v) for v in R_xw.reshape(-1).tolist()] + [float(v) for v in t_xw.tolist()]

    def _decorate_wrist_panel(self, img_bgr: np.ndarray, side: str) -> np.ndarray:
        out = cv2.resize(img_bgr, (WRIST_W, WRIST_H), interpolation=cv2.INTER_AREA)
        st = self.arm_state[side]
        quality = st["tracking"].get("ik", "")
        col = (248, 189, 56) if st["clutched"] else (150, 175, 205)
        if quality in ("half", "position"):
            col = (40, 180, 250)
        if not st["ik_ok"]:
            col = (60, 60, 245)
        # Sleek monitor bezel + crisp header tag
        cv2.rectangle(out, (0, 0), (WRIST_W - 1, WRIST_H - 1), (18, 24, 34), 6)
        cv2.rectangle(out, (3, 3), (WRIST_W - 4, WRIST_H - 4), col, 2)
        lbl = f"{side.upper()} WRIST  {quality.upper()}" if quality else f"{side.upper()} WRIST"
        (tw, _), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        box_w = min(WRIST_W - 7, max(118, 18 + tw))
        cv2.rectangle(out, (6, 6), (box_w, 28), (14, 18, 26), -1)
        cv2.putText(out, lbl, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
        return out

    def _draw_verdict_banner(self, eye_bgr: np.ndarray) -> np.ndarray:
        need_banner = bool(self.done_banner and time.time() < self.done_banner_until)
        if not need_banner:
            return eye_bgr
        out = eye_bgr.copy()
        h, w = out.shape[:2]
        oc = str(self.done_banner.get("outcome", ""))
        bg = (22, 95, 34) if oc == "SUCCESS" else (25, 25, 135)
        cx, cy = w // 2, h // 2
        fd = int(self.done_banner.get("false_discard", 0) or 0)
        half_h = 62 if fd > 0 else 52
        cv2.rectangle(out, (cx - 205, cy - half_h), (cx + 205, cy + half_h), bg, -1)
        cv2.rectangle(out, (cx - 205, cy - half_h), (cx + 205, cy + half_h), (240, 245, 255), 2)
        cv2.putText(out, f"VERDICT: {oc}", (cx - 165, cy - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        sub = f"Targets {self.done_banner.get('recovered')}/{self.done_banner.get('K_total')} | W={self.done_banner.get('W_world_complete')} | t={self.done_banner.get('sim_time_s')}s"
        cv2.putText(out, sub, (cx - 180, cy + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 240, 255), 1, cv2.LINE_AA)
        if fd > 0:
            cv2.putText(out, f"False discard: {fd} healthy item(s)", (cx - 145, cy + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (160, 210, 255), 1, cv2.LINE_AA)
        return out

    def _render_and_publish(self, steps: int = 2, force_ver: bool = False) -> None:
        self.env._sync_wrist_cameras()
        self.env.env.sim.render()
        dt_cam = PHYSICS_DT * max(1, steps)
        self.cam_eye_l.update(dt=dt_cam)
        self.cam_eye_r.update(dt=dt_cam)
        self.env.env.cam_left_wrist.update(dt=dt_cam)
        self.env.env.cam_right_wrist.update(dt=dt_cam)
        lw_bgr = cv2.cvtColor(self.env.env.read_rgb(self.env.env.cam_left_wrist), cv2.COLOR_RGB2BGR)
        rw_bgr = cv2.cvtColor(self.env.env.read_rgb(self.env.env.cam_right_wrist), cv2.COLOR_RGB2BGR)

        now = time.time()
        dt = max(1e-3, now - self._last_t)
        self._last_t = now
        self._fps_ema = 0.85 * self._fps_ema + 0.15 * (1.0 / dt)

        if force_ver or (now - self._last_ver_t >= 0.45):
            self._last_ver_t = now
            self.env.verifier.update_passive(self.env._gripper_state(), self.env.sim_time_s, self.env.calls_used)
            snap = self.env.verifier.inspect(grip=self.env._gripper_state(), check_settled=True)
            self._cached_ver = {
                "world_complete": bool(snap.world_complete),
                "K_total": int(snap.k_total),
                "recovered": int(snap.recovered),
                "remaining": int(snap.remaining),
                "spill_ratio": float(snap.spill_ratio),
                "false_discard": int(snap.false_discard),
                "detail": snap.detail,
            }

        l_bgr = cv2.cvtColor(self.env.env.read_rgb(self.cam_eye_l), cv2.COLOR_RGB2BGR)
        r_bgr = cv2.cvtColor(self.env.env.read_rgb(self.cam_eye_r), cv2.COLOR_RGB2BGR)

        # Clean unobstructed stereo eyes (verdict card only when done() was triggered)
        l_out = self._draw_verdict_banner(l_bgr)
        r_out = self._draw_verdict_banner(r_bgr)
        sbs = np.concatenate([l_out, r_out], axis=1)

        # Pack Left/Right wrist panels in a clean 240px bottom atlas strip for 3D standing table monitors in WebXR!
        lw_panel = self._decorate_wrist_panel(lw_bgr, "left")
        rw_panel = self._decorate_wrist_panel(rw_bgr, "right")
        atlas = np.zeros((EYE_H + WRIST_H, EYE_W * 2, 3), dtype=np.uint8)
        atlas[:EYE_H, :] = sbs
        atlas[EYE_H:EYE_H + WRIST_H, 0:WRIST_W] = lw_panel
        atlas[EYE_H:EYE_H + WRIST_H, WRIST_W:WRIST_W * 2] = rw_panel

        # Clean 2D desktop monitor preview: Left Eye on top + L/R wrist monitors side by side below
        mono_preview = np.full((EYE_H + 220, EYE_W, 3), (12, 16, 24), dtype=np.uint8)
        mono_preview[:EYE_H, :] = l_out
        pw, ph = 290, 210
        mono_preview[EYE_H + 5:EYE_H + 5 + ph, 55:55 + pw] = cv2.resize(lw_panel, (pw, ph), interpolation=cv2.INTER_AREA)
        mono_preview[EYE_H + 5:EYE_H + 5 + ph, EYE_W - 55 - pw:EYE_W - 55] = cv2.resize(rw_panel, (pw, ph), interpolation=cv2.INTER_AREA)

        # Encode desktop previews alongside the Quest atlas. Never queue another frame.
        params = [int(cv2.IMWRITE_JPEG_QUALITY), 82]
        sbs_job = self.jpeg_pool.submit(cv2.imencode, ".jpg", sbs, params)
        mono_job = self.jpeg_pool.submit(cv2.imencode, ".jpg", mono_preview, params)
        _, atlas_buf = cv2.imencode(".jpg", atlas, params)
        _, sbs_buf = sbs_job.result()
        _, mono_buf = mono_job.result()

        cur_flags = (1 if (self.view_mode == "fpv" and self.head_calibrated) else 0) | (2 if self.show_fpv_overlay else 0)
        cur_quat = list(self.last_rendered_xr_quat)
        cur_xw = self._world_to_xr_12()
        stamp_flags = self._pipe_prev_flags
        qx, qy, qz, qw = self._pipe_prev_quat
        xw = self._pipe_prev_xw
        self._pipe_prev_flags = cur_flags
        self._pipe_prev_quat = cur_quat
        self._pipe_prev_xw = cur_xw

        eye_v_max = float(EYE_H) / float(EYE_H + WRIST_H)
        hdr = struct.pack(
            "<4sI4f2f12ff",
            FRAME_MAGIC,
            stamp_flags,
            float(qx), float(qy), float(qz), float(qw),
            float(self.tan_half_x), float(self.tan_half_y),
            *xw,
            eye_v_max,
        )
        sbs_pkt = hdr + atlas_buf.tobytes()

        hud = {
            "task_id": self.env.task_id,
            "seed": self.env.seed,
            "instruction": self.env.instruction,
            "sim_time_s": round(self.env.sim_time_s, 2),
            "fps": round(self._fps_ema, 1),
            "view_mode": self.view_mode,
            "show_fpv_overlay": self.show_fpv_overlay,
            "eye_pos_w": [round(float(v), 3) for v in self.cur_eye_w.tolist()],
            "fov_deg": [
                round(math.degrees(2.0 * math.atan(self.tan_half_x)), 1),
                round(math.degrees(2.0 * math.atan(self.tan_half_y)), 1),
            ],
            "scale": self.scale,
            "status_msg": self._status_msg,
            "clutched": {s: self.arm_state[s]["clutched"] for s in ("left", "right")},
            "ik_ok": {s: self.arm_state[s]["ik_ok"] for s in ("left", "right")},
            "tracking": {s: self.arm_state[s]["tracking"] for s in ("left", "right")},
            "proprio": self.env._proprio(),
            "verifier": self._cached_ver,
            "done_banner": self.done_banner if (self.done_banner and time.time() < self.done_banner_until) else None,
        }
        mono_bytes = mono_buf.tobytes()
        self.hub.publish(sbs_pkt, sbs_buf.tobytes(), mono_bytes, hud)
        self.recorder.maybe_capture(mono_bytes, active=self._last_active, force=force_ver)

    def run_forever(self) -> None:
        previous = time.monotonic()
        remainder = 0.0
        while True:
            t0 = time.time()
            while True:
                try:
                    kind, body, ev, box = self.cmd_q.get_nowait()
                except queue.Empty:
                    break
                try:
                    res = self._handle_cmd(kind, body)
                except Exception as e:
                    print(f"[QUEST VR CMD ERROR] kind={kind}: {e}", flush=True)
                    res = {"ok": False, "error": str(e)}
                if ev is not None and box is not None:
                    box["result"] = res
                    ev.set()

            now = time.monotonic()
            n_ticks, remainder = tick_budget(now - previous, remainder, PHYSICS_DT)
            previous = now
            active = self._process_xr_inputs(n_ticks * PHYSICS_DT) or any(
                st["override_ticks"] > 0 for st in self.arm_state.values()
            )
            self._last_active = active
            self._step_physics_chunk(n_ticks=n_ticks)
            self._render_and_publish(steps=n_ticks)

            # Run as fast as GPU allows when VR head/hands are active (cap ~45 FPS); idle ~18 FPS
            target_dt = 0.022 if active else 0.055
            dt = time.time() - t0
            if dt < target_dt:
                time.sleep(target_dt - dt)


def _sig(*_):
    os._exit(0)


def main():
    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    run_dir = Path(args_cli.out_dir) / f"{args_cli.task}_seed{args_cli.seed}"
    print(f"[QUEST VR WORKER] Booting {args_cli.task} (seed={args_cli.seed}) 6-DoF FPV stereo engine...", flush=True)
    t0 = time.time()
    hub = StereoFrameHub()
    engine = QuestStereoTeleopEngine(args_cli.task, args_cli.seed, run_dir, hub)
    print(f"[QUEST VR WORKER] Ready in {time.time() - t0:.1f}s (fps={hub.latest_hud().get('fps')})", flush=True)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *a):
            pass

        def _send_bytes(self, code: int, body: bytes, ct: str):
            self.send_response(code)
            self.send_header("Content-Type", ct)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def _send_json(self, code: int, obj: dict[str, Any]):
            self._send_bytes(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

        def _serve_mjpeg(self, stereo: bool):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            last_seq = -1
            try:
                while True:
                    seq, jpg = hub.wait_sbs(last_seq, 1.5) if stereo else hub.wait_mono(last_seq, 1.5)
                    if not jpg or seq == last_seq:
                        continue
                    last_seq = seq
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        + jpg + b"\r\n"
                    )
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def _serve_bin_stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            last_seq = -1
            try:
                while True:
                    seq, pkt = hub.wait_sbs_pkt(last_seq, 1.5)
                    if not pkt or seq == last_seq:
                        continue
                    last_seq = seq
                    self.wfile.write(struct.pack("<I", len(pkt)) + pkt)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/health":
                h = hub.latest_hud()
                self._send_json(200, {"ok": True, "pid": os.getpid(), "task_id": engine.env.task_id, "seed": engine.env.seed, "fps": h.get("fps", 0.0)})
                return
            if path == "/api/hud":
                self._send_json(200, hub.latest_hud())
                return
            if path == "/api/recording":
                self._send_json(200, engine.recorder.status())
                return
            if path == "/frame/sbs.jpg":
                self._send_bytes(200, hub.sbs_jpg, "image/jpeg")
                return
            if path == "/frame/mono.jpg":
                self._send_bytes(200, hub.mono_jpg, "image/jpeg")
                return
            if path == "/stream/mono.mjpg":
                self._serve_mjpeg(stereo=False)
                return
            if path == "/stream/sbs.mjpg":
                self._serve_mjpeg(stereo=True)
                return
            if path == "/stream/sbs.bin":
                self._serve_bin_stream()
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self):
            path = self.path.split("?")[0]
            try:
                body = self._read_json()
            except Exception as e:
                self._send_json(400, {"error": str(e)})
                return
            if path == "/api/xr":
                engine.update_xr_packet(body)
                self._send_json(200, {"ok": True})
                return
            if path == "/api/cmd":
                kind = str(body.get("kind", ""))
                wait = kind == "done"
                res = engine.submit_cmd(kind, body, wait=wait)
                self._send_json(200, res)
                return
            self._send_json(404, {"error": "not_found"})

    ThreadingHTTPServer.allow_reuse_address = True
    srv = ThreadingHTTPServer((args_cli.host, args_cli.port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"[QUEST VR WORKER READY] http://{args_cli.host}:{args_cli.port} | {args_cli.task} seed={args_cli.seed}", flush=True)
    engine.run_forever()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        os._exit(1)
