"""Minimal Agent-First Environment Wrapper for RoboRookie (all 5 tasks, 3 tracks).

Canonical 3-Track Design:
  - `standard`:   3-camera pure RGB (`head`, `left_wrist`, `right_wrist`), unknown K, zero depth/GT.
  - `depth_3d`:   enables rendered depth on all 3 robot cameras and exposes `pixel_to_3d(cam, points)`.
  - `privileged`: discloses K and exposes exact live physical 3D poses via `get_privileged_state()`.
  - Active Perception: reset() and physical actions NEVER push images or state automatically;
    the Agent must explicitly invoke observe() whenever it wants to see cameras or read proprioception.
  - Minimal Atomic Action Space (NO hand-engineered pick/place/drag/home macros):
      * Mode A (`ee_pose`):   move_arm(left={x,y,z,roll,pitch,yaw,gripper}, right={...}, duration_s?)
      * Mode B (`joint_pos`): set_joints(left_joints=[j1..j6, grip], right_joints=[j1..j6, grip], duration_s?)
      * Plus done(report?) for autonomous black-box stopping (calling done() immediately ends the episode for verification).
  - Unbounded by Default: NO built-in time/call limit and ZERO budget/remaining counters ever exposed to the Agent.
    Optional external safety guardrails may be set via BudgetCfg by a harness without ever informing the Agent.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image

from isaacsim.core.prims import RigidPrim

from roborookie.core import (
    PHYSICS_DT,
    TABLE_Z,
    quat_axis_angle_error,
)
from roborookie.depth_3d import DepthFrame, query_pixel_to_3d
from roborookie.domestic_env import sync_wrist_cameras
from roborookie.protocol import AUTO_COMPLETE_TASKS, BudgetCfg, format_task_instruction, normalize_track
from roborookie.x5_ik import make_x5_planner, solve_tip
from roborookie.scenes import SCENE_BUILDERS
from roborookie.verifier import BlackBoxVerifier, GripperState

VALID_CAMERAS = ("head", "left_wrist", "right_wrist")


def rpy_deg_to_quat_wxyz(roll_deg: float, pitch_deg: float, yaw_deg: float) -> torch.Tensor:
    """Convert extrinsic XYZ Euler angles (R = Rz(yaw) @ Ry(pitch) @ Rx(roll)) in degrees to unit (w,x,y,z) quat."""
    r = math.radians(float(roll_deg))
    p = math.radians(float(pitch_deg))
    y = math.radians(float(yaw_deg))
    cr, sr = math.cos(0.5 * r), math.sin(0.5 * r)
    cp, sp = math.cos(0.5 * p), math.sin(0.5 * p)
    cy, sy = math.cos(0.5 * y), math.sin(0.5 * y)
    w = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    q = torch.tensor([w, qx, qy, qz], device="cuda:0", dtype=torch.float32)
    return q / torch.linalg.norm(q)


def quat_wxyz_to_rpy_deg(q: torch.Tensor) -> list[float]:
    """Exact inverse of rpy_deg_to_quat_wxyz -> [roll_deg, pitch_deg, yaw_deg]."""
    qn = (q / torch.linalg.norm(q)).detach().cpu().numpy().astype(np.float64)
    w, x, y, z = float(qn[0]), float(qn[1]), float(qn[2]), float(qn[3])
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    sp = max(-1.0, min(1.0, -r20))
    pitch = math.asin(sp)
    if abs(abs(sp) - 1.0) < 1e-6:
        roll = 0.0
        yaw = math.atan2(-r01, r11)
    else:
        roll = math.atan2(r21, r22)
        yaw = math.atan2(r10, r00)
    return [round(math.degrees(roll), 1), round(math.degrees(pitch), 1), round(math.degrees(yaw), 1)]


def _rotmat_to_rpy_deg(R: np.ndarray) -> list[float]:
    """Exact inverse of extrinsic XYZ R = Rz(yaw) @ Ry(pitch) @ Rx(roll) -> [roll_deg, pitch_deg, yaw_deg]."""
    sp = max(-1.0, min(1.0, -float(R[2, 0])))
    pitch = math.asin(sp)
    if abs(abs(sp) - 1.0) < 1e-6:
        roll = 0.0
        yaw = math.atan2(-float(R[0, 1]), float(R[1, 1]))
    else:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return [round(math.degrees(roll), 1), round(math.degrees(pitch), 1), round(math.degrees(yaw), 1)]


def _quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    qn = np.asarray(q, dtype=np.float64)
    qn = qn / max(float(np.linalg.norm(qn)), 1e-12)
    w, x, y, z = qn
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


class RoboRookieAgentEnv:
    """Minimal Agent-First Isaac Sim 5.1 environment for RoboRookie (all 3 tracks)."""

    # Command envelope. Actual reach depends on the base and requested orientation.
    X_MIN, X_MAX = -0.62, 0.62
    Y_MIN, Y_MAX = -0.36, 0.34
    Z_MIN, Z_MAX = TABLE_Z + 0.029, TABLE_Z + 0.420
    REACH_TOL_CM = 1.0
    ROT_TOL_DEG = 5.0

    def __init__(
        self,
        task_id: str,
        seed: int = 0,
        out_dir: str | Path = "./agent_runs",
        action_mode: str = "ee_pose",
        budget: BudgetCfg | None = None,
        record_video: bool = True,
        track: str = "standard",
    ):
        if action_mode not in ("ee_pose", "joint_pos", "both"):
            raise ValueError(f"Invalid action_mode={action_mode!r}; expected 'ee_pose', 'joint_pos', or 'both'")
        self.task_id = task_id
        self.seed = seed
        self.action_mode = action_mode
        self.track = normalize_track(track)
        self._priv_scoop_rp: RigidPrim | None = None
        self._cached_depth_frames: dict[str, DepthFrame] = {}
        self.budget = budget or BudgetCfg()
        limit = self.budget.max_sim_time_s
        self._sim_step_limit = None if (limit is None or limit <= 0) else math.floor(limit / PHYSICS_DT + 1e-9)
        self._ee_planner = None
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.record_video = record_video

        builder = SCENE_BUILDERS[task_id]
        enable_depth = self.track == "depth_3d"
        if task_id == "cabinet_gold":
            self.env, self.scene_info = builder(seed=seed, demo_open_drawer=None, enable_depth=enable_depth)
        else:
            self.env, self.scene_info = builder(seed=seed, demo_reveal=False, enable_depth=enable_depth)

        self.verifier = BlackBoxVerifier(task_id, self.env.stage, self.scene_info)
        self.scene_info["pre_episode_settle_s"] = self._settle_until_at_rest()

        self.sim_steps = 0
        self.calls_used = 0
        self.observe_calls = 0
        self.action_calls = 0
        self.consecutive_non_physical = 0
        self.done_called = False
        self.done_report = ""
        self.termination_reason = "running"
        self.last_action_label = "Init"

        self._w_tl = None
        self._frame_cnt = 0

        if self.record_video:
            self._w_tl = imageio.get_writer(
                str(self.out_dir / "preview_timelapse.mp4"),
                fps=20,
                codec="libx264",
                quality=6,
                macro_block_size=16,
            )

        self._refresh_cameras()
        self.verifier.update_passive(self._gripper_state(), 0.0, 0)
        self._append_video_hold_frame()

    def _settle_until_at_rest(self, chunk: int = 30, tol_mm: float = 0.5, max_s: float = 20.0) -> float:
        """Idle-step (arms holding, outside the episode clock) until no loose body moves more than tol_mm over a
        chunk twice in a row, so every episode starts from a pile at rest instead of one still caving in."""
        views = [g.rp for g in self.verifier._groups.values() if g.rp is not None]
        if not views:
            return 0.0

        def _pos() -> np.ndarray:
            return np.concatenate([v.get_world_poses()[0].detach().cpu().numpy() for v in views], axis=0)

        env, steps, calm = self.env, 0, 0
        prev = _pos()
        while steps < max_s / PHYSICS_DT and calm < 2:
            for _ in range(chunk):
                env.ik_l.hold_current()
                env.ik_r.hold_current()
                env.left_arm.write_data_to_sim()
                env.right_arm.write_data_to_sim()
                for a in env.extra_articulations:
                    a.write_data_to_sim()
                env.sim.step(render=False)
                env.left_arm.update(PHYSICS_DT)
                env.right_arm.update(PHYSICS_DT)
                for a in env.extra_articulations:
                    a.update(PHYSICS_DT)
                for hk in env.step_hooks:
                    hk()
            steps += chunk
            cur = _pos()
            moved_mm = float(np.linalg.norm(cur - prev, axis=1).max()) * 1000.0
            calm = calm + 1 if moved_mm < tol_mm else 0
            prev = cur
        return round(steps * PHYSICS_DT, 2)

    @property
    def sim_time_s(self) -> float:
        return self.sim_steps * PHYSICS_DT

    @property
    def instruction(self) -> str:
        return format_task_instruction(
            self.task_id,
            track=self.track,
            k_total=self.verifier.k_total,
        )

    @property
    def is_terminated(self) -> bool:
        return self.termination_reason != "running"

    def _sync_wrist_cameras(self):
        sync_wrist_cameras(self.env)

    def _refresh_cameras(self, render_steps: int = 3):
        self._sync_wrist_cameras()
        for _ in range(render_steps):
            self.env.sim.render()
        for cam in (self.env.cam_head, self.env.cam_left_wrist, self.env.cam_right_wrist):
            cam.update(dt=PHYSICS_DT)

    def _compose_hud_frame(self, head: np.ndarray, lw: np.ndarray, rw: np.ndarray) -> np.ndarray:
        W, H = 960, 540
        canvas = np.full((H, W, 3), 18, dtype=np.uint8)
        canvas[8:448, 8:628] = cv2.resize(head, (620, 440), interpolation=cv2.INTER_AREA)
        canvas[8:222, 638:950] = cv2.resize(lw, (312, 214), interpolation=cv2.INTER_AREA)
        canvas[234:448, 638:950] = cv2.resize(rw, (312, 214), interpolation=cv2.INTER_AREA)
        for x0, y0, x1, txt in [
            (12, 12, 190, "cam_head (640x480)"),
            (642, 12, 815, "cam_left_wrist"),
            (642, 238, 825, "cam_right_wrist"),
        ]:
            cv2.rectangle(canvas, (x0, y0), (x1, y0 + 22), (16, 20, 28), -1)
            cv2.putText(canvas, txt, (x0 + 6, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 242, 250), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (8, 456), (952, 532), (28, 33, 44), -1)
        cv2.rectangle(canvas, (8, 456), (952, 532), (65, 80, 102), 1)
        cv2.putText(
            canvas,
            f"RoboRookie {self.task_id} (seed={self.seed}) | Turn {self.calls_used:02d} | {self.last_action_label[:50]}",
            (18, 483), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 248, 252), 1, cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"SimTime {self.sim_time_s:5.1f}s | Obs={self.observe_calls} Act={self.action_calls} | Status: {self.termination_reason}",
            (18, 514), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (130, 225, 175), 1, cv2.LINE_AA,
        )
        return canvas

    def _append_video_hold_frame(self, n_frames: int = 4):
        if self._w_tl is None:
            return
        head = self.env.read_rgb(self.env.cam_head)
        lw = self.env.read_rgb(self.env.cam_left_wrist)
        rw = self.env.read_rgb(self.env.cam_right_wrist)
        frame = self._compose_hud_frame(head, lw, rw)
        for _ in range(n_frames):
            self._w_tl.append_data(frame)

    def _available_steps(self, requested: int) -> int:
        if self._sim_step_limit is None:
            return requested
        return max(0, min(requested, self._sim_step_limit - self.sim_steps))

    def _step_physics(self, n_steps: int = 1):
        for _ in range(self._available_steps(n_steps)):
            self.env.left_arm.write_data_to_sim()
            self.env.right_arm.write_data_to_sim()
            for a in self.env.extra_articulations:
                a.write_data_to_sim()
            do_rec = self.record_video and (self.sim_steps % 8 == 0)
            self.env.sim.step(render=False)
            self.env.left_arm.update(PHYSICS_DT)
            self.env.right_arm.update(PHYSICS_DT)
            for a in self.env.extra_articulations:
                a.update(PHYSICS_DT)
            for hk in self.env.step_hooks:
                hk()
            if do_rec:
                self._sync_wrist_cameras()
                self.env.sim.render()
            self.sim_steps += 1
            if self.task_id in ("cat_litter", "luban_lock", "interlocked_claws") and (self.sim_steps % 4 == 0):
                self.verifier.record_step(self._gripper_state())
            if do_rec and self._w_tl is not None:
                for cam in (self.env.cam_head, self.env.cam_left_wrist, self.env.cam_right_wrist):
                    cam.update(dt=PHYSICS_DT * 8)
                self._w_tl.append_data(
                    self._compose_hud_frame(
                        self.env.read_rgb(self.env.cam_head),
                        self.env.read_rgb(self.env.cam_left_wrist),
                        self.env.read_rgb(self.env.cam_right_wrist),
                    )
                )
                self._frame_cnt += 1

    def _parse_grip(self, ik, grip: Any) -> float:
        if grip is None:
            return float(ik.last_cmd_8[6].item())
        if isinstance(grip, bool) or not isinstance(grip, (int, float)):
            raise ValueError("gripper must be a finite number in [0.0, 0.044]")
        val = float(grip)
        if not math.isfinite(val):
            raise ValueError("gripper must be a finite number in [0.0, 0.044]")
        return float(np.clip(val, 0.0, 0.044))

    def _clamp_xyz(self, x: float, y: float, z: float) -> tuple[tuple[float, float, float], bool]:
        cx = float(np.clip(x, self.X_MIN, self.X_MAX))
        cy = float(np.clip(y, self.Y_MIN, self.Y_MAX))
        cz = float(np.clip(z, self.Z_MIN, self.Z_MAX))
        clamped = (abs(cx - x) > 1e-4) or (abs(cy - y) > 1e-4) or (abs(cz - z) > 1e-4)
        return (cx, cy, cz), clamped

    def _proprio(self) -> dict[str, Any]:
        """Pure robot proprioception ONLY — zero GT, zero K, zero budget/remaining limits."""
        pl, ql, _ = self.env.ik_l.tip_pose_w()
        pr, qr, _ = self.env.ik_r.tip_pose_w()
        jl = self.env.ik_l.state_7()
        jr = self.env.ik_r.state_7()
        gl_cm = float(self.env.left_arm.data.joint_pos[0, self.env.ik_l.grip_ids].mean().item()) * 200.0
        gr_cm = float(self.env.right_arm.data.joint_pos[0, self.env.ik_r.grip_ids].mean().item()) * 200.0
        return {
            "left_tip_xyz": [round(float(v), 4) for v in pl],
            "left_tip_rpy_deg": quat_wxyz_to_rpy_deg(ql),
            "left_joints_rad": [round(float(v), 4) for v in jl[:6]],
            "left_gripper_width_cm": round(gl_cm, 2),
            "right_tip_xyz": [round(float(v), 4) for v in pr],
            "right_tip_rpy_deg": quat_wxyz_to_rpy_deg(qr),
            "right_joints_rad": [round(float(v), 4) for v in jr[:6]],
            "right_gripper_width_cm": round(gr_cm, 2),
            "sim_time_s": round(self.sim_time_s, 2),
        }

    def _gripper_state(self) -> GripperState:
        pl, _, _ = self.env.ik_l.tip_pose_w()
        pr, _, _ = self.env.ik_r.tip_pose_w()
        gl = float(self.env.left_arm.data.joint_pos[0, self.env.ik_l.grip_ids].mean().item()) * 2.0
        gr = float(self.env.right_arm.data.joint_pos[0, self.env.ik_r.grip_ids].mean().item()) * 2.0
        return GripperState(
            left_tip_xyz=(float(pl[0]), float(pl[1]), float(pl[2])),
            left_width_m=gl,
            right_tip_xyz=(float(pr[0]), float(pr[1]), float(pr[2])),
            right_width_m=gr,
        )

    def _post_tool_update(self, is_physical: bool, action_label: str):
        self.last_action_label = action_label
        if is_physical:
            self.action_calls += 1

        self.verifier.update_passive(
            self._gripper_state(),
            self.sim_time_s,
            self.calls_used,
        )

        # Fixed-condition tasks (e.g. luban_lock, interlocked_claws) immediately succeed once the exact world condition holds.
        if not self.is_terminated and getattr(self, "task_id", None) in AUTO_COMPLETE_TASKS:
            snap_auto = self.verifier.inspect(grip=self._gripper_state(), check_settled=True)
            if snap_auto.world_complete:
                self.calls_used += 1
                self.termination_reason = "world_condition_met"

        # Optional hidden harness sim-time safety cap (None by default)
        if not self.is_terminated and self._available_steps(1) == 0:
            self.calls_used += 1
            self.termination_reason = "budget_sim_time_exhausted"

    def end_api_turn(self, had_physical_action: bool):
        """Advance per-turn counters and check optional hidden harness safety caps (all None by default)."""
        if self.done_called or self.is_terminated:
            return
        self.calls_used += 1
        if had_physical_action:
            self.consecutive_non_physical = 0
        else:
            self.consecutive_non_physical += 1

        if self._available_steps(1) == 0:
            self.termination_reason = "budget_sim_time_exhausted"
        elif self.budget.max_calls is not None and self.budget.max_calls > 0 and self.calls_used >= self.budget.max_calls:
            self.termination_reason = "budget_calls_exhausted"
        elif (
            self.budget.max_consecutive_non_physical is not None
            and self.budget.max_consecutive_non_physical > 0
            and self.consecutive_non_physical >= self.budget.max_consecutive_non_physical
        ):
            self.termination_reason = "budget_consecutive_no_physical_action"

    # -----------------------------------------------------------------------
    # Mode A (Cartesian 6-DoF) & Mode B (14-DoF Joint Space) Atomic Controllers
    # -----------------------------------------------------------------------
    def _drive_joints(self, targets, steps):
        for k in range(1, self._available_steps(steps) + 1):
            alpha = (1.0 - math.cos(math.pi * k / steps)) / 2
            for side, ik in (("left", self.env.ik_l), ("right", self.env.ik_r)):
                if side in targets:
                    q0, g0, q1, g1 = targets[side]
                    ik.hold_joint_target(torch.lerp(q0, q1, alpha), g0 + alpha * (g1 - g0))
                else:
                    ik.hold_current()
            self._step_physics()

    def _exec_move_arm(self, args: dict[str, Any]) -> dict[str, Any]:
        left_spec = args.get("left")
        right_spec = args.get("right")
        if not isinstance(left_spec, dict) and not isinstance(right_spec, dict):
            return {"status": "error", "message": "Provide at least one of 'left' or 'right' target pose dicts."}

        targets, poses, rejected = {}, {}, []
        duration = 0.32
        for side, spec, ik in (("left", left_spec, self.env.ik_l), ("right", right_spec, self.env.ik_r)):
            if spec is None:
                continue
            if not isinstance(spec, dict):
                return {"status": "error", "message": f"{side} must be a pose object."}
            p0, q0, _ = ik.tip_pose_w()
            j0 = ik.arm.data.joint_pos[0, ik.arm_ids].clone()
            g0 = float(ik.last_cmd_8[6])
            try:
                g1 = self._parse_grip(ik, spec.get("gripper"))
                coords = [float(spec.get(axis, v)) for axis, v in zip("xyz", p0)]
                p1 = p0.new_tensor(coords)
                q1 = q0
                if any(key in spec for key in ("roll", "pitch", "yaw")):
                    current_rpy = quat_wxyz_to_rpy_deg(q0)
                    q1 = rpy_deg_to_quat_wxyz(*(spec.get(a, v) for a, v in zip(("roll", "pitch", "yaw"), current_rpy)))
            except (TypeError, ValueError, OverflowError):
                return {"status": "error", "message": f"{side} pose coordinates and gripper must be finite numbers."}
            distance = float(torch.linalg.norm(p1 - p0))
            angle = float(torch.linalg.norm(quat_axis_angle_error(q1, q0)))
            j1 = j0
            if not torch.isfinite(p1).all() or not torch.isfinite(q1).all() or not math.isfinite(g1):
                return {"status": "error", "message": f"{side} target must contain finite values."}
            if distance > 1e-5 or angle > 1e-4:
                if self._clamp_xyz(*coords)[1]:
                    rejected.append(side)
                    continue
                if self._ee_planner is None:
                    self._ee_planner = make_x5_planner(float(ik.arm.data.root_link_pose_w[0, 2]))
                j1 = solve_tip(self._ee_planner, ik, p1, q1)
                if j1 is None:
                    rejected.append(side)
                    continue
            duration = max(duration, 0.25 + 2.2 * distance + 0.30 * angle + 5 * abs(g1 - g0))
            targets[side] = (j0, g0, j1, g1)
            poses[side] = (ik, p1, q1)

        if rejected:
            self._post_tool_update(True, "move_arm: unreachable")
            return {"status": "target_not_reached", "unreachable": rejected, "moved": [],
                    "message": "No joint command issued. Change the target position or orientation."}

        duration = float(np.clip(args.get("duration_s", min(duration, 2.2)), 0.15, 3.0))
        self._drive_joints(targets, max(1, round(duration / PHYSICS_DT)))
        for _ in range(self._available_steps(18)):
            self.env.ik_l.hold_current()
            self.env.ik_r.hold_current()
            self._step_physics()

        position_errors, angle_errors = {}, {}
        for side, (ik, p1, q1) in poses.items():
            position, rotation, _ = ik.tip_pose_w()
            position_errors[side] = float(torch.linalg.norm(p1 - position)) * 100
            angle_errors[side] = math.degrees(float(torch.linalg.norm(quat_axis_angle_error(q1, rotation))))
        reached = max(position_errors.values()) <= self.REACH_TOL_CM and max(angle_errors.values()) <= self.ROT_TOL_DEG
        self._post_tool_update(True, f"move_arm({','.join(targets)})")
        return {"status": "ok" if reached else "target_not_reached", "moved": list(targets),
                "ik_error_cm": {s: round(v, 2) for s, v in position_errors.items()},
                "orientation_error_deg": {s: round(v, 2) for s, v in angle_errors.items()}}

    def _exec_set_joints(self, args: dict[str, Any]) -> dict[str, Any]:
        lj = args.get("left_joints")
        rj = args.get("right_joints")
        if lj is None and rj is None:
            return {"status": "error", "message": "Provide at least one of 'left_joints' or 'right_joints' (7 floats: 6 arm rad + gripper m)."}

        targets = {}
        for side, j_in, ik in (("left", lj, self.env.ik_l), ("right", rj, self.env.ik_r)):
            if j_in is None:
                continue
            if not isinstance(j_in, (list, tuple)) or len(j_in) != 7:
                return {"status": "error", "message": f"'{side}_joints' must be a list of 7 floats [j1..j6_rad, gripper_m]."}
            q0 = ik.arm.data.joint_pos[0, ik.arm_ids].clone()
            g0 = float(ik.last_cmd_8[6].item())
            try:
                values = [float(v) for v in j_in]
            except (ValueError, TypeError, OverflowError):
                return {"status": "error", "message": f"{side} joint targets must be finite numbers."}
            if not all(math.isfinite(v) for v in values):
                return {"status": "error", "message": f"{side} joint targets must be finite numbers."}
            q1 = torch.clamp(q0.new_tensor(values[:6]), ik.low, ik.high)
            g1 = float(np.clip(values[6], 0.0, 0.044))
            targets[side] = (q0, g0, q1, g1)

        req_dur = args.get("duration_s")
        dur = float(np.clip(float(req_dur), PHYSICS_DT, 3.0)) if req_dur is not None else 0.40
        n = max(1, int(round(dur / PHYSICS_DT)))
        self._drive_joints(targets, n)

        self._post_tool_update(True, f"set_joints({','.join(targets.keys())}, {dur:.2f}s)")
        return {"status": "ok", "moved": list(targets.keys())}

    def _get_privileged_state(self) -> dict[str, Any]:
        """Physical ground-truth state for the `privileged` track.

        Returns ONLY objective physical poses, dimensions, container geometry, K_total, and
        proprioception—never task-specific grasp heuristics or occlusion counts.
        """
        def _read_group(key: str, local_center_off: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> list[dict[str, Any]]:
            grp = self.verifier._groups.get(key)
            if grp is None or grp.rp is None:
                return []
            pos_t, quat_t = grp.rp.get_world_poses()
            pos = pos_t.detach().cpu().numpy().astype(np.float64)
            quat = quat_t.detach().cpu().numpy().astype(np.float64)
            off = np.asarray(local_center_off, dtype=np.float64)
            items = []
            for path, p, q in zip(grp.rp.prim_paths, pos, quat):
                R = _quat_wxyz_to_rotmat(q)
                ctr = p + R @ off
                items.append({
                    "name": path.split("/")[-1],
                    "xyz": [round(float(v), 4) for v in p],
                    "center_xyz": [round(float(v), 4) for v in ctr],
                    "rpy_deg": quat_wxyz_to_rpy_deg(torch.as_tensor(q, dtype=torch.float32)),
                    "local_z_axis": [round(float(v), 3) for v in R[:, 2]],
                })
            return items

        out: dict[str, Any] = {
            "status": "ok",
            "task_id": self.task_id,
            "K_total": int(self.verifier.k_total),
            "table_z": round(TABLE_Z, 4),
            "proprioception": self._proprio(),
        }

        if self.task_id == "cabinet_gold":
            cab_y0 = float(self.scene_info.get("drawer_closed_y", 0.07 - 0.004))
            cab_sz = float(self.scene_info.get("cabinet_scale_z", 0.80))
            drawers = _read_group("drawers")
            for d in drawers:
                _, y, _ = d["xyz"]
                d["pull_m"] = round(max(0.0, cab_y0 - y), 4)
            targets = _read_group("gold", (0.0, 0.0, 0.010))
            for t in targets:
                t["size_xyz"] = [0.078, 0.035, 0.020]
            out["targets"] = targets
            out["drawers"] = drawers
            out["cabinet"] = {
                "center_xy": list(self.scene_info.get("cabinet_center_xy", (-0.02, 0.07))),
                "scale_z": cab_sz,
                "drawer_closed_y": round(cab_y0, 4),
                "drawer_max_pull_m": float(self.scene_info.get("drawer_max_pull_m", 0.205)),
            }
            out["delivery_zone"] = {"name": "DeliveryTray", "center_xyz": [0.39, -0.06, round(TABLE_Z + 0.018, 4)], "radius_m": 0.100}

        elif self.task_id == "cat_litter":
            lbx, lby = self.scene_info.get("litter_box_center_xy", (-0.10, -0.02))
            scoop_grp = self.verifier._groups.get("scoop")
            scoop_rp = scoop_grp.rp if scoop_grp is not None else self._priv_scoop_rp
            if scoop_rp is None and self.env.stage.GetPrimAtPath("/World/Task/LitterScoop").IsValid():
                self._priv_scoop_rp = RigidPrim("/World/Task/LitterScoop")
                self._priv_scoop_rp.initialize()
                scoop_rp = self._priv_scoop_rp
            scoop_info = None
            if scoop_rp is not None:
                sp_t, sq_t = scoop_rp.get_world_poses()
                sp = sp_t[0].detach().cpu().numpy().astype(np.float64)
                sq = sq_t[0].detach().cpu().numpy().astype(np.float64)
                scoop_info = {
                    "xyz": [round(float(v), 4) for v in sp],
                    "rpy_deg": quat_wxyz_to_rpy_deg(torch.as_tensor(sq, dtype=torch.float32)),
                }
            clumps = _read_group("clumps", (0.0, 0.0, 0.015))
            for cl in clumps:
                cl["size_xyz"] = [0.060, 0.052, 0.029]
            out["targets"] = clumps
            out["scoop"] = scoop_info
            out["litter_box"] = {
                "center_xy": [round(float(lbx), 4), round(float(lby), 4)],
                "inner_x": [round(float(lbx - 0.185), 4), round(float(lbx + 0.185), 4)],
                "inner_y": [round(float(lby - 0.135), 4), round(float(lby + 0.135), 4)],
                "floor_z": round(TABLE_Z + 0.017, 4),
                "rim_z": round(TABLE_Z + 0.185, 4),
            }
            wbx, wby = self.scene_info.get("waste_bin_center_xy", (0.500, -0.020))
            out["delivery_zone"] = {
                "name": "WasteBin",
                "center_xyz": [round(float(wbx), 4), round(float(wby), 4), round(TABLE_Z + 0.174, 4)],
                "yaw_deg": -10.0,
                "inner_half_xy": [0.080, 0.065],
            }

        elif self.task_id == "foam_parcel":
            sbx, sby = self.scene_info.get("shipping_box_center_xy", (-0.07, -0.04))
            rim_z = float(self.scene_info.get("shipping_box_rim_z", TABLE_Z + 0.157))
            cans = _read_group("cans", (0.0, 0.0, 0.052))
            for can in cans:
                can["size_xyz"] = [0.068, 0.068, 0.104]
            out["targets"] = cans
            out["shipping_box"] = {
                "center_xy": [round(float(sbx), 4), round(float(sby), 4)],
                "inner_x": [round(float(sbx - 0.203), 4), round(float(sbx + 0.203), 4)],
                "inner_y": [round(float(sby - 0.153), 4), round(float(sby + 0.153), 4)],
                "floor_z": round(TABLE_Z + 0.006, 4),
                "rim_z": round(rim_z, 4),
            }
            out["delivery_zone"] = {"name": "DeliveryMat", "center_xyz": [0.37, -0.04, round(TABLE_Z + 0.007, 4)], "radius_m": 0.125}

        elif self.task_id == "valet_tokens":
            vtx, vty = self.scene_info.get("valet_tray_center_xy", (-0.07, -0.03))
            tokens = _read_group("tokens", (0.0, 0.0, 0.0048))
            clutter = _read_group("clutter", (0.0, 0.0, 0.015))
            for tok in tokens:
                tok["size_xyz"] = [0.044, 0.044, 0.0095]
            out["targets"] = tokens
            out["clutter"] = clutter
            out["valet_tray"] = {
                "center_xy": [round(float(vtx), 4), round(float(vty), 4)],
                "inner_x": [round(float(vtx - 0.205), 4), round(float(vtx + 0.205), 4)],
                "inner_y": [round(float(vty - 0.145), 4), round(float(vty + 0.145), 4)],
                "floor_z": round(TABLE_Z + 0.013, 4),
                "rim_z": round(TABLE_Z + 0.062, 4),
            }
            out["delivery_zone"] = {"name": "TokenBowl", "center_xyz": [0.34, -0.05, round(TABLE_Z + 0.057, 4)], "inner_radius_m": 0.070}

        elif self.task_id == "fruit_basket":
            fbx, fby = self.scene_info.get("basket_center_xy", (0.0, -0.03))
            floor_z = float(self.scene_info.get("basket_floor_z", TABLE_Z + 0.0165))
            rim_z = float(self.scene_info.get("basket_rim_z", TABLE_Z + 0.110))
            rotten = _read_group("rotten")
            good = _read_group("good")
            for rt in rotten:
                rt["size_xyz"] = [0.060, 0.060, 0.058]
            out["targets"] = rotten
            out["good_apples"] = good
            out["source_basket"] = {
                "center_xy": [round(float(fbx), 4), round(float(fby), 4)],
                "floor_z": round(floor_z, 4),
                "rim_z": round(rim_z, 4),
            }
            out["transfer_crate"] = {"center_xyz": [-0.31, -0.04, round(TABLE_Z + 0.112, 4)], "yaw_deg": 8.0}
            out["delivery_zone"] = {"name": "WasteFruitBasket", "center_xyz": [0.31, -0.04, round(TABLE_Z + 0.123, 4)], "yaw_deg": -10.0, "inner_half_xy": [0.090, 0.090]}

        elif self.task_id == "luban_lock":
            bars = _read_group("bars")
            bar_meta = {f"LubanBar_{int(b['id'])}": b for b in self.scene_info.get("bars", [])}
            for b in bars:
                bm = bar_meta.get(b["name"], {})
                b["id"] = bm.get("id")
                b["wood"] = bm.get("name")
                b["local_axis"] = bm.get("axis")
                b["bar_length_m"] = self.scene_info.get("bar_length_m", 0.240)
                b["bar_width_m"] = self.scene_info.get("bar_width_m", 0.0466)
            out["targets"] = bars
            out["lock"] = {
                "mat_center_xy": self.scene_info.get("mat_center_xy"),
                "lock_center_xyz": self.scene_info.get("lock_center_xyz"),
                "lock_yaw_deg": self.scene_info.get("lock_yaw_deg", 0.0),
            }

        elif self.task_id == "interlocked_claws":
            claw_meta = {c["name"]: c for c in self.scene_info.get("claws", [])}
            claws = _read_group("claws")
            grp_c = self.verifier._groups.get("claws")
            quat_by_name: dict[str, np.ndarray] = {}
            if grp_c is not None and grp_c.rp is not None:
                _, q_t = grp_c.rp.get_world_poses()
                q_np = q_t.detach().cpu().numpy().astype(np.float64)
                for pth, q in zip(grp_c.rp.prim_paths, q_np):
                    quat_by_name[pth.split("/")[-1]] = q
            for cl in claws:
                cm = claw_meta.get(cl["name"], {})
                g_off = np.asarray(cm.get("grip_local_pos", [0.0, 0.0, 0.0]), dtype=np.float64)
                pos_c = np.asarray(cl["center_xyz"], dtype=np.float64)
                if cl["name"] in quat_by_name:
                    quat_c = quat_by_name[cl["name"]]
                    R = _quat_wxyz_to_rotmat(quat_c)
                else:
                    r_d, p_d, y_d = (math.radians(float(a)) for a in cl["rpy_deg"])
                    cr, sr = math.cos(r_d), math.sin(r_d)
                    cp, sp = math.cos(p_d), math.sin(p_d)
                    cy, sy = math.cos(y_d), math.sin(y_d)
                    R = np.array([
                        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                        [-sp,     cp * sr,                cp * cr],
                    ], dtype=np.float64)
                g_w = pos_c + R @ g_off
                g_q_loc = np.asarray(cm.get("grip_local_quat_wxyz", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64)
                R_grip_w = R @ _quat_wxyz_to_rotmat(g_q_loc)
                cl["color"] = cm.get("color_name")
                cl["grasp_block_center_xyz"] = [round(float(v), 4) for v in g_w]
                cl["grasp_block_rpy_deg"] = _rotmat_to_rpy_deg(R_grip_w)
                cl["grasp_block_size_xyz"] = cm.get("grip_size", [0.030, 0.028, 0.024])
            out["targets"] = claws
            out["puzzle"] = {
                "pair_center_xy": self.scene_info.get("pair_center_xy"),
                "pair_yaw_deg": self.scene_info.get("pair_yaw_deg"),
                "scale": self.scene_info.get("scale"),
                "surface_inset_mm": self.scene_info.get("surface_inset_mm"),
            }
            lz = self.scene_info.get("left_zone") or {"name": "LeftDropZone", "center_xy": [-0.34, -0.10], "inner_half_xy": [0.095, 0.100]}
            rz = self.scene_info.get("right_zone") or {"name": "RightDropZone", "center_xy": [+0.34, -0.10], "inner_half_xy": [0.095, 0.100]}
            out["delivery_zones"] = {
                "left": {
                    "name": lz.get("name", "LeftDropZone"),
                    "center_xyz": [lz["center_xy"][0], lz["center_xy"][1], round(TABLE_Z, 4)],
                    "inner_half_xy": lz["inner_half_xy"],
                },
                "right": {
                    "name": rz.get("name", "RightDropZone"),
                    "center_xyz": [rz["center_xy"][0], rz["center_xy"][1], round(TABLE_Z, 4)],
                    "inner_half_xy": rz["inner_half_xy"],
                },
            }

        return out

    # -----------------------------------------------------------------------
    # Strictly Minimal Tool Dispatch: observe() | move_arm() / set_joints() | done()
    # -----------------------------------------------------------------------
    def execute_tool(self, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Execute one tool call. Returns (result_dict, images_dict).
        images_dict is ONLY populated on observe(); NEVER on move_arm / set_joints / done!
        """
        if self.is_terminated:
            return {"status": "terminated", "reason": self.termination_reason}, {}

        if not isinstance(args, dict):
            return {"status": "error", "message": "Tool arguments must be an object."}, {}
        if name in ("move_arm", "set_joints") and "duration_s" in args:
            duration = args["duration_s"]
            if not isinstance(duration, (int, float)) or not math.isfinite(duration):
                return {"status": "error", "message": "duration_s must be a finite number."}, {}

        if name == "observe":
            req_cams = args.get("cameras")
            if isinstance(req_cams, list) and req_cams:
                cams = [c for c in req_cams if c in VALID_CAMERAS]
                if not cams:
                    cams = list(VALID_CAMERAS)
            else:
                cams = list(VALID_CAMERAS)
            self._refresh_cameras(render_steps=2)
            cam_map = {
                "head": self.env.cam_head,
                "left_wrist": self.env.cam_left_wrist,
                "right_wrist": self.env.cam_right_wrist,
            }
            imgs = {c: self.env.read_rgb(cam_map[c]) for c in cams}
            if self.track == "depth_3d":
                for c in cams:
                    self._cached_depth_frames[c] = self.env.read_depth_frame(cam_map[c])
            self.observe_calls += 1
            obs_dir = self.out_dir / "obs_frames"
            obs_dir.mkdir(parents=True, exist_ok=True)
            for cam_name, arr in imgs.items():
                Image.fromarray(arr).save(
                    str(obs_dir / f"obs_{self.observe_calls:03d}_{cam_name}.jpg"),
                    format="JPEG",
                    quality=88,
                )
            self._post_tool_update(False, f"observe({','.join(cams)})")
            return {
                "status": "ok",
                "cameras": cams,
                "proprioception": self._proprio(),
            }, imgs

        if name == "move_arm":
            if self.action_mode not in ("ee_pose", "both"):
                return {"status": "error", "message": f"move_arm disabled in action_mode='{self.action_mode}'; use set_joints."}, {}
            return self._exec_move_arm(args), {}

        if name == "set_joints":
            if self.action_mode not in ("joint_pos", "both"):
                return {"status": "error", "message": f"set_joints disabled in action_mode='{self.action_mode}'; use move_arm."}, {}
            return self._exec_set_joints(args), {}

        if name == "pixel_to_3d":
            if self.track != "depth_3d":
                return {"status": "error", "message": "pixel_to_3d is disabled (requires track='depth_3d')."}, {}
            cam = str(args.get("cam") or "").strip()
            if cam not in VALID_CAMERAS:
                return {"status": "error", "message": f"Invalid cam '{cam}'. Expected one of {list(VALID_CAMERAS)}."}, {}
            frame = self._cached_depth_frames.get(cam)
            if frame is None:
                return {
                    "status": "error",
                    "message": f"No cached depth frame for camera '{cam}'. Call observe() including '{cam}' first.",
                }, {}
            res = query_pixel_to_3d(frame, cam_name=cam, points=args.get("points"))
            self._post_tool_update(False, f"pixel_to_3d({cam})")
            return res, {}

        if name == "get_privileged_state":
            if self.track != "privileged":
                return {"status": "error", "message": "get_privileged_state is disabled (requires track='privileged')."}, {}
            self._post_tool_update(False, "get_privileged_state()")
            return self._get_privileged_state(), {}

        if name == "done":
            # Minimal stopping semantics: invoking done() immediately terminates the episode
            # and submits the current physical world state to the offline BlackBoxVerifier.
            report_val = args.get("report", "")
            self.done_called = True
            self.done_report = "" if report_val is None else str(report_val)
            self.termination_reason = "agent_called_done"
            self.calls_used += 1
            self.last_action_label = "done()"
            # Strictly black-box: NEVER reveal pass/fail to Agent!
            return {"status": "episode_ended", "message": "Episode terminated by agent done() call."}, {}

        self._post_tool_update(False, f"unknown_tool({name})")
        return {"status": "error", "message": f"Unknown tool: {name}"}, {}

    def finalize_and_save(self, agent_meta: dict[str, Any] | None = None) -> dict[str, Any]:
        """Score the state at termination and flush the recorded evidence."""
        self._refresh_cameras(render_steps=3)
        self._append_video_hold_frame()

        if self._w_tl is not None:
            self._w_tl.close()
            self._w_tl = None

        score = self.verifier.finalize(
            called_done=self.done_called,
            sim_time_s=self.sim_time_s,
            calls_used=self.calls_used,
            termination_reason=self.termination_reason,
            grip=self._gripper_state(),
        )
        score["seed"] = self.seed
        score["action_mode"] = self.action_mode
        score["track"] = self.track
        score["sim_time_s"] = round(self.sim_time_s, 2)
        score["limits"] = {"sim_seconds": self.budget.max_sim_time_s, "api_turns": self.budget.max_calls,
                           "consecutive_non_physical": self.budget.max_consecutive_non_physical}
        score["calls_used"] = self.calls_used
        score["observe_calls"] = self.observe_calls
        score["action_calls"] = self.action_calls
        score["done_report"] = self.done_report
        if agent_meta:
            score["agent"] = agent_meta

        return score
