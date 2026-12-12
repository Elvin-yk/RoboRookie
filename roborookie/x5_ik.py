"""Standalone NVIDIA cuRobo v2 6-DoF IK solver for RoboRookie's dual ARX X5 arms.

Uses the self-contained ARX X5 robot assets bundled in ``<assets>/robots/x5/``
(``X5A.urdf`` with clamped physical joint limits and portable ``curobo.yml``)
and calls NVIDIA cuRobo v2's ``InverseKinematics`` directly—zero external
RoboDojo checkout, zero unused trajectory/batch planners, zero ``transforms3d``.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Sequence

import yaml

from roborookie.assets_check import resolve_assets_dir

# Physical ARX X5 revolute joint limits (rad), baked into bundled robots/x5/X5A.urdf.
X5_JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "joint1": (-2.6, 2.6),
    "joint2": (0.0, 3.14),
    "joint3": (0.0, 3.14),
    "joint4": (-2.1, 2.1),
    "joint5": (-1.65, 1.65),
    "joint6": (-3.14, 3.14),
}

X5_ACTIVE_JOINTS: tuple[str, ...] = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")

_CSPACE_ALLOWED_KEYS = frozenset({
    "joint_names",
    "default_joint_position",
    "cspace_distance_weight",
    "null_space_weight",
    "null_space_maximum_distance",
    "max_acceleration",
    "max_jerk",
    "velocity_scale",
    "acceleration_scale",
    "jerk_scale",
    "position_limit_clip",
})

_KINEMATICS_ALLOWED_KEYS = frozenset({
    "format_version",
    "base_link",
    "tool_frames",
    "collision_link_names",
    "collision_spheres",
    "collision_sphere_buffer",
    "extra_collision_spheres",
    "self_collision_ignore",
    "self_collision_buffer",
    "asset_root_path",
    "mesh_link_names",
    "lock_joints",
    "extra_links",
    "cspace",
    "urdf_path",
    "use_global_cumul",
    "grasp_contact_link_names",
})


def resolve_x5_asset_dir(assets_dir: str | Path | None = None) -> Path:
    """Locate the bundled ``robots/x5`` directory and verify required files exist."""
    root = resolve_assets_dir(assets_dir)
    x5_dir = root / "robots" / "x5"
    required = ("ARX.usd", "X5A.urdf", "curobo.yml")
    missing = [name for name in required if not (x5_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Bundled ARX X5 robot assets incomplete at {x5_dir} (missing: {', '.join(missing)}). "
            f"Run 'bash scripts/init_assets.sh --dir \"{root}\"' "
            f"or 'python3 -m roborookie.assets_check --dir \"{root}\" --repair'."
        )
    return x5_dir


def _normalize_quat_wxyz(q: Sequence[float]) -> tuple[float, float, float, float]:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    return (w / n, x / n, y / n, z / n)


def _quat_wxyz_to_rotmat(q: tuple[float, float, float, float]) -> tuple[tuple[float, float, float], ...]:
    w, x, y, z = q
    return (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)),
        (2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)),
        (2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)),
    )


def _quat_mul_wxyz(
    q1: tuple[float, float, float, float],
    q2: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def world_pose_to_base_frame(
    base_pose_w: Sequence[float],
    target_pose_w: Sequence[float],
    frame_bias: Sequence[float] = (0.0, 0.0, 0.0),
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Express a world-frame pose ``[x, y, z, qw, qx, qy, qz]`` in the robot base frame."""
    dx = float(target_pose_w[0]) - float(base_pose_w[0])
    dy = float(target_pose_w[1]) - float(base_pose_w[1])
    dz = float(target_pose_w[2]) - float(base_pose_w[2])

    bq = _normalize_quat_wxyz(base_pose_w[3:7])
    tq = _normalize_quat_wxyz(target_pose_w[3:7])
    r = _quat_wxyz_to_rotmat(bq)

    # p_rel = R_base^T @ (p_target - p_base) + frame_bias
    px = r[0][0] * dx + r[1][0] * dy + r[2][0] * dz + float(frame_bias[0])
    py = r[0][1] * dx + r[1][1] * dy + r[2][1] * dz + float(frame_bias[1])
    pz = r[0][2] * dx + r[1][2] * dy + r[2][2] * dz + float(frame_bias[2])

    bq_conj = (bq[0], -bq[1], -bq[2], -bq[3])
    q_rel = _normalize_quat_wxyz(_quat_mul_wxyz(bq_conj, tq))
    if q_rel[0] < 0.0:
        q_rel = (-q_rel[0], -q_rel[1], -q_rel[2], -q_rel[3])
    return (px, py, pz), q_rel


def build_x5_robot_and_scene_cfg(
    x5_dir: Path,
    table_height: float,
    active_joints: Sequence[str] = X5_ACTIVE_JOINTS,
) -> tuple[dict[str, Any], dict[str, Any], tuple[float, float, float]]:
    """Build cuRobo v2 ``robot_cfg``, tabletop ``scene_model``, and ``frame_bias`` from ``robots/x5``."""
    yml_path = x5_dir / "curobo.yml"
    yml_data = yaml.safe_load(yml_path.read_text(encoding="utf-8"))
    kin = copy.deepcopy(yml_data.get("robot_cfg", {}).get("kinematics", {}))

    tool_frames = kin.get("tool_frames")
    if not tool_frames:
        ee_link = kin.get("ee_link")
        if not ee_link:
            raise ValueError(f"robot_cfg.kinematics in {yml_path} requires 'tool_frames' or 'ee_link'.")
        tool_frames = [ee_link]
    kin["tool_frames"] = list(tool_frames)
    kin["format_version"] = 2.0

    # Resolve portable paths inside curobo.yml against the local robots/x5 directory.
    raw_asset_root = str(kin.get("asset_root_path", ".") or ".")
    asset_root = Path(raw_asset_root)
    if not asset_root.is_absolute():
        asset_root = (x5_dir / asset_root).resolve()
    kin["asset_root_path"] = str(asset_root)

    raw_urdf = str(kin.get("urdf_path", "X5A.urdf") or "X5A.urdf")
    urdf_path = Path(raw_urdf)
    if not urdf_path.is_absolute():
        urdf_path = (asset_root / urdf_path).resolve()
    kin["urdf_path"] = str(urdf_path)

    cspace = copy.deepcopy(kin.get("cspace", {}))
    if "default_joint_position" not in cspace and "retract_config" in cspace:
        cspace["default_joint_position"] = cspace["retract_config"]
    cspace = {k: v for k, v in cspace.items() if k in _CSPACE_ALLOWED_KEYS}
    if "joint_names" not in cspace:
        cspace["joint_names"] = list(active_joints)
    if "default_joint_position" not in cspace:
        cspace["default_joint_position"] = [0.0 for _ in cspace["joint_names"]]
    kin["cspace"] = cspace

    kin = {k: v for k, v in kin.items() if k in _KINEMATICS_ALLOWED_KEYS}
    robot_cfg_v2: dict[str, Any] = {
        "robot_cfg": {"kinematics": kin},
        "load_dynamics": bool(yml_data.get("load_dynamics", False)),
    }

    # 5 cm tabletop slab whose top surface sits at table_height in base frame.
    scene_model: dict[str, Any] = {
        "cuboid": {
            "table": {
                "dims": [3.0, 3.0, 0.05],
                "pose": [0.0, 0.0, float(table_height) - 0.025, 1.0, 0.0, 0.0, 0.0],
            }
        }
    }
    raw_bias = yml_data.get("planner", {}).get("frame_bias", [0.0, 0.0, 0.0])
    frame_bias = (float(raw_bias[0]), float(raw_bias[1]), float(raw_bias[2]))
    return robot_cfg_v2, scene_model, frame_bias


class X5IKPlanner:
    """Dedicated cuRobo v2 InverseKinematics planner for ARX X5 (shared by left & right arms)."""

    def __init__(
        self,
        *,
        table_height: float,
        assets_dir: str | Path | None = None,
        active_joints: Sequence[str] = X5_ACTIVE_JOINTS,
        num_seeds: int = 32,
        use_cuda_graph: bool = True,
    ):
        try:
            import curobo.runtime as curobo_runtime
            from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
            from curobo.types import DeviceCfg, GoalToolPose, JointState, Pose
        except ImportError as exc:
            raise ImportError(
                "RoboRookie's ARX X5 6-DoF IK requires NVIDIA cuRobo v2 (https://github.com/NVlabs/curobo). "
                "Install it into your Isaac Sim Python environment:\n"
                "  git clone https://github.com/NVlabs/curobo.git /tmp/curobo\n"
                "  /path/to/isaac_sim/bin/python -m pip install --no-build-isolation '/tmp/curobo[cu12]'"
            ) from exc

        import numpy as np
        import torch

        self._np = np
        self._torch = torch
        self._GoalToolPose = GoalToolPose
        self._JointState = JointState
        self._Pose = Pose

        curobo_runtime.cuda_graph_reset = True

        self.x5_dir = resolve_x5_asset_dir(assets_dir)
        self.active_joints_name = list(active_joints)
        self.robot_cfg, self.scene_model, self.frame_bias = build_x5_robot_and_scene_cfg(
            self.x5_dir,
            table_height=table_height,
            active_joints=self.active_joints_name,
        )

        kin = self.robot_cfg["robot_cfg"]["kinematics"]
        self.tool_frames = list(kin["tool_frames"])
        self.ee_link = self.tool_frames[0]

        cspace_cfg = kin.get("cspace", {})
        self.cspace_joint_names = list(cspace_cfg.get("joint_names", self.active_joints_name))
        retract = cspace_cfg.get("default_joint_position")
        if retract is None:
            self.cspace_retract_config = np.zeros(len(self.cspace_joint_names), dtype=np.float32)
        else:
            self.cspace_retract_config = np.asarray(retract, dtype=np.float32).reshape(-1)
        if self.cspace_retract_config.shape[0] != len(self.cspace_joint_names):
            raise ValueError(
                f"curobo cspace mismatch: {self.cspace_retract_config.shape[0]} values "
                f"for {len(self.cspace_joint_names)} joints"
            )
        self._active_to_cspace_idx = [self.cspace_joint_names.index(n) for n in self.active_joints_name]

        self.device_cfg = DeviceCfg()
        ik_cfg = InverseKinematicsCfg.create(
            robot=self.robot_cfg,
            scene_model=self.scene_model,
            device_cfg=self.device_cfg,
            num_seeds=num_seeds,
            seed_solver_num_seeds=num_seeds,
            position_tolerance=0.001,
            orientation_tolerance=0.02,
            self_collision_check=True,
            use_cuda_graph=use_cuda_graph,
            max_batch_size=1,
            multi_env=False,
            max_goalset=1,
        )
        self.ik_solver = InverseKinematics(ik_cfg)

        # Align cspace_joint_names with the IK solver's active kinematics DOF order
        # (cuRobo v2 excludes non-contributing gripper joints like joint7/joint8 from the IK chain).
        solver_joint_names = list(
            getattr(self.ik_solver, "joint_names", None)
            or getattr(getattr(self.ik_solver, "kinematics", None), "joint_names", None)
            or self.cspace_joint_names
        )
        if solver_joint_names != self.cspace_joint_names:
            new_retract = np.zeros(len(solver_joint_names), dtype=np.float32)
            for idx, name in enumerate(solver_joint_names):
                if name in self.cspace_joint_names:
                    new_retract[idx] = self.cspace_retract_config[self.cspace_joint_names.index(name)]
            self.cspace_joint_names = solver_joint_names
            self.cspace_retract_config = new_retract
            self._active_to_cspace_idx = [solver_joint_names.index(n) for n in self.active_joints_name]

        solver_tool_frames = list(getattr(self.ik_solver, "tool_frames", None) or [])
        if solver_tool_frames:
            self.tool_frames = solver_tool_frames
            self.ee_link = self.tool_frames[0]

    def _build_joint_state(self, curr_joint_pos: Sequence[float]):
        np = self._np
        arr = np.asarray(curr_joint_pos, dtype=np.float32).reshape(-1)
        cspace_pos = self.cspace_retract_config.copy()
        if arr.shape[0] == len(self.cspace_joint_names):
            cspace_pos[:] = arr
        elif arr.shape[0] == len(self.active_joints_name):
            cspace_pos[self._active_to_cspace_idx] = arr
        else:
            raise ValueError(
                f"Expected {len(self.active_joints_name)} active or {len(self.cspace_joint_names)} cspace joints, "
                f"got {arr.shape[0]}"
            )
        q_tensor = self._torch.as_tensor(cspace_pos, dtype=self._torch.float32, device=self.device_cfg.device).reshape(1, -1)
        return self._JointState.from_position(q_tensor, joint_names=self.cspace_joint_names)

    def solve_ik_to_joint(
        self,
        curr_joint_pos: Sequence[float],
        target_ee_pose: Sequence[float],
        real_robot_pose: Sequence[float],
    ) -> dict[str, Any]:
        """Solve 6-DoF IK for world-frame ``link6`` pose ``[x, y, z, qw, qx, qy, qz]``."""
        np = self._np
        p_base, q_base = world_pose_to_base_frame(real_robot_pose, target_ee_pose, self.frame_bias)
        device = self.device_cfg.device
        pos = self._torch.as_tensor(p_base, dtype=self._torch.float32, device=device).reshape(1, 3)
        quat = self._torch.as_tensor(q_base, dtype=self._torch.float32, device=device).reshape(1, 4)
        goal_tool_poses = self._GoalToolPose.from_poses(
            {self.ee_link: self._Pose(position=pos, quaternion=quat)},
            ordered_tool_frames=self.tool_frames,
            num_goalset=1,
        )
        current_state = self._build_joint_state(curr_joint_pos)

        ik_result = self.ik_solver.solve_pose(
            goal_tool_poses=goal_tool_poses,
            current_state=current_state,
            return_seeds=1,
        )
        success = ik_result.success
        if success is None:
            ok = False
        elif isinstance(success, self._torch.Tensor):
            ok = bool(success.any().item())
        else:
            ok = bool(np.asarray(success).any())
        if not ok:
            return {"status": "Fail", "joint_names": self.active_joints_name}

        sol = np.asarray(ik_result.js_solution.position.detach().cpu())
        while sol.ndim > 1:
            sol = sol[0]
        dof = sol.shape[0]
        js_names = list(getattr(ik_result.js_solution, "joint_names", None) or [])
        if len(js_names) == dof:
            indices = [js_names.index(n) for n in self.active_joints_name]
            sol = sol[indices]
        elif dof == len(self.cspace_joint_names):
            sol = sol[self._active_to_cspace_idx]
        elif dof != len(self.active_joints_name):
            raise ValueError(
                f"Unexpected cuRobo IK DOF {dof} (active={len(self.active_joints_name)}, "
                f"cspace={len(self.cspace_joint_names)})"
            )
        return {
            "status": "Success",
            "joint_names": self.active_joints_name,
            "joint_value": sol,
        }


def make_x5_planner(base_height: float, *, assets_dir: str | Path | None = None) -> X5IKPlanner:
    """Create the standalone cuRobo v2 IK planner with tabletop collision clearance."""
    from roborookie.core import TABLE_Z

    # Place the planner's table surface 25 mm below the X5 base at TABLE_Z (0.765 m).
    return X5IKPlanner(
        table_height=float(TABLE_Z) - 0.025 - float(base_height),
        assets_dir=assets_dir,
    )


def solve_tip(planner: X5IKPlanner, ik, tip_xyz, quat):
    """Return the 6-DoF joint target for a world-frame fingertip pose, or None when unreachable."""
    import torch
    from isaaclab.utils.math import matrix_from_quat
    from roborookie.core import TIP_OFFSET_LOCAL

    wrist_xyz = tip_xyz - matrix_from_quat(quat[None])[0] @ TIP_OFFSET_LOCAL
    root_pose = ik.arm.data.root_link_pose_w[0].tolist()
    result = planner.solve_ik_to_joint(
        ik.state_8()[:6],
        torch.cat((wrist_xyz, quat)).tolist(),
        real_robot_pose=root_pose,
    )
    if result["status"] != "Success":
        return None
    q = torch.as_tensor(result["joint_value"], device=tip_xyz.device, dtype=tip_xyz.dtype)
    if (q < ik.low - 1e-3).any() or (q > ik.high + 1e-3).any():
        return None
    return torch.clamp(q, ik.low, ik.high)
