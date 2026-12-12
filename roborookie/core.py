"""Shared RoboRookie Isaac Sim 5.1 Dual-Arm ARX X5 Primitives and Utilities.

Embodiment:
  - Dual ARX X5 arms at (-0.30, -0.45, 0.765) and (+0.30, -0.45, 0.765)
  - 3x 640x480 RGB cameras: cam_head, cam_left_wrist (D435), cam_right_wrist (D435)
  - 14-DoF joint state & action [L_j1..6, L_grip, R_j1..6, R_grip]
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import torch
from PIL import ImageFont
from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.utils.math import matrix_from_quat, quat_conjugate, quat_mul

from roborookie.assets_check import resolve_assets_dir

TABLE_Z = 0.765
PHYSICS_DT = 1.0 / 60.0
RECORD_EVERY = 4       # 15 Hz control/recording frequency
TIP_OFFSET_LOCAL = torch.tensor([0.132, 0.0, 0.0], device="cuda:0")

# World-frame orientations for ARX X5 link6 (local +X = finger pointing dir, local +Y = finger opening axis)
Q_FRONT = torch.tensor([0.7071068, 0.0, 0.0, 0.7071068], device="cuda:0")    # +X->+Y_w, fingers open along X_w
Q_TOP_X = torch.tensor([0.5, -0.5, 0.5, 0.5], device="cuda:0")               # +X->-Z_w, fingers open along X_w, cam->+Y_w
Q_TOP_X_REV = torch.tensor([0.5, 0.5, 0.5, -0.5], device="cuda:0")           # +X->-Z_w, fingers open along X_w, cam->-Y_w (clears back walls!)
Q_TOP_Y = torch.tensor([0.7071068, 0.0, 0.7071068, 0.0], device="cuda:0")    # +X->-Z_w, fingers open along Y_w
REST_Q = [0.0, 0.62, 0.96, -0.72, 0.0, 0.0]


def resolve_x5_usd_path(assets_dir: str | Path | None = None) -> Path:
    """Locate the bundled ARX X5 robot OpenUSD model inside the RoboRookie assets directory."""
    root = resolve_assets_dir(assets_dir)
    usd_path = root / "robots" / "x5" / "ARX.usd"
    if not usd_path.is_file():
        raise FileNotFoundError(
            f"Bundled ARX X5 robot model not found at {usd_path}. "
            f"Run 'bash scripts/init_assets.sh --dir \"{root}\"' "
            f"or 'python3 -m roborookie.assets_check --dir \"{root}\" --repair'."
        )
    return usd_path


def get_font(size: int):
    for fp in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def yaw_quat(yaw_rad: float) -> tuple[float, float, float, float]:
    """Return (w, x, y, z) quaternion for rotation about +Z."""
    return (math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad))


def flush_z(usd_path: str, extra: float = 0.002) -> float:
    """Compute exact Z spawn height so an OpenUSD asset rests flush on TABLE_Z with zero drop bounce."""
    st = Usd.Stage.Open(usd_path)
    if st is None:
        return TABLE_Z + extra
    mpu = float(UsdGeom.GetStageMetersPerUnit(st) or 1.0)
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    root = st.GetDefaultPrim() or st.GetPseudoRoot()
    zmin = float(bc.ComputeWorldBound(root).ComputeAlignedRange().GetMin()[2] * mpu)
    return TABLE_Z - zmin + extra


def make_x5_cfg(prim_path: str, pos: tuple[float, float, float]) -> ArticulationCfg:
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(resolve_x5_usd_path()),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=48,
                solver_velocity_iteration_count=8,
                fix_root_link=True,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                "joint1": REST_Q[0],
                "joint2": REST_Q[1],
                "joint3": REST_Q[2],
                "joint4": REST_Q[3],
                "joint5": REST_Q[4],
                "joint6": REST_Q[5],
                "joint7": 0.044,
                "joint8": 0.044,
            },
            pos=pos,
            rot=(0.7071068, 0.0, 0.0, 0.7071068),
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=["joint[1-6]"],
                effort_limit_sim=35.0,
                velocity_limit_sim=4.0,
                stiffness=1200.0,
                damping=85.0,
                armature=0.01,
            ),
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=["joint7", "joint8"],
                effort_limit_sim=45.0,
                velocity_limit_sim=0.25,
                stiffness=2400.0,
                damping=90.0,
            ),
        },
    )


def spawn_rigid_usd(
    stage,
    prim_path: str,
    usd_path: str,
    pos: tuple[float, float, float],
    rot: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> RigidObject:
    """Spawn a rigid OpenUSD object cleanly, flattening multi-RB sub-parts and setting high grip damping."""
    sim_utils.spawn_from_usd(
        prim_path,
        sim_utils.UsdFileCfg(
            usd_path=usd_path,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=False),
        ),
        translation=pos,
        orientation=rot,
    )
    root_prim = stage.GetPrimAtPath(prim_path)
    rb_prims = [p for p in Usd.PrimRange(root_prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if len(rb_prims) > 1:
        bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        def _vol(pr):
            sz = bc.ComputeWorldBound(pr).ComputeAlignedRange().GetSize()
            return float(sz[0] * sz[1] * sz[2])
        rb_prims.sort(key=_vol, reverse=True)
        for extra in rb_prims[1:]:
            extra.SetActive(False)
        target_rb = rb_prims[0]
    elif len(rb_prims) == 1:
        target_rb = rb_prims[0]
    else:
        UsdPhysics.RigidBodyAPI.Apply(root_prim)
        target_rb = root_prim
    prb = PhysxSchema.PhysxRigidBodyAPI.Apply(target_rb)
    prb.CreateLinearDampingAttr(0.6)
    prb.CreateAngularDampingAttr(1.2)
    prb.CreateMaxDepenetrationVelocityAttr(2.0)  # Caps contact impulse so light objects NEVER catapult!
    # Bind high-friction grip material (combineMode=max) so imported OpenUSD / SimReady objects never slip
    pmat_path = f"{prim_path}/GripPhysMat"
    if not stage.GetPrimAtPath(pmat_path).IsValid():
        pmat = UsdShade.Material.Define(stage, pmat_path)
        pm_api = UsdPhysics.MaterialAPI.Apply(pmat.GetPrim())
        pm_api.CreateStaticFrictionAttr(3.5)
        pm_api.CreateDynamicFrictionAttr(3.0)
        pm_api.CreateRestitutionAttr(0.0)
        px_pm = PhysxSchema.PhysxMaterialAPI.Apply(pmat.GetPrim())
        px_pm.CreateFrictionCombineModeAttr("max")
        px_pm.CreateRestitutionCombineModeAttr("min")
        UsdShade.MaterialBindingAPI.Apply(root_prim).Bind(pmat, UsdShade.Tokens.strongerThanDescendants, "physics")
    return RigidObject(
        RigidObjectCfg(
            prim_path=prim_path,
            spawn=None,
            init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=rot),
        )
    )


def skew(v: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(v[0])
    return torch.stack([
        torch.stack([z, -v[2], v[1]]),
        torch.stack([v[2], z, -v[0]]),
        torch.stack([-v[1], v[0], z]),
    ])


def quat_axis_angle_error(q_target: torch.Tensor, q_curr: torch.Tensor) -> torch.Tensor:
    q_err = quat_mul(q_target.unsqueeze(0), quat_conjugate(q_curr.unsqueeze(0)))[0]
    if q_err[0] < 0:
        q_err = -q_err
    sin_half = torch.linalg.norm(q_err[1:4])
    if sin_half < 1e-6:
        return 2.0 * q_err[1:4]
    angle = 2.0 * torch.atan2(sin_half, torch.clamp(q_err[0], -1.0, 1.0))
    return (angle / sin_half) * q_err[1:4]


def slerp_quat(q0: torch.Tensor, q1: torch.Tensor, alpha: float) -> torch.Tensor:
    dot = float(torch.dot(q0, q1).item())
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        q = q0 + alpha * (q1 - q0)
        return q / torch.linalg.norm(q)
    theta_0 = math.acos(max(-1.0, min(1.0, dot)))
    sin_0 = math.sin(theta_0)
    s0 = math.sin((1.0 - alpha) * theta_0) / sin_0
    s1 = math.sin(alpha * theta_0) / sin_0
    q = s0 * q0 + s1 * q1
    return q / torch.linalg.norm(q)


class ArmIK:
    """World-frame Damped Least-Squares IK with gripper-tip offset & nullspace centering for ARX X5."""

    def __init__(self, arm: Articulation):
        self.arm = arm
        self.ee_idx = arm.find_bodies("link6")[0][0]
        self.jac_idx = self.ee_idx - 1
        self.arm_ids = arm.find_joints("joint[1-6]")[0]
        self.grip_ids = arm.find_joints("joint[7-8]")[0]
        self.rest_q = torch.tensor(REST_Q, device="cuda:0", dtype=torch.float32)
        self.low = torch.tensor([-2.6, 0.0, 0.0, -2.1, -1.65, -3.14], device="cuda:0")
        self.high = torch.tensor([2.6, 3.14, 3.14, 2.1, 1.65, 3.14], device="cuda:0")
        self.last_cmd_8 = torch.tensor(REST_Q + [0.044, 0.044], device="cuda:0", dtype=torch.float32)
        self._grip_smooth: float | None = None

    def link6_pose_w(self):
        pose = self.arm.data.body_pose_w[0, self.ee_idx]
        p = pose[:3].clone()
        q = pose[3:7].clone()
        R = matrix_from_quat(q.unsqueeze(0))[0]
        return p, q, R

    def tip_pose_w(self):
        p, q, R = self.link6_pose_w()
        return p + R @ TIP_OFFSET_LOCAL, q, R

    def state_8(self) -> np.ndarray:
        jp = self.arm.data.joint_pos[0]
        j6 = jp[self.arm_ids]
        g2 = jp[self.grip_ids]
        return torch.cat([j6, g2]).detach().cpu().numpy().astype(np.float32)

    def state_7(self) -> np.ndarray:
        s8 = self.state_8()
        return np.concatenate([s8[:6], [0.5 * (s8[6] + s8[7])]]).astype(np.float32)

    def cmd_7(self) -> np.ndarray:
        c8 = self.last_cmd_8.detach().cpu().numpy().astype(np.float32)
        return np.concatenate([c8[:6], [0.5 * (c8[6] + c8[7])]]).astype(np.float32)

    def hold_joint_target(self, q6: torch.Tensor, grip: float):
        full = self.arm.data.joint_pos.clone()
        full[0, self.arm_ids] = q6
        grip_clamped = float(np.clip(float(grip), 0.0, 0.044))
        q_real = self.arm.data.joint_pos[0, self.grip_ids]
        # Rate-limited per-finger proportional squeeze (~0.22 m/s closing ramp so rapid trigger pulls never
        # slam-tunnel fingers through light objects in free air, while continuing smoothly past contact all
        # the way to grip_clamped so clamping force & Coulomb friction scale linearly with squeeze depth up
        # to effort_limit_sim = 45 N/finger). Release snaps past contact immediately for crisp opening.
        if self._grip_smooth is None:
            self._grip_smooth = float(q_real.mean().item())
        max_dg = 0.22 * PHYSICS_DT
        if grip_clamped > self._grip_smooth:
            q_min = float(q_real.min().item())
            if self._grip_smooth < q_min:
                self._grip_smooth = min(grip_clamped, q_min)
            self._grip_smooth = min(grip_clamped, self._grip_smooth + max_dg)
        elif grip_clamped < self._grip_smooth - max_dg:
            self._grip_smooth -= max_dg
        else:
            self._grip_smooth = grip_clamped
        # Independent per-finger over-travel bound (±18 mm -> up to ~43 N/finger) prevents asymmetric
        # off-center grasps from over-driving one finger while starving the opposite finger.
        g_tgt = torch.full_like(q_real, self._grip_smooth)
        full[0, self.grip_ids] = torch.clamp(g_tgt, q_real - 0.018, q_real + 0.018)
        self.arm.set_joint_position_target(full)
        self.last_cmd_8 = torch.cat([q6, torch.tensor([grip_clamped, grip_clamped], device="cuda:0")])

    def hold_current(self):
        q_curr = self.last_cmd_8[:6]
        grip = float(self.last_cmd_8[6].item())
        self.hold_joint_target(q_curr, grip)

    def step_ik(
        self,
        target_pos_w: torch.Tensor,
        target_quat_w: torch.Tensor,
        grip: float,
        max_dq: float = 0.055,
        lam: float = 0.075,
    ):
        p_tip, q_curr, R = self.tip_pose_w()
        r_w = R @ TIP_OFFSET_LOCAL
        J_l6 = self.arm.root_physx_view.get_jacobians()[0, self.jac_idx, :, :][:, self.arm_ids]
        J_tip = J_l6.clone()
        J_tip[:3, :] = J_l6[:3, :] - skew(r_w) @ J_l6[3:, :]

        pos_err = target_pos_w - p_tip
        rot_err = quat_axis_angle_error(target_quat_w, q_curr)
        pn = torch.linalg.norm(pos_err)
        if pn > 0.055:
            pos_err = pos_err * (0.055 / pn)
        rn = torch.linalg.norm(rot_err)
        if rn > 0.25:
            rot_err = rot_err * (0.25 / rn)

        err = torch.cat([pos_err * 0.92, rot_err * 0.62], dim=0)
        JJt = J_tip @ J_tip.T + (lam**2) * torch.eye(6, device="cuda:0")
        J_pinv = J_tip.T @ torch.linalg.inv(JJt)
        dq = J_pinv @ err

        q_curr_j = self.arm.data.joint_pos[0, self.arm_ids]
        N = torch.eye(6, device="cuda:0") - J_pinv @ J_tip
        dq = dq + 0.025 * (N @ (self.rest_q - q_curr_j))
        dq = torch.clamp(dq, -max_dq, max_dq)
        q_cmd = torch.clamp(q_curr_j + dq, self.low, self.high)
        self.hold_joint_target(q_cmd, grip)
