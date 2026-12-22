"""interlocked_claws: Dual-Arm Watertight M-Shaped Interlocked Wire Claws (PhysX SDF + Oriented Flat Grasp Blocks).

Derived from MIT-licensed RoboARC `interlocked-claws-05-i01` (fixed canonical geometry: scale=0.68, 3mm surface inset,
30x28x24mm flat grasp pads). Rests directly on the clean wooden tabletop with no mat; random seed varies only initial
tabletop (x, y) placement and pair yaw orientation.
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

from roborookie.core import TABLE_Z
from roborookie.domestic_env import (
    CUSTOM_USD,
    DomesticSceneBuilder,
    create_physics_material,
    fix_blender_usd_normal_maps,
    strip_descendant_physics,
)

PAIR_CENTER_XY = (0.0, -0.13)


def _apply_sdf_collider(
    prim: Usd.Prim,
    *,
    sdf_res: int = 256,
    contact_offset: float = 0.0010,
    phys_mat: UsdShade.Material | None = None,
):
    """Apply high-resolution PhysX Signed Distance Field (SDF) collider to a watertight mesh."""
    col = UsdPhysics.CollisionAPI.Apply(prim)
    col.CreateCollisionEnabledAttr().Set(True)
    mc = UsdPhysics.MeshCollisionAPI.Apply(prim)
    mc.CreateApproximationAttr("sdf")
    sdf = PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim)
    sdf.CreateSdfResolutionAttr(int(sdf_res))
    sdf.CreateSdfSubgridResolutionAttr(6)
    sdf.CreateSdfBitsPerSubgridPixelAttr("BitsPerPixel16")
    pxc = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    pxc.CreateContactOffsetAttr(float(contact_offset))
    pxc.CreateRestOffsetAttr(0.0)
    if phys_mat is not None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(phys_mat, UsdShade.Tokens.strongerThanDescendants, "physics")


def _add_oriented_box_collider(
    stage: Usd.Stage,
    prim_path: str,
    size: tuple[float, float, float],
    local_pos: tuple[float, float, float],
    local_quat_wxyz: tuple[float, float, float, float],
    phys_mat: UsdShade.Material | None = None,
):
    """Add an invisible guide-purpose oriented box collider matching the beveled grasp block 1:1."""
    cube = UsdGeom.Cube.Define(stage, prim_path)
    cube.CreateSizeAttr(1.0)
    cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
    ops = UsdGeom.Xformable(cube.GetPrim())
    ops.ClearXformOpOrder()
    ops.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in local_pos]))
    w, x, y, z = (float(v) for v in local_quat_wxyz)
    ops.AddOrientOp().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
    ops.AddScaleOp().Set(Gf.Vec3f(*[float(v) for v in size]))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    pxc = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
    pxc.CreateContactOffsetAttr(0.0012)
    pxc.CreateRestOffsetAttr(0.0)
    if phys_mat is not None:
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(
            phys_mat, UsdShade.Tokens.strongerThanDescendants, "physics"
        )


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    q = np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def build_interlocked_claws_scene(
    seed: int = 0,
    demo_reveal: bool = False,
    *,
    enable_depth: bool = False,
) -> tuple[DomesticSceneBuilder, dict[str, Any]]:
    """Build Dual-Arm M-Shaped Interlocked Wire Claws resting directly on the clean walnut tabletop."""
    meta = json.loads((CUSTOM_USD / "t08_mclaw_meta.json").read_text(encoding="utf-8"))
    tspec = meta["tabletop_spec"]

    env = DomesticSceneBuilder("interlocked_claws", enable_depth=enable_depth)
    stage = env.stage

    pmat_metal = create_physics_material(stage, "/World/Looks/MClawMetalPhysMat", 0.28, 0.22, 0.02, "average")
    pmat_grip = create_physics_material(stage, "/World/Looks/MClawGripPhysMat", 3.4, 3.0, 0.0, "max")

    mx, my = PAIR_CENTER_XY
    if int(seed) == 0:
        yaw_deg = 0.0
    else:
        rng = np.random.default_rng(int(seed) * 1013 + 83)
        mx = round(float(rng.uniform(-0.04, 0.04)), 4)
        my = round(float(rng.uniform(-0.16, -0.10)), 4)
        yaw_deg = round(float(rng.uniform(-22.0, 22.0)), 2)

    yaw_rad = math.radians(yaw_deg)
    q_yaw = np.array([math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)], dtype=np.float64)
    R_yaw = _quat_to_rotmat(q_yaw)
    z_clear = 0.0015  # 1.5 mm drop onto wooden tabletop for zero initial penetration

    claw_infos = []
    for cid in (0, 1):
        c_key = f"claw_{cid}"
        cspec = tspec[c_key]
        p_tab = np.asarray(cspec["pos_table_origin"], dtype=np.float64)
        q_tab = np.asarray(cspec["quat_wxyz"], dtype=np.float64)

        if demo_reveal:
            # Show both claws cleanly unlinked side-by-side on the tabletop
            x_sep = -0.135 if cid == 0 else +0.135
            pos_w = np.array([mx + x_sep, my, TABLE_Z + float(p_tab[2]) + z_clear], dtype=np.float64)
            quat_w = q_tab.copy()
        else:
            p_rot = R_yaw @ p_tab
            pos_w = np.array([mx + p_rot[0], my + p_rot[1], TABLE_Z + p_rot[2] + z_clear], dtype=np.float64)
            quat_w = _quat_mul(q_yaw, q_tab)

        prim_name = f"Claw_{cid}"
        prim_path = f"/World/Task/{prim_name}"
        xf = UsdGeom.Xform.Define(stage, prim_path)
        prim = xf.GetPrim()
        ops = UsdGeom.Xformable(prim)
        ops.ClearXformOpOrder()
        ops.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in pos_w]))
        ops.AddOrientOp().Set(Gf.Quatf(float(quat_w[0]), Gf.Vec3f(float(quat_w[1]), float(quat_w[2]), float(quat_w[3]))))

        geo = UsdGeom.Xform.Define(stage, f"{prim_path}/Geo")
        geo.GetPrim().GetReferences().AddReference(str(CUSTOM_USD / f"t08_mclaw_{cid}.usd"))
        strip_descendant_physics(geo.GetPrim(), remove_rb=True, remove_col=True)
        fix_blender_usd_normal_maps(geo.GetPrim())

        for pr in Usd.PrimRange(geo.GetPrim()):
            if not pr.IsA(UsdGeom.Mesh):
                continue
            nm = pr.GetName() + "/" + pr.GetParent().GetName()
            if "ClawBody" in nm:
                _apply_sdf_collider(pr, sdf_res=256, contact_offset=0.0010, phys_mat=pmat_metal)

        g_pos = tuple(float(v) for v in cspec["grip_local_pos"])
        g_quat = tuple(float(v) for v in cspec["grip_local_quat_wxyz"])
        g_sz = tuple(float(v) for v in cspec["grip_size"])
        _add_oriented_box_collider(
            stage,
            f"{prim_path}/ColGraspBlock",
            g_sz,
            g_pos,
            g_quat,
            phys_mat=pmat_grip,
        )

        rb = UsdPhysics.RigidBodyAPI.Apply(prim)
        rb.CreateRigidBodyEnabledAttr(True)
        ma = UsdPhysics.MassAPI.Apply(prim)
        ma.CreateMassAttr(0.12)
        prb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        prb.CreateLinearDampingAttr(1.2)
        prb.CreateAngularDampingAttr(2.5)
        prb.CreateMaxDepenetrationVelocityAttr(0.5)
        prb.CreateMaxLinearVelocityAttr(1.5)
        prb.CreateMaxAngularVelocityAttr(360.0)
        prb.CreateSleepThresholdAttr(0.003)
        prb.CreateStabilizationThresholdAttr(0.002)
        prb.CreateSolverPositionIterationCountAttr(32)
        prb.CreateSolverVelocityIterationCountAttr(8)

        R_w = _quat_to_rotmat(quat_w)
        g_world = pos_w + R_w @ np.asarray(g_pos, dtype=np.float64)
        claw_infos.append({
            "id": cid,
            "name": prim_name,
            "color_name": "coral_orange" if cid == 0 else "ice_cyan",
            "init_xyz": [round(float(v), 5) for v in pos_w],
            "init_quat_wxyz": [round(float(v), 6) for v in quat_w],
            "grip_local_pos": [round(v, 6) for v in g_pos],
            "grip_local_quat_wxyz": [round(v, 6) for v in g_quat],
            "grip_size": list(g_sz),
            "grip_init_w": [round(float(v), 4) for v in g_world],
        })

    env.start_and_settle(
        settle_steps=100,
        hero_eye=(-0.05, -0.74, TABLE_Z + 0.48),
        hero_tgt=(mx, my, TABLE_Z + 0.055),
        closeup_eye=(mx - 0.16, my - 0.36, TABLE_Z + 0.26),
        closeup_tgt=(mx, my, TABLE_Z + 0.055),
    )

    info: dict[str, Any] = {
        "task_id": "interlocked_claws",
        "seed": seed,
        "K": 1,
        "pair_center_xy": [mx, my],
        "pair_yaw_deg": yaw_deg,
        "scale": float(tspec.get("scale", 0.68)),
        "surface_inset_mm": round(float(tspec.get("surface_inset_m", 0.003)) * 1000.0, 2),
        "claws": claw_infos,
        "meta_file": "t08_mclaw_meta.json",
    }
    return env, info
