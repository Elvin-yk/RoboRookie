"""luban_lock: Classic 6-Piece Hardwood Luban Lock (Zero-Overlap Parametric Joinery & Exact Compound Colliders)."""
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
    add_invisible_box_collider,
    create_physics_material,
    fix_blender_usd_normal_maps,
    strip_descendant_physics,
)

MAT_CENTER_XY = (-0.01, -0.14)
SEED_YAWS_DEG = (0.0, 28.0, -35.0, 90.0)


def _rot_z(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def build_luban_lock_scene(
    seed: int = 0,
    demo_reveal: bool = False,
    *,
    enable_depth: bool = False,
) -> tuple[DomesticSceneBuilder, dict[str, Any]]:
    """Build classic 6-piece hardwood Luban Lock resting directly on the wooden tabletop (no mat)."""
    meta = json.loads((CUSTOM_USD / "t07_luban_meta.json").read_text(encoding="utf-8"))
    yaw_deg = SEED_YAWS_DEG[int(seed) % len(SEED_YAWS_DEG)]
    R_z = _rot_z(yaw_deg)

    env = DomesticSceneBuilder("luban_lock", enable_depth=enable_depth)
    stage = env.stage

    # Low wood-on-wood friction (0.22, average) so bars glide smoothly out of tight notches without wedging,
    # while ARX X5 rubber fingers (1.8) average to ~1.01 for solid pinch gripping!
    pmat_wood = create_physics_material(stage, "/World/Looks/LubanWoodPhysMat", 0.24, 0.20, 0.01, "average")

    # Random seed varies only initial tabletop placement and orientation; lock geometry & clearance stay fixed.
    # Base y=-0.14 sits 6cm closer to the ARX X5 bases so disassembled 24cm bars cannot roll out of reach!
    mx, my = MAT_CENTER_XY
    if int(seed) != 0:
        rng = np.random.default_rng(int(seed) * 1013 + 37)
        mx = round(float(rng.uniform(-0.04, 0.03)), 4)
        my = round(float(rng.uniform(-0.16, -0.11)), 4)
    # Place the 2.0x 6-piece Luban Lock directly on the clean hardwood tabletop (no presentation mat)!
    # bar_length = 240 mm -> vertical Z bars span [-120, +120] mm -> lock center Z = TABLE_Z + 0.1205
    bar_len = float(meta["bar_length_m"])
    lock_ctr_w = np.array([mx, my, TABLE_Z + 0.5 * bar_len + 0.0005], dtype=np.float64)

    bars_info = []
    for bspec in meta["bars"]:
        bid = int(bspec["id"])
        off_loc = np.asarray(bspec["assembled_offset_from_lock_center"], dtype=np.float64)
        # In demo_reveal, pull Red Rosewood Key Bar (Bar 6) 105mm out along -Y_local to showcase crisp wood joinery!
        if demo_reveal and bid == 6:
            off_loc = off_loc + np.array([0.0, -0.105, 0.0])
        pos_w = lock_ctr_w + R_z @ off_loc

        prim_path = f"/World/Task/LubanBar_{bid}"
        bar_xf = UsdGeom.Xform.Define(stage, prim_path)
        bar_prim = bar_xf.GetPrim()
        ops = UsdGeom.Xformable(bar_prim)
        ops.ClearXformOpOrder()
        ops.AddTranslateOp().Set(Gf.Vec3d(*pos_w.tolist()))
        if abs(yaw_deg) > 1e-4:
            ops.AddRotateZOp().Set(float(yaw_deg))

        geo_xf = UsdGeom.Xform.Define(stage, f"{prim_path}/Geo")
        geo_xf.GetPrim().GetReferences().AddReference(str(CUSTOM_USD / f"t07_luban_bar_{bid}.usd"))
        strip_descendant_physics(geo_xf.GetPrim(), remove_rb=True, remove_col=True)
        fix_blender_usd_normal_maps(geo_xf.GetPrim())

        # Exact compound analytical box colliders (zero notch-sealing convexHull artifacts!)
        for ci, cbox in enumerate(bspec["colliders"]):
            c_prim = add_invisible_box_collider(
                stage,
                f"{prim_path}/ColBox_{ci}",
                tuple(cbox["size"]),
                tuple(cbox["center"]),
                phys_mat=pmat_wood,
            )
            PhysxSchema.PhysxCollisionAPI(c_prim.GetPrim()).GetContactOffsetAttr().Set(0.0006)

        rb = UsdPhysics.RigidBodyAPI.Apply(bar_prim)
        rb.CreateRigidBodyEnabledAttr(True)
        ma = UsdPhysics.MassAPI.Apply(bar_prim)
        ma.CreateMassAttr(0.14)
        prb = PhysxSchema.PhysxRigidBodyAPI.Apply(bar_prim)
        prb.CreateLinearDampingAttr(0.8)
        prb.CreateAngularDampingAttr(1.6)
        prb.CreateMaxDepenetrationVelocityAttr(0.5)
        prb.CreateMaxLinearVelocityAttr(1.5)
        prb.CreateMaxAngularVelocityAttr(360.0)
        prb.CreateSleepThresholdAttr(0.003)
        prb.CreateStabilizationThresholdAttr(0.002)
        prb.CreateSolverPositionIterationCountAttr(32)
        prb.CreateSolverVelocityIterationCountAttr(8)

        bars_info.append({
            "id": bid,
            "name": bspec["name"],
            "axis": bspec["axis"],
            "assembled_offset": [round(float(v), 5) for v in bspec["assembled_offset_from_lock_center"]],
            "init_xyz": [round(float(v), 4) for v in pos_w],
        })

    env.start_and_settle(
        settle_steps=100,
        hero_eye=(-0.06, -0.78, TABLE_Z + 0.54),
        hero_tgt=(mx, my, TABLE_Z + 0.125),
        closeup_eye=(mx - 0.34, my - 0.40, TABLE_Z + 0.30),
        closeup_tgt=(mx, my, TABLE_Z + 0.125),
    )

    info: dict[str, Any] = {
        "task_id": "luban_lock",
        "seed": seed,
        "K": 6,
        "mat_center_xy": [mx, my],
        "lock_center_xyz": [round(float(v), 4) for v in lock_ctr_w],
        "lock_yaw_deg": yaw_deg,
        "bar_length_m": bar_len,
        "bar_width_m": float(meta["bar_width_m"]),
        "bars": bars_info,
    }
    return env, info
