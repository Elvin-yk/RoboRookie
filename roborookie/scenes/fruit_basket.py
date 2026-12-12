"""fruit_basket: Full Wicker Fruit Basket Inspection — Multi-Pathology 3D-Seamless Spoiled Apples (Mold, Bitter Rot, Split, Shriveled, Wormhole)."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
import numpy as np
import torch
from pxr import Gf, UsdGeom

from roborookie.core import TABLE_Z, PHYSICS_DT, Q_TOP_X_REV
from roborookie.domestic_env import (
    sync_wrist_cameras,
    CUSTOM_USD,
    ROTTEN_DIR,
    DomesticSceneBuilder,
    create_physics_material,
    require_polyhaven_usd,
    require_simready_usd,
    spawn_normalized_usd,
)


def _find_rotten_usd(idx: int) -> Path | None:
    d = ROTTEN_DIR / f"rotten_apple_{idx}"
    if not d.exists():
        return None
    cands = [p for p in sorted(d.iterdir()) if p.is_file() and p.suffix.lower() in (".usd", ".usda", ".usdc")]
    return cands[0] if cands else None


def _rot_xyz_matrix(rot_xyz_deg: tuple[float, float, float]) -> np.ndarray:
    """Exact OpenUSD AddRotateXYZOp column-vector rotation matrix: R = Rz(rz) @ Ry(ry) @ Rx(rx)."""
    rx, ry, rz = [math.radians(a) for a in rot_xyz_deg]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _euler_xyz_to_aim(src_vec: list[float] | None, dst_vec: tuple[float, float, float]) -> tuple[float, float, float]:
    """Compute OpenUSD AddRotateXYZOp degrees rotating local unit vector src_vec to world unit vector dst_vec."""
    if not src_vec:
        return (0.0, 0.0, 0.0)
    a = np.asarray(src_vec, dtype=np.float64)
    b = np.asarray(dst_vec, dtype=np.float64)
    a = a / max(np.linalg.norm(a), 1e-8)
    b = b / max(np.linalg.norm(b), 1e-8)
    v = np.cross(a, b)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if np.linalg.norm(v) < 1e-6:
        R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64)
        R = np.eye(3) + vx + (vx @ vx) * (1.0 / (1.0 + c))
    sy = float(np.clip(-R[2, 0], -1.0, 1.0))
    ry = math.asin(sy)
    if abs(math.cos(ry)) > 1e-5:
        rx = math.atan2(R[2, 1], R[2, 2])
        rz = math.atan2(R[1, 0], R[0, 0])
    else:
        rx = math.atan2(-R[1, 2], R[1, 1])
        rz = 0.0
    return (math.degrees(rx), math.degrees(ry), math.degrees(rz))


def build_fruit_basket_scene(
    seed: int = 0,
    demo_reveal: bool = False,
    *,
    enable_depth: bool = False,
) -> tuple[DomesticSceneBuilder, dict]:
    """Build fruit_basket with a right-sized 30x23x15cm handwoven wicker fruit basket, 7 diverse healthy photogrammetry apple
    models (SimReady + PolyHaven), and 5 genuinely distinct real-life spoiled apple pathologies & 3D deformations
    (bitter rot, Penicillium blue-green mold, soft split-skin rot, dehydrated shriveled old apple, wormhole+scab)."""
    rng = random.Random(5000 + seed)
    env = DomesticSceneBuilder("fruit_basket", enable_depth=enable_depth)
    stage = env.stage

    pmat_basket = create_physics_material(stage, "/World/Looks/BasketPhysMat", 0.55, 0.45, 0.01, "average")
    pmat_apple = create_physics_material(stage, "/World/Looks/ApplePhysMat", 0.42, 0.35, 0.03, "average")

    # 1. Center Original Deep Handwoven Wicker Fruit Basket at (0.0, -0.03, TABLE_Z)
    # Z-scale 1.22 (rim height ~11.0cm) keeps all 12 apples stably nested with 0 spill while allowing ARX X5 wrist clearance to reach bottom back-row apples!
    bx, by = 0.0, -0.03
    basket_scale_z = 1.22
    wicker_usd = require_polyhaven_usd("wicker_basket_01")
    _, b_size = spawn_normalized_usd(
        stage, "/World/Task/SourceFruitBasket", wicker_usd,
        pos_xy=(bx, by), surface_z=TABLE_Z, yaw_deg=0.0,
        target_max_dim=0.295, scale_xyz_mult=(1.0, 1.0, basket_scale_z),
        dynamic=False, approx="none", phys_mat=pmat_basket,
        extra_z=0.0, contact_offset=0.0015,
    )

    # 2. Left Empty Open-Top Slatted Natural Oak Transfer Crate at (-0.31, -0.04)
    tx, ty = -0.31, -0.04
    spawn_normalized_usd(
        stage, "/World/Task/TransferCrate", CUSTOM_USD / "t05_wood_transfer_crate.usd",
        pos_xy=(tx, ty), surface_z=TABLE_Z, yaw_deg=8.0,
        uniform_scale=1.0, dynamic=False, approx="convexHull", phys_mat=pmat_basket,
        extra_z=0.0, contact_offset=0.0015,
    )

    # 3. Right Open-Top Matte Slate Kitchen Waste Fruit Bin at (+0.31, -0.04)
    wx, wy = 0.31, -0.04
    spawn_normalized_usd(
        stage, "/World/Task/WasteFruitBasket", CUSTOM_USD / "t05_waste_fruit_bin.usd",
        pos_xy=(wx, wy), surface_z=TABLE_Z, yaw_deg=-10.0,
        uniform_scale=1.0, dynamic=False, approx="convexHull", phys_mat=pmat_basket,
        extra_z=0.0, contact_offset=0.0015,
    )

    # 4. 12 Photogrammetry Apples (7 diverse healthy apple models + 0-5 distinct real-life spoiled apple pathologies!)
    good_apple_usds = [
        require_simready_usd(n) for n in [
            "food_produce_apple_b01",
            "food_produce_apple_c01",
            "food_produce_apple_d01",
            "food_produce_apple_e01",
            "food_produce_apple_f01",
            "food_produce_apple_redDelicous_a01",
        ]
    ]
    good_apple_usds.append(require_polyhaven_usd("food_apple_01"))

    rotten_usds: dict[int, Path] = {}
    for i in range(5):
        p = _find_rotten_usd(i)
        if p is None:
            raise FileNotFoundError(
                f"Required rotten apple asset rotten_apple_{i} missing under {ROTTEN_DIR}. "
                "Run 'bash scripts/init_assets.sh' to restore complete assets."
            )
        rotten_usds[i] = p
    ld_file = ROTTEN_DIR / "lesion_dirs.json"
    if not ld_file.is_file():
        raise FileNotFoundError(
            f"Required rotten apple metadata missing: {ld_file}. "
            "Run 'bash scripts/init_assets.sh' to restore complete assets."
        )
    lesion_dirs = json.loads(ld_file.read_text())

    # Single tidy 3x4 layer (12 apples total, halved from 24 while keeping rotten count 0-5 unchanged) inside the
    # tapered woven wicker_basket_01 inner cavity (floor_top=19.1mm; at z=45mm X_in=121.2mm, Y_in=92.4mm).
    # Spoiled lesions still aim straight down (-Z) so every apple must be picked up and flipped to inspect.
    max_diam = 0.060
    pitch_x, pitch_y = 0.059, 0.059
    floor_top = 0.0195 * (basket_scale_z / 1.45)
    inner_half_x, inner_half_y = 0.121, 0.092
    if 1.5 * pitch_x + max_diam / 2 > inner_half_x + 0.002 or pitch_y + max_diam / 2 > inner_half_y + 0.002:
        raise ValueError(f"Basket interior too small for apples: {inner_half_x=:.3f}, {inner_half_y=:.3f}")
    ring_pts = [(0, (col - 1.5) * pitch_x, (row - 1) * pitch_y,
                 TABLE_Z + floor_top + max_diam / 2 + 0.003)
                for row in range(3) for col in range(4)]

    k_rotten = 4 if seed == 0 else rng.choice([0, 1, 2, 3, 4, 5])
    if seed == 0:
        rotten_map = {1: 3, 5: 2, 10: 4, 8: 1}
    else:
        rotten_map = {slot: i % len(rotten_usds)
                      for i, slot in enumerate(rng.sample(range(len(ring_pts)), k_rotten))}

    transfer_spots = [(tx - 0.055, ty - 0.02), (tx + 0.048, ty + 0.01), (tx - 0.005, ty + 0.045)]
    transfer_map = {0: transfer_spots[0], 4: transfer_spots[1], 6: transfer_spots[2]}
    held_rotten_prim = None
    apple_radii = {}

    for idx, (layer, ox, oy, z0) in enumerate(ring_pts):
        is_rotten = idx in rotten_map and rotten_map[idx] in rotten_usds
        r_kind = rotten_map.get(idx, 0)
        usd_p = rotten_usds[r_kind] if is_rotten else good_apple_usds[idx % len(good_apple_usds)]
        diam = rng.uniform(0.058, max_diam)
        tag = f"RottenApple_{idx:02d}_t{r_kind}" if is_rotten else f"GoodApple_{idx:02d}"

        px, py, pz = bx + ox + rng.uniform(-0.0005, 0.0005), by + oy + rng.uniform(-0.0005, 0.0005), z0
        rot_xyz = (rng.uniform(-18, 18), rng.uniform(-18, 18), rng.uniform(0, 360))
        is_dyn = True

        if is_rotten and not demo_reveal:
            ldir = lesion_dirs.get(f"rotten_apple_{r_kind}")
            rot_xyz = _euler_xyz_to_aim(ldir, (0.0, 0.0, -1.0))
        elif demo_reveal:
            ldir = lesion_dirs.get(f"rotten_apple_{r_kind}")
            if idx in transfer_map:
                px, py = transfer_map[idx]
                pz = TABLE_Z + 0.018
            elif idx == 8:
                # Gripper holds Penicillium blue-green mold apple flipped toward closeup & wrist cameras!
                px, py, pz = wx - 0.02, wy - 0.01, TABLE_Z + 0.165
                rot_xyz = _euler_xyz_to_aim(ldir, (0.24, -0.82, 0.52))
                is_dyn = False
            elif idx == 10:
                # Discarded wormhole + corky scab apple sitting on right side of waste bin floor!
                rot_xyz = _euler_xyz_to_aim(ldir, (0.06, -0.52, 0.85))
                c_rot = _rot_xyz_matrix(rot_xyz) @ np.array([0.0, 0.0, diam * 0.5])
                px, py = wx + 0.036 - float(c_rot[0]), wy + 0.018 - float(c_rot[1])
                pz = TABLE_Z + 0.015 + diam * 0.5 - float(c_rot[2])
                is_dyn = False
            elif idx == 1:
                # Second discarded variety right beside it: shriveled dehydrated puckered old apple!
                rot_xyz = _euler_xyz_to_aim(ldir, (-0.12, -0.48, 0.87))
                c_rot = _rot_xyz_matrix(rot_xyz) @ np.array([0.0, 0.0, diam * 0.5])
                px, py = wx - 0.038 - float(c_rot[0]), wy - 0.016 - float(c_rot[1])
                pz = TABLE_Z + 0.015 + diam * 0.5 - float(c_rot[2])
                is_dyn = False

        p_obj, size = spawn_normalized_usd(
            stage, f"/World/Task/{tag}", usd_p,
            pos_xy=(px, py), surface_z=pz, yaw_deg=rot_xyz[2],
            target_max_dim=diam, dynamic=is_dyn, mass=0.14,
            approx="convexDecomposition", phys_mat=pmat_apple,
            no_collider=(not is_dyn), extra_z=0.0,
            extra_rot_xyz_deg=rot_xyz, max_depen_vel=1.0, contact_offset=0.001,
        )
        # Set the rigid-body origin to the fruit centre. This makes live PhysX
        # positions independent of the orientation of the bottom-pivoted scan.
        center_z = float(size[2]) / 2
        geo = p_obj.GetChild("Geo")
        align = UsdGeom.Xformable(geo).GetOrderedXformOps()[0]
        align.Set(align.Get() - Gf.Vec3d(0, 0, center_z))
        center = np.array([px, py, pz])
        if demo_reveal and (idx in transfer_map or idx in (1, 8, 10)):
            center += _rot_xyz_matrix(rot_xyz)[:, 2] * center_z
        UsdGeom.Xformable(p_obj).GetOrderedXformOps()[0].Set(Gf.Vec3d(*center))
        apple_radii[str(p_obj.GetPath())] = float(np.min(size)) / 2.0
        if demo_reveal and idx == 8:
            held_rotten_prim = p_obj

    env.start_and_settle(
        settle_steps=220,
        hero_eye=(0.56, -1.24, TABLE_Z + 0.96),
        hero_tgt=(0.0, 0.01, TABLE_Z + 0.09),
        closeup_eye=(-0.16, -0.32, TABLE_Z + 0.34),
        closeup_tgt=(0.0, 0.02, TABLE_Z + 0.08),
    )

    if demo_reveal and held_rotten_prim is not None:
        hold_target = torch.tensor([wx - 0.02, wy - 0.02, TABLE_Z + 0.205], device="cuda:0", dtype=torch.float32)
        for _ in range(95):
            env.ik_l.hold_joint_target(env.ik_l.rest_q, 0.044)
            env.ik_r.step_ik(hold_target, Q_TOP_X_REV, grip=0.029, max_dq=0.065)
            env.left_arm.write_data_to_sim()
            env.right_arm.write_data_to_sim()
            env.sim.step(render=False)
            env.left_arm.update(PHYSICS_DT)
            env.right_arm.update(PHYSICS_DT)

        p_tip, _, _ = env.ik_r.tip_pose_w()
        ax_w, ay_w, az_w = float(p_tip[0]), float(p_tip[1]), float(p_tip[2])
        a_ops = UsdGeom.Xformable(held_rotten_prim).GetOrderedXformOps()
        if a_ops:
            a_ops[0].Set(Gf.Vec3d(ax_w, ay_w, az_w))

        sync_wrist_cameras(env)

        # Elevated front-right closeup framing ALL 3 distinct spoiled varieties (held blue-green mold + waste-bin wormhole/scab + shriveled old apple!)
        env.cam_closeup.set_world_poses_from_view(
            torch.tensor([[ax_w + 0.11, ay_w - 0.27, az_w + 0.14]], device="cuda:0"),
            torch.tensor([[ax_w + 0.01, ay_w + 0.01, az_w - 0.068]], device="cuda:0"),
        )
        for _ in range(18):
            env.sim.render()
        for cam in (env.cam_head, env.cam_left_wrist, env.cam_right_wrist, env.cam_hero, env.cam_closeup):
            cam.update(dt=PHYSICS_DT)

    info = {
        "task_id": "fruit_basket",
        "seed": seed,
        "K": len(rotten_map),
        "total_apples": len(ring_pts),
        "rotten_pathologies": sorted(set(rotten_map.values())),
        "demo_reveal": demo_reveal,
        "basket_center_xy": (bx, by),
        "basket_inner_half_xy": (inner_half_x, inner_half_y),
        "basket_floor_z": TABLE_Z + floor_top,
        "basket_rim_z": round(TABLE_Z + float(b_size[2]), 4),
        "apple_radii": apple_radii,
    }
    return env, info
