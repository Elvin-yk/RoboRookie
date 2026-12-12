"""cabinet_gold: Spacious 3x3 Walnut Drawer Cabinet — Hidden Stamped 24K Gold Bars + Real ARX X5 Reach-In Verification."""
from __future__ import annotations

import random
import torch
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics

from roborookie.core import TABLE_Z, PHYSICS_DT, Q_TOP_X_REV
from roborookie.domestic_env import (
    sync_wrist_cameras,
    CUSTOM_USD,
    DomesticSceneBuilder,
    add_invisible_box_collider,
    create_physics_material,
    fix_blender_usd_normal_maps,
    require_polyhaven_usd,
    spawn_normalized_usd,
    strip_descendant_physics,
)


def build_cabinet_gold_scene(
    seed: int = 0,
    demo_open_drawer: tuple[int, int] | None = None,
    *,
    enable_depth: bool = False,
) -> tuple[DomesticSceneBuilder, dict]:
    """Build cabinet_gold with a spacious 54x27x37cm 3x3 walnut cabinet (14.0cm clear inner drawer width so ARX X5 fits easily!),
    3 UV-unique drawers, stamped 24K gold bars, and real ARX X5 right-arm IK reach-in proof in demo_open_drawer."""
    rng = random.Random(1000 + seed)
    env = DomesticSceneBuilder("cabinet_gold", enable_depth=enable_depth)
    stage = env.stage

    cab_x, cab_y = -0.02, 0.07
    s_z = 0.80  # Scale cabinet & drawers Z uniformly (visual + all colliders 0.0mm matched) so all 9 drawer interiors sit cleanly inside ARX X5 top-down reach
    W, D, H = 0.540, 0.270, 0.372 * s_z
    wall_t, div_t, plinth_h = 0.015, 0.011, 0.014 * s_z
    wall_t_z, div_t_z = 0.015 * s_z, 0.011 * s_z
    inner_h = H - plinth_h - 2 * wall_t_z - 0.004 * s_z
    usable_w = W - 2 * wall_t
    bay_w = (usable_w - 2 * div_t) / 3.0
    bay_h = (inner_h - 2 * div_t_z) / 3.0
    dw, dh, dd = bay_w - 0.006, bay_h - 0.006 * s_z, D - 0.026

    pmat_wood = create_physics_material(stage, "/World/Looks/WoodPhysMat", 0.55, 0.48, 0.02, "average")
    # Smooth satin-varnished outer drawer wood (combine="min" overrides high-friction rubber fingers so
    # casually grazing a drawer face or side slides cleanly off instead of dragging the drawer like Velcro).
    pmat_drawer_outer = create_physics_material(stage, "/World/Looks/DrawerOuterPhysMat", 0.04, 0.02, 0.0, "min")
    pmat_gold = create_physics_material(stage, "/World/Looks/GoldPhysMat", 0.70, 0.60, 0.01, "average")

    cab_root = UsdGeom.Xform.Define(stage, "/World/Task/Cabinet")
    UsdGeom.XformCommonAPI(cab_root.GetPrim()).SetTranslate(Gf.Vec3d(cab_x, cab_y, TABLE_Z))

    UsdGeom.Xform.Define(stage, "/World/Task/Cabinet/Carcass")
    carcass_geo = UsdGeom.Xform.Define(stage, "/World/Task/Cabinet/Carcass/Geo")
    carcass_geo.GetPrim().GetReferences().AddReference(str(CUSTOM_USD / "t01_cabinet_carcass.usd"))
    UsdGeom.XformCommonAPI(carcass_geo.GetPrim()).SetScale(Gf.Vec3f(1.0, 1.0, s_z))
    strip_descendant_physics(carcass_geo.GetPrim(), remove_rb=True, remove_col=True)
    fix_blender_usd_normal_maps(carcass_geo.GetPrim())

    mid_z = plinth_h + wall_t_z + inner_h * 0.5
    add_invisible_box_collider(stage, "/World/Task/Cabinet/Carcass/ColBottom", (W, D, plinth_h + wall_t_z), (0, 0, (plinth_h + wall_t_z) * 0.5), phys_mat=pmat_wood)
    add_invisible_box_collider(stage, "/World/Task/Cabinet/Carcass/ColTop", (W + 0.018, D + 0.009, wall_t_z + 0.004 * s_z), (0, -0.0045, H - (wall_t_z + 0.004 * s_z) * 0.5), phys_mat=pmat_wood)
    add_invisible_box_collider(stage, "/World/Task/Cabinet/Carcass/ColLeft", (wall_t, D, inner_h), (-W * 0.5 + wall_t * 0.5, 0, mid_z), phys_mat=pmat_wood)
    add_invisible_box_collider(stage, "/World/Task/Cabinet/Carcass/ColRight", (wall_t, D, inner_h), (W * 0.5 - wall_t * 0.5, 0, mid_z), phys_mat=pmat_wood)
    add_invisible_box_collider(stage, "/World/Task/Cabinet/Carcass/ColBack", (W - 2 * wall_t, 0.012, inner_h), (0, D * 0.5 - 0.006, mid_z), phys_mat=pmat_wood)
    # Interior vertical & horizontal cabinet dividers (2mm thinner than visual so drawers glide freely with zero binding, while robot fingers never ghost through!)
    for c_div in (1, 2):
        vx = -usable_w * 0.5 + c_div * bay_w + (c_div - 0.5) * div_t
        add_invisible_box_collider(stage, f"/World/Task/Cabinet/Carcass/ColVDiv{c_div}", (div_t - 0.002, D - 0.020, inner_h), (vx, 0.002, mid_z), phys_mat=pmat_wood)
    for r_div in (1, 2):
        hz = plinth_h + wall_t_z + r_div * bay_h + (r_div - 0.5) * div_t_z
        add_invisible_box_collider(stage, f"/World/Task/Cabinet/Carcass/ColHDiv{r_div}", (usable_w, D - 0.020, div_t_z - 0.002 * s_z), (0.0, 0.002, hz), phys_mat=pmat_wood)

    k_gold = 3 if seed == 0 else rng.choice([0, 1, 2, 3, 4])
    all_slots = [(r, c) for r in range(3) for c in range(3)]
    gold_slots = sorted(rng.sample(all_slots, k=k_gold)) if k_gold > 0 else []
    if demo_open_drawer is not None and k_gold > 0 and demo_open_drawer not in gold_slots:
        gold_slots[0] = demo_open_drawer

    open_gold_pos: tuple[float, float, float] | None = None
    drawer_records: list[tuple[int, int, str, UsdPhysics.DriveAPI, float]] = []

    for r in range(3):
        for c in range(3):
            bay_cx = -usable_w * 0.5 + (c + 0.5) * bay_w + c * div_t
            bay_cz = plinth_h + wall_t_z + (r + 0.5) * bay_h + r * div_t_z
            slide_out = -0.195 if demo_open_drawer == (r, c) else 0.0
            bay_cy = -0.004 + slide_out

            dpath = f"/World/Task/Cabinet/Drawer_r{r}_c{c}"
            dxf = UsdGeom.Xform.Define(stage, dpath)
            UsdGeom.XformCommonAPI(dxf.GetPrim()).SetTranslate(Gf.Vec3d(bay_cx, bay_cy, bay_cz))

            drb = UsdPhysics.RigidBodyAPI.Apply(dxf.GetPrim())
            drb.CreateRigidBodyEnabledAttr(True)
            UsdPhysics.MassAPI.Apply(dxf.GetPrim()).CreateMassAttr(1.00)
            dprb = PhysxSchema.PhysxRigidBodyAPI.Apply(dxf.GetPrim())
            dprb.CreateLinearDampingAttr(2.0)
            dprb.CreateAngularDampingAttr(4.0)
            dprb.CreateMaxDepenetrationVelocityAttr(1.0)

            jpath = f"/World/Task/Cabinet/Joint_r{r}_c{c}"
            pj = UsdPhysics.PrismaticJoint.Define(stage, jpath)
            pj.CreateAxisAttr("Y")
            pj.CreateLowerLimitAttr(-0.220)
            pj.CreateUpperLimitAttr(0.002)
            pj.CreateBody0Rel().SetTargets([Sdf.Path("/World/Task/Cabinet/Carcass")])
            pj.CreateBody1Rel().SetTargets([Sdf.Path(dpath)])
            pj.CreateLocalPos0Attr(Gf.Vec3f(bay_cx, -0.004, bay_cz))
            pj.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
            pxj = PhysxSchema.PhysxJointAPI.Apply(pj.GetPrim())
            if hasattr(pxj, "CreateJointFrictionAttr"):
                pxj.CreateJointFrictionAttr(0.10)
            drv = UsdPhysics.DriveAPI.Apply(pj.GetPrim(), "linear")
            drv.CreateTypeAttr("force")
            drv.CreateDampingAttr(18.0)
            # Passive free-sliding drawer (stiffness=0): all 9 drawers open & close independently like a real domestic cabinet
            drv.CreateStiffnessAttr(1800.0 if demo_open_drawer == (r, c) else 0.0)
            drv.CreateTargetPositionAttr(slide_out)
            drawer_records.append((r, c, dpath, drv, cab_y - 0.004))

            variant_idx = (r * 2 + c) % 3
            dgeo = UsdGeom.Xform.Define(stage, f"{dpath}/Geo")
            dgeo.GetPrim().GetReferences().AddReference(str(CUSTOM_USD / f"t01_drawer_{variant_idx}.usd"))
            UsdGeom.XformCommonAPI(dgeo.GetPrim()).SetScale(Gf.Vec3f(1.0, 1.0, s_z))
            strip_descendant_physics(dgeo.GetPrim(), remove_rb=True, remove_col=True)
            fix_blender_usd_normal_maps(dgeo.GetPrim())

            box_h = dh - 0.013 * s_z
            box_z0 = -dh * 0.5 + 0.004 * s_z
            dt = 0.008
            floor_t = 0.010 * s_z
            add_invisible_box_collider(stage, f"{dpath}/ColFloor", (dw, dd - 0.015, floor_t), (0, 0.0075, box_z0 + floor_t * 0.5), phys_mat=pmat_wood)
            add_invisible_box_collider(stage, f"{dpath}/ColFront", (dw + 0.004, 0.015, dh), (0, -dd * 0.5 + 0.0075, 0), phys_mat=pmat_drawer_outer)
            add_invisible_box_collider(stage, f"{dpath}/ColLeft", (dt, dd - 0.015, box_h), (-dw * 0.5 + dt * 0.5, 0.0075, box_z0 + box_h * 0.5), phys_mat=pmat_drawer_outer)
            add_invisible_box_collider(stage, f"{dpath}/ColRight", (dt, dd - 0.015, box_h), (dw * 0.5 - dt * 0.5, 0.0075, box_z0 + box_h * 0.5), phys_mat=pmat_drawer_outer)
            add_invisible_box_collider(stage, f"{dpath}/ColBack", (dw - 2 * dt, dt, box_h), (0, dd * 0.5 - dt * 0.5, box_z0 + box_h * 0.5), phys_mat=pmat_drawer_outer)
            pmat_handle = create_physics_material(stage, f"{dpath}/HandlePhysMat", 0.90, 0.80, 0.0, "max")
            # Single solid convex pull-handle block matching outer brass pull envelope (no hollow U-cavity):
            # eliminates finger lassoing/snagging when grazing or releasing, while preserving clean side/top pinching.
            add_invisible_box_collider(
                stage, f"{dpath}/ColHandle",
                (0.064, 0.032, 0.010 * s_z),
                (0.0, -dd * 0.5 - 0.0175, 0.002 * s_z),
                phys_mat=pmat_handle,
            )

            if (r, c) in gold_slots:
                gx = cab_x + bay_cx + (0.0 if demo_open_drawer == (r, c) else rng.uniform(-0.012, 0.012))
                # Center gold bar within the exposed open-drawer cavity (y_world in [-0.261, -0.1005] at 22 cm pull ->
                # midpoint y_local = -0.027) so it looks centered when opened while keeping >= 8 cm clearance from upper handles.
                gy = cab_y + bay_cy + (-0.028 if demo_open_drawer == (r, c) else (-0.028 + rng.uniform(-0.010, 0.010)))
                gz = TABLE_Z + bay_cz + box_z0 + floor_t + 0.0005
                spawn_normalized_usd(
                    stage, f"/World/Task/GoldBar_r{r}_c{c}", CUSTOM_USD / "t01_gold_bar.usd",
                    pos_xy=(gx, gy), surface_z=gz, yaw_deg=90.0 if demo_open_drawer == (r, c) else rng.uniform(-15.0, 15.0),
                    uniform_scale=1.0, dynamic=True, mass=0.35, approx="convexHull", phys_mat=pmat_gold,
                    extra_z=0.001, max_depen_vel=1.0, contact_offset=0.0015,
                )
                if demo_open_drawer == (r, c):
                    open_gold_pos = (gx, gy, gz)

    # Carved wooden delivery valet plate on right side (+0.39, -0.06)
    tray_usd = require_polyhaven_usd("carved_wooden_plate")
    spawn_normalized_usd(
        stage, "/World/Task/DeliveryTray", tray_usd,
        pos_xy=(0.39, -0.06), surface_z=TABLE_Z, yaw_deg=0.0,
        target_max_dim=0.20, dynamic=False, approx="convexDecomposition", phys_mat=pmat_wood, extra_z=0.0,
    )

    # All 9 drawers slide freely & independently (no artificial interlock restriction)
    env.start_and_settle(
        settle_steps=90,
        hero_eye=(0.60, -1.28, TABLE_Z + 1.00),
        hero_tgt=(0.01, 0.10, TABLE_Z + 0.16),
        closeup_eye=(-0.14, -0.36, TABLE_Z + 0.50),
        closeup_tgt=(-0.02, 0.00, TABLE_Z + 0.16),
    )

    # In reveal mode, drive REAL ARX X5 right arm via 2-phase ArmIK:
    # Phase 1: Lift HIGH above open drawer (clear of all walls!), Phase 2: Descend straight DOWN straddling the gold bar!
    if demo_open_drawer is not None and open_gold_pos is not None:
        gx, gy, gz = open_gold_pos
        pre_hover = torch.tensor([gx, gy, gz + 0.145], device="cuda:0", dtype=torch.float32)
        grasp_hover = torch.tensor([gx, gy, gz + 0.028], device="cuda:0", dtype=torch.float32)
        for step_i in range(115):
            env.ik_l.hold_joint_target(env.ik_l.rest_q, 0.044)
            tgt_p = pre_hover if step_i < 55 else grasp_hover
            # Open fingers to 3.4cm half-span (6.8cm total) straddling the 3.5cm-wide bar inside the 14.0cm-wide drawer!
            env.ik_r.step_ik(tgt_p, Q_TOP_X_REV, grip=0.034, max_dq=0.075)
            env.left_arm.write_data_to_sim()
            env.right_arm.write_data_to_sim()
            env.sim.step(render=False)
            env.left_arm.update(PHYSICS_DT)
            env.right_arm.update(PHYSICS_DT)

        sync_wrist_cameras(env)

        # Elevated front-left closeup clearly showing both gripper fingers centered inside the spacious drawer around the gold bar!
        env.cam_closeup.set_world_poses_from_view(
            torch.tensor([[gx - 0.15, gy - 0.27, gz + 0.31]], device="cuda:0"),
            torch.tensor([[gx + 0.01, gy + 0.01, gz + 0.02]], device="cuda:0"),
        )
        for _ in range(18):
            env.sim.render()
        for cam in (env.cam_head, env.cam_left_wrist, env.cam_right_wrist, env.cam_hero, env.cam_closeup):
            cam.update(dt=PHYSICS_DT)

    info = {
        "task_id": "cabinet_gold",
        "seed": seed,
        "K": k_gold,
        "gold_slots": gold_slots,
        "demo_open_drawer": demo_open_drawer,
        "cabinet_center_xy": (cab_x, cab_y),
        "cabinet_scale_z": s_z,
        "drawer_closed_y": cab_y - 0.004,
        "drawer_max_pull_m": 0.220,
    }
    return env, info
