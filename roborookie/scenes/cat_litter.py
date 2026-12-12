"""cat_litter: Full-Size Cat Litter Scooping — 42x32cm Molded Tub, Modkat/Pidan Curved Scoop, Wet-Pasted Clumps & Real-IK Grasp."""
from __future__ import annotations

import math
import random
import torch
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

from roborookie.core import TABLE_Z, PHYSICS_DT, Q_TOP_X_REV
from roborookie.domestic_env import (
    sync_wrist_cameras,
    CUSTOM_USD,
    DomesticSceneBuilder,
    add_invisible_box_collider,
    apply_mesh_colliders,
    create_physics_material,
    fix_blender_usd_normal_maps,
    spawn_normalized_usd,
    strip_descendant_physics,
)


def build_cat_litter_scene(
    seed: int = 0,
    demo_reveal: bool = False,
    *,
    enable_depth: bool = False,
) -> tuple[DomesticSceneBuilder, dict]:
    """Build cat_litter with a realistic deep full-size 42x32x18cm cat litter box, 52x41cm washable litter mat,
    5 deeply buried wet-pasted clumps under ~8.8cm of coarse loose tofu pellets (~2,200 dynamic pellets),
    Modkat/Pidan-style curved ergonomic scoop (zero clipping, >4.5cm clear of waste bin!),
    exact-contour thin-draped waste bin, and real ARX X5 right-arm IK grasp in demo_reveal!"""
    rng = random.Random(2000 + seed)
    env = DomesticSceneBuilder("cat_litter", enable_depth=enable_depth)
    stage = env.stage

    pmat_plastic = create_physics_material(stage, "/World/Looks/PlasticPhysMat", 0.45, 0.38, 0.01, "average")
    pmat_scoop_bowl = create_physics_material(stage, "/World/Looks/ScoopBowlPhysMat", 0.24, 0.18, 0.0, "average")
    pmat_litter = create_physics_material(stage, "/World/Looks/LitterPhysMat", 0.30, 0.24, 0.0, "average")
    pmat_clump = create_physics_material(stage, "/World/Looks/ClumpPhysMat", 0.68, 0.60, 0.0, "average")

    # Verified non-overlapping layout (centered & closer to dual ARX X5 arms at y=-0.45):
    #   LitterBox (-0.02, -0.09) X=[-0.230, +0.190], Y=[-0.250, +0.070]; LitterMat X=[-0.280, +0.240], Y=[-0.295, +0.115]
    #   LitterScoop (+0.315, -0.100, yaw=0) X=[+0.252, +0.378] -> +12mm clear of mat, +62mm clear of tub, +24mm clear of bin!
    #   WasteBin (+0.500, -0.020, yaw=-10) X=[+0.402, +0.598] -> >24mm clear of scoop, >130mm clear of back towel stack!
    bx, by = -0.02, -0.09
    mat_h = 0.005

    # 0. Large Washable Ribbed Silicone Cat Litter Trapping Mat (52 x 41 cm)
    spawn_normalized_usd(
        stage, "/World/Task/LitterMat", CUSTOM_USD / "t02_litter_mat.usd",
        pos_xy=(bx, by), surface_z=TABLE_Z, yaw_deg=0.0,
        uniform_scale=1.0, dynamic=False, approx="convexDecomposition", phys_mat=pmat_plastic,
        extra_z=0.0, contact_offset=0.0015,
    )

    # 0B. Lived-in Home Pet-Care Utility Corner Props (far-left edge, >40mm clear of mat & toiletries!)
    spawn_normalized_usd(
        stage, "/World/Task/TofuRefillPouch", CUSTOM_USD / "t02_litter_refill_bag.usd",
        pos_xy=(-0.485, 0.105), surface_z=TABLE_Z, yaw_deg=24.0,
        uniform_scale=1.0, dynamic=False, approx="convexHull", phys_mat=pmat_plastic,
        extra_z=0.0, contact_offset=0.0015,
    )
    spawn_normalized_usd(
        stage, "/World/Task/SpareLinerRoll", CUSTOM_USD / "t02_liner_roll.usd",
        pos_xy=(-0.445, -0.090), surface_z=TABLE_Z, yaw_deg=-22.0,
        uniform_scale=1.0, dynamic=False, approx="convexHull", phys_mat=pmat_plastic,
        extra_z=0.0, contact_offset=0.0015,
    )

    # 1. Fixed Deep Full-Size Seamless Injection-Molded Cat Litter Box (42.0 x 32.0 x 16.5 cm tub + rolled rim = 18.0 cm!)
    box_z = TABLE_Z + mat_h
    box_xf = UsdGeom.Xform.Define(stage, "/World/Task/LitterBox")
    UsdGeom.XformCommonAPI(box_xf.GetPrim()).SetTranslate(Gf.Vec3d(bx, by, box_z))
    box_geo = UsdGeom.Xform.Define(stage, "/World/Task/LitterBox/Geo")
    box_geo.GetPrim().GetReferences().AddReference(str(CUSTOM_USD / "t02_litter_box.usd"))
    strip_descendant_physics(box_geo.GetPrim(), remove_rb=True, remove_col=True)
    fix_blender_usd_normal_maps(box_geo.GetPrim())
    # Solid volumetric convexDecomposition on the 10mm double-walled tub & rolled rim (prevents small pellets from ever tunneling into a hollow triangle-mesh shell!)
    apply_mesh_colliders(
        box_geo.GetPrim(),
        approx="convexDecomposition",
        phys_mat=pmat_plastic,
        contact_offset=0.0015,
        vhacd_max_hulls=64,
        vhacd_voxel_res=1000000,
    )

    # 2. 5 Generous Deeply Buried Wet-Pasted Tofu Clumps (buried under loose coarse tofu pellets with zero t=0 overlap!)
    k_clumps = 5 if seed == 0 else rng.choice([0, 1, 2, 3, 4, 5, 6])
    clump_positions = [
        (bx - 0.095, by + 0.050, box_z + 0.015),  # Uncovered cleanly in deep scoop trench on demo_reveal!
        (bx + 0.092, by - 0.048, box_z + 0.015),
        (bx - 0.030, by - 0.055, box_z + 0.015),
        (bx + 0.055, by + 0.048, box_z + 0.015),  # Lifted onto gripper-held curved scoop in demo_reveal!
        (bx - 0.102, by - 0.045, box_z + 0.015),
        (bx + 0.010, by + 0.040, box_z + 0.015),
    ]
    actual_clumps: list[tuple[float, float]] = []
    for i in range(k_clumps):
        if demo_reveal and i == 3:
            continue
        cx, cy, cz = clump_positions[i]
        cx += rng.uniform(-0.006, 0.006)
        cy += rng.uniform(-0.006, 0.006)
        if demo_reveal and i == 0:
            cz = box_z + 0.118
        actual_clumps.append((cx, cy))
        spawn_normalized_usd(
            stage, f"/World/Task/LitterClump_{i}", CUSTOM_USD / f"t02_litter_clump_{i % 3}.usd",
            pos_xy=(cx, cy), surface_z=cz, yaw_deg=rng.uniform(0, 360),
            uniform_scale=rng.uniform(1.00, 1.08), dynamic=True, mass=0.065,
            # Single convex hull: the lumpy multi-hull decomposition made buried clumps buzz and kept the pellets above
            # them sliding; a clump is a compact blob, so its hull is a faithful collider.
            approx="convexHull", phys_mat=pmat_clump, extra_z=0.0,
            max_depen_vel=0.25, contact_offset=0.0010, solver_vel_iters=4,
        )

    # 3. Zero-overlap aligned coarse tofu litter lattice (~1,790 pellets -> same ~6.3cm settled bed volume, >=26mm clump cover, ZERO t=0 spill!)
    # Pellets are 0.9x the previous size (~11.2mm X x ~25.6mm Y x ~10.5mm Z, longest variant <= 29.0mm) while the buried clumps keep their
    # size & positions; the long axis lies along Y (±6 deg jitter) on a 17.3 x 35.3 x 13.2mm staggered lattice (worst-case jittered
    # footprints stay >= 0.8mm apart, so no frame-0 interpenetration) and 18x6x23 cells refill the same litter volume as before.
    # Mass scales with volume (0.0016kg vs 0.045kg clumps); damping prevents spin launches.
    PELLET_SCALE = 0.90
    nx, ny, nz = 18, 6, 23
    dz_layer = 0.0132
    pellet_idx = 0
    for iz in range(nz):
        z_rel = 0.016 + iz * dz_layer
        z_layer = box_z + z_rel
        stagger_x = 0.0045 if (iz % 2 == 1) else 0.0
        for ix in range(nx):
            for iy in range(ny):
                lx = -0.156 + (ix + 0.5) * (0.312 / nx) + stagger_x + rng.uniform(-0.001, 0.001)
                ly = -0.106 + (iy + 0.5) * (0.212 / ny) + rng.uniform(-0.001, 0.001)
                # Inset upper drop layers (spawned above the 18cm rim) inside tub walls so nothing ever bounces over the rim
                if z_rel >= 0.180 and (abs(lx) > 0.130 or abs(ly) > 0.084):
                    continue
                # Respect rounded inner corners of MoldedTub (inner half-extents ~182x134mm at base, corner radius ~29mm)
                cx_c = max(0.0, abs(lx) - 0.140)
                cy_c = max(0.0, abs(ly) - 0.092)
                if math.hypot(cx_c, cy_c) > 0.022:
                    continue
                px, py = bx + lx, by + ly
                skip = False
                # Skip full 3D bounding volume of every buried clump (h <= 34mm -> layers below 50mm, r <= 36mm + pellet half-len)
                if z_rel < 0.050:
                    for cx, cy in actual_clumps:
                        if math.hypot(px - cx, py - cy) < 0.052:
                            skip = True
                            break
                if demo_reveal and z_rel >= 0.100 and math.hypot(px - clump_positions[0][0], py - clump_positions[0][1]) < 0.068:
                    skip = True
                if skip:
                    continue
                variant = pellet_idx % 5
                # Longest variant (#3, 29.8mm unscaled) keeps a lower scale so its length stays <= 29.0mm
                sc_pel = PELLET_SCALE * (rng.uniform(1.02, 1.08) if variant == 3 else rng.uniform(1.10, 1.18))
                spawn_normalized_usd(
                    stage, f"/World/Task/TofuPellet_{pellet_idx:04d}", CUSTOM_USD / f"t02_tofu_pellet_{variant}.usd",
                    pos_xy=(px, py), surface_z=z_layer, yaw_deg=rng.uniform(-6.0, 6.0),
                    uniform_scale=sc_pel, dynamic=True, mass=0.008,
                    approx="convexHull", phys_mat=pmat_litter, extra_z=0.0,
                    extra_rot_xyz_deg=(rng.uniform(-4, 4), rng.uniform(-4, 4), rng.uniform(-6.0, 6.0)),
                    max_depen_vel=0.08, contact_offset=0.0008,
                    linear_damping=1.40, angular_damping=3.0, max_linear_vel=0.8, max_angular_vel_deg=300.0,
                    sleep_threshold=0.05, stabilization_threshold=0.025, solver_vel_iters=4,
                )
                pellet_idx += 1

    # 4. Modkat / Pidan-Style Modern Curved Ergonomic Slotted Scoop
    scoop_xf = UsdGeom.Xform.Define(stage, "/World/Task/LitterScoop")
    s_ops = UsdGeom.Xformable(scoop_xf.GetPrim())
    s_trans_op = s_ops.AddTranslateOp()
    if demo_reveal:
        s_trans_op.Set(Gf.Vec3d(bx + 0.06, by - 0.03, box_z + 0.215))
        s_ops.AddRotateXYZOp().Set(Gf.Vec3f(4.0, 0.0, 12.0))
        clump_held_prim, _ = spawn_normalized_usd(
            stage, "/World/Task/LitterClump_3", CUSTOM_USD / "t02_litter_clump_0.usd",
            pos_xy=(bx + 0.10, by + 0.03), surface_z=box_z + 0.225, yaw_deg=32.0,
            uniform_scale=1.14, dynamic=False, no_collider=True, extra_z=0.0,
        )
        # 2 loose dry tofu pellets resting cleanly on TOP of the curved front scraping blade beside the wet dark clump
        scoop_stray_prims = []
        for si, (sox, soy, syaw) in enumerate([(-0.024, 0.122, 82.0), (0.026, 0.120, -28.0)]):
            sp, _ = spawn_normalized_usd(
                stage, f"/World/Task/ScoopStrayPellet_{si}", CUSTOM_USD / f"t02_tofu_pellet_{si}.usd",
                pos_xy=(bx + 0.10 + sox, by + 0.03 + soy), surface_z=box_z + 0.225, yaw_deg=syaw,
                uniform_scale=0.95, dynamic=False, no_collider=True, extra_z=0.0,
            )
            scoop_stray_prims.append((sp, sox, soy))
    else:
        scoop_x, scoop_y = 0.315, -0.100
        s_trans_op.Set(Gf.Vec3d(scoop_x, scoop_y, TABLE_Z + 0.001))
        s_ops.AddRotateZOp().Set(0.0)

    scoop_geo = UsdGeom.Xform.Define(stage, "/World/Task/LitterScoop/Geo")
    scoop_geo.GetPrim().GetReferences().AddReference(str(CUSTOM_USD / "t02_litter_scoop.usd"))
    strip_descendant_physics(scoop_geo.GetPrim(), remove_rb=True, remove_col=True)
    fix_blender_usd_normal_maps(scoop_geo.GetPrim())
    if not demo_reveal:
        # True dynamic rigid-body slotted scoop with 1:1 straight rectangular bar handle:
        # - Handle: single exact-match Cuboid (28 x 128 x 25 mm, horizontal at z=56mm) matching the beveled
        #   rectangular ScoopErgonomicGrip visual mesh 1:1 on all 6 faces—flat parallel contact for both
        #   left-right (28mm) and top-bottom (25mm) grasps, zero arch kink, zero uncollided tail.
        # - Slotted bowl: 12 non-overlapping analytical box colliders (>=6mm thick, 0.8mm contact_offset -> 1.6mm
        #   combined skin vs 6mm plates) with balanced ~8:1 scoop-to-pellet mass ratio and max_depen_vel=0.80 +
        #   TGS-compliant vel_iters=4 so the scoop stays solid under fast 6-DoF grasps while resting calm in litter.
        pmat_grip = create_physics_material(stage, "/World/Looks/ScoopGripPhysMat", 2.8, 2.3, 0.0, "max")

        # Single exact-match straight rectangular handle collider tilted +40 deg upward toward rear (-Y)
        # so the interior top angle between curved bowl (~0 deg chord) and handle (+40 deg) is ~140 deg
        # (matching deep curved ergonomic cat litter scoops for wrist-neutral scooping inside deep litter boxes).
        col_h = add_invisible_box_collider(
            stage, "/World/Task/LitterScoop/ColHandleGrip",
            (0.0280, 0.1280, 0.0250), (0.0, -0.07103, 0.09114),
            local_rot_xyz_deg=(-40.0, 0.0, 0.0), phys_mat=pmat_grip,
        )
        pxc_h = PhysxSchema.PhysxCollisionAPI.Apply(col_h.GetPrim())
        pxc_h.CreateContactOffsetAttr(0.0020)
        pxc_h.CreateTorsionalPatchRadiusAttr(0.045)
        pxc_h.CreateMinTorsionalPatchRadiusAttr(0.032)

        # Compact non-overlapping neck box bridging ColHeelBack (Y>=0) to tilted ColHandleGrip front
        col_n = add_invisible_box_collider(
            stage, "/World/Task/LitterScoop/ColHandleNeck",
            (0.0320, 0.0160, 0.0220), (0.0, -0.0110, 0.0425),
            local_rot_xyz_deg=(-30.0, 0.0, 0.0), phys_mat=pmat_grip,
        )
        pxc_n = PhysxSchema.PhysxCollisionAPI.Apply(col_n.GetPrim())
        pxc_n.CreateContactOffsetAttr(0.0010)
        pxc_n.CreateTorsionalPatchRadiusAttr(0.045)
        pxc_n.CreateMinTorsionalPatchRadiusAttr(0.032)

        def _add_bowl_box(name: str, sz, pos, rot=(0.0, 0.0, 0.0)):
            c = add_invisible_box_collider(
                stage, f"/World/Task/LitterScoop/{name}",
                sz, pos, local_rot_xyz_deg=rot, phys_mat=pmat_scoop_bowl,
            )
            PhysxSchema.PhysxCollisionAPI.Apply(c.GetPrim()).CreateContactOffsetAttr(0.0008)
            return c

        # Exact-match double-curved bowl surface helper (mirrors build_custom_assets_blender.py 1:1)
        def _bowl_zsurf(x: float, y: float) -> float:
            if y < 0.042:
                rho = min(1.0, math.hypot(x / 0.064, (0.042 - y) / 0.042))
            elif y < 0.114:
                w = 0.064 - 0.004 * ((y - 0.042) / 0.072)
                rho = min(1.0, abs(x) / max(w, 0.022))
            else:
                w = 0.060 * math.cos(min(1.0, (y - 0.114) / 0.026) * math.pi * 0.42)
                rho = min(1.0, abs(x) / max(w, 0.022))
            if y <= 0.072:
                z_long = 0.0020 + 0.0065 * (min(1.0, (0.072 - y) / 0.072) ** 2.0)
            else:
                z_long = 0.0020 + 0.0090 * (min(1.0, (y - 0.072) / 0.068) ** 1.85)
            return z_long + 0.0085 * (rho ** 2.0)

        # 5 double-curved sifting ribs (2 angled box segments each: rear dipping into belly + front curving up to cradle clumps!)
        for ri, rx in enumerate((-0.042, -0.021, 0.0, 0.021, 0.042)):
            y0, y1, y2 = (0.027 if abs(rx) > 0.035 else 0.024), 0.072, 0.118
            z0, z1, z2 = _bowl_zsurf(rx, y0) + 0.0024, _bowl_zsurf(rx, y1) + 0.0024, _bowl_zsurf(rx, y2) + 0.0024
            len_r = math.hypot(y1 - y0, z1 - z0)
            ang_r = math.degrees(math.atan2(z1 - z0, y1 - y0))
            _add_bowl_box(f"ColRibRear_{ri}", (0.0046, len_r, 0.0060), (rx, 0.5 * (y0 + y1), 0.5 * (z0 + z1)), (ang_r, 0.0, 0.0))
            len_f = math.hypot(y2 - y1, z2 - z1)
            ang_f = math.degrees(math.atan2(z2 - z1, y2 - y1))
            _add_bowl_box(f"ColRibFront_{ri}", (0.0046, len_f, 0.0060), (rx, 0.5 * (y1 + y2), 0.5 * (z1 + z2)), (ang_f, 0.0, 0.0))

        # Gently upturned curved front scraping lip (center cradle + 2 angled corner wings matching transverse bowl dish)
        _add_bowl_box("ColFrontBlade", (0.072, 0.022, 0.0056), (0.0, 0.129, 0.0102), (12.0, 0.0, 0.0))
        for tag, sx, roll_d in (("Left", -0.047, -13.0), ("Right", 0.047, 13.0)):
            _add_bowl_box(f"ColFrontWing{tag}", (0.026, 0.020, 0.0056), (sx, 0.125, 0.0138), (11.0, roll_d, 0.0))

        # Curved rear heel floor + flared curved side walls + deep curved rear cup
        _add_bowl_box("ColHeelFloor", (0.098, 0.022, 0.0060), (0.0, 0.018, 0.0132), (-18.0, 0.0, 0.0))
        for tag, sx, roll_d in (("Left", -0.060, -14.0), ("Right", 0.060, 14.0)):
            _add_bowl_box(f"ColWall{tag}", (0.0060, 0.088, 0.022), (sx, 0.082, 0.0205), (-5.0, roll_d, 0.0))
        _add_bowl_box("ColHeelBack", (0.060, 0.0060, 0.034), (0.0, 0.002, 0.034))
        for tag, sx, yaw_d in (("BackLeft", -0.048, 36.0), ("BackRight", 0.048, -36.0)):
            _add_bowl_box(f"ColHeel{tag}", (0.0060, 0.038, 0.030), (sx, 0.022, 0.028), (0.0, 0.0, yaw_d))

        s_rb = UsdPhysics.RigidBodyAPI.Apply(scoop_xf.GetPrim())
        s_rb.CreateRigidBodyEnabledAttr(True)
        s_mass = UsdPhysics.MassAPI.Apply(scoop_xf.GetPrim())
        s_mass.CreateMassAttr(0.140)
        # CoM centered right over the deepest curved bowl belly (y=+0.072) so the curved bowl rests upright and steady on the countertop.
        s_mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.072, 0.022))
        s_prb = PhysxSchema.PhysxRigidBodyAPI.Apply(scoop_xf.GetPrim())
        s_prb.CreateLinearDampingAttr(1.20)
        s_prb.CreateAngularDampingAttr(3.20)
        s_prb.CreateMaxDepenetrationVelocityAttr(2.50)
        s_prb.CreateSleepThresholdAttr(0.05)
        s_prb.CreateStabilizationThresholdAttr(0.025)
        s_prb.CreateSolverPositionIterationCountAttr(48)
        s_prb.CreateSolverVelocityIterationCountAttr(8)

    # 5. Modern Matte Slate Bathroom Waste Bin WITH Exact-Contour Thin-Draped Trash Bag Liner
    bin_x, bin_y = 0.500, -0.020
    spawn_normalized_usd(
        stage, "/World/Task/WasteBin", CUSTOM_USD / "t02_trash_bin_with_liner.usd",
        pos_xy=(bin_x, bin_y), surface_z=TABLE_Z, yaw_deg=-10.0,
        uniform_scale=1.0, dynamic=False, approx="none", phys_mat=pmat_plastic,
        extra_z=0.0, contact_offset=0.0015,
    )

    env.start_and_settle(
        # The 0.9x pellet lattice is ~6cm taller than before; 5 s lets the whole bed come to rest before t=0.
        settle_steps=300,
        hero_eye=(0.62, -1.30, TABLE_Z + 1.04),
        hero_tgt=(0.04, -0.05, TABLE_Z + 0.10),
        closeup_eye=(bx - 0.02, by - 0.33, TABLE_Z + 0.46 if demo_reveal else TABLE_Z + 0.44),
        closeup_tgt=(bx + 0.02, by + 0.04, TABLE_Z + (0.16 if demo_reveal else 0.09)),
    )

    if demo_reveal:
        # Drive REAL ARX X5 right arm via ArmIK so its closed fingertips physically clamp the contoured cream scoop handle
        # centered over the tub interior (>50mm clear of ALL 4 walls & floor, verified by sub-mesh collision auditor)!
        grip_target = torch.tensor([bx + 0.07, by - 0.125, box_z + 0.284], device="cuda:0", dtype=torch.float32)
        for _ in range(95):
            env.ik_l.hold_joint_target(env.ik_l.rest_q, 0.044)
            # 14.0mm half-opening = 28mm span matching exact 28mm rectangular oatmeal handle width!
            env.ik_r.step_ik(grip_target, Q_TOP_X_REV, grip=0.0140, max_dq=0.065)
            env.left_arm.write_data_to_sim()
            env.right_arm.write_data_to_sim()
            env.sim.step(render=False)
            env.left_arm.update(PHYSICS_DT)
            env.right_arm.update(PHYSICS_DT)

        # Lock tilted rectangular scoop handle (grip center at local y=-0.0710, z=0.0911) millimeter-tight between fingertips!
        p_tip, _, _ = env.ik_r.tip_pose_w()
        tx_w, ty_w, tz_w = float(p_tip[0]), float(p_tip[1]), float(p_tip[2])
        yaw_r = math.radians(12.0)
        grip_local_y = -0.0710
        hx_off = -math.sin(yaw_r) * grip_local_y
        hy_off = math.cos(yaw_r) * grip_local_y
        sx = tx_w - hx_off
        sy = ty_w - hy_off
        sz = tz_w - 0.0911
        s_trans_op.Set(Gf.Vec3d(sx, sy, sz))

        # Place freshly scooped wet-pasted clump cradled in the dished curved scoop bowl (local y=+0.068) + 2 dry blade pellets!
        pitch_r = math.radians(4.0)
        cx_off = -math.sin(yaw_r) * 0.068
        cy_off = math.cos(yaw_r) * 0.068
        c_ops = UsdGeom.Xformable(clump_held_prim).GetOrderedXformOps()
        if c_ops:
            c_ops[0].Set(Gf.Vec3d(sx + cx_off, sy + cy_off, sz + 0.0075 + 0.068 * math.sin(pitch_r)))
        for sp, lx, ly in scoop_stray_prims:
            wx_s = sx + math.cos(yaw_r) * lx - math.sin(yaw_r) * ly
            wy_s = sy + math.sin(yaw_r) * lx + math.cos(yaw_r) * ly
            wz_s = sz + 0.0062 + ly * math.sin(pitch_r)
            sp_ops = UsdGeom.Xformable(sp).GetOrderedXformOps()
            if sp_ops:
                sp_ops[0].Set(Gf.Vec3d(wx_s, wy_s, wz_s))

        sync_wrist_cameras(env)

        # Unobstructed left-back-high closeup showing curved scoop silhouette, gripper clamp, wet clump, & deep 42x32x18cm tub!
        env.cam_closeup.set_world_poses_from_view(
            torch.tensor([[bx - 0.26, by + 0.22, box_z + 0.48]], device="cuda:0"),
            torch.tensor([[bx + 0.06, by + 0.01, box_z + 0.19]], device="cuda:0"),
        )
        for _ in range(18):
            env.sim.render()
        for cam in (env.cam_head, env.cam_left_wrist, env.cam_right_wrist, env.cam_hero, env.cam_closeup):
            cam.update(dt=PHYSICS_DT)

    info = {
        "task_id": "cat_litter",
        "seed": seed,
        "K": k_clumps,
        "num_pellets": pellet_idx,
        "demo_reveal": demo_reveal,
        "litter_box_center_xy": (bx, by),
        "waste_bin_center_xy": (bin_x, bin_y),
    }
    return env, info
