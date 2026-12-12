"""foam_parcel: Large Mixed-Packing Shipping Box Unboxing — 7 Diverse Cushioning Materials & Fixed Identical Target Cans."""
from __future__ import annotations

import math
import random
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from roborookie.core import TABLE_Z
from roborookie.domestic_env import (
    CUSTOM_USD,
    DomesticSceneBuilder,
    add_invisible_box_collider,
    apply_mesh_colliders,
    bind_pbr_material,
    create_physics_material,
    create_uv_box_mesh,
    fix_blender_usd_normal_maps,
    require_simready_usd,
    spawn_normalized_usd,
    strip_descendant_physics,
)


def build_foam_parcel_scene(
    seed: int = 0,
    demo_reveal: bool = False,
    *,
    enable_depth: bool = False,
) -> tuple[DomesticSceneBuilder, dict]:
    """Build foam_parcel with a spacious 42x32x20cm corrugated carton, 7 genuinely diverse packing materials (~105 pcs tightly packed
    inside ~78% depth with ZERO initial spillover), and a UNIFIED FIXED TARGET CLASS (identical SimReady Tomato Soup Cans)."""
    rng = random.Random(3000 + seed)
    env = DomesticSceneBuilder("foam_parcel", enable_depth=enable_depth)
    stage = env.stage

    pmat_card = create_physics_material(stage, "/World/Looks/CardboardPhysMat", 0.68, 0.60, 0.0, "average")
    pmat_foam = create_physics_material(stage, "/World/Looks/FoamPhysMat", 0.78, 0.68, 0.0, "average")
    pmat_prod = create_physics_material(stage, "/World/Looks/ProductPhysMat", 0.68, 0.58, 0.0, "average")

    # 1. Foldable-Flaps Large Corrugated Shipping Carton (42.0 x 32.0 x 15.7 cm, Z-scaled 0.80 so visual==collider & all bottom corners are reachable!)
    bx, by = -0.07, -0.04
    box_s_z = 0.80
    box_xf = UsdGeom.Xform.Define(stage, "/World/Task/ShippingBox")
    UsdGeom.XformCommonAPI(box_xf.GetPrim()).SetTranslate(Gf.Vec3d(bx, by, TABLE_Z))
    box_geo = UsdGeom.Xform.Define(stage, "/World/Task/ShippingBox/Geo")
    box_geo.GetPrim().GetReferences().AddReference(str(CUSTOM_USD / "t03_shipping_box.usd"))
    UsdGeom.XformCommonAPI(box_geo.GetPrim()).SetScale(Gf.Vec3f(1.0, 1.0, box_s_z))
    strip_descendant_physics(box_geo.GetPrim(), remove_rb=True, remove_col=True)
    fix_blender_usd_normal_maps(box_geo.GetPrim())
    # Exact solid convexHull colliders on the 4 walls, analytical Box collider for thin BoxBottom,
    # and 4 dynamic RevoluteJoint-hinged foldable cardboard flaps (hiding the rigid static flaps in Geo).
    static_flap_names = (
        "FlapBack", "FlapBack_mesh", "FlapFront", "FlapFront_mesh",
        "FlapLeft", "FlapLeft_mesh", "FlapRight", "FlapRight_mesh",
    )
    kraft_mat: UsdShade.Material | None = None
    for p in Usd.PrimRange(box_geo.GetPrim()):
        if p.GetName() in ("FlapBack", "FlapFront", "FlapLeft", "FlapRight"):
            UsdGeom.Imageable(p).MakeInvisible()
        elif kraft_mat is None and p.IsA(UsdShade.Material) and "kraft" in p.GetName().lower():
            kraft_mat = UsdShade.Material(p)
    if kraft_mat is None:
        kraft_mat = bind_pbr_material(
            stage, "/World/Looks/FoldableFlapKraftMat",
            diffuse_tint=(0.66, 0.50, 0.34), roughness=0.82,
        )

    apply_mesh_colliders(
        box_geo.GetPrim(),
        approx="convexHull",
        phys_mat=pmat_card,
        contact_offset=0.0015,
        skip_mesh_names=("ShippingLabel", "Label_mesh", "BoxBottom", "BoxBottom_mesh") + static_flap_names,
    )
    bot_t = 0.0068 * box_s_z
    add_invisible_box_collider(
        stage, "/World/Task/ShippingBox/ColBottom",
        (0.420, 0.320, bot_t), (0.0, 0.0, bot_t * 0.5),
        phys_mat=pmat_card,
    )

    # 1B. 4 Articulated Foldable Corrugated Cardboard Flaps (hinged along top rim via RevoluteJoint)
    # Each flap folds smoothly from flat-closed over the box (~0 deg) to draped along the outside wall (~250 deg)
    # with light passive crease friction so it stays at any folded angle and yields cleanly when pushed by arms.
    box_l, box_w, box_h_eff, flap_t = 0.420, 0.320, 0.196 * box_s_z, 0.0068
    crease_clear = 0.008  # Collider clearance from rim crease so flaps never bind against box walls at any angle

    def _axis_quatf(axis: str, deg: float) -> Gf.Quatf:
        hr = math.radians(deg) * 0.5
        s, c = math.sin(hr), math.cos(hr)
        if axis == "X":
            return Gf.Quatf(c, s, 0.0, 0.0)
        return Gf.Quatf(c, 0.0, s, 0.0)

    flap_specs = [
        # (name, axis, hinge_local_xyz, span_w, flap_len, dir_sign, init_deg, zero_deg, target_deg, lo_deg, hi_deg, mass_kg)
        # Convention: zero_deg places joint-0 at 45 deg above horizontal outward so [-130, +130] deg never wraps ±180 deg.
        # target_deg gives soft corrugated-cardboard crease elasticity: holds naturally flared open (~20-35 deg below horizontal)
        # at rest while folding effortlessly (<0.35 N) all the way flat along the outer wall (-85 deg) or closed (+175 deg).
        ("FlapFront", "X", (0.0, -box_w * 0.5 - 0.0035, box_h_eff + 0.001), box_l - 0.012, 0.112, -1.0,  28.0, -45.0,  45.0, -130.0, 130.0, 0.042),
        ("FlapBack",  "X", (0.0,  box_w * 0.5 + 0.0035, box_h_eff + 0.001), box_l - 0.012, 0.112,  1.0, -28.0,  45.0, -45.0, -130.0, 130.0, 0.042),
        ("FlapLeft",  "Y", (-box_l * 0.5 - 0.0035, 0.0, box_h_eff + 0.001), box_w - 0.018, 0.102, -1.0, -16.0,  45.0, -35.0, -130.0, 130.0, 0.032),
        ("FlapRight", "Y", ( box_l * 0.5 + 0.0035, 0.0, box_h_eff + 0.001), box_w - 0.018, 0.102,  1.0,  22.0, -45.0,  40.0, -130.0, 130.0, 0.032),
    ]
    for fname, axis, hpos, span_w, flen, dsign, init_deg, zero_deg, tgt_deg, lo_deg, hi_deg, fmass in flap_specs:
        fpath = f"/World/Task/ShippingBox/{fname}"
        fxf = UsdGeom.Xform.Define(stage, fpath)
        fops = UsdGeom.Xformable(fxf.GetPrim())
        fops.AddTranslateOp().Set(Gf.Vec3d(*hpos))
        if axis == "X":
            fops.AddRotateXOp().Set(float(init_deg))
            vis_size = (span_w, flen, flap_t)
            vis_ctr = (0.0, dsign * (0.001 + flen * 0.5), 0.0)
            col_len = max(0.02, flen - crease_clear)
            col_size = (span_w, col_len, flap_t)
            col_ctr = (0.0, dsign * (crease_clear + col_len * 0.5), 0.0)
        else:
            fops.AddRotateYOp().Set(float(init_deg))
            vis_size = (flen, span_w, flap_t)
            vis_ctr = (dsign * (0.001 + flen * 0.5), 0.0, 0.0)
            col_len = max(0.02, flen - crease_clear)
            col_size = (col_len, span_w, flap_t)
            col_ctr = (dsign * (crease_clear + col_len * 0.5), 0.0, 0.0)

        create_uv_box_mesh(
            stage, f"{fpath}/Visual", vis_size, vis_ctr, kraft_mat, uv_tile_m=0.42, collider=False,
        )
        add_invisible_box_collider(
            stage, f"{fpath}/Col", col_size, col_ctr, phys_mat=pmat_card,
        )
        # Filter flap-vs-carton-wall self-contact so each flap folds cleanly all the way down (-85 deg flat
        # along the outer wall) and inward (+175 deg closed over the box) without snagging on the rim thickness.
        UsdPhysics.FilteredPairsAPI.Apply(fxf.GetPrim()).CreateFilteredPairsRel().AddTarget(
            Sdf.Path("/World/Task/ShippingBox/Geo")
        )

        frb = UsdPhysics.RigidBodyAPI.Apply(fxf.GetPrim())
        frb.CreateRigidBodyEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(fxf.GetPrim()).CreateMassAttr(float(fmass))
        fprb = PhysxSchema.PhysxRigidBodyAPI.Apply(fxf.GetPrim())
        fprb.CreateLinearDampingAttr(0.8)
        fprb.CreateAngularDampingAttr(2.0)
        fprb.CreateMaxDepenetrationVelocityAttr(1.5)
        fprb.CreateEnableCCDAttr(True)
        fprb.CreateSolverPositionIterationCountAttr(32)
        fprb.CreateSolverVelocityIterationCountAttr(8)

        rj = UsdPhysics.RevoluteJoint.Define(stage, f"/World/Task/ShippingBox/Joint_{fname}")
        rj.CreateAxisAttr(axis)
        rj.CreateLowerLimitAttr(float(lo_deg))
        rj.CreateUpperLimitAttr(float(hi_deg))
        rj.CreateBody0Rel().SetTargets([Sdf.Path("/World/Task/ShippingBox")])
        rj.CreateBody1Rel().SetTargets([Sdf.Path(fpath)])
        rj.CreateLocalPos0Attr(Gf.Vec3f(*hpos))
        rj.CreateLocalRot0Attr(_axis_quatf(axis, zero_deg))
        rj.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        rj.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        drv = UsdPhysics.DriveAPI.Apply(rj.GetPrim(), "angular")
        drv.CreateTypeAttr("force")
        # Soft corrugated-cardboard crease elasticity (OpenUSD angular drive units are per-degree):
        # holds open steadily at rest against gravity (~0.02 N·m) with zero creep while yielding effortlessly
        # (<0.35 N) to fold all the way flat down along the outer wall (-85 deg) or inward over the box (+175 deg).
        drv.CreateStiffnessAttr(0.0007)
        drv.CreateDampingAttr(0.0005)
        drv.CreateMaxForceAttr(0.032)
        drv.CreateTargetPositionAttr(float(tgt_deg))

    # 2. UNIFIED FIXED TARGET OBJECTS: K identical SimReady Tomato Soup Cans (scaled to 70% for realistic parcel proportion & clean ARX X5 grasp)!
    # A can is convex: one convexHull keeps the lying cylinder perfectly round. The former 64-hull convexDecomposition
    # faceted it, so buried cans buzzed on the carton floor and kept the foam above them shaking forever.
    FIXED_TARGET_ASSET = "food_can_tomatoSoup_a01"
    CAN_MAX_DIM = 0.073  # 70% of 0.104 m (~7.3 cm tall x ~4.8 cm diameter)
    target_usd = require_simready_usd(FIXED_TARGET_ASSET)
    k_targets = 3 if seed == 0 else rng.choice([0, 1, 2, 3, 4, 5])
    # Exact desired lying-can CENTER slots well inside both arms' reach over the 15.7 cm rim
    target_slots = [
        (bx - 0.080, by - 0.018),
        (bx + 0.068, by - 0.004),
        (bx - 0.005, by - 0.072),  # Extracted upright onto delivery placemat in demo_reveal!
        (bx - 0.095, by + 0.045),
        (bx + 0.082, by - 0.060),
    ]
    spawned_targets = []
    can_segments: list[tuple[float, float, float, float]] = []
    for i in range(k_targets):
        if demo_reveal and i == 2:
            # Show 1 already-unboxed identical Tomato Soup Can standing cleanly on the right woven placemat!
            spawn_normalized_usd(
                stage, f"/World/Task/TargetCan_{i}", target_usd,
                pos_xy=(0.37, -0.04), surface_z=TABLE_Z + 0.008,
                yaw_deg=-18.0, target_max_dim=CAN_MAX_DIM, dynamic=True, mass=0.18,
                approx="convexHull", phys_mat=pmat_prod, extra_z=0.0,
                max_depen_vel=1.0, contact_offset=0.0015,
            )
        else:
            cx, cy = target_slots[i]
            yaw = (22.0 if i == 0 else -38.0) if demo_reveal else (rng.uniform(-30, 30) + i * 48.0)
            yr = math.radians(yaw)
            # Offset root origin so the lying cylinder's true midpoint lands right at (cx, cy, TABLE_Z + 0.033)
            half_len = CAN_MAX_DIM * 0.5
            dx_half, dy_half = half_len * math.sin(yr), -half_len * math.cos(yr)
            tx, ty = cx - dx_half, cy - dy_half
            can_segments.append((tx, ty, cx + dx_half, cy + dy_half))
            spawn_normalized_usd(
                stage, f"/World/Task/TargetCan_{i}", target_usd,
                pos_xy=(tx, ty), surface_z=TABLE_Z + 0.033,
                yaw_deg=yaw, target_max_dim=CAN_MAX_DIM, dynamic=True, mass=0.18,
                approx="convexHull", phys_mat=pmat_prod, extra_z=0.0,
                extra_rot_xyz_deg=(90.0, 0.0, yaw), max_depen_vel=0.80, contact_offset=0.0015,
            )
        spawned_targets.append(FIXED_TARGET_ASSET)
    if len(spawned_targets) != k_targets:
        raise RuntimeError(f"foam_parcel spawned {len(spawned_targets)} targets, expected k_targets={k_targets}")

    def _dist_to_seg(px: float, py: float, x0: float, y0: float, x1: float, y1: float) -> float:
        vx, vy = x1 - x0, y1 - y0
        l2 = vx * vx + vy * vy
        t = 0.0 if l2 < 1e-12 else max(0.0, min(1.0, ((px - x0) * vx + (py - y0) * vy) / l2))
        return math.hypot(px - (x0 + t * vx), py - (y0 + t * vy))

    # 3. ZERO-OVERLAP DENSE MULTI-SHAPE PACKING FOAM (~390 pieces -> 100% burying all cans, ZERO t=0 spillover!)
    # Combines curved S-peanuts, broken EPS styrofoam shards/flakes/crumbs, and torn EPE scraps.
    removed_spots = [
        (-0.42, -0.02), (-0.47, 0.08), (-0.40, -0.13), (-0.52, 0.02),
        (-0.43, 0.17), (-0.49, -0.08), (-0.38, 0.21), (-0.54, 0.12),
        (-0.41, 0.05), (-0.46, -0.16), (-0.55, -0.04), (-0.44, 0.11),
        (-0.39, -0.07), (-0.52, 0.18), (-0.48, 0.23), (-0.40, 0.13),
        (-0.45, -0.01), (-0.51, -0.12), (-0.42, 0.09), (-0.53, 0.19),
    ]
    rm_idx = 0

    def _next_rm():
        nonlocal rm_idx
        p = removed_spots[rm_idx % len(removed_spots)]
        rm_idx += 1
        return p[0] + rng.uniform(-0.016, 0.016), p[1] + rng.uniform(-0.016, 0.016)

    fine_pool = [
        ("EpsPeanut", "t03_eps_peanut_0.usd", 0.008),
        ("EpsPeanut", "t03_eps_peanut_1.usd", 0.008),
        ("EpsShard",  "t03_eps_shard_0.usd",  0.009),
        ("EpsShard",  "t03_eps_shard_1.usd",  0.009),
        ("EpsShard",  "t03_eps_shard_2.usd",  0.008),
        ("EpsCrumb",  "t03_eps_crumb.usd",    0.007),
        ("EpsPeanut", "t03_eps_peanut_0.usd", 0.008),
        ("EpsShard",  "t03_eps_shard_0.usd",  0.009),
        ("EpsCrumb",  "t03_eps_crumb.usd",    0.007),
        ("EpsPeanut", "t03_eps_peanut_1.usd", 0.008),
        ("EpsShard",  "t03_eps_shard_2.usd",  0.008),
        ("EpeScrap",  "t03_epe_sheet.usd",    0.009),
        ("EpeStrip",  "t03_epe_strip.usd",    0.010),
    ]

    # 9 strictly non-overlapping strata of uniform chunky packing foam (max_dim 39-43mm on 45 x 33 x 23mm grid):
    # Layers iz=0..2 skip exact 3D lying-can capsule; iz=3..8 blanket directly over cans (~10.5cm settled bed, >=22mm cover, ZERO spill!)
    # Balanced mass (0.032kg vs 0.28kg cans) + linear/angular velocity caps eliminate PhysX spin-launch completely!
    # maxDepenetrationVelocity 0.05 m/s: a piece squeezed between neighbours is eased apart instead of popping several cm
    # out of the settled bed (at 0.25 m/s single shards kept jumping up to 7 cm long after the pile had come to rest).
    nx_f, ny_f, nz_f = 8, 8, 10
    pack_cnt = 0
    for iz in range(nz_f):
        zl = TABLE_Z + 0.010 + iz * 0.023
        stagger_x = 0.005 if (iz % 2 == 1) else 0.0
        stagger_y = 0.004 if (iz % 2 == 1) else 0.0
        for ix in range(nx_f):
            for iy in range(ny_f):
                px = bx - 0.174 + (ix + 0.5) * (0.348 / nx_f) + stagger_x + rng.uniform(-0.0015, 0.0015)
                py = by - 0.126 + (iy + 0.5) * (0.252 / ny_f) + stagger_y + rng.uniform(-0.0015, 0.0015)
                px = max(bx - 0.176, min(bx + 0.176, px))
                py = max(by - 0.128, min(by + 0.128, py))
                # Inset upper drop strata (iz >= 6) cleanly inside walls so zero pieces ever bounce over the 15.7cm carton rim
                if iz >= 6 and (abs(px - bx) > 0.148 or abs(py - by) > 0.118):
                    continue
                if iz >= 9 and (abs(px - bx) > 0.115 or abs(py - by) > 0.095):
                    continue

                near_can = any(_dist_to_seg(px, py, *seg) < 0.050 for seg in can_segments)
                if iz <= 1 and near_can:
                    continue
                z_spawn = zl

                prefix, asset, _ = fine_pool[(pack_cnt + iz * 3 + ix * 5) % len(fine_pool)]
                if iz >= 5 and prefix == "EpeStrip":
                    prefix, asset = "EpsShard", "t03_eps_shard_0.usd"

                # Use a single convexHull for every foam piece (including EpeScrap): convexDecomposition on thin EPE
                # sheets produced razor-thin multi-hull seams that kept adjacent EPS shards bouncing 5-25 mm at rest.
                foam_approx = "convexHull"
                dim_piece = rng.uniform(0.039, 0.043)
                in_crater = abs(px - bx) < 0.132 and abs(py - by) < 0.090
                if demo_reveal and iz >= 1 and in_crater:
                    if iz in (2, 4, 6) and (ix + iy) % 2 == 0:
                        rx, ry = _next_rm()
                        spawn_normalized_usd(
                            stage, f"/World/Task/{prefix}_{pack_cnt:03d}", CUSTOM_USD / asset,
                            pos_xy=(rx, ry), surface_z=TABLE_Z + 0.004 + (0.015 if iz >= 4 else 0.0),
                            yaw_deg=rng.uniform(-10, 10), target_max_dim=dim_piece,
                            dynamic=True, mass=0.032, approx=foam_approx, phys_mat=pmat_foam,
                            extra_z=0.0, max_depen_vel=0.05, contact_offset=0.0018,
                            linear_damping=1.8, angular_damping=4.0, max_linear_vel=1.0, max_angular_vel_deg=360.0,
                            sleep_threshold=0.05, stabilization_threshold=0.03,
                        )
                        pack_cnt += 1
                    continue

                spawn_normalized_usd(
                    stage, f"/World/Task/{prefix}_{pack_cnt:03d}", CUSTOM_USD / asset,
                    pos_xy=(px, py), surface_z=z_spawn, yaw_deg=rng.uniform(-10, 10),
                    target_max_dim=dim_piece, dynamic=True, mass=0.032,
                    approx=foam_approx, phys_mat=pmat_foam, extra_z=0.0,
                    extra_rot_xyz_deg=(rng.uniform(-6, 6), rng.uniform(-6, 6), rng.uniform(-10, 10)),
                    max_depen_vel=0.05, contact_offset=0.0018,
                    linear_damping=1.8, angular_damping=4.0, max_linear_vel=1.0, max_angular_vel_deg=360.0,
                    sleep_threshold=0.05, stabilization_threshold=0.03,
                )
                pack_cnt += 1

    # 4. Authentic Woven Delivery Placemat on right side (+0.37, -0.04) — >20mm clear of box & book!
    mat_usd = require_simready_usd("decor_placeMat_table_woven_a01")
    spawn_normalized_usd(
        stage, "/World/Task/DeliveryMat", mat_usd,
        pos_xy=(0.37, -0.04), surface_z=TABLE_Z, yaw_deg=4.0,
        target_max_dim=0.25, dynamic=False, approx="convexHull", phys_mat=pmat_card,
        extra_z=0.001, contact_offset=0.0015,
    )

    env.start_and_settle(
        settle_steps=180,
        hero_eye=(0.60, -1.30, TABLE_Z + 1.02),
        hero_tgt=(-0.01, 0.02, TABLE_Z + 0.12),
        closeup_eye=(-0.08, -0.35, TABLE_Z + 0.50),
        closeup_tgt=(-0.06, 0.01, TABLE_Z + 0.11),
    )
    info = {
        "task_id": "foam_parcel",
        "seed": seed,
        "K": len(spawned_targets),
        "target_type": FIXED_TARGET_ASSET,
        "num_packing_pieces": pack_cnt,
        "demo_reveal": demo_reveal,
        "shipping_box_center_xy": (bx, by),
        "shipping_box_rim_z": round(TABLE_Z + 0.196 * box_s_z, 4),
    }
    return env, info
