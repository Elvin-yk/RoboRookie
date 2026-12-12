"""valet_tokens: Spacious 44x32cm Walnut Valet Tray — 30 Same-Category Diverse Household Items Burying 3D-Stepped Brass Tokens."""
from __future__ import annotations

import math
import random

import numpy as np
from pxr import Gf, UsdGeom

from roborookie.core import TABLE_Z
from roborookie.domestic_env import (
    CUSTOM_USD,
    DomesticSceneBuilder,
    add_invisible_box_collider,
    apply_mesh_colliders,
    create_physics_material,
    fix_blender_usd_normal_maps,
    inspect_usd_meta,
    require_polyhaven_usd,
    require_simready_usd,
    spawn_normalized_usd,
    strip_descendant_physics,
)


def _rot_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """OpenUSD rotateXYZ op as a column-vector matrix: R = Rz @ Ry @ Rx."""
    rx, ry, rz = (math.radians(a) for a in (rx_deg, ry_deg, rz_deg))
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _resting_pose(size_xyz: np.ndarray, yaw_deg: float) -> tuple[tuple[float, float, float], np.ndarray, np.ndarray]:
    """Natural resting rotation + rotated AABB (min, max) of an item whose normalized geometry spans
    x,y in [-s/2, s/2] and z in [0, sz]. Items authored standing on one end (screwdriver, adjustable wrench,
    magnifying glass, taper candle, tall tin) are laid flat, exactly as they would lie in a real tray; squat items
    (alarm clock, duck, jar candle) keep standing."""
    sx, sy, sz = (float(v) for v in size_xyz)
    rx = 90.0 if sz > 1.35 * max(sx, sy) else 0.0
    R = _rot_xyz(rx, 0.0, yaw_deg)
    corners = np.array([[x, y, z] for x in (-sx / 2, sx / 2) for y in (-sy / 2, sy / 2) for z in (0.0, sz)])
    rc = corners @ R.T
    return (rx, 0.0, yaw_deg), rc.min(axis=0), rc.max(axis=0)


def _stack_height(placed, x0: float, x1: float, y0: float, y1: float, floor_z: float) -> float:
    under = [p[4] for p in placed if p[0] < x1 + 0.001 and p[1] > x0 - 0.001 and p[2] < y1 + 0.001 and p[3] > y0 - 0.001]
    return max([floor_z] + under) + 0.0015


def build_valet_tokens_scene(
    seed: int = 0,
    demo_reveal: bool = False,
    *,
    enable_depth: bool = False,
) -> tuple[DomesticSceneBuilder, dict]:
    """Build valet_tokens with a spacious 44x32x6.2cm walnut+green-felt valet tray packed with 30 real household items
    featuring multiple same-category variants (different scissors, tapes, pens/markers, hand tools, glasses, cases/tins)
    deeply burying K=5 thick 3D-stepped antique brass tokens."""
    rng = random.Random(4000 + seed)
    env = DomesticSceneBuilder("valet_tokens", enable_depth=enable_depth)
    stage = env.stage

    pmat_wood = create_physics_material(stage, "/World/Looks/TrayWoodPhysMat", 0.68, 0.58, 0.0, "average")
    pmat_clutter = create_physics_material(stage, "/World/Looks/ClutterPhysMat", 0.65, 0.56, 0.0, "average")
    pmat_tok = create_physics_material(stage, "/World/Looks/TokenPhysMat", 0.78, 0.68, 0.0, "average")

    # 1. Spacious Walnut & Plush Forest-Green Felt Valet Tray (44.0 x 32.0 x 6.2 cm!) at (-0.07, -0.03, TABLE_Z)
    tx, ty = -0.07, -0.03
    tray_xf = UsdGeom.Xform.Define(stage, "/World/Task/ValetTray")
    UsdGeom.XformCommonAPI(tray_xf.GetPrim()).SetTranslate(Gf.Vec3d(tx, ty, TABLE_Z))
    tray_geo = UsdGeom.Xform.Define(stage, "/World/Task/ValetTray/Geo")
    tray_geo.GetPrim().GetReferences().AddReference(str(CUSTOM_USD / "t04_valet_tray.usd"))
    strip_descendant_physics(tray_geo.GetPrim(), remove_rb=True, remove_col=True)
    fix_blender_usd_normal_maps(tray_geo.GetPrim())
    # Exact solid convexHull colliders on the 4 walls & 4 corner pins + rock-solid analytical Box collider for TrayBase+TrayFelt (z=[0.000, 0.013], 0.0mm alignment!)
    # Avoids PhysX degenerate convexHull cooking on the 3mm thin TrayFelt beveled mesh so tokens NEVER sink into the felt!
    apply_mesh_colliders(
        tray_geo.GetPrim(),
        approx="convexHull",
        phys_mat=pmat_wood,
        contact_offset=0.0015,
        skip_mesh_names=("TrayBase", "TrayBase_mesh", "TrayFelt", "TrayFelt_mesh"),
    )
    add_invisible_box_collider(
        stage, "/World/Task/ValetTray/ColFloor",
        (0.440, 0.320, 0.013), (0.0, 0.0, 0.0065),
        phys_mat=pmat_wood,
    )

    # 2. Hidden Thick 3D-Stepped Embossed Antique Brass Tokens (K=5 for seed=0) resting flat on green felt!
    k_tokens = 5 if seed == 0 else rng.choice([0, 1, 2, 3, 4, 5, 6])
    tok_xy = [
        (tx - 0.088, ty - 0.036),  # Revealed cleanly in demo_reveal!
        (tx + 0.025, ty - 0.042),  # Revealed cleanly in demo_reveal!
        (tx - 0.028, ty + 0.024),  # Revealed cleanly in demo_reveal!
        (tx - 0.118, ty + 0.068),
        (tx + 0.108, ty + 0.056),
        (tx + 0.095, ty - 0.072),
    ]
    # Height map of everything already resting in the tray cavity: (x0, x1, y0, y1, z_top). Clutter is stacked onto it
    # item by item so that NOTHING interpenetrates at t=0 (the old fixed 3-layer grid spawned 10-15cm items into each
    # other and left 15cm tools standing on their tips; the pile then kept popping apart for the whole episode).
    placed: list[tuple[float, float, float, float, float]] = []
    tok_r, tok_h = 0.022, 0.0095
    for i in range(k_tokens):
        px, py = tok_xy[i]
        placed.append((px - tok_r, px + tok_r, py - tok_r, py + tok_r, TABLE_Z + 0.0145 + 0.0005 + tok_h))
        spawn_normalized_usd(
            stage, f"/World/Task/BrassToken_{i}", CUSTOM_USD / "t04_brass_token.usd",
            pos_xy=(px, py), surface_z=TABLE_Z + 0.0145, yaw_deg=rng.uniform(0, 360),
            uniform_scale=1.0, dynamic=True, mass=0.055,
            approx="convexHull", phys_mat=pmat_tok, extra_z=0.0005,
            max_depen_vel=0.60, contact_offset=0.0015,
        )

    # 3. 30 REAL HOUSEHOLD CLUTTER ITEMS — Rich Same-Category Multi-Material / Multi-Size Sets!
    # Categories deliberately include multiple visually/materially distinct variants:
    #   - 3 different scissors (plastic-handle, all-metal slim, kitchen shear)
    #   - 6 different pens/markers/pencils (metal pen, plastic pen, thick marker, orange alcohol marker, thin blue, wood pencil)
    #   - 6 different tapes & dispensers (silver duct tape, white medical cloth tape, 2 clear tape rolls, 2 weighted dispensers, tape measure)
    #   - 4 different hand tools (insulated pliers, tongue-groove pliers, adjustable wrench, combination wrench, flathead screwdriver)
    #   - 2 different eyeglasses (modern dark rectangular, vintage round wire)
    #   - 4 different cases/notepads/tins (leather notepad, paper notepad, metal cigarette case, vintage printed tin, marker box)
    # Format: (source, asset_name, max_dim, ox, oy, layer_z, extra_rot_xyz_or_None, shift_on_reveal_xy_or_None)
    clutter_layout = [
        # --- Layer 0: Directly burying tokens & covering bottom of spacious 44x32cm tray ---
        ("sr", "cleaning_sponge_b01",                      0.098, -0.088, -0.038, 0.026, None,              (-0.41, -0.10)),
        ("sr", "stationery_notePad_leather_a01",           0.125,  0.026, -0.044, 0.026, None,              (-0.42,  0.04)),
        ("sr", "decor_book_b05",                           0.115, -0.028,  0.024, 0.026, None,              (-0.38,  0.16)),
        ("sr", "toys_rubiksCube_a01",                      0.060, -0.122,  0.068, 0.026, None,              None),
        ("sr", "utensil_tin_taiwaneseOld_a01",             0.092,  0.110,  0.058, 0.026, None,              None),
        ("sr", "cleaning_barSoap_b01",                     0.088,  0.098, -0.078, 0.026, None,              None),
        # Tapes (same category, 6 different materials/sizes!)
        ("sr", "tool_tape_duct_a02",                       0.092,  0.132, -0.012, 0.024, None,              None),
        ("ph", "medical_tape",                             0.056, -0.142, -0.072, 0.024, None,              None),
        ("sr", "tape_clear_a01",                           0.062, -0.148,  0.010, 0.024, None,              None),
        ("sr", "tape_clear_a02",                           0.078,  0.062,  0.092, 0.024, None,              None),
        ("sr", "tape_dispenser_a02",                       0.095, -0.142,  0.095, 0.024, None,              None),
        ("sr", "tape_dispenser_a03",                       0.082,  0.138,  0.096, 0.024, None,              None),
        # Eyeglasses (2 completely different frame shapes/materials!)
        ("sr", "accessory_eyeglasses_a01",                 0.128, -0.032,  0.096, 0.022, None,              None),
        ("ph", "round_spectacles",                         0.118,  0.048, -0.095, 0.022, None,              None),
        # Scissors (3 distinct variants!)
        ("sr", "utensils_scissors_a01",                    0.145, -0.082,  0.098, 0.022, None,              None),
        ("sr", "stationery_scissors_metal_a01",            0.122,  0.022,  0.076, 0.022, None,              None),
        ("sr", "utensils_scissors_c01",                    0.135, -0.064, -0.096, 0.022, None,              None),
        # Hand tools (4 distinct materials & silhouettes!)
        ("sr", "tool_pliers_a01",                          0.142, -0.138, -0.024, 0.022, None,              None),
        ("ph", "adjustable_wrench",                        0.150,  0.128, -0.065, 0.022, None,              None),
        ("ph", "combination_wrench",                       0.136, -0.015, -0.098, 0.022, None,              None),
        ("ph", "flathead_screwdriver",                     0.155,  0.078,  0.015, 0.022, None,              None),

        # --- Layer 1: Overlapping upper clutter pile (real messy drawer/tray depth!) ---
        # Pens / Markers / Pencils (6 different materials/diameters/colors!)
        ("sr", "stationery_pen_metal_a01",                 0.135, -0.048, -0.048, 0.048, None,              (-0.46, -0.02)),
        ("sr", "stationery_pen_plastic_a01",               0.130,  0.044,  0.038, 0.048, None,              None),
        ("sr", "stationery_marker_large_a01",              0.132, -0.092,  0.026, 0.048, None,              (-0.36, -0.18)),
        ("sr", "stationery_marker_alcohol_chromeOrange_a01", 0.138, 0.085, -0.035, 0.048, None,             None),
        ("sr", "stationery_marker_thin_blue_a01",          0.130, -0.012,  0.056, 0.048, None,              None),
        ("sr", "stationery_pencil_watercolor_yellow_a01",  0.148, -0.105, -0.068, 0.048, None,              None),
        # Everyday personal / desk items (different shapes & materials!)
        ("ph", "measuring_tape_01",                        0.072,  0.146,  0.036, 0.048, None,              None),
        ("ph", "magnifying_glass_01",                      0.126, -0.016, -0.022, 0.054, None,              (-0.45,  0.13)),
        ("ph", "alarm_clock_01",                           0.082,  0.052,  0.056, 0.048, None,              None),
        ("ph", "digital_wrist_watch",                      0.076, -0.064,  0.048, 0.050, None,              None),
        ("ph", "vintage_stapler",                          0.115, -0.122,  0.044, 0.050, None,              None),
        ("ph", "cigarette_case",                           0.086,  0.012, -0.062, 0.052, None,              (-0.35,  0.02)),
        ("ph", "rubber_duck_toy",                          0.068, -0.058, -0.012, 0.054, None,              (-0.46, -0.14)),
        ("sr", "decor_candle_a01",                         0.062, -0.154, -0.035, 0.046, None,              None),
        ("sr", "decor_candle_c01",                         0.058,  0.145, -0.095, 0.046, None,              None),
    ]
    # Use solid convexHull for all clutter items: concave multi-hull decompositions on thin rings/frames (tape rolls,
    # scissors loops, eyeglasses frames) lassoed onto sweeping fingers and remained hooked even with wide-open grippers.
    spawned_clutter = []
    floor_z = TABLE_Z + 0.013          # top of the felt floor (ColFloor)
    rim_z = TABLE_Z + 0.062
    half_in_x, half_in_y = 0.202, 0.142  # 41 x 29 cm cavity minus 3 mm clearance
    for idx, (src, name, dim, ox, oy, lz, rot_ovr, reveal_xy) in enumerate(clutter_layout):
        usd_p = require_simready_usd(name) if src == "sr" else require_polyhaven_usd(name)
        # Preferred XY: 6 hand-placed token blankets, then two staggered 3 x 5 grids (packing below may shift them)
        if idx < 6:
            ox_c, oy_c = ox, oy
        elif idx < 21:
            g = idx - 6
            gr, gc = divmod(g, 5)  # 3 rows x 5 cols inside [-0.132..+0.132] x [-0.078..+0.078]
            ox_c = -0.132 + gc * 0.066 + rng.uniform(-0.006, 0.006)
            oy_c = -0.078 + gr * 0.078 + rng.uniform(-0.006, 0.006)
        else:
            g = idx - 21
            gr, gc = divmod(g, 5)
            ox_c = -0.120 + gc * 0.060 + rng.uniform(-0.006, 0.006)
            oy_c = -0.068 + gr * 0.068 + rng.uniform(-0.006, 0.006)
        yaw = rng.uniform(0, 360) if rot_ovr is None else rot_ovr[2]
        meta = inspect_usd_meta(usd_p)
        size = np.asarray(meta["size"], dtype=np.float64) * (dim / max(float(np.max(meta["size"])), 1e-4))
        if demo_reveal and reveal_xy is not None:
            rot_xyz, a_mn, a_mx = _resting_pose(size, yaw)
            px, py, z_base = reveal_xy[0], reveal_xy[1], TABLE_Z + 0.001
        elif idx < 6:
            # Hand-placed blankets directly over the buried tokens
            rot_xyz, a_mn, a_mx = _resting_pose(size, yaw)
            hw, hd = 0.5 * (a_mx[0] - a_mn[0]), 0.5 * (a_mx[1] - a_mn[1])
            px = tx + float(np.clip(ox_c, -max(0.0, half_in_x - hw), max(0.0, half_in_x - hw)))
            py = ty + float(np.clip(oy_c, -max(0.0, half_in_y - hd), max(0.0, half_in_y - hd)))
            z_base = _stack_height(placed, px - hw, px + hw, py - hd, py + hd, floor_z)
            placed.append((px - hw, px + hw, py - hd, py + hd, z_base + float(a_mx[2] - a_mn[2])))
        else:
            # Greedy packing: near-axis-aligned yaw (±6 deg jitter) at the LOWEST free spot of the cavity, preferring
            # the old grid slot; keeps the settled pile below the 6.2cm rim instead of a tall unstable tower.
            jitter = ((yaw % 90.0) - 45.0) * (6.0 / 45.0)
            best = None
            for yaw_c in (90.0 * round(yaw / 90.0) + jitter, 90.0 * round(yaw / 90.0) + 90.0 + jitter):
                rot_c, mn_c, mx_c = _resting_pose(size, yaw_c)
                hw, hd = 0.5 * (mx_c[0] - mn_c[0]), 0.5 * (mx_c[1] - mn_c[1])
                h_item = float(mx_c[2] - mn_c[2])
                xs = np.arange(-max(0.0, half_in_x - hw), max(0.0, half_in_x - hw) + 1e-9, 0.005)
                ys = np.arange(-max(0.0, half_in_y - hd), max(0.0, half_in_y - hd) + 1e-9, 0.005)
                cx, cy = np.meshgrid(tx + xs, ty + ys, indexing="ij")
                cx, cy = cx.ravel(), cy.ravel()
                P = np.asarray(placed, dtype=np.float64).reshape(-1, 5)
                ov = ((P[None, :, 0] < (cx + hw)[:, None] + 0.001) & (P[None, :, 1] > (cx - hw)[:, None] - 0.001)
                      & (P[None, :, 2] < (cy + hd)[:, None] + 0.001) & (P[None, :, 3] > (cy - hd)[:, None] - 0.001))
                zb = np.maximum(floor_z, np.where(ov, P[None, :, 4], floor_z).max(axis=1, initial=floor_z)) + 0.0015
                score = (zb - floor_z) * 10.0 + np.hypot(cx - (tx + ox_c), cy - (ty + oy_c))
                score += np.where(zb + h_item > rim_z + 0.010, 1.0, 0.0)  # avoid towers poking far above the rim
                # Anything stacked on other items (or reaching above the rim) must sit >= 6 cm inside the walls so it
                # cannot roll or slide over the 6.2cm wall while the pile settles
                near_wall = (np.abs(cx - tx) > 0.142 - hw) | (np.abs(cy - ty) > 0.082 - hd)
                score += np.where(((zb > floor_z + 0.010) | (zb + h_item > rim_z - 0.010)) & near_wall, 5.0, 0.0)
                k = int(np.argmin(score))
                if best is None or score[k] < best[0]:
                    best = (float(score[k]), rot_c, mn_c, mx_c, float(cx[k]), float(cy[k]), float(zb[k]), hw, hd, h_item)
            _, rot_xyz, a_mn, a_mx, px, py, z_base, hw, hd, h_item = best
            yaw = rot_xyz[2]
            placed.append((px - hw, px + hw, py - hd, py + hd, z_base + h_item))
        # Root origin sits at the item's local bottom-center; shift it so the rotated AABB rests at (px, py, z_base)
        root_x = px - 0.5 * float(a_mn[0] + a_mx[0])
        root_y = py - 0.5 * float(a_mn[1] + a_mx[1])
        clut_approx = "convexHull"
        spawn_normalized_usd(
            stage, f"/World/Task/Clutter_{idx:02d}_{name}", usd_p,
            pos_xy=(root_x, root_y), surface_z=z_base - float(a_mn[2]), yaw_deg=yaw,
            target_max_dim=dim, dynamic=True, mass=0.095,
            approx=clut_approx, phys_mat=pmat_clutter, extra_z=0.0,
            extra_rot_xyz_deg=rot_xyz, max_depen_vel=1.2, contact_offset=0.0015,
            linear_damping=1.4, angular_damping=3.0, max_linear_vel=1.0, max_angular_vel_deg=360.0,
            sleep_threshold=0.04, stabilization_threshold=0.025,
        )
        spawned_clutter.append(name)
    if len(spawned_clutter) != len(clutter_layout):
        raise RuntimeError(f"valet_tokens spawned {len(spawned_clutter)} clutter items, expected {len(clutter_layout)}")
    pile_top_cm = (max(p[4] for p in placed) - TABLE_Z) * 100 if placed else 0.0

    # 4. Wide-Mouth Carved Wooden Token Collection Bowl (PolyHaven) at (+0.34, -0.05)
    # Volumetric convexDecomposition prevents 55g brass tokens from tunneling through the thin triangle-mesh inner floor.
    bowl_x, bowl_y = 0.34, -0.05
    bowl_usd = require_polyhaven_usd("wooden_bowl_01")
    spawn_normalized_usd(
        stage, "/World/Task/TokenBowl", bowl_usd,
        pos_xy=(bowl_x, bowl_y), surface_z=TABLE_Z, yaw_deg=25.0,
        target_max_dim=0.165, scale_xyz_mult=(1.0, 1.0, 1.15),
        dynamic=False, approx="convexDecomposition", phys_mat=pmat_wood,
        extra_z=0.0, contact_offset=0.0015,
    )

    env.start_and_settle(
        settle_steps=210,
        hero_eye=(0.60, -1.28, TABLE_Z + 1.00),
        hero_tgt=(0.00, 0.00, TABLE_Z + 0.06),
        closeup_eye=(-0.09, -0.36, TABLE_Z + 0.38),
        closeup_tgt=(-0.07, 0.00, TABLE_Z + 0.04),
    )
    info = {
        "task_id": "valet_tokens",
        "seed": seed,
        "K": k_tokens,
        "clutter_count": len(spawned_clutter),
        "spawn_pile_top_cm": round(pile_top_cm, 1),
        "demo_reveal": demo_reveal,
        "valet_tray_center_xy": (tx, ty),
    }
    return env, info
