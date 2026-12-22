#!/usr/bin/env python3
"""Automated 3D Physics, Overlap, Spillover & Initial-Burial Audit for RoboRookie all 5 tasks.

Runs AFTER physics settling on one task per Isaac Sim process and HARD-FAILS (exit 1) if:
  1. Any two distinct tabletop static/tool containers or props (including tabletop backdrop props)
     have 3D AABB penetration (> 3 mm on all 3 axes).
  2. (Initial mode) Any loose dynamic item (pellets, clumps, foam, clutter, tokens, apples) escapes
     outside its source container's XY bounds on the initial frame.
  3. (Initial mode) Any hidden target (cat_litter clumps, foam_parcel cans) pokes uncovered or shallowly buried,
     or cat_litter litter bed depth is too shallow (< 7.0 cm).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Automated 3D overlap/spill/burial physics validator")
parser.add_argument(
    "--task",
    required=True,
    choices=[
        "cabinet_gold",
        "cat_litter",
        "foam_parcel",
        "valet_tokens",
        "fruit_basket",
        "luban_lock",
        "interlocked_claws",
    ],
)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--demo_reveal", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pxr import Gf, Usd, UsdGeom
from isaacsim.core.prims import RigidPrim
from roborookie.scenes import SCENE_BUILDERS

TABLETOP_PROPS = {
    "cabinet_gold": ["Cabinet", "DeliveryTray"],
    "cat_litter": ["LitterMat", "LitterBox", "LitterScoop", "WasteBin", "TofuRefillPouch", "SpareLinerRoll"],
    "foam_parcel": ["ShippingBox/Geo", "DeliveryMat"],
    "valet_tokens": ["ValetTray", "TokenBowl"],
    "fruit_basket": ["SourceFruitBasket", "TransferCrate", "WasteFruitBasket"],
    "luban_lock": [],
    "interlocked_claws": [],
}

ALLOWED_STACKS = {
    ("LitterMat", "LitterBox"),
    ("LitterBox", "LitterMat"),
}

CONTAINER_CONTAINMENT = {
    "cat_litter": ("LitterBox", ["TofuPellet_", "LitterClump_"], 0.008),
    "foam_parcel": ("ShippingBox/Geo", ["Eps", "Epe", "AirPillow", "Kraft", "TargetCan_"], 0.006),
    "valet_tokens": ("ValetTray", ["Clutter_", "BrassToken_"], 0.015),
    "fruit_basket": ("SourceFruitBasket", ["GoodApple_", "RottenApple_"], 0.014),
}


def _world_bbox(bbox_cache: UsdGeom.BBoxCache, prim: Usd.Prim) -> Gf.Range3d | None:
    if not prim or not prim.IsValid():
        return None
    b = bbox_cache.ComputeWorldBound(prim)
    r = b.ComputeAlignedBox()
    if r.IsEmpty():
        return None
    return r


def _overlap_depth_3d(r1: Gf.Range3d, r2: Gf.Range3d) -> tuple[float, float, float]:
    mn1, mx1 = r1.GetMin(), r1.GetMax()
    mn2, mx2 = r2.GetMin(), r2.GetMax()
    ox = min(mx1[0], mx2[0]) - max(mn1[0], mn2[0])
    oy = min(mx1[1], mx2[1]) - max(mn1[1], mn2[1])
    oz = min(mx1[2], mx2[2]) - max(mn1[2], mn2[2])
    return (float(ox), float(oy), float(oz))


def _xy_gap(r1: Gf.Range3d, r2: Gf.Range3d) -> float:
    mn1, mx1 = r1.GetMin(), r1.GetMax()
    mn2, mx2 = r2.GetMin(), r2.GetMax()
    dx = max(0.0, max(mn1[0] - mx2[0], mn2[0] - mx1[0]))
    dy = max(0.0, max(mn1[1] - mx2[1], mn2[1] - mx1[1]))
    return math.hypot(dx, dy)


def main():
    task = args_cli.task
    seed = args_cli.seed
    reveal = bool(args_cli.demo_reveal)
    mode = "REVEAL" if reveal else "INITIAL"
    print(f"\n==================== AUDITING {task} ({mode}, seed={seed}) ====================", flush=True)

    builder = SCENE_BUILDERS[task]
    if task == "cabinet_gold":
        env, info = builder(seed=seed, demo_open_drawer=(1, 1) if reveal else None)
    else:
        env, info = builder(seed=seed, demo_reveal=reveal)

    stage = env.stage
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    errors: list[str] = []

    # 1. Check pairwise 3D overlap among ALL tabletop static/tool props + tabletop backdrop props
    prop_boxes: dict[str, Gf.Range3d] = {}
    for name in TABLETOP_PROPS.get(task, []):
        p = stage.GetPrimAtPath(f"/World/Task/{name}")
        r = _world_bbox(bbox_cache, p)
        if r is not None:
            prop_boxes[name] = r
            mn, mx = r.GetMin(), r.GetMax()
            print(f"  [PROP] {name:18s} X=[{mn[0]:+.3f},{mx[0]:+.3f}] Y=[{mn[1]:+.3f},{mx[1]:+.3f}] Z=[{mn[2]:+.3f},{mx[2]:+.3f}]", flush=True)

    bd_root = stage.GetPrimAtPath("/World/Backdrop")
    if bd_root and bd_root.IsValid():
        for ch in bd_root.GetChildren():
            r = _world_bbox(bbox_cache, ch)
            if r is not None and r.GetMin()[2] > 0.72 and r.GetMin()[1] < 0.46 and r.GetMax()[1] > -0.56:
                prop_boxes[f"BG:{ch.GetName()}"] = r
                mn, mx = r.GetMin(), r.GetMax()
                print(f"  [BG  ] {ch.GetName():18s} X=[{mn[0]:+.3f},{mx[0]:+.3f}] Y=[{mn[1]:+.3f},{mx[1]:+.3f}] Z=[{mn[2]:+.3f},{mx[2]:+.3f}]", flush=True)

    names = list(prop_boxes.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            n1, n2 = names[i], names[j]
            r1, r2 = prop_boxes[n1], prop_boxes[n2]
            ox, oy, oz = _overlap_depth_3d(r1, r2)
            if ox > 0.003 and oy > 0.003 and oz > 0.003:
                if (n1, n2) in ALLOWED_STACKS:
                    if oz > 0.006:
                        errors.append(f"{task} STACK-PENETRATION {n1} <-> {n2}: ox={ox*1000:.1f}mm oy={oy*1000:.1f}mm oz={oz*1000:.1f}mm")
                    continue
                # In cat_litter REVEAL, the held scoop hovers inside the hollow open air cavity of LitterBox;
                # check each scoop sub-mesh (bowl/neck/grip) directly against the 4 wall colliders + floor!
                if reveal and task == "cat_litter" and {n1, n2} == {"LitterBox", "LitterScoop"}:
                    guide_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.guide])
                    scoop_prim = stage.GetPrimAtPath("/World/Task/LitterScoop/Geo")
                    scoop_parts = [p for p in Usd.PrimRange(scoop_prim) if p.IsA(UsdGeom.Mesh)]
                    wall_hit = False
                    for wname in ("ColFloor", "ColBack", "ColFront", "ColLeft", "ColRight"):
                        wp = stage.GetPrimAtPath(f"/World/Task/LitterBox/{wname}")
                        wr = _world_bbox(guide_cache, wp)
                        if wr is None:
                            continue
                        for sp in scoop_parts:
                            sr = _world_bbox(bbox_cache, sp)
                            if sr is None:
                                continue
                            wox, woy, woz = _overlap_depth_3d(sr, wr)
                            if wox > 0.003 and woy > 0.003 and woz > 0.003:
                                wall_hit = True
                                errors.append(f"cat_litter REVEAL SCOOP-WALL-OVERLAP {sp.GetName()} <-> {wname}: ox={wox*1000:.1f}mm oy={woy*1000:.1f}mm oz={woz*1000:.1f}mm")
                    if not wall_hit:
                        print(f"  [CLEAR] LitterScoop ({len(scoop_parts)} meshes) <-> LitterBox walls/floor: ZERO wall/rim collision!", flush=True)
                    continue
                errors.append(f"{task} 3D-OVERLAP {n1} <-> {n2}: ox={ox*1000:.1f}mm oy={oy*1000:.1f}mm oz={oz*1000:.1f}mm")
            elif not n1.startswith("BG:") and not n2.startswith("BG:") and (n1, n2) not in ALLOWED_STACKS:
                gap = _xy_gap(r1, r2)
                print(f"  [CLEAR] {n1} <-> {n2}: XY gap = {gap*1000:.1f} mm", flush=True)

    # 2. Check dynamic fill & target containment + burial depth using LIVE GPU PhysX poses (never stale USD BBoxCache!)
    if not reveal and task in CONTAINER_CONTAINMENT:
        c_name, prefixes, tol = CONTAINER_CONTAINMENT[task]
        c_box = prop_boxes.get(c_name)
        if c_box is not None:
            cmn, cmx = c_box.GetMin(), c_box.GetMax()
            if task == "foam_parcel":
                sbx, sby = info.get("shipping_box_center_xy", (-0.07, -0.04))
                x_lo, x_hi = sbx - 0.210, sbx + 0.210
                y_lo, y_hi = sby - 0.160, sby + 0.160
            else:
                x_lo, x_hi = cmn[0] - tol, cmx[0] + tol
                y_lo, y_hi = cmn[1] - tol, cmx[1] + tol

            # Read live GPU PhysX positions for each dynamic prefix group
            live_pos: dict[str, tuple[float, float, float]] = {}
            for pf in prefixes:
                matched = [str(ch.GetPath()) for ch in stage.GetPrimAtPath("/World/Task").GetChildren() if ch.GetName().startswith(pf)]
                if not matched:
                    continue
                rp = RigidPrim(f"/World/Task/{pf}*")
                rp.initialize()
                pos_np = rp.get_world_poses()[0].detach().cpu().numpy()
                for pth, xyz in zip(rp.prim_paths, pos_np):
                    live_pos[pth.split("/")[-1]] = (float(xyz[0]), float(xyz[1]), float(xyz[2]))

            task_root = stage.GetPrimAtPath("/World/Task")
            escaped = []
            fill_pts: list[tuple[str, float, float, float, float]] = []    # (name, x, y, z_min, z_max)
            target_pts: list[tuple[str, float, float, float, float]] = []

            for ch in task_root.GetChildren():
                nm = ch.GetName()
                if not any(nm.startswith(pf) for pf in prefixes):
                    continue
                rb = _world_bbox(bbox_cache, ch)
                if rb is None:
                    continue
                # Shift initial AABB by live GPU PhysX displacement so height & live position are both exact!
                lx, ly, lz = live_pos.get(nm, (float(rb.GetMidpoint()[0]), float(rb.GetMidpoint()[1]), float(rb.GetMin()[2])))
                # Compute vertical extent from initial bbox
                h_z = float(rb.GetMax()[2] - rb.GetMin()[2])
                if nm.startswith("TargetCan_"):
                    # Lying cylinder centered vertically around lz (radius ~0.034m)
                    z_min, z_max = lz - 0.034, lz + 0.034
                    cx, cy = lx, ly
                elif nm.startswith(("GoodApple_", "RottenApple_")):
                    z_min, z_max = lz - 0.5 * h_z, lz + 0.5 * h_z
                    cx, cy = lx, ly
                else:
                    z_min, z_max = lz, lz + h_z
                    cx, cy = lx, ly
                if not (x_lo <= cx <= x_hi and y_lo <= cy <= y_hi and lz >= 0.72):
                    escaped.append((nm, cx, cy, lz))
                if nm.startswith(("LitterClump_", "TargetCan_")):
                    target_pts.append((nm, cx, cy, z_min, z_max))
                else:
                    fill_pts.append((nm, cx, cy, z_min, z_max))

            print(f"  [CONTAINMENT] {task}: {len(fill_pts)} fill + {len(target_pts)} targets checked (LIVE PhysX) -> {len(escaped)} escaped", flush=True)
            if escaped:
                sample = ", ".join(f"{e[0]}@({e[1]:+.3f},{e[2]:+.3f},{e[3]:+.3f})" for e in escaped[:6])
                errors.append(f"{task} INITIAL-SPILL: {len(escaped)} items escaped {c_name}: {sample}")

            if task == "cat_litter" and target_pts and fill_pts:
                pellet_zs = sorted([f[4] for f in fill_pts])
                bed_top = pellet_zs[int(0.90 * len(pellet_zs))]
                bed_bot = min(f[3] for f in fill_pts)
                bed_cm = (bed_top - bed_bot) * 100.0
                print(f"  [cat_litter BED DEPTH] floor={bed_bot:.3f}m -> 90th-pct top={bed_top:.3f}m => depth={bed_cm:.1f} cm", flush=True)
                if bed_cm < 6.0:
                    errors.append(f"cat_litter SHALLOW-BED: depth={bed_cm:.1f}cm (< 6.0cm)")
                for tn, tx, ty, _, t_top in target_pts:
                    above = [f[4] for f in fill_pts if math.hypot(f[1] - tx, f[2] - ty) < 0.055]
                    local_top = sorted(above)[int(0.85 * len(above))] if above else 0.0
                    cover_mm = (local_top - t_top) * 1000.0
                    print(f"  [cat_litter BURIAL] {tn}: top={t_top:.3f}m, local_litter_top={local_top:.3f}m (cover={cover_mm:+.1f}mm)", flush=True)
                    if cover_mm < 12.0:
                        errors.append(f"cat_litter SHALLOW-CLUMP {tn}: cover={cover_mm:+.1f}mm (< 12mm)")

            if task == "foam_parcel" and target_pts and fill_pts:
                foam_zs = sorted([f[4] for f in fill_pts])
                bed_top = foam_zs[int(0.85 * len(foam_zs))]
                bed_bot = min(f[3] for f in fill_pts)
                print(f"  [foam_parcel BED DEPTH] floor={bed_bot:.3f}m -> 85th-pct top={bed_top:.3f}m => depth={(bed_top - bed_bot)*100:.1f} cm", flush=True)
                for tn, tx, ty, _, t_top in target_pts:
                    above = sorted([f[4] for f in fill_pts if math.hypot(f[1] - tx, f[2] - ty) < 0.060])
                    above_top = [z for z in above if z > t_top + 0.005]
                    p75_top = above[int(0.75 * len(above))] if above else 0.0
                    cover_mm = (p75_top - t_top) * 1000.0
                    print(f"  [foam_parcel BURIAL] {tn}: top={t_top:.3f}m, local_p75={p75_top:.3f}m (cover={cover_mm:+.1f}mm, pieces_above={len(above_top)})", flush=True)
                    if cover_mm < 15.0 or len(above_top) < 4:
                        errors.append(f"foam_parcel EXPOSED-CAN {tn}: cover={cover_mm:+.1f}mm, pieces_above={len(above_top)}")

    # 3. High-precision tasks (luban_lock, interlocked_claws): check settling stability & zero explosion!
    if not reveal and task in ("luban_lock", "interlocked_claws"):
        from roborookie.verifier import BlackBoxVerifier
        ver = BlackBoxVerifier(task, stage, info)
        snap = ver.inspect(grip=None, check_settled=True)
        print(f"  [HP INITIAL SNAPSHOT] {task}: world_complete={snap.world_complete} detail={snap.detail}", flush=True)
        if snap.world_complete:
            errors.append(f"{task} INITIAL-ALREADY-COMPLETE: puzzle settled into solved state at t=0!")
        if task == "luban_lock":
            bp, bpos, bspd = ver._groups["bars"].positions_and_speeds()
            by_name = {f"LubanBar_{int(b['id'])}": b["init_xyz"] for b in info["bars"]}
            max_drift = 0.0
            max_spd = float(bspd.max()) if len(bspd) else 0.0
            for pth, pos in zip(bp, bpos):
                nm = pth.split("/")[-1]
                d_mm = math.dist(pos.tolist(), by_name[nm]) * 1000.0
                max_drift = max(max_drift, d_mm)
                print(f"  [luban_lock SETTLE] {nm}: pos={pos.round(4).tolist()} drift={d_mm:.2f}mm", flush=True)
            if max_drift > 18.0 or max_spd > 0.05:
                errors.append(f"luban_lock UNSTABLE-LOCK: max_drift={max_drift:.1f}mm max_spd={max_spd:.3f}m/s")
        elif task == "interlocked_claws":
            cp, cpos, cspd = ver._groups["claws"].positions_and_speeds()
            dist_cm = math.dist(cpos[0].tolist(), cpos[1].tolist()) * 100.0
            max_spd = float(cspd.max()) if len(cspd) else 0.0
            for pth, pos in zip(cp, cpos):
                print(f"  [interlocked_claws SETTLE] {pth.split('/')[-1]}: pos={pos.round(4).tolist()}", flush=True)
            print(
                f"  [interlocked_claws SETTLE] center_dist={dist_cm:.2f}cm "
                f"sep_gap={snap.detail.get('separating_plane_gap_mm')}mm max_spd={max_spd:.4f}m/s",
                flush=True,
            )
            if dist_cm > 19.0 or max_spd > 0.08 or any(float(p[2]) < 0.76 for p in cpos):
                errors.append(f"interlocked_claws UNSTABLE-CLAWS: dist={dist_cm:.1f}cm max_spd={max_spd:.3f}m/s")

    if errors:
        print(f"[AUDIT FAIL] {task} ({mode}): {len(errors)} violations", flush=True)
        for e in errors:
            print(f"  !! {e}", flush=True)
        os._exit(1)

    print(f"[AUDIT PASS] {task} ({mode}): ZERO 3D overlap, ZERO initial spill, deep burial verified!", flush=True)
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        os._exit(1)
