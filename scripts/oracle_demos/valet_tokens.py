"""Reproducible Oracle Demo for valet_tokens: Cluttered Valet Tray Antique Brass Token Search."""
from __future__ import annotations

import math
from typing import Any

from .common import OracleClient, nat_yaw


def _in_bowl(xyz: list[float]) -> bool:
    return math.hypot(xyz[0] - 0.34, xyz[1] - (-0.05)) <= 0.068 and 0.745 <= xyz[2] <= 0.835


def _get_tok(s: dict[str, Any], name: str) -> dict[str, Any]:
    return next(t for t in s["targets"] if t["name"] == name)


def _nearby_clutter(s: dict[str, Any], tok: dict[str, Any], max_dist: float) -> list[dict[str, Any]]:
    tx, ty, tz = tok["center_xyz"]
    blockers = []
    for cl in s.get("clutter", []):
        cx, cy, cz = cl["center_xyz"]
        d = math.hypot(cx - tx, cy - ty)
        if d < max_dist and cz > tz - 0.005:
            blockers.append({"name": cl["name"], "dist_xy": round(d, 4), "center_xyz": cl["center_xyz"]})
    blockers.sort(key=lambda b: b["dist_xy"])
    return blockers[:5]


def run_valet_tokens(client: OracleClient, seed: int = 0) -> dict[str, Any]:
    def mv(arm: str, x: float, y: float, z: float, roll: float, pitch: float, yaw: float, g: float, label: str = ""):
        return client.mv_arm(arm, x, y, z, roll, pitch, yaw, g, label=label, is_tip=True, z_min=0.7905)

    def mv_try(arm: str, x: float, y: float, zp_list: list[tuple[float, float]], roll: float, yaw: float, g: float, label: str = "", max_err: float = 1.2):
        best = None
        best_err = 999.0
        res = {}
        for z, pt in zp_list:
            rl = roll if (roll != 0.0 or abs(pt - 90.0) <= 4.0) else 0.0
            res = mv(arm, x, y, z, rl, pt, yaw, g, f"{label}_z{int(z*1000)}_p{int(pt)}")
            err = (res.get("ik_error_cm") or {}).get(arm)
            if not res.get("unreachable") and err is not None:
                if err < best_err:
                    best_err = err
                    best = (res, z, pt)
                if err <= max_err:
                    return res, z, pt
        if best is not None:
            return best
        return res, zp_list[-1][0], zp_list[-1][1]

    def park(arm: str):
        if arm == "left":
            mv("left", -0.320, -0.280, 0.990, 0.0, 55.0, 90.0, 0.044, "l_park")
        else:
            mv("right", 0.300, -0.270, 0.990, 0.0, 55.0, 90.0, 0.044, "r_park")

    def broad_sweep(arm: str, x0: float, y0: float, x1: float, y1: float, z_sw: float, label: str):
        park("right" if arm == "left" else "left")
        yw0, yw1 = nat_yaw(arm, x0, y0), nat_yaw(arm, x1, y1)
        mv_try(arm, x0, y0, [(0.930, 72.0), (0.930, 60.0), (0.930, 52.0)], 0.0, yw0, 0.042, f"{label}-hov")
        mv_try(arm, x0, y0, [(z_sw, 80.0), (z_sw, 72.0), (z_sw, 62.0)], 0.0, yw0, 0.042, f"{label}-dn")
        mv_try(arm, x1, y1, [(z_sw, 78.0), (z_sw, 70.0), (z_sw, 60.0)], 0.0, yw1, 0.042, f"{label}-go")
        mv_try(arm, x1, y1, [(0.940, 68.0), (0.940, 58.0)], 0.0, yw1, 0.044, f"{label}-up")

    bowl_slots = [
        (0.340, -0.050), (0.352, -0.050), (0.328, -0.050),
        (0.340, -0.038), (0.340, -0.062),
    ]
    bowl_i = 0

    def deliver_right_to_bowl(name: str, drop_xy: tuple[float, float], g_hold: float = 0.0080, do_park: bool = True):
        dx, dy = drop_xy
        yw_d = nat_yaw("right", dx, dy)
        mv_try("right", 0.220, -0.120, [(0.950, 70.0), (0.950, 60.0)], 0.0, nat_yaw("right", 0.220, -0.120), g_hold, f"{name}-btr")
        mv_try("right", dx, dy, [(0.925, 72.0), (0.925, 62.0)], 0.0, yw_d, g_hold, f"{name}-bhov")
        mv_try("right", dx, dy, [(0.798, 80.0), (0.802, 72.0)], 0.0, yw_d, g_hold, f"{name}-bdn")
        mv_try("right", dx, dy, [(0.798, 80.0), (0.802, 72.0)], 0.0, yw_d, 0.044, f"{name}-bop")
        mv_try("right", dx, dy, [(0.940, 66.0), (0.940, 56.0)], 0.0, yw_d, 0.044, f"{name}-bup")
        if do_park:
            park("right")

    def quick_clear_token(tname: str, sweep_dir_i: int = 0):
        for sw_i in range(2):
            s_priv = client.priv()
            t = _get_tok(s_priv, tname)
            tx, ty, tz = t["center_xyz"]
            blockers = [b for b in _nearby_clutter(s_priv, t, 0.062) if b["center_xyz"][2] >= tz - 0.002]
            if not blockers:
                return
            blockers.sort(key=lambda b: -b["center_xyz"][2])
            b0 = blockers[0]
            bx, by, bz = b0["center_xyz"]
            arm = "left" if bx <= 0.02 else "right"
            if arm == "left":
                dx_p = -0.16 if (sweep_dir_i + sw_i) % 2 == 0 else 0.15
                dy_p = -0.11 if by >= -0.04 else 0.11
                nx = max(-0.36, min(0.06, bx + dx_p))
                ny = max(-0.22, min(0.07, by + dy_p))
            else:
                dx_p = -0.15 if (sweep_dir_i + sw_i) % 2 == 0 else 0.11
                dy_p = -0.11 if by >= -0.04 else 0.09
                nx = max(-0.10, min(0.16, bx + dx_p))
                ny = max(-0.18, min(0.07, by + dy_p))
            plen = max(1e-4, math.hypot(nx - bx, ny - by))
            ux, uy = (nx - bx) / plen, (ny - by) / plen
            sx = max(-0.24, min(0.14, bx - 0.052 * ux))
            sy = max(-0.16, min(0.10, by - 0.052 * uy))
            z_sw = max(tz + 0.014, min(0.835, bz - 0.006))
            broad_sweep(arm, sx, sy, nx, ny, z_sw, f"qc-{tname}-{sw_i}")

    def pick_token(arm: str, name: str, att: int = 0) -> tuple[bool, float]:
        t = _get_tok(client.priv(), name)
        tx, ty, tz = t["center_xyz"]
        yw = nat_yaw(arm, tx, ty)
        bx, by = (-0.30, -0.45) if arm == "left" else (0.30, -0.45)
        r_arm = math.hypot(tx - bx, ty - by)
        # When a brass token stands vertically on its 12mm edge (tz > 0.785), g_cl=0.006 (12mm gap) exerts
        # zero clamping force! Closing to g_cl=0.000 (force-limited) firmly grips both flat (36mm) and vertical (12mm) coins.
        g_cl = 0.000 if (tz > 0.785 or att >= 1) else 0.0060
        z1 = max(0.771, tz - 0.004)
        z2 = max(0.774, tz - 0.001)
        rl_pref = 90.0 if (tx < -0.235 or (0.095 < tx < 0.220)) else 0.0
        if att >= 1 and tz <= 0.785:
            rl_pref = 90.0 - rl_pref
        pitches = [80.0, 74.0, 68.0, 62.0, 54.0] if r_arm > 0.47 else [88.0, 82.0, 74.0, 66.0, 56.0]
        mv_try(arm, tx, ty, [(0.915, 76.0), (0.915, 68.0), (0.915, 60.0), (0.915, 50.0)], rl_pref, yw, 0.032, f"{name}-hov")
        zp_dn = [(z1, p) for p in pitches] + [(z2, p) for p in pitches]
        _, zu, pt_u = mv_try(arm, tx, ty, zp_dn, rl_pref, yw, 0.032, f"{name}-dn")
        mv(arm, tx, ty, zu, rl_pref, pt_u, yw, g_cl, f"{name}-cl")
        mv_try(arm, tx, ty, [(0.870, pt_u), (0.870, max(52.0, pt_u - 8.0))], rl_pref, yw, g_cl, f"{name}-up0")
        mv_try(arm, tx, ty, [(0.945, 68.0), (0.945, 58.0), (0.945, 48.0)], 0.0, yw, g_cl, f"{name}-up1")
        tu = _get_tok(client.priv(), name)
        return (tu["center_xyz"][2] > 0.855), g_cl

    def pick_staged_right(tname: str, rnd: int = 0) -> bool:
        nonlocal bowl_i
        t = _get_tok(client.priv(), tname)
        if _in_bowl(t["center_xyz"]):
            return True
        sx, sy, sz = t["center_xyz"]
        # Near ValetTray front rim (y > -0.228, x < 0.16): use yaw=90 so fingers stay strictly along X!
        near_front_rim = (sy > -0.228 and sx < 0.165)
        if near_front_rim:
            gx, gy = sx, sy - 0.006
            mv("right", gx, gy, 0.880, 0.0, 86.0, 90.0, 0.032, f"{tname}-fhov")
            r_dn = mv("right", gx, gy, 0.768, 0.0, 88.0, 90.0, 0.032, f"{tname}-fdn")
            if r_dn.get("unreachable"):
                mv("right", gx, gy, 0.770, 0.0, 86.0, 90.0, 0.032, f"{tname}-fdn2")
                mv("right", gx, gy, 0.770, 0.0, 86.0, 90.0, 0.0080, f"{tname}-fcl2")
            else:
                mv("right", gx, gy, 0.768, 0.0, 88.0, 90.0, 0.0080, f"{tname}-fcl")
            mv("right", gx, gy, 0.925, 0.0, 78.0, 90.0, 0.0080, f"{tname}-fup")
            g_cl = 0.0080
        else:
            ryw = nat_yaw("right", sx, sy)
            z1 = max(0.771, sz - 0.003) if sz > 0.775 else 0.771
            z2 = max(0.774, sz - 0.001)
            g_cl = 0.000 if (sz > 0.785 or rnd >= 1) else 0.0060
            mv_try("right", sx, sy, [(0.885, 84.0), (0.885, 76.0), (0.885, 64.0), (0.885, 52.0)], 0.0, ryw, 0.032, f"{tname}-shov")
            _, zu, rpt = mv_try("right", sx, sy, [(z1, 86.0), (z1, 80.0), (z1, 70.0), (z1, 58.0), (z2, 86.0), (z2, 74.0), (z2, 60.0)], 0.0, ryw, 0.032, f"{tname}-sdn")
            mv("right", sx, sy, zu, 0.0, rpt, ryw, g_cl, f"{tname}-scl")
            mv_try("right", sx, sy, [(0.935, 72.0), (0.935, 62.0), (0.935, 50.0)], 0.0, ryw, g_cl, f"{tname}-sup")

        if _get_tok(client.priv(), tname)["center_xyz"][2] > 0.855:
            dx, dy = bowl_slots[bowl_i % len(bowl_slots)]
            yw_d = nat_yaw("right", dx, dy)
            mv_try("right", dx, dy, [(0.925, 72.0), (0.925, 62.0)], 0.0, yw_d, g_cl, f"{tname}-bhov")
            mv_try("right", dx, dy, [(0.798, 80.0), (0.802, 72.0)], 0.0, yw_d, g_cl, f"{tname}-bdn")
            mv_try("right", dx, dy, [(0.798, 80.0), (0.802, 72.0)], 0.0, yw_d, 0.044, f"{tname}-bop")
            mv_try("right", dx, dy, [(0.925, 68.0), (0.925, 58.0)], 0.0, yw_d, 0.044, f"{tname}-bup")
            if _in_bowl(_get_tok(client.priv(), tname)["center_xyz"]):
                bowl_i += 1
                return True
        return False

    client.reset()
    client.observe()

    # PHASE 1: 3 clean over-token sweeps (strictly >= 0.796 so brass tokens stay flat on felt)
    print("=== PHASE 1: OVER-TOKEN CLUTTER SWEEPS ===", flush=True)
    broad_sweep("right", 0.115, 0.045, -0.065, -0.105, 0.800, "bsw1")
    broad_sweep("left", -0.015, -0.055, -0.355, -0.115, 0.796, "bsw2")
    broad_sweep("left", -0.015,  0.042, -0.355,  0.065, 0.804, "bsw3")
    park("left")

    # PHASE 2: Collect tokens from tray -> direct right delivery or left stage to open right tabletop
    stage_spots = [(0.165, -0.235), (0.125, -0.275), (0.185, -0.285), (0.155, -0.305)]
    stage_i = 0

    for pass_i in range(2):
        s_cur = client.priv()
        if s_cur["proprioception"].get("sim_time_s", 0) > 225:
            break
        rem = [t for t in s_cur["targets"] if not _in_bowl(t["center_xyz"])]
        if not rem:
            break
        rem.sort(key=lambda t: (len(_nearby_clutter(s_cur, t, 0.058)), -t["center_xyz"][0]))
        for t_info in rem:
            tname = t_info["name"]
            for att in range(2):
                s_now = client.priv()
                if s_now["proprioception"].get("sim_time_s", 0) > 240:
                    break
                t = _get_tok(s_now, tname)
                if _in_bowl(t["center_xyz"]):
                    break
                tx, ty, tz = t["center_xyz"]
                # Already on right-side staging tabletop? Hand off to Phase 3 right-arm sweeper!
                if tx > 0.04 and ty < -0.17:
                    park("left")
                    if pick_staged_right(tname, rnd=att):
                        break
                    continue

                quick_clear_token(tname, sweep_dir_i=pass_i + att)
                t = _get_tok(client.priv(), tname)
                tx, ty, tz = t["center_xyz"]

                use_arm = "right" if tx >= -0.02 else "left"
                park("left" if use_arm == "right" else "right")
                ok, g_hold = pick_token(use_arm, tname, att=att)
                if not ok:
                    park(use_arm)
                    continue

                if use_arm == "right":
                    drop_xy = bowl_slots[bowl_i % len(bowl_slots)]
                    deliver_right_to_bowl(tname, drop_xy, g_hold)
                    if _in_bowl(_get_tok(client.priv(), tname)["center_xyz"]):
                        bowl_i += 1
                        break
                else:
                    stx, sty = stage_spots[stage_i % len(stage_spots)]
                    stage_i += 1
                    mv_try("left", 0.000, -0.240, [(0.945, 72.0), (0.945, 62.0)], 0.0, nat_yaw("left", 0.000, -0.240), g_hold, f"{tname}-lmid")
                    mv_try("left", stx, sty, [(0.905, 68.0), (0.905, 60.0)], 0.0, nat_yaw("left", stx, sty), g_hold, f"{tname}-sthov")
                    mv_try("left", stx, sty, [(0.775, 80.0), (0.775, 72.0)], 0.0, nat_yaw("left", stx, sty), g_hold, f"{tname}-stdn")
                    mv_try("left", stx, sty, [(0.775, 80.0), (0.775, 72.0)], 0.0, nat_yaw("left", stx, sty), 0.044, f"{tname}-stop")
                    mv_try("left", stx, sty, [(0.940, 66.0)], 0.0, nat_yaw("left", stx, sty), 0.044, f"{tname}-stup")
                    park("left")
                    if pick_staged_right(tname, rnd=0):
                        break

    # PHASE 3: Clean sweep of any remaining tokens (use left+stage if still in left half, else right arm directly)
    for rnd in range(3):
        s_now = client.priv()
        if s_now["proprioception"].get("sim_time_s", 0) > 282:
            break
        rem = [t for t in s_now["targets"] if not _in_bowl(t["center_xyz"])]
        if not rem:
            break
        rem.sort(key=lambda t: (-round(t["center_xyz"][2], 3), -t["center_xyz"][0]))
        for t_info in rem:
            if client.priv()["proprioception"].get("sim_time_s", 0) > 286:
                break
            tname = t_info["name"]
            t_cur = _get_tok(client.priv(), tname)
            if _in_bowl(t_cur["center_xyz"]):
                continue
            tx = t_cur["center_xyz"][0]
            if tx > 0.02:
                park("left")
                pick_staged_right(tname, rnd=rnd)
            else:
                quick_clear_token(tname, sweep_dir_i=rnd + 2)
                park("right")
                ok, g_hold = pick_token("left", tname, att=1)
                if ok:
                    stx, sty = stage_spots[stage_i % len(stage_spots)]
                    stage_i += 1
                    mv_try("left", 0.000, -0.240, [(0.945, 72.0), (0.945, 62.0)], 0.0, nat_yaw("left", 0.000, -0.240), g_hold, f"{tname}-lmid3")
                    mv_try("left", stx, sty, [(0.905, 68.0), (0.905, 60.0)], 0.0, nat_yaw("left", stx, sty), g_hold, f"{tname}-sthov3")
                    mv_try("left", stx, sty, [(0.775, 80.0), (0.775, 72.0)], 0.0, nat_yaw("left", stx, sty), g_hold, f"{tname}-stdn3")
                    mv_try("left", stx, sty, [(0.775, 80.0), (0.775, 72.0)], 0.0, nat_yaw("left", stx, sty), 0.044, f"{tname}-stop3")
                    mv_try("left", stx, sty, [(0.940, 66.0)], 0.0, nat_yaw("left", stx, sty), 0.044, f"{tname}-stup3")
                    park("left")
                    pick_staged_right(tname, rnd=rnd)
                else:
                    park("left")

    s_fin = client.priv()
    cnt = sum(1 for t in s_fin["targets"] if _in_bowl(t["center_xyz"]))
    print(f"\n=== FINAL valet_tokens CHECK: {cnt}/{len(s_fin['targets'])} IN_BOWL | sim_time={s_fin['proprioception'].get('sim_time_s')}s ===", flush=True)
    client.observe()
    if cnt == len(s_fin["targets"]):
        client.done(
            report="Cleared blocking clutter onto the tabletop and recovered all 5 antique brass tokens (BrassToken_0..4) into TokenBowl.",
        )
    fin = client.finalize(agent_meta={"mode": "oracle_demo", "oracle": "valet_tokens", "seed": seed})
    return fin["summary"]
