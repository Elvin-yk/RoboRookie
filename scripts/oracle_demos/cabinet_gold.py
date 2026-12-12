"""Reproducible Oracle Demo for cabinet_gold: 3x3 Walnut Apothecary Cabinet Gold Bar Search."""
from __future__ import annotations

import math
from typing import Any

from .common import OracleClient, fold90, nat_yaw


def _get_bar(s: dict[str, Any], name: str) -> dict[str, Any]:
    return next(t for t in s["targets"] if t["name"] == name)


def _get_drw(s: dict[str, Any], name: str) -> dict[str, Any]:
    return next(d for d in s["drawers"] if d["name"] == name)


def _drawer_handle_xyz(s: dict[str, Any], drw: dict[str, Any]) -> list[float]:
    cab_sz = float((s.get("cabinet") or {}).get("scale_z", 0.80))
    x, y, z = drw["xyz"]
    return [round(x, 4), round(y - 0.152, 4), round(z + 0.002 * cab_sz, 4)]


def _in_tray(xyz: list[float]) -> bool:
    cx, cy, cz = xyz
    return math.hypot(cx - 0.39, cy - (-0.06)) <= 0.100 and 0.745 <= cz <= 0.865


def _in_tray_count(s: dict[str, Any]) -> int:
    cnt = 0
    for t in s["targets"]:
        cx, cy, cz = t["center_xyz"]
        d = math.hypot(cx - 0.39, cy - (-0.06))
        ok = _in_tray(t["center_xyz"])
        print(f"  target {t['name']}: ctr={[round(v, 4) for v in t['center_xyz']]} r_tray={d:.4f} ok={ok}", flush=True)
        if ok:
            cnt += 1
    return cnt


def run_cabinet_gold(client: OracleClient, seed: int = 0) -> dict[str, Any]:
    mv = client.mv_arm

    def pull_drawer(arm: str, drw_name: str):
        s_priv = client.priv()
        drw = _get_drw(s_priv, drw_name)
        if drw["pull_m"] >= 0.205:
            return
        handle_xyz = _drawer_handle_xyz(s_priv, drw)
        hx, hy, hz = handle_xyz
        yw = 90.0 if arm == "left" else 102.0
        mx = -0.220 if arm == "left" else 0.140
        ox = hx if arm == "left" else hx + 0.005
        print(f"\n=== PULL {drw_name} ({arm}) handle={handle_xyz} ===", flush=True)
        mv(arm, mx, -0.240, min(1.060, hz + 0.055), 0.0, 20.0, 85.0 if arm == "left" else 105.0, 0.044, f"{drw_name}-mid", is_tip=False)
        mv(arm, ox, max(-0.340, hy - 0.091), hz + 0.006, 0.0, 10.0, yw, 0.044, f"{drw_name}-pre", is_tip=False)
        mv(arm, ox, hy - 0.014, hz + 0.004, 0.0, 10.0, yw, 0.044, f"{drw_name}-in", is_tip=False)
        mv(arm, ox, hy - 0.014, hz + 0.004, 0.0, 10.0, yw, 0.020, f"{drw_name}-cl", is_tip=False)
        for i, (py, pp) in enumerate([(-0.164, 12.0), (-0.226, 16.0), (-0.287, 20.0), (-0.328, 24.0)], 1):
            if py < hy - 0.015:
                mv(arm, ox, py, hz + 0.005 + i * 0.0015, 0.0, pp, yw, 0.020, f"{drw_name}-p{i}", is_tip=False)
        mv(arm, ox, -0.326, hz + 0.010, 0.0, 24.0, yw, 0.044, f"{drw_name}-rel", is_tip=False)
        mv(arm, ox, -0.331, min(1.077, hz + 0.075), 0.0, 35.0, yw, 0.044, f"{drw_name}-up", is_tip=False)
        d2 = _get_drw(client.priv(), drw_name)
        print(f"  pulled {drw_name}: pull_m={d2['pull_m']:.4f}", flush=True)

    def right_deliver_from_stage(bar_name: str, tray_xy: tuple[float, float]):
        for r_att in range(2):
            b = _get_bar(client.priv(), bar_name)
            if _in_tray(b["center_xyz"]):
                return
            sx, sy, sz = b["center_xyz"]
            syaw = b["rpy_deg"][2]
            ryw = nat_yaw("right", sx, sy)
            rrl = fold90(ryw - syaw + (90.0 if r_att == 1 else 0.0))
            g_op = 0.032 if r_att == 0 else 0.044
            print(f"  R-PICK staged {bar_name} (att={r_att}): ({sx:.4f},{sy:.4f},{sz:.4f}) yaw={syaw:.1f} rrl={rrl:.1f}", flush=True)
            mv("right", sx, sy, sz + 0.110, rrl, 90.0, ryw, g_op, f"{bar_name}-rhov")
            pt_use, rl_use = 90.0, rrl
            res_dn = mv("right", sx, sy, sz - 0.003, rl_use, pt_use, ryw, g_op, f"{bar_name}-rdn")
            if res_dn.get("unreachable") or float((res_dn.get("ik_error_cm") or {}).get("right", 99.0)) > 1.0:
                pt_use, rl_use = 82.0, 0.0
                mv("right", sx, sy, sz - 0.002, rl_use, pt_use, ryw, 0.042, f"{bar_name}-rdn82")
            mv("right", sx, sy, sz - 0.003, rl_use, pt_use, ryw, 0.007, f"{bar_name}-rcl")
            mv("right", sx, sy, 0.945, rl_use, pt_use, ryw, 0.007, f"{bar_name}-rlift")
            if _get_bar(client.priv(), bar_name)["center_xyz"][2] < 0.85:
                mv("right", 0.270, -0.260, 0.955, 0.0, 55.0, 92.0, 0.044, f"{bar_name}-rretry")
                continue
            mv("right", 0.250, -0.260, 0.960, 0.0, 72.0, 96.0, 0.007, f"{bar_name}-rtrans")
            dx, dy = tray_xy
            mv("right", dx, dy, 0.935, 0.0, 72.0, nat_yaw("right", dx, dy), 0.007, f"{bar_name}-thov")
            mv("right", dx, dy, 0.815, 0.0, 78.0, nat_yaw("right", dx, dy), 0.007, f"{bar_name}-tdn")
            mv("right", dx, dy, 0.815, 0.0, 78.0, nat_yaw("right", dx, dy), 0.038, f"{bar_name}-topen")
            mv("right", dx, dy, 0.940, 0.0, 72.0, nat_yaw("right", dx, dy), 0.038, f"{bar_name}-tup")
            mv("right", 0.270, -0.260, 0.955, 0.0, 55.0, 92.0, 0.044, f"{bar_name}-rpark")
            if _in_tray(_get_bar(client.priv(), bar_name)["center_xyz"]):
                return

    def stage_and_deliver_r2_from_tabletop(bar_name: str, tray_xy: tuple[float, float], flip_axis: bool = False):
        b = _get_bar(client.priv(), bar_name)
        gx, gy, gz = b["center_xyz"]
        gyaw = b["rpy_deg"][2]
        if gx > 0.02 and gz < 0.83:
            right_deliver_from_stage(bar_name, tray_xy)
            return
        ux, uy = math.cos(math.radians(gyaw)), math.sin(math.radians(gyaw))
        if uy < 0:
            ux, uy = -ux, -uy
        if gy < -0.346 and uy > 0.2:
            shift = min(0.028, (-0.346 - gy) / uy)
            tx, ty = gx + shift * ux, gy + shift * uy
        else:
            tx, ty = gx, max(gy, -0.346)
        yw = nat_yaw("left", tx, ty)
        rl = fold90(yw - gyaw + (90.0 if flip_axis else 0.0))
        g_op = 0.042 if flip_axis else 0.030
        z_dn = max(0.768, gz - (0.006 if flip_axis else 0.002))
        print(f"  TABLETOP PICK {bar_name} (flip={flip_axis}): tx={tx:.4f} ty={ty:.4f} z={z_dn:.4f} yw={yw:.1f} rl={rl:.1f}", flush=True)
        if ty > -0.27:
            ox_in = min(tx, -0.295)
            mv("left", ox_in, -0.320, 0.855, 0.0, 76.0, nat_yaw("left", ox_in, -0.320), g_op, "r2t-lin")
        mv("left", tx, ty, 0.855, rl, 90.0, yw, g_op, "r2t-lhov")
        mv("left", tx, ty, z_dn, rl, 90.0, yw, g_op, "r2t-ldn")
        mv("left", tx, ty, z_dn, rl, 90.0, yw, 0.005, "r2t-lcl")
        # Keep lift low (0.840) if under open Drawer_r2_c0, then pull straight forward (-Y) into open air!
        mv("left", tx, ty, 0.840, rl, 90.0, yw, 0.005, "r2t-llift")
        if ty > -0.27:
            ox_out = min(tx, -0.285)
            mv("left", ox_out, -0.325, 0.855, 0.0, 78.0, nat_yaw("left", ox_out, -0.325), 0.005, "r2t-lout")
        mv("left", 0.040, -0.300, 0.905, 0.0, 78.0, nat_yaw("left", 0.040, -0.300), 0.005, "r2t-lcarry")
        sx_t, sy_t = 0.050, -0.260
        mv("left", sx_t, sy_t, 0.880, 0.0, 82.0, nat_yaw("left", sx_t, sy_t), 0.005, "r2t-sthov")
        mv("left", sx_t, sy_t, 0.790, 0.0, 86.0, nat_yaw("left", sx_t, sy_t), 0.005, "r2t-stdn")
        mv("left", sx_t, sy_t, 0.790, 0.0, 86.0, nat_yaw("left", sx_t, sy_t), 0.044, "r2t-stopen")
        mv("left", sx_t, sy_t, 0.905, 0.0, 76.0, nat_yaw("left", sx_t, sy_t), 0.044, "r2t-stup")
        mv("left", -0.280, -0.340, 0.950, 0.0, 55.0, 90.0, 0.044, "r2t-lpark")
        if _get_bar(client.priv(), bar_name)["center_xyz"][0] > 0.02:
            right_deliver_from_stage(bar_name, tray_xy)

    client.reset()
    client.observe()

    # --- BAR 1: GoldBar_r1_c0 (Left pulls, waist-picks, stages, Right delivers; Left shuts Drawer_r1_c0) ---
    pull_drawer("left", "Drawer_r1_c0")
    b = _get_bar(client.priv(), "GoldBar_r1_c0")
    gx, gy, gz = b["center_xyz"]
    gyaw = b["rpy_deg"][2]
    yw = nat_yaw("left", gx, gy)
    rl = fold90(yw - gyaw)
    mv("left", gx, gy, gz + 0.115, rl, 90.0, yw, 0.026, "r1-hov")
    mv("left", gx, gy, gz - 0.004, rl, 90.0, yw, 0.026, "r1-dn")
    mv("left", gx, gy, gz - 0.004, rl, 90.0, yw, 0.007, "r1-cl")
    mv("left", gx, gy, 1.005, rl, 90.0, yw, 0.007, "r1-lift")
    mv("left", -0.220, -0.285, 0.990, 0.0, 72.0, nat_yaw("left", -0.220, -0.285), 0.007, "r1-out")
    mv("left", 0.050, -0.260, 0.870, 0.0, 82.0, nat_yaw("left", 0.050, -0.260), 0.007, "r1-sthov")
    mv("left", 0.050, -0.260, 0.802, 0.0, 86.0, nat_yaw("left", 0.050, -0.260), 0.007, "r1-stdn")
    mv("left", 0.050, -0.260, 0.802, 0.0, 86.0, nat_yaw("left", 0.050, -0.260), 0.038, "r1-stopen")
    mv("left", 0.050, -0.260, 0.920, 0.0, 76.0, nat_yaw("left", 0.050, -0.260), 0.038, "r1-stup")
    mv("left", -0.300, -0.260, 0.960, 0.0, 55.0, 90.0, 0.044, "r1-lpark")
    right_deliver_from_stage("GoldBar_r1_c0", (0.400, -0.078))

    # Push Drawer_r1_c0 shut so Drawer_r2_c0 pull is completely clear
    mv("left", -0.194, -0.340, 0.928, 0.0, 20.0, 90.0, 0.000, "r1-shut1", is_tip=False)
    mv("left", -0.194, -0.210, 0.928, 0.0, 20.0, 90.0, 0.000, "r1-shut2", is_tip=False)
    mv("left", -0.194, -0.115, 0.928, 0.0, 20.0, 90.0, 0.000, "r1-shut3", is_tip=False)
    mv("left", -0.250, -0.260, 0.990, 0.0, 40.0, 90.0, 0.044, "r1-shutout", is_tip=False)

    # --- BAR 2: GoldBar_r0_c1 (Right pulls, waist-picks, delivers directly) ---
    pull_drawer("right", "Drawer_r0_c1")
    b = _get_bar(client.priv(), "GoldBar_r0_c1")
    gx, gy, gz = b["center_xyz"]
    gyaw = b["rpy_deg"][2]
    yw = nat_yaw("right", gx, gy)
    rl = fold90(yw - gyaw)
    mv("right", gx, gy, gz + 0.112, rl, 90.0, yw, 0.026, "r0-hov")
    mv("right", gx, gy, gz - 0.004, rl, 90.0, yw, 0.026, "r0-dn")
    mv("right", gx, gy, gz - 0.004, rl, 90.0, yw, 0.007, "r0-cl")
    mv("right", gx, gy, 0.922, rl, 90.0, yw, 0.007, "r0-lift")
    mv("right", gx, -0.265, 0.922, 0.0, 82.0, nat_yaw("right", gx, -0.265), 0.007, "r0-out")
    mv("right", 0.250, -0.260, 0.960, 0.0, 72.0, 96.0, 0.007, "r0-trans")
    mv("right", 0.375, -0.100, 0.935, 0.0, 72.0, nat_yaw("right", 0.375, -0.100), 0.007, "r0-thov")
    mv("right", 0.375, -0.100, 0.815, 0.0, 78.0, nat_yaw("right", 0.375, -0.100), 0.007, "r0-tdn")
    mv("right", 0.375, -0.100, 0.815, 0.0, 78.0, nat_yaw("right", 0.375, -0.100), 0.038, "r0-topen")
    mv("right", 0.375, -0.100, 0.940, 0.0, 72.0, nat_yaw("right", 0.375, -0.100), 0.038, "r0-tup")
    # Push Drawer_r0_c1 shut so front-center staging (0.050, -0.260) is 100% unobstructed for Bar 3!
    mv("right", -0.015, -0.340, 0.838, 0.0, 20.0, 102.0, 0.000, "r0-shut1", is_tip=False)
    mv("right", -0.015, -0.210, 0.838, 0.0, 20.0, 102.0, 0.000, "r0-shut2", is_tip=False)
    mv("right", -0.015, -0.115, 0.838, 0.0, 20.0, 102.0, 0.000, "r0-shut3", is_tip=False)
    mv("right", 0.270, -0.260, 0.955, 0.0, 55.0, 92.0, 0.044, "r0-rpark")

    # --- BAR 3: GoldBar_r2_c0 (Top-row high-clearance lift + -X exit over ColLeft, with closed-loop retry) ---
    pull_drawer("left", "Drawer_r2_c0")
    for att in range(4):
        s = client.priv()
        bar = _get_bar(s, "GoldBar_r2_c0")
        if _in_tray(bar["center_xyz"]):
            break
        gx, gy, gz = bar["center_xyz"]
        # If bar already dropped onto open tabletop (below top-row drawer), pick straight from tabletop!
        if gz < 0.85:
            stage_and_deliver_r2_from_tabletop("GoldBar_r2_c0", (0.375, -0.025), flip_axis=(att % 2 == 1))
            continue

        pull_drawer("left", "Drawer_r2_c0")
        s = client.priv()
        drw = _get_drw(s, "Drawer_r2_c0")
        bar = _get_bar(s, "GoldBar_r2_c0")
        gx, gy, gz = bar["center_xyz"]
        gyaw = bar["rpy_deg"][2]
        col_left_x = drw["center_xyz"][0] - 0.0703
        front_inner_y = _drawer_handle_xyz(s, drw)[1] + 0.0450

        # Drawer_r2_c0 opens full 22 cm (front_inner_y ≈ -0.245), leaving >= 34 mm front clearance:
        # clamp the rock-solid 35 mm WAIST directly (g_open=0.0245 -> g_close=0.0070)!
        g_open, g_close = 0.0245, 0.0070
        tx = max(gx, col_left_x + g_open + 0.0115)
        ty = max(gy, front_inner_y + 0.031)
        yw = nat_yaw("left", tx, ty)
        rl = fold90(yw - gyaw)
        mode_str = "WAIST_35mm"
        print(f"\n=== PICK GoldBar_r2_c0 (att={att}, {mode_str}) bar=({gx:.4f},{gy:.4f},{gz:.4f}) yaw={gyaw:.1f} tx={tx:.4f} ty={ty:.4f} ===", flush=True)

        mv("left", -0.330, -0.310, 1.055, 0.0, 50.0, 90.0, g_open, f"r2a{att}-air1")
        mv("left", -0.320, ty, 1.062, 0.0, 56.0, nat_yaw("left", -0.320, ty), g_open, f"r2a{att}-airhi")
        mv("left", tx, ty, 1.062, 0.0, 56.0, yw, g_open, f"r2a{att}-overhi")
        mv("left", tx, ty, gz + 0.028, rl, 90.0, yw, g_open, f"r2a{att}-predn")
        mv("left", tx, ty, gz - 0.006, rl, 90.0, yw, g_open, f"r2a{att}-dn")
        mv("left", tx, ty, gz - 0.006, rl, 90.0, yw, g_close, f"r2a{att}-clamp")

        # Lift straight UP keeping bar horizontal so bottom clears ColLeft (1.0377)
        mv("left", tx, ty, 1.034, rl, 90.0, yw, g_close, f"r2a{att}-lift1")
        z_ex, p_ex = 1.058, 76.0
        for p_try, z_try in [(78.0, 1.058), (74.0, 1.059), (70.0, 1.060), (66.0, 1.061)]:
            r = mv("left", tx, ty, z_try, 0.0, p_try, yw, g_close, f"r2a{att}-lp{int(p_try)}")
            if not r.get("unreachable"):
                z_ex, p_ex = z_try, p_try
                break

        b_u = _get_bar(client.priv(), "GoldBar_r2_c0")
        if b_u["center_xyz"][2] > gz + 0.025:
            for ox in (-0.270, -0.335):
                r_e = mv("left", ox, ty, z_ex, 0.0, p_ex, nat_yaw("left", ox, ty), g_close, f"r2a{att}-ex{int(-ox*1000)}")
                if r_e.get("unreachable"):
                    mv("left", ox, ty, z_ex - 0.004, 0.0, p_ex - 6.0, nat_yaw("left", ox, ty), g_close, f"r2a{att}-exfb")

            b_ex = _get_bar(client.priv(), "GoldBar_r2_c0")
            if b_ex["center_xyz"][2] < 0.85:
                mv("left", -0.280, -0.340, 0.960, 0.0, 55.0, 90.0, 0.044, f"r2a{att}-lpark0")
                stage_and_deliver_r2_from_tabletop("GoldBar_r2_c0", (0.375, -0.025))
                continue

            mv("left", -0.260, -0.310, 1.020, 0.0, 65.0, nat_yaw("left", -0.260, -0.310), g_close, f"r2a{att}-front")
            mv("left", -0.050, -0.300, 0.940, 0.0, 72.0, nat_yaw("left", -0.050, -0.300), g_close, f"r2a{att}-mid")
            sx_t, sy_t = 0.050, -0.260
            mv("left", sx_t, sy_t, 0.870, 0.0, 80.0, nat_yaw("left", sx_t, sy_t), g_close, f"r2a{att}-sthov")
            mv("left", sx_t, sy_t, 0.795, 0.0, 84.0, nat_yaw("left", sx_t, sy_t), g_close, f"r2a{att}-stdn")
            mv("left", sx_t, sy_t, 0.795, 0.0, 84.0, nat_yaw("left", sx_t, sy_t), 0.044, f"r2a{att}-stopen")
            mv("left", sx_t, sy_t, 0.910, 0.0, 74.0, nat_yaw("left", sx_t, sy_t), 0.044, f"r2a{att}-stup")
            mv("left", -0.280, -0.340, 0.960, 0.0, 55.0, 90.0, 0.044, f"r2a{att}-lpark")

            b_st = _get_bar(client.priv(), "GoldBar_r2_c0")
            if b_st["center_xyz"][0] > 0.00 and b_st["center_xyz"][1] < -0.15 and b_st["center_xyz"][2] < 0.83:
                right_deliver_from_stage("GoldBar_r2_c0", (0.375, -0.025))

    s_fin = client.priv()
    print(f"\n=== FINAL cabinet_gold CHECK (sim_time={s_fin['proprioception'].get('sim_time_s')}s) ===", flush=True)
    cnt = _in_tray_count(s_fin)
    print(f"IN_TRAY_COUNT = {cnt}/{len(s_fin['targets'])}", flush=True)
    client.observe()
    if cnt == len(s_fin["targets"]):
        client.done(
            report="Opened cabinet drawers and extracted all 3 gold bars (GoldBar_r0_c1, GoldBar_r1_c0, GoldBar_r2_c0) onto DeliveryTray.",
        )
    fin = client.finalize(agent_meta={"mode": "oracle_demo", "oracle": "cabinet_gold", "seed": seed})
    return fin["summary"]
