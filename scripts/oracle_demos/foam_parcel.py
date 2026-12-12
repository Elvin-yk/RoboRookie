"""Reproducible Oracle Demo for foam_parcel: Mixed-Foam Shipping Box Unboxing."""
from __future__ import annotations

import math
from typing import Any

from .common import OracleClient, fold90, nat_yaw


def _on_mat(xyz: list[float]) -> bool:
    return math.hypot(xyz[0] - 0.37, xyz[1] - (-0.04)) <= 0.132 and 0.745 <= xyz[2] <= 1.030


def _get_can(s: dict[str, Any], name: str) -> dict[str, Any]:
    return next(t for t in s["targets"] if t["name"] == name)


def _can_waist_roll(t: dict[str, Any], yw: float) -> float:
    ax, ay, az = t.get("local_z_axis", [1.0, 0.0, 0.0])
    if abs(az) > 0.72:
        return 0.0
    cyaw = math.degrees(math.atan2(ay, ax))
    return fold90(yw - cyaw)


def run_foam_parcel(client: OracleClient, seed: int = 0) -> dict[str, Any]:
    mv = client.mv_arm

    def mv_try(arm: str, x: float, y: float, zp_list: list[tuple[float, float]], roll: float, yaw: float, g: float, label: str = ""):
        res = {}
        for z, pt in zp_list:
            rl = roll if abs(pt - 90.0) <= 10.0 else 0.0
            res = mv(arm, x, y, z, rl, pt, yaw, g, f"{label}_z{int(z*1000)}_p{int(pt)}")
            if not res.get("unreachable"):
                return res
        return res

    def park(arm: str):
        if arm == "left":
            mv("left", -0.320, -0.280, 0.990, 0.0, 55.0, 90.0, 0.044, "l_park")
        else:
            mv("right", 0.300, -0.270, 0.990, 0.0, 55.0, 90.0, 0.044, "r_park")

    def deliver_right_to_mat(name: str, drop_xy: tuple[float, float], g_hold: float = 0.010):
        dx, dy = drop_xy
        yw_d = nat_yaw("right", dx, dy)
        mv_try("right", 0.250, -0.140, [(1.020, 62.0), (1.010, 54.0)], 0.0, nat_yaw("right", 0.250, -0.140), g_hold, f"{name}-mtrans")
        mv_try("right", dx, dy, [(1.010, 62.0), (1.000, 54.0)], 0.0, yw_d, g_hold, f"{name}-mhov")
        mv_try("right", dx, dy, [(0.870, 82.0), (0.870, 72.0)], 0.0, yw_d, g_hold, f"{name}-mmid")
        mv_try("right", dx, dy, [(0.796, 84.0), (0.798, 76.0)], 0.0, yw_d, g_hold, f"{name}-mdn")
        mv_try("right", dx, dy, [(0.796, 84.0), (0.798, 76.0)], 0.0, yw_d, 0.044, f"{name}-mopen")
        mv_try("right", dx, dy, [(0.970, 68.0), (0.970, 58.0)], 0.0, yw_d, 0.044, f"{name}-mup")
        park("right")

    def stage_left_outside_flap_and_deliver(name: str, drop_xy: tuple[float, float], g_hold: float = 0.010):
        # Stage strictly at (0.145, -0.325) outside ShippingBox's splayed front flap (y < -0.29)
        mv_try("left", -0.140, -0.295, [(1.020, 64.0), (1.010, 56.0)], 0.0, nat_yaw("left", -0.140, -0.295), g_hold, f"{name}-lout")
        mv_try("left", 0.020, -0.320, [(1.000, 70.0), (0.990, 62.0)], 0.0, nat_yaw("left", 0.020, -0.320), g_hold, f"{name}-lmid")
        mv_try("left", 0.145, -0.325, [(0.910, 78.0), (0.910, 70.0)], 0.0, nat_yaw("left", 0.145, -0.325), g_hold, f"{name}-sthov")
        mv_try("left", 0.145, -0.325, [(0.798, 82.0), (0.798, 74.0)], 0.0, nat_yaw("left", 0.145, -0.325), g_hold, f"{name}-stdn")
        mv_try("left", 0.145, -0.325, [(0.798, 82.0), (0.798, 74.0)], 0.0, nat_yaw("left", 0.145, -0.325), 0.044, f"{name}-stopen")
        mv_try("left", 0.145, -0.325, [(0.960, 66.0)], 0.0, nat_yaw("left", 0.145, -0.325), 0.044, f"{name}-stup")
        park("left")

        for _r in range(2):
            t_st = _get_can(client.priv(), name)
            if _on_mat(t_st["center_xyz"]):
                return
            sx, sy, sz = t_st["center_xyz"]
            print(f"  STAGED {name} OUTSIDE FLAP: ({sx:.4f},{sy:.4f},{sz:.4f})", flush=True)
            if sx > 0.03 and sy < -0.24:
                ryw = nat_yaw("right", sx, sy)
                rrl = _can_waist_roll(t_st, ryw)
                mv_try("right", sx, sy, [(0.915, 90.0), (0.915, 78.0)], rrl, ryw, 0.044, f"{name}-rhov")
                z_rp = max(0.785, sz - 0.008)
                mv_try("right", sx, sy, [(z_rp, 90.0), (z_rp, 80.0)], rrl, ryw, 0.044, f"{name}-rdn")
                mv_try("right", sx, sy, [(z_rp, 90.0), (z_rp, 80.0)], rrl, ryw, 0.010, f"{name}-rcl")
                mv_try("right", sx, sy, [(0.920, 90.0), (0.945, 76.0)], rrl, ryw, 0.010, f"{name}-rup1")
                mv_try("right", sx, sy, [(1.010, 66.0), (1.000, 58.0)], 0.0, ryw, 0.010, f"{name}-rup2")
                if _get_can(client.priv(), name)["center_xyz"][2] > 0.900:
                    deliver_right_to_mat(name, drop_xy, g_hold=0.010)
                    return
                park("right")

    def sweep_foam_over(arm: str, cx: float, cy: float, cz: float, tag: str):
        # Part overlying foam pieces away from a deeply buried can before waist-grasping
        park("left" if arm == "right" else "right")
        sx = max(-0.23, min(0.09, cx - 0.055 if arm == "left" else cx + 0.055))
        sy = max(-0.16, min(0.08, cy - 0.040))
        ex = max(-0.23, min(0.09, cx + 0.075 if arm == "left" else cx - 0.075))
        ey = max(-0.16, min(0.09, cy + 0.065))
        z_sw = max(0.822, cz + 0.025)
        yw_s, yw_e = nat_yaw(arm, sx, sy), nat_yaw(arm, ex, ey)
        mv_try(arm, sx, sy, [(0.970, 68.0), (0.970, 60.0)], 0.0, yw_s, 0.036, f"{tag}-swhov")
        mv_try(arm, sx, sy, [(z_sw, 76.0), (z_sw, 68.0)], 0.0, yw_s, 0.036, f"{tag}-swdn")
        mv_try(arm, ex, ey, [(z_sw, 76.0), (z_sw, 68.0)], 0.0, yw_e, 0.036, f"{tag}-swgo")
        mv_try(arm, ex, ey, [(0.970, 64.0), (0.970, 56.0)], 0.0, yw_e, 0.044, f"{tag}-swup")

    def pick_and_deliver_can(name: str, drop_xy: tuple[float, float], rnd: int = 0) -> bool:
        t = _get_can(client.priv(), name)
        if _on_mat(t["center_xyz"]):
            return True
        cx, cy, cz = t["center_xyz"]
        # Already staged outside box on right tabletop?
        if cx > 0.03 and cy < -0.24:
            park("left")
            stage_left_outside_flap_and_deliver(name, drop_xy, g_hold=0.010)
            return _on_mat(_get_can(client.priv(), name)["center_xyz"])

        arm = "right" if cx > -0.025 else "left"
        if rnd > 0 and cz < 0.815:
            sweep_foam_over(arm, cx, cy, cz, f"{name}-r{rnd}")
            t = _get_can(client.priv(), name)
            cx, cy, cz = t["center_xyz"]
            arm = "right" if cx > -0.025 else "left"

        # If can is tucked tightly against the front wall (y < -0.115), gently pull/push it slightly inward first
        if cy < -0.115 and rnd == 0:
            park("right")
            yw_b = nat_yaw("left", cx, -0.168)
            rl_par = fold90(yw_b - 90.0)
            mv_try("left", cx, -0.110, [(0.960, 74.0), (0.960, 66.0)], 0.0, yw_b, 0.025, f"{name}-bden")
            mv_try("left", cx, -0.166, [(0.920, 90.0), (0.920, 80.0)], rl_par, yw_b, 0.025, f"{name}-bdal")
            mv_try("left", cx, -0.168, [(0.810, 90.0), (0.810, 82.0)], rl_par, yw_b, 0.025, f"{name}-bddn")
            mv_try("left", cx, -0.025, [(0.810, 88.0), (0.810, 80.0)], rl_par, nat_yaw("left", cx, -0.025), 0.025, f"{name}-bdpu")
            mv_try("left", cx, -0.025, [(0.955, 68.0)], 0.0, nat_yaw("left", cx, -0.025), 0.044, f"{name}-bdup")
            t = _get_can(client.priv(), name)
            cx, cy, cz = t["center_xyz"]
            arm = "right" if cx > -0.025 else "left"

        park("left" if arm == "right" else "right")
        ax, ay, az = t["local_z_axis"]
        yw = nat_yaw(arm, cx, cy)
        rl = _can_waist_roll(t, yw)
        print(f"\n>>> {name} WAIST PICK (arm={arm}, rnd={rnd}): ({cx:.4f},{cy:.4f},{cz:.4f}) yw={yw:.1f} rl={rl:.1f}", flush=True)
        mv_try(arm, cx, cy, [(0.970, 72.0), (0.970, 64.0), (0.970, 56.0)], 0.0, yw, 0.044, f"{name}-en")
        z_g = max(0.786, cz - 0.008)
        r_al = mv_try(arm, cx, cy, [(0.920, 90.0), (0.900, 90.0)], rl, yw, 0.044, f"{name}-al")
        if not r_al.get("unreachable"):
            mv_try(arm, cx, cy, [(z_g, 90.0), (z_g + 0.006, 86.0)], rl, yw, 0.044, f"{name}-dn")
            mv_try(arm, cx, cy, [(z_g, 90.0), (z_g + 0.006, 86.0)], rl, yw, 0.010, f"{name}-cl")
            mv_try(arm, cx, cy, [(0.935, 90.0), (0.945, 76.0)], rl, yw, 0.010, f"{name}-up1")
        else:
            cyaw = math.degrees(math.atan2(ay, ax)) if abs(az) <= 0.72 else yw
            yw1, yw2c = cyaw, (cyaw + 180.0 if cyaw <= 0 else cyaw - 180.0)
            yw_u = yw1 if abs(((yw1 - yw + 180) % 360) - 180) < abs(((yw2c - yw + 180) % 360) - 180) else yw2c
            # Try wrist aligned with can axis, or fallback to natural yaw
            res_dn = mv_try(arm, cx, cy, [(z_g, 78.0), (z_g, 72.0), (z_g, 66.0)], 0.0, yw_u, 0.044, f"{name}-dnfb")
            use_yw = yw_u
            if res_dn.get("unreachable"):
                use_yw = yw
                mv_try(arm, cx, cy, [(z_g, 78.0), (z_g, 72.0), (z_g, 66.0)], 0.0, use_yw, 0.044, f"{name}-dnny")
            mv_try(arm, cx, cy, [(z_g, 78.0), (z_g, 72.0), (z_g, 66.0)], 0.0, use_yw, 0.010, f"{name}-clfb")
            mv_try(arm, cx, cy, [(0.945, 68.0), (0.945, 60.0)], 0.0, use_yw, 0.010, f"{name}-up1fb")
        mv_try(arm, cx, cy, [(1.020, 62.0), (1.010, 54.0)], 0.0, yw, 0.010, f"{name}-up2")
        if _get_can(client.priv(), name)["center_xyz"][2] > 0.905:
            if arm == "right":
                deliver_right_to_mat(name, drop_xy, g_hold=0.010)
            else:
                stage_left_outside_flap_and_deliver(name, drop_xy, g_hold=0.010)
            return _on_mat(_get_can(client.priv(), name)["center_xyz"])
        park(arm)
        return False

    client.reset()
    client.observe()

    drop_map = {
        "TargetCan_0": (0.340, -0.095),
        "TargetCan_1": (0.405, -0.055),
        "TargetCan_2": (0.355,  0.015),
        "TargetCan_3": (0.395,  0.015),
        "TargetCan_4": (0.335, -0.025),
    }

    for rnd in range(4):
        s_now = client.priv()
        if s_now["proprioception"].get("sim_time_s", 0) > 250:
            break
        rem = [t for t in s_now["targets"] if not _on_mat(t["center_xyz"])]
        if not rem:
            break
        # Pick highest / rightmost exposed cans first
        rem.sort(key=lambda t: (-round(t["center_xyz"][2], 2), -t["center_xyz"][0]))
        for t in rem:
            if client.priv()["proprioception"].get("sim_time_s", 0) > 260:
                break
            pick_and_deliver_can(t["name"], drop_map.get(t["name"], (0.37, -0.04)), rnd=rnd)

    s_fin = client.priv()
    print(f"\n=== FINAL foam_parcel CHECK (sim_time={s_fin['proprioception'].get('sim_time_s')}s) ===", flush=True)
    cnt = sum(1 for t in s_fin["targets"] if _on_mat(t["center_xyz"]))
    for t in s_fin["targets"]:
        print(f"  {t['name']}: ctr={[round(v, 4) for v in t['center_xyz']]} on_mat={_on_mat(t['center_xyz'])}", flush=True)
    print(f"ON_MAT_COUNT = {cnt}/{len(s_fin['targets'])}", flush=True)
    client.observe()
    if cnt == len(s_fin["targets"]):
        client.done(
            report="Unboxed and delivered all 3 Tomato Soup Cans (TargetCan_0..2) from ShippingBox onto DeliveryMat.",
        )
    fin = client.finalize(agent_meta={"mode": "oracle_demo", "oracle": "foam_parcel", "seed": seed})
    return fin["summary"]
