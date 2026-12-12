"""Reproducible Oracle Demo for fruit_basket: Full Wicker Fruit Basket Rotten Apple Sorting."""
from __future__ import annotations

import math
from typing import Any

from .common import OracleClient, nat_yaw


def _in_waste(xyz: list[float]) -> bool:
    dx, dy = xyz[0] - 0.31, xyz[1] - (-0.04)
    a = math.radians(10.0)
    lx = dx * math.cos(a) - dy * math.sin(a)
    ly = dx * math.sin(a) + dy * math.cos(a)
    return abs(lx) <= 0.088 and abs(ly) <= 0.088 and 0.760 <= xyz[2] <= 0.930


def _in_source_basket(xyz: list[float]) -> bool:
    return abs(xyz[0] - 0.0) <= 0.145 and abs(xyz[1] - (-0.03)) <= 0.115


def _get_obj(s: dict[str, Any], name: str) -> dict[str, Any] | None:
    for a in s["targets"] + s["good_apples"]:
        if a["name"] == name:
            return a
    return None


def run_fruit_basket(client: OracleClient, seed: int = 0) -> dict[str, Any]:
    def mv(arm: str, x: float, y: float, z: float, roll: float, pitch: float, yaw: float, g: float, label: str = ""):
        return client.mv_arm(arm, x, y, z, roll, pitch, yaw, g, label=label, is_tip=True, z_min=0.7905)

    def mv_try(arm: str, x: float, y: float, rzp_list: list[tuple[float, float, float]], yaw: float, g: float, label: str = "", max_err: float = 1.5):
        best = None
        best_err = 999.0
        res = {}
        for rl, z, pt in rzp_list:
            res = mv(arm, x, y, z, rl, pt, yaw, g, f"{label}_r{int(rl)}_z{int(z*1000)}_p{int(pt)}")
            err = (res.get("ik_error_cm") or {}).get(arm)
            if not res.get("unreachable") and err is not None:
                if err < best_err:
                    best_err = err
                    best = (res, rl, z, pt)
                if err <= max_err:
                    return res, rl, z, pt
        if best is not None:
            return best
        rl, z, pt = rzp_list[-1]
        return res, rl, z, pt

    def mv_try_y(arm: str, x: float, y: float, rzpy_list: list[tuple[float, float, float, float]], g: float, label: str = "", max_err: float = 1.4):
        best = None
        best_err = 999.0
        res = {}
        for rl, z, pt, yw in rzpy_list:
            res = mv(arm, x, y, z, rl, pt, yw, g, f"{label}_z{int(z*1000)}_p{int(pt)}_y{int(yw)}")
            err = (res.get("ik_error_cm") or {}).get(arm)
            if not res.get("unreachable") and err is not None:
                if err < best_err:
                    best_err = err
                    best = (res, rl, z, pt, yw)
                if err <= max_err:
                    return res, rl, z, pt, yw
        if best is not None:
            return best
        rl, z, pt, yw = rzpy_list[-1]
        return res, rl, z, pt, yw

    parked = {"left": False, "right": False}

    def park(arm: str):
        if parked[arm]:
            return
        if arm == "left":
            mv("left", -0.340, -0.280, 0.995, 0.0, 55.0, 90.0, 0.044, "l_park")
        else:
            mv("right", 0.340, -0.280, 0.995, 0.0, 55.0, 90.0, 0.044, "r_park")
        parked[arm] = True

    crate_slots = [
        (-0.365, -0.075), (-0.265, -0.075), (-0.365,  0.005), (-0.265,  0.005),
        (-0.315, -0.035), (-0.355, -0.035), (-0.275, -0.035), (-0.315, -0.075),
        (-0.315,  0.015), (-0.360, -0.050), (-0.270, -0.050), (-0.315, -0.010),
    ]
    front_safe_slots = [
        (-0.070, -0.255), (0.005, -0.255), (0.080, -0.265), (-0.140, -0.255),
        (-0.035, -0.320), (0.045, -0.320), (0.125, -0.305),
    ]
    waste_slots = [
        (0.280, -0.068), (0.340, -0.068), (0.280, -0.012), (0.340, -0.012),
    ]
    crate_i = 0
    front_i = 0
    waste_i = 0

    def pick_apple(arm: str, name: str, att: int = 0) -> tuple[bool, float]:
        parked[arm] = False
        a = _get_obj(client.priv(), name)
        assert a is not None
        ax, ay, az = a["center_xyz"]
        bx, by = (-0.30, -0.45) if arm == "left" else (0.30, -0.45)
        r_arm = math.hypot(ax - bx, ay - by)
        yw = nat_yaw(arm, ax, ay)
        g_op = 0.042
        g_cl = 0.0165 if att == 0 else 0.0150
        z_g = max(0.774, az - 0.007)
        p_hov = 64.0 if r_arm > 0.47 else 74.0
        p_up0 = 60.0 if r_arm > 0.47 else 72.0
        p_up1 = 58.0 if r_arm > 0.47 else 68.0
        if r_arm > 0.47:
            rzp_dn = [(0.0, z_g, 74.0), (90.0, z_g, 74.0), (0.0, z_g + 0.006, 70.0), (90.0, z_g + 0.006, 70.0)]
        else:
            rzp_dn = [(0.0, z_g, 82.0), (90.0, z_g, 82.0), (0.0, z_g + 0.006, 76.0), (90.0, z_g + 0.006, 76.0)]
        if att > 0:
            rzp_dn = [
                (-45.0, z_g, 74.0 if r_arm > 0.47 else 82.0),
                (90.0, z_g, 74.0 if r_arm > 0.47 else 82.0),
                (45.0, z_g, 74.0 if r_arm > 0.47 else 82.0),
                (0.0, z_g + 0.005, 70.0 if r_arm > 0.47 else 78.0),
            ]
        # Narrower opening (0.037 vs 0.042) when tucked near basket walls avoids wicker corner snag!
        if abs(ax) > 0.075 or ay > 0.020:
            g_op = 0.037
        mv_try(arm, ax, ay, [(rzp_dn[0][0], 0.960, p_hov), (rzp_dn[0][0], 0.960, 56.0)], yw, g_op, f"{name}-hov")
        _, rlu, zu, ptu = mv_try(arm, ax, ay, rzp_dn, yw, g_op, f"{name}-dn", max_err=1.6)
        mv(arm, ax, ay, zu, rlu, ptu, yw, g_cl, f"{name}-cl")
        mv_try(arm, ax, ay, [(rlu, 0.915, p_up0), (0.0, 0.915, 58.0)], yw, g_cl, f"{name}-up0")
        mv_try(arm, ax, ay, [(0.0, 0.975, p_up1), (0.0, 0.975, 52.0)], yw, g_cl, f"{name}-up1")
        au = _get_obj(client.priv(), name)
        assert au is not None
        return (au["center_xyz"][2] > 0.905), g_cl

    def drop_into_crate(name: str, g_hold: float):
        nonlocal crate_i
        dx, dy = crate_slots[crate_i % len(crate_slots)]
        crate_i += 1
        yw = nat_yaw("left", dx, dy)
        mv_try("left", dx, dy, [(0.0, 0.965, 70.0), (0.0, 0.965, 60.0)], yw, g_hold, f"{name}-chov")
        mv_try("left", dx, dy, [(0.0, 0.855, 80.0), (0.0, 0.855, 70.0)], yw, g_hold, f"{name}-cdn")
        mv_try("left", dx, dy, [(0.0, 0.855, 80.0), (0.0, 0.855, 70.0)], yw, 0.044, f"{name}-cop")
        mv_try("left", dx, dy, [(0.0, 0.965, 64.0)], yw, 0.044, f"{name}-cup")

    def drop_into_waste(name: str, g_hold: float):
        nonlocal waste_i
        dx, dy = waste_slots[waste_i % len(waste_slots)]
        waste_i += 1
        yw = nat_yaw("right", dx, dy)
        mv_try("right", dx, dy, [(0.0, 0.965, 70.0), (0.0, 0.965, 60.0)], yw, g_hold, f"{name}-whov")
        mv_try("right", dx, dy, [(0.0, 0.865, 80.0), (0.0, 0.865, 70.0)], yw, g_hold, f"{name}-wdn")
        mv_try("right", dx, dy, [(0.0, 0.865, 80.0), (0.0, 0.865, 70.0)], yw, 0.044, f"{name}-wop")
        mv_try("right", dx, dy, [(0.0, 0.965, 64.0)], yw, 0.044, f"{name}-wup")

    def move_good_out(gname: str) -> bool:
        nonlocal front_i
        a = _get_obj(client.priv(), gname)
        assert a is not None
        if not _in_source_basket(a["center_xyz"]):
            return True
        gx, _, _ = a["center_xyz"]
        if gx <= 0.020:
            park("right")
            for att in range(2):
                ok, g_hold = pick_apple("left", gname, att=att)
                if ok:
                    drop_into_crate(gname, g_hold)
                    return True
            return False
        park("left")
        for att in range(2):
            ok, g_hold = pick_apple("right", gname, att=att)
            if ok:
                stx, sty = front_safe_slots[front_i % len(front_safe_slots)]
                front_i += 1
                yw_s = nat_yaw("right", stx, sty)
                mv_try("right", stx, sty, [(0.0, 0.955, 72.0), (0.0, 0.955, 62.0)], yw_s, g_hold, f"{gname}-fshov")
                mv_try("right", stx, sty, [(0.0, 0.793, 82.0), (0.0, 0.793, 72.0)], yw_s, g_hold, f"{gname}-fsdn")
                mv_try("right", stx, sty, [(0.0, 0.793, 82.0), (0.0, 0.793, 72.0)], yw_s, 0.044, f"{gname}-fsop")
                mv_try("right", stx, sty, [(0.0, 0.955, 66.0)], yw_s, 0.044, f"{gname}-fsup")
                return True
        return False

    def pick_right_front_rim_and_drop(rname: str) -> bool:
        """Specialized front-rim clear pick (yaw=90, pitch=96..88 tilts forearm +Y clear of wicker rim) + inward roll fallback."""
        park("left")
        parked["right"] = False
        for att in range(2):
            rt = _get_obj(client.priv(), rname)
            assert rt is not None
            if _in_waste(rt["center_xyz"]):
                return True
            ax, ay, az = rt["center_xyz"]
            nyw = nat_yaw("right", ax, ay)
            z1 = max(0.778, az - 0.005)
            z2 = max(0.785, az + 0.002)
            g_op, g_cl = 0.039, 0.0155
            mv_try_y("right", ax, ay, [(0.0, 0.955, 76.0, 90.0), (0.0, 0.955, 66.0, nyw)], g_op, f"{rname}-frhov{att}")
            if ay < -0.070:
                cands = [
                    (0.0, z1, 96.0, 90.0), (0.0, z1, 90.0, 90.0),
                    (0.0, z2, 96.0, 90.0), (0.0, z2, 88.0, 90.0),
                    (0.0, z2, 82.0, nyw),
                ]
            else:
                cands = [(0.0, z1, 80.0, nyw), (90.0, z1, 80.0, nyw), (0.0, z2, 74.0, nyw)]
            _, rlu, zu, ptu, ywu = mv_try_y("right", ax, ay, cands, g_op, f"{rname}-frdn{att}", max_err=1.4)
            mv("right", ax, ay, zu, rlu, ptu, ywu, g_cl, f"{rname}-frcl{att}")
            mv_try_y("right", ax, ay, [(0.0, 0.920, min(ptu, 76.0), ywu), (0.0, 0.920, 62.0, nyw)], g_cl, f"{rname}-frup0")
            mv_try_y("right", ax, ay, [(0.0, 0.975, 62.0, nyw), (0.0, 0.975, 54.0, nyw)], g_cl, f"{rname}-frup1")
            rtu = _get_obj(client.priv(), rname)
            assert rtu is not None
            if rtu["center_xyz"][2] > 0.905:
                drop_into_waste(rname, g_cl)
                return _in_waste(_get_obj(client.priv(), rname)["center_xyz"])
            if att == 0:
                # Roll inward away from front wicker rim into open basket center (+0.025, -0.020)
                rt2 = _get_obj(client.priv(), rname)
                assert rt2 is not None
                ax2, ay2, _ = rt2["center_xyz"]
                mv_try_y("right", ax2, ay2 - 0.012, [(0.0, 0.945, 92.0, 90.0), (0.0, 0.945, 80.0, 90.0)], 0.008, f"{rname}-rlhov")
                mv_try_y("right", ax2, ay2 - 0.012, [(0.0, 0.815, 96.0, 90.0), (0.0, 0.815, 90.0, 90.0)], 0.008, f"{rname}-rldn")
                yw_c = nat_yaw("right", 0.025, -0.020)
                mv_try_y("right", 0.025, -0.020, [(0.0, 0.815, 84.0, yw_c), (0.0, 0.815, 74.0, yw_c)], 0.008, f"{rname}-rlgo")
                mv_try_y("right", 0.025, -0.020, [(0.0, 0.955, 66.0, yw_c)], 0.042, f"{rname}-rlup")
        return _in_waste(_get_obj(client.priv(), rname)["center_xyz"])

    def deliver_rotten(rname: str) -> bool:
        for att in range(2):
            s_now = client.priv()
            if s_now["proprioception"].get("sim_time_s", 0) > 282:
                return False
            rt = _get_obj(s_now, rname)
            assert rt is not None
            if _in_waste(rt["center_xyz"]):
                return True
            rx, ry, rz = rt["center_xyz"]

            blockers = []
            for gd in s_now["good_apples"]:
                gx, gy, gz = gd["center_xyz"]
                if not _in_source_basket(gd["center_xyz"]):
                    continue
                d = math.hypot(gx - rx, gy - ry)
                if d < 0.082 and gz > rz + 0.015:
                    blockers.append((0, -gz, d, gd["name"]))
                elif att == 1 and d < 0.082 and gz >= rz - 0.015:
                    blockers.append((1, -gz, d, gd["name"]))
            blockers.sort()
            if att == 1:
                blockers = blockers[:2]
            for _, _, _, gname in blockers:
                if client.priv()["proprioception"].get("sim_time_s", 0) > 265:
                    break
                move_good_out(gname)

            rt = _get_obj(client.priv(), rname)
            assert rt is not None
            rx, ry, rz = rt["center_xyz"]
            if _in_waste(rt["center_xyz"]):
                return True

            if rx >= -0.042:
                if ry < -0.070:
                    if pick_right_front_rim_and_drop(rname):
                        return True
                    continue
                park("left")
                ok, g_hold = pick_apple("right", rname, att=att)
                if ok:
                    drop_into_waste(rname, g_hold)
                    if _in_waste(_get_obj(client.priv(), rname)["center_xyz"]):
                        return True
            else:
                park("right")
                ok, g_hold = pick_apple("left", rname, att=att)
                if not ok:
                    continue
                stx, sty = 0.135, -0.235
                yw_s = nat_yaw("left", stx, sty)
                mv_try("left", stx, sty, [(0.0, 0.955, 68.0), (0.0, 0.955, 58.0)], yw_s, g_hold, f"{rname}-lshov")
                mv_try("left", stx, sty, [(0.0, 0.793, 80.0), (0.0, 0.793, 72.0)], yw_s, g_hold, f"{rname}-lsdn")
                mv_try("left", stx, sty, [(0.0, 0.793, 80.0), (0.0, 0.793, 72.0)], yw_s, 0.044, f"{rname}-lsop")
                mv_try("left", stx, sty, [(0.0, 0.955, 64.0)], yw_s, 0.044, f"{rname}-lsup")
                park("left")

                rts = _get_obj(client.priv(), rname)
                assert rts is not None
                sx, sy, sz = rts["center_xyz"]
                if sx > -0.02 and sy < -0.15 and sz > 0.75:
                    ok2, g_h2 = pick_apple("right", rname, att=0)
                    if ok2:
                        drop_into_waste(rname, g_h2)
                        if _in_waste(_get_obj(client.priv(), rname)["center_xyz"]):
                            return True
        return _in_waste(_get_obj(client.priv(), rname)["center_xyz"])

    client.reset()
    client.observe()
    s0 = client.priv()
    order = sorted(s0["targets"], key=lambda r: (r["center_xyz"][1], r["center_xyz"][0]))
    print("EXECUTION ORDER:", [r["name"] for r in order], flush=True)

    for pass_i in range(2):
        s_cur = client.priv()
        if s_cur["proprioception"].get("sim_time_s", 0) > 272:
            break
        rem = [r for r in order if not _in_waste(_get_obj(s_cur, r["name"])["center_xyz"])]
        if not rem:
            break
        for r in rem:
            print(f"\n=== PASS {pass_i} TARGET {r['name']} ===", flush=True)
            deliver_rotten(r["name"])

    # Final cleanup for any remaining rotten apple exposed in basket (arm-aware + back-left corner nudge!)
    for r in order:
        s_now = client.priv()
        if s_now["proprioception"].get("sim_time_s", 0) > 286:
            break
        rt = _get_obj(s_now, r["name"])
        if rt is None or _in_waste(rt["center_xyz"]):
            continue
        rx, ry, rz = rt["center_xyz"]
        if rx >= -0.042:
            pick_right_front_rim_and_drop(r["name"])
        else:
            # Tucked in left/back-left corner: nudge gently toward open basket center (-0.015, -0.030) with closed left tip, then deliver!
            park("right")
            parked["left"] = False
            sx0 = max(-0.125, rx - 0.025)
            sy0 = min(0.062, ry + 0.028)
            yw0 = nat_yaw("left", sx0, sy0)
            yw1 = nat_yaw("left", -0.010, -0.035)
            mv_try("left", sx0, sy0, [(0.0, 0.945, 66.0), (0.0, 0.945, 58.0)], yw0, 0.006, f"{r['name']}-lnhov")
            mv_try("left", sx0, sy0, [(0.0, 0.815, 72.0), (0.0, 0.815, 64.0)], yw0, 0.006, f"{r['name']}-lndn")
            mv_try("left", -0.010, -0.035, [(0.0, 0.815, 76.0), (0.0, 0.815, 68.0)], yw1, 0.006, f"{r['name']}-lngo")
            mv_try("left", -0.010, -0.035, [(0.0, 0.955, 64.0)], yw1, 0.042, f"{r['name']}-lnup")
            deliver_rotten(r["name"])

    s_fin = client.priv()
    rec = sum(1 for rt in s_fin["targets"] if _in_waste(rt["center_xyz"]))
    false_disc = [g["name"] for g in s_fin["good_apples"] if _in_waste(g["center_xyz"])]
    print(f"\n=== FINAL fruit_basket CHECK: {rec}/{len(s_fin['targets'])} | FALSE_DISCARD={len(false_disc)} | sim_time={s_fin['proprioception'].get('sim_time_s')}s ===", flush=True)
    park("left")
    park("right")
    client.observe()
    if rec == len(s_fin["targets"]) and len(false_disc) == 0:
        client.done(
            report="Moved blocking healthy apples safely out of the basket and discarded all 4 spoiled apples into WasteFruitBasket with 0 healthy apples discarded.",
        )
    fin = client.finalize(agent_meta={"mode": "oracle_demo", "oracle": "fruit_basket", "seed": seed})
    return fin["summary"]
