"""Reproducible Dual-Arm Oracle Demo for luban_lock (Classic 6-Piece Hardwood Burr Puzzle)."""
from __future__ import annotations

import math
from typing import Any

from .common import OracleClient, fold90, nat_yaw, rot_rpy, mat_vec


def _get_bar(st: dict[str, Any], bid: int) -> dict[str, Any]:
    name = f"LubanBar_{bid}"
    return next(t for t in st["targets"] if t["name"] == name)


def _bar_axis_w(bar: dict[str, Any]) -> list[float]:
    ax_map = {"X": [1.0, 0.0, 0.0], "Y": [0.0, 1.0, 0.0], "Z": [0.0, 0.0, 1.0]}
    R = rot_rpy(*bar["rpy_deg"])
    return mat_vec(R, ax_map[bar["local_axis"]])


def _seg_seg_dist_3d(a0: list[float], a1: list[float], b0: list[float], b1: list[float]) -> float:
    u = [a1[i] - a0[i] for i in range(3)]
    v = [b1[i] - b0[i] for i in range(3)]
    w = [a0[i] - b0[i] for i in range(3)]
    a = sum(x * x for x in u)
    b = sum(u[i] * v[i] for i in range(3))
    c = sum(x * x for x in v)
    d = sum(u[i] * w[i] for i in range(3))
    e = sum(v[i] * w[i] for i in range(3))
    D = a * c - b * b
    sc = 0.0 if D < 1e-12 else max(0.0, min(1.0, (b * e - c * d) / D))
    tc = max(0.0, min(1.0, (e + b * sc) / c)) if c > 1e-12 else 0.0
    sc = max(0.0, min(1.0, (b * tc - d) / a)) if a > 1e-12 else 0.0
    return math.sqrt(sum((w[i] + sc * u[i] - tc * v[i]) ** 2 for i in range(3)))


def _bar_min_seg_dist(bar: dict[str, Any], all_bars: list[dict[str, Any]]) -> float:
    hl = 0.5 * float(bar.get("bar_length_m", 0.240)) - 0.006
    ax = _bar_axis_w(bar)
    c = bar["xyz"]
    a0 = [c[i] - hl * ax[i] for i in range(3)]
    a1 = [c[i] + hl * ax[i] for i in range(3)]
    best = float("inf")
    for o in all_bars:
        if o["name"] == bar["name"]:
            continue
        oax = _bar_axis_w(o)
        oc = o["xyz"]
        b0 = [oc[i] - hl * oax[i] for i in range(3)]
        b1 = [oc[i] + hl * oax[i] for i in range(3)]
        d = _seg_seg_dist_3d(a0, a1, b0, b1)
        if d < best:
            best = d
    return best


def run_luban_lock(client: OracleClient, seed: int = 0) -> dict[str, Any]:
    """Dual-arm cooperative Luban Lock disassembly:
    Left Arm steadies the lock while Right Arm slides out the Red Rosewood Key Bar (Bar 6) cleanly,
    then both arms extract & lay all 6 hardwood bars flat and neatly separated across the desk!"""
    mv = client.mv_arm
    client.reset()
    client.observe()

    def mv_safe(arm: str, x: float, y: float, z: float, rl: float, pt: float, yw: float, g: float, tag: str, dur: float = 0.65):
        res = mv(arm, x, y, z, rl, pt, yw, g, tag, duration_s=dur)
        if res.get("unreachable"):
            for pt_fb in (82.0, 74.0, 66.0):
                res = mv(arm, x, y, max(0.798, z), 0.0 if pt_fb < 78.0 else rl, pt_fb, yw, g, f"{tag}f", duration_s=dur)
                if not res.get("unreachable"):
                    break
        return res

    def park(arm: str, tag: str):
        px = -0.32 if arm == "left" else 0.32
        mv(arm, px, -0.26, 0.985, 0.0, 52.0, 90.0, 0.044, f"{tag}-pk", duration_s=0.55)

    def place_flat_horizontal(arm: str, dst_xy: tuple[float, float], grip_c: float, tag: str):
        dx, dy = dst_xy
        yw = nat_yaw(arm, dx, dy)
        mv_safe(arm, dx, dy, 1.040, 0.0, 82.0, yw, grip_c, f"{tag}-ov", dur=0.72)
        mv_safe(arm, dx, dy, 0.818, 0.0, 86.0, yw, grip_c, f"{tag}-dn", dur=0.70)
        mv_safe(arm, dx, dy, 0.818, 0.0, 86.0, yw, 0.044, f"{tag}-rel", dur=0.45)
        mv_safe(arm, dx, dy, 1.010, 0.0, 72.0, yw, 0.044, f"{tag}-up", dur=0.55)
        park(arm, tag)

    def lay_vertical_bar_flat(arm: str, dst_xy: tuple[float, float], grip_c: float, tag: str):
        """Tilt vertically held 24cm bar (gripped by top stub) cleanly to pitch=24 and lay gently flat onto desk."""
        dx, dy = dst_xy
        yw = nat_yaw(arm, dx, dy)
        mv_safe(arm, dx, dy, 1.080, 0.0, 55.0, yw, grip_c, f"{tag}-t1", dur=0.65)
        mv_safe(arm, dx, dy, 1.010, 0.0, 24.0, yw, grip_c, f"{tag}-t2", dur=0.65)
        mv_safe(arm, dx, dy, 0.865, 0.0, 22.0, yw, grip_c, f"{tag}-dn", dur=0.70)
        mv_safe(arm, dx, dy, 0.865, 0.0, 22.0, yw, 0.044, f"{tag}-rel", dur=0.48)
        mv_safe(arm, dx, dy, 1.020, 0.0, 45.0, yw, 0.044, f"{tag}-up", dur=0.55)
        park(arm, tag)

    def extract_bar(
        bid: int,
        pull_local: tuple[float, float, float],
        dst_xy: tuple[float, float],
        tag: str,
        prefer_arm: str | None = None,
        stub_sign: float = -1.0,
    ):
        b = _get_bar(client.priv(), bid)
        ax = _bar_axis_w(b)
        ctr = b["xyz"]
        R_bar = rot_rpy(*b["rpy_deg"])
        pv = mat_vec(R_bar, list(pull_local))
        is_vert = abs(ax[2]) > 0.55

        if is_vert:
            if ax[2] < 0:
                ax = [-v for v in ax]
            stub = [ctr[i] + 0.088 * ax[i] for i in range(3)]
        elif abs(stub_sign) < 1e-3:
            stub = list(ctr)
            if stub[1] < -0.33:
                s_neg = [ctr[i] - 0.085 * ax[i] for i in range(3)]
                s_pos = [ctr[i] + 0.085 * ax[i] for i in range(3)]
                stub = max([s_neg, s_pos, list(ctr)], key=lambda p: p[1])
        else:
            s_neg = [ctr[i] - 0.088 * ax[i] for i in range(3)]
            s_pos = [ctr[i] + 0.088 * ax[i] for i in range(3)]
            if stub_sign < 0:
                stub = s_neg if s_neg[1] <= s_pos[1] + 0.01 else s_pos
            else:
                stub = s_pos if s_pos[0] >= s_neg[0] - 0.01 else s_neg
            if stub[1] < -0.33:
                stub = s_pos if s_pos[1] >= s_neg[1] else s_neg

        # Enforce workspace-consistent arm selection so Left Arm never reaches across +X or Right Arm across -X!
        if stub[0] > 0.06:
            arm = "right"
        elif stub[0] < -0.06:
            arm = "left"
        else:
            arm = prefer_arm or ("left" if stub[0] < 0.0 else "right")
        if is_vert:
            yw = nat_yaw(arm, stub[0], stub[1])
            rl = 0.0
        else:
            byaw = math.degrees(math.atan2(ax[1], ax[0]))
            yw = nat_yaw(arm, stub[0], stub[1])
            rl = fold90(yw - byaw)

        print(f"\n=== [{tag}] Bar_{bid} ({b['wood']}, arm={arm}, vert={is_vert}) stub={[round(v,4) for v in stub]} pv={[round(v,3) for v in pv]} ===", flush=True)
        mv_safe(arm, stub[0], stub[1], min(1.13, stub[2] + 0.105), rl, 90.0, yw, 0.044, f"{tag}-hov", dur=0.70)
        mv_safe(arm, stub[0], stub[1], max(0.806, stub[2] - 0.002), rl, 90.0, yw, 0.044, f"{tag}-dn", dur=0.68)
        mv_safe(arm, stub[0], stub[1], max(0.806, stub[2] - 0.002), rl, 90.0, yw, 0.012, f"{tag}-cl", dur=0.55)

        # Pull cleanly in 2 smooth steps along live local unlocked direction!
        if math.sqrt(pv[0] ** 2 + pv[1] ** 2 + pv[2] ** 2) > 1e-3:
            for k, frac in ((1, 0.45), (2, 1.00)):
                px_t = stub[0] + frac * pv[0]
                py_t = max(-0.34, stub[1] + frac * pv[1])
                pz_t = max(0.806, stub[2] + frac * pv[2])
                mv_safe(arm, px_t, py_t, pz_t, rl, 90.0, nat_yaw(arm, px_t, py_t), 0.012, f"{tag}-p{k}", dur=0.65)
        px_e, py_e, pz_e = stub[0] + pv[0], max(-0.34, stub[1] + pv[1]), stub[2] + pv[2]
        mv_safe(arm, px_e, py_e, min(1.13, max(1.020, pz_e + 0.095)), rl, 82.0, nat_yaw(arm, px_e, py_e), 0.012, f"{tag}-lift", dur=0.62)
        # Always place onto an open slot reachable by the SAME arm that picked the bar (never cross midline!)
        if (arm == "right" and dst_xy[0] < 0.02) or (arm == "left" and dst_xy[0] > -0.02):
            bars_cur = client.priv()["targets"]
            same_side_slots = (
                [(+0.44, -0.14), (+0.32, -0.14), (+0.20, -0.14), (+0.40, +0.06), (+0.22, +0.06), (+0.12, -0.22)]
                if arm == "right"
                else [(-0.44, -0.14), (-0.32, -0.14), (-0.20, -0.14), (-0.40, +0.06), (-0.22, +0.06), (-0.12, -0.22)]
            )
            dst_xy = max(
                same_side_slots,
                key=lambda sl: min(
                    math.hypot(sl[0] - o["xyz"][0], sl[1] - o["xyz"][1])
                    for o in bars_cur
                    if o["name"] != f"LubanBar_{bid}"
                ),
            )
            print(f"  [{tag}] Auto-routed {arm} arm placement to open same-side slot {dst_xy}!", flush=True)

        if is_vert:
            lay_vertical_bar_flat(arm, dst_xy, 0.012, tag)
        else:
            place_flat_horizontal(arm, dst_xy, 0.012, tag)

    # --- STEP 1: Dual-Arm Key Bar Extraction (2.0x Scale: 46.6x46.6x240mm bars)! ---
    # Left Arm clamps Bar 1's left stub to hold the 6-piece burr rock-steady while Right Arm slides Bar 6 & Bar 5 out cleanly!
    b1 = _get_bar(client.priv(), 1)
    ax1 = _bar_axis_w(b1)
    s1 = [b1["xyz"][i] - 0.088 * ax1[i] for i in range(3)]
    yw1 = nat_yaw("left", s1[0], s1[1])
    rl1 = fold90(yw1 - math.degrees(math.atan2(ax1[1], ax1[0])))
    mv_safe("left", s1[0], s1[1], min(1.13, s1[2] + 0.105), rl1, 90.0, yw1, 0.044, "hold-hov", dur=0.70)
    mv_safe("left", s1[0], s1[1], s1[2] - 0.002, rl1, 90.0, yw1, 0.044, "hold-dn", dur=0.65)
    mv_safe("left", s1[0], s1[1], s1[2] - 0.002, rl1, 90.0, yw1, 0.012, "hold-cl", dur=0.55)

    # Right Arm pulls Red Rosewood Key Bar (Bar 6) cleanly out along -Y while Left Arm anchors Bar 1!
    extract_bar(6, (0.0, -0.145, 0.0), (+0.44, -0.14), "b6", prefer_arm="right", stub_sign=-1.0)

    # Keep Left Arm anchoring Bar 1 while Right Arm slides vertical SmokedWalnut Bar 5 cleanly out along +X!
    extract_bar(5, (+0.135, 0.0, 0.0), (+0.32, -0.10), "b5", prefer_arm="right")

    # Release Left Arm's stabilizing grip cleanly now that BOTH key bars (6 & 5) are extracted!
    mv_safe("left", s1[0], s1[1], s1[2] - 0.002, rl1, 90.0, yw1, 0.044, "hold-rel", dur=0.48)
    mv_safe("left", s1[0], s1[1], min(1.13, s1[2] + 0.110), rl1, 82.0, yw1, 0.044, "hold-up", dur=0.55)
    park("left", "hold")

    # --- STEP 3..6: Exact voxel-verified zero-wedge disassembly order: 1 -> 4 -> 3 -> 2 ---
    # Spread 24cm bars cleanly in parallel columns (>= 12cm spacing!)
    extract_bar(1, (0.0, +0.055, 0.08), (-0.44, -0.14), "b1", prefer_arm="left",  stub_sign=-1.0)
    extract_bar(4, (-0.135, 0.0, 0.0),  (-0.32, -0.10), "b4", prefer_arm="left",  stub_sign=-1.0)
    extract_bar(3, (0.0, +0.080, 0.07), (+0.18, -0.14), "b3", prefer_arm="right", stub_sign=+1.0)

    b2 = _get_bar(client.priv(), 2)
    ax2 = _bar_axis_w(b2)
    if abs(ax2[2]) > 0.30 or _bar_min_seg_dist(b2, client.priv()["targets"]) < 0.075:
        extract_bar(2, (0.0, 0.0, 0.04), (-0.18, -0.14), "b2", prefer_arm="left")

    # Same-side cleanup pass: check exact 3D segment-to-segment clearance (>= 72 mm margin vs 60 mm threshold)!
    left_slots  = [(-0.46, -0.14), (-0.34, -0.14), (-0.22, -0.14), (-0.42, +0.06), (-0.24, +0.06), (-0.10, -0.16)]
    right_slots = [(+0.46, -0.14), (+0.34, -0.14), (+0.22, -0.14), (+0.42, +0.06), (+0.24, +0.06), (+0.10, -0.16)]
    for _pass in range(3):
        bars_now = client.priv()["targets"]
        moved_any = False
        for b in bars_now:
            bid = int(b["id"])
            ax = _bar_axis_w(b)
            min_seg = _bar_min_seg_dist(b, bars_now)
            if abs(ax[2]) > 0.30 or min_seg < 0.072 or b["xyz"][2] > 0.835:
                arm_side = "right" if b["xyz"][0] >= 0.0 else "left"
                cand_slots = right_slots if arm_side == "right" else left_slots
                best_slot = max(
                    cand_slots,
                    key=lambda sl: min(
                        math.hypot(sl[0] - o["xyz"][0], sl[1] - o["xyz"][1])
                        for o in bars_now
                        if o["name"] != b["name"]
                    ),
                )
                print(
                    f"  [CLEANUP p{_pass}] Re-placing {b['name']} ({arm_side}, ax_z={ax[2]:+.2f}, min_seg={min_seg*1000:.1f}mm) -> {best_slot}",
                    flush=True,
                )
                extract_bar(bid, (0.0, 0.0, 0.05), best_slot, f"fix{bid}", prefer_arm=arm_side, stub_sign=0.0)
                bars_now = client.priv()["targets"]
                moved_any = True
        if not moved_any:
            break

    client.observe()
    st_fin = client.priv()
    print("\n=== FINAL luban_lock CHECK ===", flush=True)
    for b in st_fin["targets"]:
        ax = _bar_axis_w(b)
        print(f"  {b['name']} ({b['wood']}): xyz={[round(v,4) for v in b['xyz']]} ax_z={ax[2]:+.3f}", flush=True)
    client.done(
        report="Stabilized the Luban Lock with the left arm while extracting the rosewood key bar (Bar 6) with the right arm, then disassembled and laid all 6 hardwood bars flat and separated."
    )
    fin = client.finalize(agent_meta={"mode": "oracle_demo", "oracle": "luban_lock", "seed": seed})
    return fin["summary"]
