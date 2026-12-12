"""Reproducible Oracle Demo for cat_litter: Real-Physics Slotted-Scoop Cat Litter Cleaning.

Strictly uses the ergonomic 140-deg (+40 deg tilted handle) double-curved slotted litter scoop
via real PhysX contacts:
  - Direct single-arm roll=90 axial form-closure grasp dead-center on the 25 mm top/bottom faces
    of the 128 mm handle (zero bimanual handoff, zero side bump, full mechanical form-closure).
  - Exact live EE-frame rigid FK + rim-safe floor-hugging glides + blade-pivoted 3-stage lift
    clearing the inward-overhanging SeamlessSageRim lip, plus a roll=-90 vertical-spade rake
    for clumps pinned inside the tight front-right corner.
  - Gentle slot sifting over LitterBox, smooth multi-step cradled transit, and monotonic leftward
    wrist-roll pour (+90 -> +55 -> +22 -> +4 -> -18 deg) centered over WasteBin (0.500, -0.020);
    0 bare-hand contacts.
"""
from __future__ import annotations

import math
from typing import Any

from .common import OracleClient, vec_sub, wrap180

# Exact WasteBin cavity (matches roborookie/scenes/cat_litter.py & verifier.py)
WASTE_BIN_XY = (0.500, -0.020)
WASTE_BIN_YAW_DEG = -10.0

# LitterBox inner cavity bounds (center=(-0.02, -0.09), floor=0.782, rim=0.950; tapered walls widen at z=0.88)
BOX_XMIN, BOX_XMAX = -0.202, 0.164
BOX_YMIN, BOX_YMAX = -0.224, 0.044
BOX_FLOOR_Z = 0.782
BOX_RIM_Z = 0.950

# ARX X5 right shoulder approximate center (for analytical reach-sphere scoring)
R_SHOULDER = (0.30, -0.45, 0.825)

# Upright carrying roll & maximum clamping target for direct top/bottom form-closure grasp
HOLD_ROLL = 90.0
GRIP_CLOSE = 0.000


def _rot_rpy(roll_deg: float, pitch_deg: float, yaw_deg: float) -> list[list[float]]:
    """Extrinsic XYZ rotation matrix R = Rz(yaw) @ Ry(pitch) @ Rx(roll) matching agent_env.py."""
    r, p, y = math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ]


def _mat_vec(M: list[list[float]], v: list[float]) -> list[float]:
    return [M[i][0] * v[0] + M[i][1] * v[1] + M[i][2] * v[2] for i in range(3)]


def _matT_vec(M: list[list[float]], v: list[float]) -> list[float]:
    return [M[0][i] * v[0] + M[1][i] * v[1] + M[2][i] * v[2] for i in range(3)]


def _link6_reach_dist(rt: list[float], roll_deg: float, pitch_deg: float, yaw_deg: float) -> float:
    R = _rot_rpy(roll_deg, pitch_deg, yaw_deg)
    l6 = [rt[i] - 0.132 * R[i][0] for i in range(3)]
    return math.sqrt(sum((l6[i] - R_SHOULDER[i]) ** 2 for i in range(3)))


def _get_clump(st: dict[str, Any], name: str) -> dict[str, Any]:
    return next(c for c in st["targets"] if c["name"] == name)


def _in_bin(xyz: list[float]) -> bool:
    x, y, z = xyz
    rad = math.radians(-WASTE_BIN_YAW_DEG)
    dx, dy = x - WASTE_BIN_XY[0], y - WASTE_BIN_XY[1]
    lx = dx * math.cos(rad) - dy * math.sin(rad)
    ly = dx * math.sin(rad) + dy * math.cos(rad)
    return (abs(lx) <= 0.078) and (abs(ly) <= 0.063) and (0.760 <= z <= 0.938)


_SCOOP_GRIP_LOCAL = (0.0, -0.0710, 0.0911)
_SCOOP_BOWL_LOCAL = (0.0, 0.072, 0.014)
_SCOOP_BLADE_LOCAL = (0.0, 0.138, 0.011)


def _scoop_world_point(sc: dict[str, Any], local_off: tuple[float, float, float]) -> list[float]:
    sp = sc["xyz"]
    R = _rot_rpy(*sc["rpy_deg"])
    off = _mat_vec(R, list(local_off))
    return [round(sp[i] + off[i], 4) for i in range(3)]


def _scoop_vectors(st: dict[str, Any]) -> dict[str, Any]:
    """Compute exact live scoop heading, bowl pitch, heel estimate, and EE-frame rigid vectors."""
    pr = st["proprioception"]
    rt = pr["right_tip_xyz"]
    rpy = pr["right_tip_rpy_deg"]
    sc = st["scoop"]
    bw = _scoop_world_point(sc, _SCOOP_BOWL_LOCAL)
    bl = _scoop_world_point(sc, _SCOOP_BLADE_LOCAL)
    heel = [2.0 * bw[i] - bl[i] for i in range(3)]
    dx, dy, dz = bl[0] - bw[0], bl[1] - bw[1], bl[2] - bw[2]
    horiz = max(1e-6, math.hypot(dx, dy))
    ux, uy = dx / horiz, dy / horiz
    hdg_deg = math.degrees(math.atan2(uy, ux)) % 360.0
    bowl_pitch_deg = math.degrees(math.atan2(-dz, horiz))
    vbl = vec_sub(bl, rt)
    vbw = vec_sub(bw, rt)
    vhl = vec_sub(heel, rt)
    R_ee = _rot_rpy(rpy[0], rpy[1], rpy[2])
    return {
        "rt": rt,
        "bw": bw,
        "bl": bl,
        "heel": heel,
        "ux": ux,
        "uy": uy,
        "hdg_deg": hdg_deg,
        "bowl_pitch_deg": bowl_pitch_deg,
        "vbl": vbl,
        "vbw": vbw,
        "vhl": vhl,
        "vbl_ee": _matT_vec(R_ee, vbl),
        "vbw_ee": _matT_vec(R_ee, vbw),
        "vhl_ee": _matT_vec(R_ee, vhl),
    }


def _ray_box_max_dist(
    x0: float, y0: float, ux: float, uy: float,
    margin_tip: float = 0.012, margin_side: float = 0.056,
) -> float:
    mx = margin_tip + margin_side * abs(uy)
    my = margin_tip + margin_side * abs(ux)
    xmin, xmax = BOX_XMIN + mx, BOX_XMAX - mx
    ymin, ymax = BOX_YMIN + my, BOX_YMAX - my
    d = 1.0
    if ux < -1e-6:
        d = min(d, (xmin - x0) / ux)
    elif ux > 1e-6:
        d = min(d, (xmax - x0) / ux)
    if uy < -1e-6:
        d = min(d, (ymin - y0) / uy)
    elif uy > 1e-6:
        d = min(d, (ymax - y0) / uy)
    return max(0.0, d)


def _clamp_blade_xy(
    bx: float, by: float, ux: float, uy: float,
    margin_tip: float = 0.012, margin_side: float = 0.056,
) -> tuple[float, float]:
    mx = margin_tip + margin_side * abs(uy)
    my = margin_tip + margin_side * abs(ux)
    return (
        max(BOX_XMIN + mx, min(BOX_XMAX - mx, bx)),
        max(BOX_YMIN + my, min(BOX_YMAX - my, by)),
    )


def _rim_safe_rt_z(tx: float, ty: float, tz: float) -> float:
    """Keep right wrist/handle above LitterBox rims ONLY when rt is outside the inner wall lip."""
    if tx > 0.172 or ty < -0.222:
        return max(tz, 0.958)
    return max(tz, 0.915)


def run_cat_litter(client: OracleClient, seed: int = 0) -> dict[str, Any]:
    def mv(
        label: str,
        right: dict[str, Any] | None = None,
        left: dict[str, Any] | None = None,
        dur: float | None = None,
        watch: str | None = None,
    ):
        args: dict[str, Any] = {}
        if right is not None:
            args["right"] = right
        if left is not None:
            args["left"] = left
        if dur is not None:
            args["duration_s"] = dur
        res = client.tool("move_arm", args)
        st = client.priv()
        if "scoop" not in st:
            raise RuntimeError(f"Episode terminated at [{label}]: {st}")
        sv = _scoop_vectors(st)
        pr = st["proprioception"]
        er = res.get("ik_error_cm", {}).get("right", -1.0)
        unr = res.get("unreachable", [])
        wstr = ""
        if watch:
            c = _get_clump(st, watch)
            wstr = f" {watch[-2:]}={[round(x, 3) for x in c['center_xyz']]}"
        print(
            f"[{label:12s}] st={res.get('status'):8s} er={er:4.1f} unr={unr} "
            f"rt={[round(x, 3) for x in pr['right_tip_xyz']]} rg={pr['right_gripper_width_cm']:4.2f} "
            f"bl={[round(x, 3) for x in sv['bl']]} hl={[round(x, 3) for x in sv['heel']]} "
            f"bp={sv['bowl_pitch_deg']:+5.1f} hdg={sv['hdg_deg']:5.1f}{wstr}",
            flush=True,
        )
        return res, st

    def pickup_scoop_roll90(st: dict[str, Any]) -> dict[str, Any]:
        """Direct single-arm roll=90 axial slide-in grasp dead-center on the 128mm +40 deg handle (zero side bump!)."""
        print("=== DIRECT ROLL=90 AXIAL FORM-CLOSURE PICKUP OF 140-DEG CURVED SCOOP ===", flush=True)
        sc = st["scoop"]
        sv = _scoop_vectors(st)
        gx, gy, gz = _scoop_world_point(sc, _SCOOP_GRIP_LOCAL)
        ux, uy = sv["ux"], sv["uy"]
        arm_yaw = wrap180(sv["hdg_deg"])
        # Fingertip rt is at the front of the ~4.5cm ARX X5 finger pads, so placing rt at s_front=+0.024
        # centers the entire 4.5cm pad span at s in [-0.021, +0.024] on the [-0.064, +0.064] handle bar:
        # 4.3 cm rear margin + 4.0 cm front margin + shorter lever arm to bowl!
        c40, s40 = math.cos(math.radians(40.0)), math.sin(math.radians(40.0))
        s_front = 0.024
        rx = gx + s_front * c40 * ux
        ry = gy + s_front * c40 * uy
        rz = gz - s_front * s40
        # Collinear approach 9.5 cm behind grip_center (3.1 cm clear behind rear tip of handle)
        s_back = -0.095
        ax = gx + s_back * c40 * ux
        ay = gy + s_back * c40 * uy
        az = gz - s_back * s40

        pick_pitch = 40.0
        _, st = mv(
            "pk-hi",
            right={"x": ax, "y": ay, "z": az + 0.065, "roll": HOLD_ROLL, "pitch": pick_pitch, "yaw": arm_yaw, "gripper": 0.044},
            dur=0.85,
        )
        _, st = mv(
            "pk-back",
            right={"x": ax, "y": ay, "z": az, "roll": HOLD_ROLL, "pitch": pick_pitch, "yaw": arm_yaw, "gripper": 0.044},
            dur=0.72,
        )
        _, st = mv(
            "pk-in",
            right={"x": rx, "y": ry, "z": rz, "roll": HOLD_ROLL, "pitch": pick_pitch, "yaw": arm_yaw, "gripper": 0.044},
            dur=0.82,
        )
        _, st = mv("pk-cls", right={"gripper": GRIP_CLOSE}, dur=0.75)
        _, st = mv(
            "pk-up",
            right={"x": rx, "y": ry, "z": 1.118, "roll": HOLD_ROLL, "pitch": 34.0, "yaw": arm_yaw, "gripper": GRIP_CLOSE},
            dur=0.88,
        )
        return st

    def calibrate_offsets(st: dict[str, Any]) -> tuple[float, float, dict[str, Any]]:
        sv = _scoop_vectors(st)
        pr = st["proprioception"]
        arm_pitch = pr["right_tip_rpy_deg"][1]
        arm_yaw = pr["right_tip_rpy_deg"][2]
        pitch_off = arm_pitch - sv["bowl_pitch_deg"]
        yaw_off = wrap180(sv["hdg_deg"] - arm_yaw)
        return pitch_off, yaw_off, sv

    def _needs_grip_reset(st: dict[str, Any]) -> tuple[bool, float, float, float]:
        p_off, y_off, _ = calibrate_offsets(st)
        rg_now = st["proprioception"]["right_gripper_width_cm"]
        drifted = rg_now >= 0.8 and (
            rg_now < 2.48 or rg_now > 3.05 or abs(y_off) > 11.0 or abs(p_off - 40.0) > 8.0
        )
        return drifted, rg_now, p_off, y_off

    def dump_into_bin(st: dict[str, Any], lifted_names: list[str]) -> dict[str, Any]:
        cname = lifted_names[0]
        print(f"--- DUMPING {lifted_names} into WasteBin {WASTE_BIN_XY} ---", flush=True)
        p_off, y_off, sv = calibrate_offsets(st)
        vbw_ee = sv["vbw_ee"]
        cradle_p = max(10.0, min(22.0, p_off - 20.0))
        dump_yaw = max(60.0, min(80.0, 68.0 - y_off))

        # 1. Smooth multi-step cradled transit so large yaw turns (e.g., 180 -> 95 deg) NEVER whip the clump out!
        pr = st["proprioception"]
        rt = pr["right_tip_xyz"]
        cur_yaw = pr["right_tip_rpy_deg"][2]
        tr_yaw = 95.0
        dyaw = wrap180(tr_yaw - cur_yaw)
        if abs(dyaw) > 42.0 or abs(0.24 - rt[0]) > 0.14:
            mid_yaw = wrap180(cur_yaw + 0.5 * dyaw)
            _, st = mv(
                f"d{cname[-1]}-tr0",
                right={
                    "x": 0.5 * (rt[0] + max(0.22, rt[0])),
                    "y": 0.5 * (rt[1] + (-0.18)),
                    "z": 1.130,
                    "roll": HOLD_ROLL,
                    "pitch": cradle_p,
                    "yaw": mid_yaw,
                    "gripper": GRIP_CLOSE,
                },
                dur=0.80,
                watch=cname,
            )
            rt = st["proprioception"]["right_tip_xyz"]
        _, st = mv(
            f"d{cname[-1]}-tr1",
            right={"x": max(0.22, rt[0]), "y": -0.18, "z": 1.125, "roll": HOLD_ROLL, "pitch": cradle_p, "yaw": tr_yaw, "gripper": GRIP_CLOSE},
            dur=0.85,
            watch=cname,
        )
        # Re-read live vbw_ee after transit before positioning over WasteBin
        p_off, y_off, sv = calibrate_offsets(st)
        vbw_ee = sv["vbw_ee"]
        dump_yaw = max(60.0, min(80.0, 68.0 - y_off))

        # 2. Position bowl_center at (+0.550, -0.005, 1.055) (+5.0cm right, +1.5cm back of WasteBin center)
        #    so BOTH rear-cup (hl_y~-0.06) and front-blade (bl_y~+0.045) sit 100% inside WasteBin Y=[-0.085,+0.045]
        #    while the gentle leftward roll pour (+90 -> +55 -> +22 -> +4 -> -18) drops dead-center at x~0.49!
        pour_xy = (WASTE_BIN_XY[0] + 0.050, WASTE_BIN_XY[1] + 0.015)
        vbw0 = _mat_vec(_rot_rpy(HOLD_ROLL, cradle_p, dump_yaw), vbw_ee)
        _, st = mv(
            f"d{cname[-1]}-ov1",
            right={
                "x": max(0.28, min(0.54, pour_xy[0] - vbw0[0])),
                "y": max(-0.28, min(0.02, pour_xy[1] - vbw0[1])),
                "z": max(1.06, min(1.135, 1.055 - vbw0[2])),
                "roll": HOLD_ROLL,
                "pitch": cradle_p,
                "yaw": dump_yaw,
                "gripper": GRIP_CLOSE,
            },
            dur=0.90,
            watch=cname,
        )

        # 3. Gentle high leftward roll pour: +90 -> +55 -> +22 -> +4 -> -18 (monotonic joint6, zero whip!)
        # Step rl4 (-18 deg, past vertical) only runs if a clump is still nestled deep inside the rear cup!
        pour_p = max(12.0, min(20.0, cradle_p))
        for lbl, rl, pt, px, py, zb in [
            (f"d{cname[-1]}-rl1",  55.0, pour_p,       pour_xy[0],         pour_xy[1],         1.058),
            (f"d{cname[-1]}-rl2",  22.0, pour_p + 2.0, pour_xy[0] - 0.008, pour_xy[1] + 0.006, 1.052),
            (f"d{cname[-1]}-rl3",   4.0, pour_p + 4.0, pour_xy[0] - 0.016, pour_xy[1] + 0.012, 1.048),
            (f"d{cname[-1]}-rl4", -18.0, pour_p + 6.0, pour_xy[0] - 0.022, pour_xy[1] + 0.016, 1.046),
        ]:
            sv_now = _scoop_vectors(st)
            vbw_p = _mat_vec(_rot_rpy(rl, pt, dump_yaw), sv_now["vbw_ee"])
            tx = max(0.28, min(0.54, px - vbw_p[0]))
            ty = max(-0.28, min(0.02, py - vbw_p[1]))
            tz = max(1.08, min(1.160, zb - vbw_p[2]))
            res_d, st = mv(
                lbl,
                right={"x": tx, "y": ty, "z": tz, "roll": rl, "pitch": pt, "yaw": dump_yaw, "gripper": GRIP_CLOSE},
                dur=0.88,
                watch=cname,
            )
            if res_d.get("unreachable"):
                rt_cur = st["proprioception"]["right_tip_xyz"]
                _, st = mv(
                    lbl + "f",
                    right={"x": min(0.50, rt_cur[0]), "y": rt_cur[1], "z": min(1.145, rt_cur[2]), "roll": rl, "pitch": pour_p + 2.0, "yaw": dump_yaw, "gripper": GRIP_CLOSE},
                    dur=0.85,
                    watch=cname,
                )
            if all(_get_clump(st, n)["center_xyz"][2] < 0.90 for n in lifted_names):
                break

        # 4. Lift/clear above WasteBin rim (z_rim=0.939) BEFORE rolling back upright to HOLD_ROLL (+90)!
        sv_chk = _scoop_vectors(st)
        rt_cur = sv_chk["rt"]
        if sv_chk["bl"][2] < 0.995:
            _, st = mv(
                f"d{cname[-1]}-clr",
                right={"x": min(0.46, rt_cur[0]), "y": min(-0.18, rt_cur[1] - 0.04), "z": 1.155, "roll": 35.0, "pitch": 16.0, "yaw": dump_yaw, "gripper": GRIP_CLOSE},
                dur=0.75,
                watch=cname,
            )
            rt_cur = st["proprioception"]["right_tip_xyz"]
        _, st = mv(
            f"d{cname[-1]}-up",
            right={"x": min(0.48, rt_cur[0]), "y": min(-0.16, rt_cur[1]), "z": max(1.140, rt_cur[2]), "roll": HOLD_ROLL, "pitch": 30.0, "yaw": dump_yaw, "gripper": GRIP_CLOSE},
            dur=0.85,
            watch=cname,
        )
        for n in lifted_names:
            c = _get_clump(st, n)
            print(
                f"==> DUMPED {n}: xyz={[round(v, 3) for v in c['center_xyz']]} "
                f"IN_BIN={_in_bin(c['center_xyz'])} rg={st['proprioception']['right_gripper_width_cm']:.2f}",
                flush=True,
            )
        # If grip drifted during scooping/dumping, reset RIGHT HERE on the adjacent spawn strip (zero box rim crossing!)
        drifted, rg_now, p_off_now, y_off_now = _needs_grip_reset(st)
        if drifted:
            print(f"  [post-dump] Grip drifted (rg={rg_now:.2f}, p_off={p_off_now:.1f}, y_off={y_off_now:.1f}) -> right-side table reset!", flush=True)
            st = table_reset_scoop(st)
        else:
            _, st = mv(
                f"d{cname[-1]}-ret",
                right={"x": 0.24, "y": -0.18, "z": 1.125, "roll": HOLD_ROLL, "pitch": 34.0, "yaw": 125.0, "gripper": GRIP_CLOSE},
                dur=0.85,
                watch=cname,
            )
        return st

    def plan_entry(
        cx: float, cy: float, p_off: float, y_off: float,
        vbl_ee: list[float], vhl_ee: list[float], attempt: int,
    ) -> dict[str, Any]:
        is_fr = (cx > 0.035 and cy < -0.095)
        is_br = (cx > 0.005 and cy >= -0.095)
        if is_fr:
            hdgs = [135.0, 150.0, 115.0] if attempt == 1 else [150.0, 115.0, 165.0]
            pitches = [80.0, 76.0]
        elif is_br:
            # Back-right (Clump_3): 95..112 deg sweeps cleanly +Y (5.5 cm run-up, 7.5 cm open runway, zero wall graze!)
            hdgs = [96.0, 106.0, 115.0] if attempt == 1 else [108.0, 92.0, 122.0]
            pitches = [78.0, 74.0]
        elif cy >= -0.085:
            # Back-left / back-center (Clump_0): 138..148 deg proven on attempt 1 in V9 (5.5 cm run-up, l6=0.48)
            hdgs = [140.0, 132.0, 148.0] if attempt == 1 else [148.0, 130.0, 122.0]
            pitches = [76.0, 74.0]
        else:
            # Front-center / front-left (Clump_2, Clump_4): 170..178 deg parallel to front wall; add +Y if pinned to left wall
            if cx < -0.155:
                hdgs = [104.0, 118.0, 168.0] if attempt == 1 else [118.0, 172.0, 96.0]
            else:
                hdgs = [170.0, 178.0, 164.0] if attempt == 1 else [176.0, 164.0, 112.0]
            pitches = [76.0, 80.0]

        best = None
        for des_hdg in hdgs:
            arm_yaw = wrap180(des_hdg - y_off)
            for dp in pitches:
                dp_c = max(70.0, min(84.0, dp + (p_off - 40.0)))
                R = _rot_rpy(HOLD_ROLL, dp_c, arm_yaw)
                vbl = _mat_vec(R, vbl_ee)
                vhl = _mat_vec(R, vhl_ee)
                vheel_bl = vec_sub(vhl, vbl)
                dx, dy = vbl[0] - vhl[0], vbl[1] - vhl[1]
                h = max(1e-6, math.hypot(dx, dy))
                ux, uy = dx / h, dy / h

                back = 0.045 if is_fr else (0.058 if attempt == 1 else 0.050)
                bx, by = cx - back * ux, cy - back * uy
                # True 56 mm front-wing half-width + 38 mm heel half-width so wings NEVER scrape tub walls!
                mbx = 0.010 + 0.056 * abs(uy)
                mby = 0.010 + 0.056 * abs(ux)
                mhx = 0.008 + 0.038 * abs(uy)
                mhy = 0.008 + 0.038 * abs(ux)
                bx_lo = max(BOX_XMIN + mbx, BOX_XMIN + mhx - vheel_bl[0])
                bx_hi = min(BOX_XMAX - mbx, BOX_XMAX - mhx - vheel_bl[0])
                by_lo = max(BOX_YMIN + mby, BOX_YMIN + mhy - vheel_bl[1])
                by_hi = min(BOX_YMAX - mby, BOX_YMAX - mhy - vheel_bl[1])
                if bx_lo > bx_hi or by_lo > by_hi:
                    continue
                bx_c = max(bx_lo, min(bx_hi, bx))
                by_c = max(by_lo, min(by_hi, by))
                behind_m = (cx - bx_c) * ux + (cy - by_c) * uy
                lat_m = abs((cx - bx_c) * (-uy) + (cy - by_c) * ux)
                d_fwd = _ray_box_max_dist(cx, cy, ux, uy, margin_tip=0.010, margin_side=0.056)
                bz = 0.784
                rt_d2 = [bx_c - vbl[0], by_c - vbl[1], bz - vbl[2]]
                l6_d2 = _link6_reach_dist(rt_d2, HOLD_ROLL, dp_c, arm_yaw)
                R_abv = _rot_rpy(HOLD_ROLL, 64.0, arm_yaw)
                vbl_abv = _mat_vec(R_abv, vbl_ee)
                rt_abv = [bx_c - vbl_abv[0], by_c - vbl_abv[1], 0.905 - vbl_abv[2]]
                l6_abv = _link6_reach_dist(rt_abv, HOLD_ROLL, 64.0, arm_yaw)

                score = (
                    behind_m
                    + 0.45 * min(0.10, d_fwd)
                    - 1.4 * lat_m
                    - 2.5 * max(0.0, l6_d2 - 0.490)
                    - 2.5 * max(0.0, l6_abv - 0.490)
                )
                cand = {
                    "yaw": arm_yaw, "dive_pitch": dp_c, "bx": bx_c, "by": by_c,
                    "ux": ux, "uy": uy, "vbl": vbl, "vheel_bl": vheel_bl,
                    "is_fr": is_fr, "l6_d2": l6_d2, "l6_abv": l6_abv, "behind_m": behind_m, "score": score,
                }
                if best is None or score > best["score"]:
                    best = cand
        assert best is not None
        return best

    def rake_fr_to_center(st: dict[str, Any], cname: str) -> dict[str, Any]:
        """Flip scoop upside-down (roll=-90, pitch=50 -> vertical 90-deg spade with 1cm horizontal footprint!),
        drop blade straight onto the 0.788 floor in front of a front-right clump, and bulldoze +Y/-X into center."""
        c0 = _get_clump(st, cname)["center_xyz"]
        print(f"=== VERTICAL-SPADE RAKE {cname} FROM FRONT-RIGHT CORNER {[round(v, 3) for v in c0]} -> CENTER ===", flush=True)
        p_off, y_off, sv = calibrate_offsets(st)
        vbl_ee = sv["vbl_ee"]
        rake_roll = -90.0
        rake_yaw = max(92.0, min(128.0, 110.0 - y_off))
        # At roll=-90, the +40 deg handle angle ADDS to pitch -> pitch=50 deg makes the bowl stand 90 deg vertical!
        rake_p = max(46.0, min(56.0, 50.0 - 0.5 * (p_off - 40.0)))
        R_rk = _rot_rpy(rake_roll, rake_p, rake_yaw)
        vbl_rk = _mat_vec(R_rk, vbl_ee)
        # Land the 12cm-wide vertical spade directly IN FRONT (-Y) of the clump on the 0.788 floor!
        bx0 = min(0.096, max(0.055, c0[0] + 0.004))
        by0 = max(-0.194, min(-0.165, c0[1] - 0.044))
        tx0, ty0 = bx0 - vbl_rk[0], by0 - vbl_rk[1]
        tz0 = max(0.965, min(1.050, 0.788 - vbl_rk[2]))

        # 1. Smooth two-stage roll +90 -> 0 -> -90 high above the tub (monotonic joint6, zero whip!)
        _, st = mv(
            f"rk{cname[-1]}-r0",
            right={"x": 0.12, "y": -0.22, "z": 1.115, "roll": 0.0, "pitch": 42.0, "yaw": rake_yaw, "gripper": GRIP_CLOSE},
            dur=0.72,
            watch=cname,
        )
        _, st = mv(
            f"rk{cname[-1]}-abv",
            right={"x": tx0, "y": ty0, "z": min(1.110, tz0 + 0.105), "roll": rake_roll, "pitch": rake_p, "yaw": rake_yaw, "gripper": GRIP_CLOSE},
            dur=0.80,
            watch=cname,
        )
        # 2. Plunge vertical spade straight down onto 0.788 floor in the gap between clump & front wall
        _, st = mv(
            f"rk{cname[-1]}-dn",
            right={"x": tx0, "y": ty0, "z": tz0, "roll": rake_roll, "pitch": rake_p, "yaw": rake_yaw, "gripper": GRIP_CLOSE},
            dur=0.80,
            watch=cname,
        )
        # 3. Bulldoze smoothly +Y (+12 cm toward open back-center) and -X (-6.5 cm leftward) along floor!
        for k, (dx, dy) in enumerate([(-0.032, 0.062), (-0.066, 0.122)], start=1):
            _, st = mv(
                f"rk{cname[-1]}-sw{k}",
                right={"x": tx0 + dx, "y": ty0 + dy, "z": tz0 + 0.003 * k, "roll": rake_roll, "pitch": rake_p, "yaw": rake_yaw, "gripper": GRIP_CLOSE},
                dur=0.80,
                watch=cname,
            )
        # 4. Lift vertical spade straight up above rim, then roll smoothly -90 -> 0 -> +90!
        rt_k = st["proprioception"]["right_tip_xyz"]
        _, st = mv(
            f"rk{cname[-1]}-up1",
            right={"x": rt_k[0], "y": rt_k[1], "z": 1.115, "roll": rake_roll, "pitch": rake_p, "yaw": rake_yaw, "gripper": GRIP_CLOSE},
            dur=0.75,
            watch=cname,
        )
        _, st = mv(
            f"rk{cname[-1]}-up2",
            right={"x": 0.10, "y": -0.20, "z": 1.120, "roll": 0.0, "pitch": 40.0, "yaw": 120.0, "gripper": GRIP_CLOSE},
            dur=0.75,
            watch=cname,
        )
        _, st = mv(
            f"rk{cname[-1]}-up3",
            right={"x": 0.14, "y": -0.19, "z": 1.125, "roll": HOLD_ROLL, "pitch": 34.0, "yaw": 135.0, "gripper": GRIP_CLOSE},
            dur=0.78,
            watch=cname,
        )
        return st

    def table_reset_scoop(st: dict[str, Any]) -> dict[str, Any]:
        """Lift blade safely above tub rim, set scoop gently onto spawn strip (0.315, -0.04), release, and re-grasp cleanly."""
        print("=== TABLE RESET FOR CRISP ROLL=90 GRIP ===", flush=True)
        p_off, y_off, sv = calibrate_offsets(st)
        put_yaw = max(68.0, min(112.0, 90.0 - y_off))
        put_pitch = max(18.0, min(44.0, p_off))
        # ALWAYS lift blade high above LitterBox rim (0.950) at current XY before translating across to x=0.315!
        if sv["rt"][0] < 0.25 or sv["bl"][2] < 1.010:
            cur_yaw = st["proprioception"]["right_tip_rpy_deg"][2]
            _, st = mv(
                "tr-lift",
                right={
                    "x": sv["rt"][0],
                    "y": sv["rt"][1],
                    "z": 1.145,
                    "roll": HOLD_ROLL,
                    "pitch": max(14.0, min(32.0, p_off - 6.0)),
                    "yaw": cur_yaw,
                    "gripper": GRIP_CLOSE,
                },
                dur=0.68,
            )
            p_off, y_off, sv = calibrate_offsets(st)
            put_yaw = max(68.0, min(112.0, 90.0 - y_off))
            put_pitch = max(18.0, min(44.0, p_off))

        # Position bowl_center over the open spawn strip (0.315, -0.03) between LitterBox (<=0.19) and WasteBin (>=0.40)
        _, st = mv("tr-hi", right={"x": 0.315, "y": -0.17, "z": 1.125, "roll": HOLD_ROLL, "pitch": put_pitch, "yaw": put_yaw, "gripper": GRIP_CLOSE}, dur=0.85)
        sv = _scoop_vectors(st)
        tx = max(0.27, min(0.36, 0.315 - sv["vbw"][0]))
        ty = max(-0.24, min(-0.12, -0.03 - sv["vbw"][1]))
        _, st = mv("tr-mid", right={"x": tx, "y": ty, "z": 0.945, "roll": HOLD_ROLL, "pitch": put_pitch, "yaw": put_yaw, "gripper": GRIP_CLOSE}, dur=0.80)
        sv = _scoop_vectors(st)
        z_dn = max(0.840, min(0.915, sv["rt"][2] - (sv["bw"][2] - 0.782)))
        _, st = mv("tr-dn", right={"x": tx, "y": ty, "z": z_dn, "roll": HOLD_ROLL, "pitch": put_pitch, "yaw": put_yaw, "gripper": GRIP_CLOSE}, dur=0.75)
        _, st = mv("tr-rel", right={"gripper": 0.044}, dur=0.65)
        rt = st["proprioception"]["right_tip_xyz"]
        # Retract cleanly straight backward along the -40 deg handle axis so pickup_scoop_roll90 can slide right back in!
        _, st = mv("tr-out", right={"x": rt[0], "y": rt[1] - 0.095, "z": max(0.915, rt[2] + 0.075), "roll": HOLD_ROLL, "pitch": 40.0, "yaw": 90.0, "gripper": 0.044}, dur=0.75)
        return pickup_scoop_roll90(st)

    def scoop_clump(st: dict[str, Any], cname: str, attempt: int = 1) -> dict[str, Any]:
        tag = f"s{cname[-1]}a{attempt}"
        c0 = _get_clump(st, cname)["center_xyz"]
        cx, cy = c0[0], c0[1]
        print(f"\n=== SCOOP {cname} (att={attempt}) at {[round(v, 3) for v in c0]} ===", flush=True)

        # Keep blade safely above the 0.950 tub rim during ref even if p_off drifted!
        _, st = mv(
            f"{tag}-ref",
            right={"x": 0.14, "y": -0.19, "z": 1.125, "roll": HOLD_ROLL, "pitch": 34.0, "yaw": 135.0, "gripper": GRIP_CLOSE},
            dur=0.68,
            watch=cname,
        )
        drifted, rg_now, p_off, y_off = _needs_grip_reset(st)
        if drifted:
            print(f"  [{tag}] Grip drifted (rg={rg_now:.2f}, p_off={p_off:.1f}, y_off={y_off:.1f}) -> table reset!", flush=True)
            st = table_reset_scoop(st)
            _, st = mv(
                f"{tag}-rf2",
                right={"x": 0.14, "y": -0.19, "z": 1.125, "roll": HOLD_ROLL, "pitch": 34.0, "yaw": 135.0, "gripper": GRIP_CLOSE},
                dur=0.68,
                watch=cname,
            )

        # If clump is pinned in the front-right corner (impossible for 13cm bowl heel to get behind it), rake to center first!
        c0 = _get_clump(st, cname)["center_xyz"]
        cx, cy = c0[0], c0[1]
        if cx > 0.035 and cy < -0.095:
            st = rake_fr_to_center(st, cname)
            drifted, rg_now, p_off, y_off = _needs_grip_reset(st)
            if drifted:
                st = table_reset_scoop(st)
            _, st = mv(
                f"{tag}-rf3",
                right={"x": 0.14, "y": -0.19, "z": 1.125, "roll": HOLD_ROLL, "pitch": 34.0, "yaw": 135.0, "gripper": GRIP_CLOSE},
                dur=0.68,
                watch=cname,
            )
            c0 = _get_clump(st, cname)["center_xyz"]
            cx, cy = c0[0], c0[1]

        p_off, y_off, sv = calibrate_offsets(st)
        vbl_ee, vhl_ee = sv["vbl_ee"], sv["vhl_ee"]
        plan = plan_entry(cx, cy, p_off, y_off, vbl_ee, vhl_ee, attempt)
        scoop_yaw = plan["yaw"]
        dive_pitch = plan["dive_pitch"]
        bx_entry, by_entry = plan["bx"], plan["by"]
        ux, uy = plan["ux"], plan["uy"]
        bz_floor = 0.784 if attempt == 1 else 0.782
        print(
            f"  [{tag}] p_off={p_off:.1f} y_off={y_off:.1f} plan yaw={scoop_yaw:.1f} dp={dive_pitch:.1f} "
            f"bl=({bx_entry:+.3f},{by_entry:+.3f}) hl=({bx_entry+plan['vheel_bl'][0]:+.3f},{by_entry+plan['vheel_bl'][1]:+.3f}) "
            f"behind={plan['behind_m']*100:.1f}cm l6={plan['l6_d2']:.3f}",
            flush=True,
        )

        # Step 1: Rim-clearing hover over entry (with steeper-pitch fallback if l6_abv is tight)
        R_abv = _rot_rpy(HOLD_ROLL, 64.0, scoop_yaw)
        vbl_abv = _mat_vec(R_abv, vbl_ee)
        bx_abv = bx_entry - (0.036 * ux if plan["is_fr"] else 0.0)
        by_abv = by_entry - (0.036 * uy if plan["is_fr"] else 0.0)
        res_abv, st = mv(
            f"{tag}-abv",
            right={
                "x": bx_abv - vbl_abv[0],
                "y": by_abv - vbl_abv[1],
                "z": max(1.015, min(1.125, 0.905 - vbl_abv[2])),
                "roll": HOLD_ROLL,
                "pitch": 64.0,
                "yaw": scoop_yaw,
                "gripper": GRIP_CLOSE,
            },
            dur=0.72,
            watch=cname,
        )
        if res_abv.get("unreachable"):
            R_abv2 = _rot_rpy(HOLD_ROLL, 70.0, scoop_yaw)
            vbl_abv2 = _mat_vec(R_abv2, vbl_ee)
            _, st = mv(
                f"{tag}-abvf",
                right={
                    "x": bx_abv - vbl_abv2[0],
                    "y": by_abv - vbl_abv2[1],
                    "z": max(1.020, min(1.105, 0.895 - vbl_abv2[2])),
                    "roll": HOLD_ROLL,
                    "pitch": 70.0,
                    "yaw": scoop_yaw,
                    "gripper": GRIP_CLOSE,
                },
                dur=0.72,
                watch=cname,
            )

        # Step 2: Two-stage steep plunge straight down to the solid 0.782 tub floor
        dn_stages = [
            (f"{tag}-dn1", bx_entry - (0.018 * ux if plan["is_fr"] else 0.0), by_entry - (0.018 * uy if plan["is_fr"] else 0.0), 0.840, dive_pitch - 2.0),
            (f"{tag}-dn2", bx_entry, by_entry, bz_floor, dive_pitch),
        ]
        for lbl, bx_t, by_t, bz_t, pt_t in dn_stages:
            R_d = _rot_rpy(HOLD_ROLL, pt_t, scoop_yaw)
            vbl_p = _mat_vec(R_d, vbl_ee)
            tx_d = bx_t - vbl_p[0]
            ty_d = by_t - vbl_p[1]
            tz_d = _rim_safe_rt_z(tx_d, ty_d, max(0.940, min(1.110, bz_t - vbl_p[2])))
            res_d, st = mv(
                lbl,
                right={"x": tx_d, "y": ty_d, "z": tz_d, "roll": HOLD_ROLL, "pitch": pt_t, "yaw": scoop_yaw, "gripper": GRIP_CLOSE},
                dur=0.78,
                watch=cname,
            )
            if res_d.get("unreachable"):
                R_f = _rot_rpy(HOLD_ROLL, pt_t - 6.0, scoop_yaw)
                vbl_f = _mat_vec(R_f, vbl_ee)
                tx_f, ty_f = bx_t - vbl_f[0], by_t - vbl_f[1]
                tz_f = _rim_safe_rt_z(tx_f, ty_f, max(0.940, min(1.085, bz_t - vbl_f[2])))
                _, st = mv(
                    lbl + "f",
                    right={"x": tx_f, "y": ty_f, "z": tz_f, "roll": HOLD_ROLL, "pitch": pt_t - 6.0, "yaw": scoop_yaw, "gripper": GRIP_CLOSE},
                    dur=0.78,
                    watch=cname,
                )
            sv_chk = _scoop_vectors(st)
            if sv_chk["bowl_pitch_deg"] < 4.0:
                print(f"  [{tag}] ABORT dive: bowl_pitch={sv_chk['bowl_pitch_deg']:.1f}", flush=True)
                rt_c = sv_chk["rt"]
                _, st = mv(f"{tag}-abt", right={"x": rt_c[0], "y": rt_c[1], "z": 1.125, "roll": HOLD_ROLL, "pitch": 34.0, "yaw": scoop_yaw, "gripper": GRIP_CLOSE}, dur=0.75)
                return st

        # Step 3: Wall-safe floor-hugging glide UNDERNEATH clump keeping pitch >= 54 deg!
        sv0 = _scoop_vectors(st)
        bl0 = sv0["bl"]
        c_live = _get_clump(st, cname)["center_xyz"]
        to_clump_deg = math.degrees(math.atan2(c_live[1] - bl0[1], c_live[0] - bl0[0]))
        glide_deg = sv0["hdg_deg"] + 0.30 * max(-12.0, min(12.0, wrap180(to_clump_deg - sv0["hdg_deg"])))
        gux, guy = math.cos(math.radians(glide_deg)), math.sin(math.radians(glide_deg))

        p1 = max(66.0, dive_pitch - 6.0)
        p2 = max(60.0, dive_pitch - 14.0)
        p3 = max(54.0, dive_pitch - 20.0)
        glide_sched = [
            (0.015, bz_floor,         p1),
            (0.058, bz_floor,         p2),
            (0.098, bz_floor + 0.003, p3),
        ]
        last_gl_p = dive_pitch
        for k, (dist_past, bz_t, pt) in enumerate(glide_sched, start=1):
            sv = _scoop_vectors(st)
            bl = sv["bl"]
            rt_cur = sv["rt"]
            c_live = _get_clump(st, cname)["center_xyz"]
            s_cur = (bl[0] - c_live[0]) * gux + (bl[1] - c_live[1]) * guy
            s_wall = _ray_box_max_dist(bl[0], bl[1], gux, guy, margin_tip=0.016, margin_side=0.056)
            if k > 1 and s_wall < 0.016:
                print(f"  [{tag}] Wall reached (s_wall={s_wall*100:.1f}cm) after gl{k-1} -> scoop up!", flush=True)
                break
            ds = max(0.018, min(0.055, dist_past - s_cur))
            ds = min(ds, max(0.0, s_wall - 0.004))
            bx_n, by_n = _clamp_blade_xy(bl[0] + ds * gux, bl[1] + ds * guy, sv["ux"], sv["uy"], margin_tip=0.016, margin_side=0.056)
            vbl_n = _mat_vec(_rot_rpy(HOLD_ROLL, pt, scoop_yaw), sv["vbl_ee"])
            tx = bx_n - vbl_n[0]
            ty = by_n - vbl_n[1]
            # NEVER yank/stall rt while buried on the floor (only advance if rt genuinely moves >=10mm forward!)
            rt_fwd = (tx - rt_cur[0]) * gux + (ty - rt_cur[1]) * guy
            if k > 1 and rt_fwd < 0.010:
                print(f"  [{tag}] Stall/yank guard (rt_fwd={rt_fwd*100:.1f}cm) at gl{k} -> scoop up!", flush=True)
                break
            tz = _rim_safe_rt_z(tx, ty, max(0.915, min(1.095, bz_t - vbl_n[2])))
            res_g, st = mv(
                f"{tag}-gl{k}",
                right={"x": tx, "y": ty, "z": tz, "roll": HOLD_ROLL, "pitch": pt, "yaw": scoop_yaw, "gripper": GRIP_CLOSE},
                dur=0.80,
                watch=cname,
            )
            last_gl_p = pt
            if res_g.get("unreachable"):
                break
            # Only break early on resistance if blade is ALREADY >= 2.5 cm past clump center (clump inside bowl belly!)
            if res_g.get("status") != "ok":
                sv_post = _scoop_vectors(st)
                c_post = _get_clump(st, cname)["center_xyz"]
                if (sv_post["bl"][0] - c_post[0]) * gux + (sv_post["bl"][1] - c_post[1]) * guy > 0.025:
                    print(f"  [{tag}] Resistance reached past clump at gl{k} -> scoop up!", flush=True)
                    break

        # Step 4: Blade-pivoted 3-stage upward spoon-scoop from live last_gl_p -> cradle_p!
        # On sc1, nudge blade +1.2cm forward (clamped 14mm from wall) to slide fully under the clump before curling up;
        # on sc2 & cr1 (bowl level/nose-up), pull >=28mm inside walls to clear overhanging SeamlessSageRim!
        cradle_p = max(14.0, min(23.0, p_off - 18.0))
        p_s1 = last_gl_p - (last_gl_p - cradle_p) * 0.34
        p_s2 = last_gl_p - (last_gl_p - cradle_p) * 0.68
        sv_b = _scoop_vectors(st)
        bl_anchor_x = sv_b["bl"][0] + 0.012 * sv_b["ux"]
        bl_anchor_y = sv_b["bl"][1] + 0.012 * sv_b["uy"]
        for lbl, target_p, bz_goal, z_min_t, rim_margin in [
            (f"{tag}-sc1", p_s1,     0.855, 0.968, 0.014),
            (f"{tag}-sc2", p_s2,     0.935, 1.005, 0.028),
            (f"{tag}-cr1", cradle_p, 1.020, 1.045, 0.028),
        ]:
            sv = _scoop_vectors(st)
            rt = sv["rt"]
            bl_t_x, bl_t_y = _clamp_blade_xy(
                bl_anchor_x, bl_anchor_y, sv["ux"], sv["uy"],
                margin_tip=rim_margin, margin_side=0.056,
            )
            vbl_next = _mat_vec(_rot_rpy(HOLD_ROLL, target_p, scoop_yaw), sv["vbl_ee"])
            tx_s = rt[0] + max(-0.042, min(0.042, (bl_t_x - vbl_next[0]) - rt[0]))
            ty_s = rt[1] + max(-0.042, min(0.042, (bl_t_y - vbl_next[1]) - rt[1]))
            tz_s = min(1.095, max(z_min_t, bz_goal - vbl_next[2]))
            _, st = mv(
                lbl,
                right={"x": tx_s, "y": ty_s, "z": tz_s, "roll": HOLD_ROLL, "pitch": target_p, "yaw": scoop_yaw, "gripper": GRIP_CLOSE},
                dur=0.76,
                watch=cname,
            )
        for k, (dz, rl) in enumerate([(0.045, HOLD_ROLL + 5.0), (0.045, HOLD_ROLL - 5.0), (0.030, HOLD_ROLL)], start=1):
            rt = st["proprioception"]["right_tip_xyz"]
            _, st = mv(
                f"{tag}-sf{k}",
                right={"x": rt[0], "y": rt[1], "z": min(1.128, rt[2] + dz), "roll": rl, "pitch": cradle_p, "yaw": scoop_yaw, "gripper": GRIP_CLOSE},
                dur=0.62,
                watch=cname,
            )

        lifted = [t["name"] for t in st["targets"] if t["center_xyz"][2] > 0.90]
        if lifted:
            st = dump_into_bin(st, lifted)
        return st

    # ---- Main Execution ----
    client.reset()
    client.observe(cameras=["head"])
    st = client.priv()
    st = pickup_scoop_roll90(st)

    for round_idx in range(1, 5):
        remaining = [c for c in st["targets"] if not _in_bin(c["center_xyz"])]
        if not remaining:
            break
        def _priority(c: dict[str, Any]) -> tuple[int, float]:
            cx, cy = c["center_xyz"][0], c["center_xyz"][1]
            is_fr_corner = 1 if (cx > 0.035 and cy < -0.095) else 0
            return (is_fr_corner, -cx)

        remaining.sort(key=_priority)
        print(f"\n================ ROUND {round_idx}: {[c['name'] for c in remaining]} ================", flush=True)
        for cl in remaining:
            cname = cl["name"]
            for att in (1, 2):
                c_now = _get_clump(st, cname)["center_xyz"]
                if _in_bin(c_now):
                    break
                if st["proprioception"]["right_gripper_width_cm"] < 0.8:
                    # Auto-recover if scoop was dropped on the countertop!
                    if _scoop_world_point(st["scoop"], _SCOOP_BOWL_LOCAL)[0] > 0.22:
                        print("!! SCOOP DROPPED ON TABLE — auto re-grasping!", flush=True)
                        st = pickup_scoop_roll90(st)
                    else:
                        print("!! SCOOP DROPPED IN TUB — aborting loop", flush=True)
                        break
                if st["proprioception"]["sim_time_s"] > 275.0:
                    print("!! APPROACHING 300s CAP — stopping loop", flush=True)
                    break
                st = scoop_clump(st, cname, attempt=att)
            if st["proprioception"]["right_gripper_width_cm"] < 0.8 or st["proprioception"]["sim_time_s"] > 275.0:
                break

    n_in = sum(1 for c in st["targets"] if _in_bin(c["center_xyz"]))
    print(
        f"\n=== FINAL cat_litter CHECK: {n_in}/{len(st['targets'])} IN_BIN | "
        f"sim_time={st['proprioception']['sim_time_s']}s ===",
        flush=True,
    )
    if n_in == len(st["targets"]):
        _, st = mv(
            "park-r",
            right={"x": 0.26, "y": -0.20, "z": 1.09, "roll": HOLD_ROLL, "pitch": 34.0, "yaw": 92.0, "gripper": GRIP_CLOSE},
            dur=0.7,
        )
    client.observe(cameras=["head"])
    if n_in == len(st["targets"]):
        client.done(
            report="All buried litter clumps cleanly scooped with the curved slotted litter scoop, sifted, and dumped into the waste bin.",
        )
    fin = client.finalize(agent_meta={"mode": "oracle_demo", "oracle": "cat_litter", "seed": seed})
    return fin["summary"]
