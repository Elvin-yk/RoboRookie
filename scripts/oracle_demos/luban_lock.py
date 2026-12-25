"""Reproducible Dual-Arm Oracle Demo for luban_lock (Classic 6-Piece Hardwood Burr Puzzle).

Uses ONLY real-physics atomic `move_arm` / `observe` calls through `env_server.py`:
  - Phase 1 (Full Disassembly):
      * Left Arm stabilizes Bar 1's `-X` stub while Right Arm pulls Rosewood Key Bar (Bar 6) out
        cleanly in 2 horizontal front-pinch strokes (`roll=90, pitch=0, yaw=115`, closing vertically
        across top/bottom faces with >= 18 mm clearance from Bar 4), then extracts vertical Bar 5
        horizontally along `+X` and lays it flat.
      * Right Arm slides Bar 1 `+Y`, Left Arm slides Bar 4 `-X` and hands off to Right Arm,
        Right Arm slides Bar 3 `+Y`, and Left Arm lays Bar 2 flat -> all 6 bars placed onto
        verified non-overlapping staging slots (`min_seg >= 78 mm >> 60 mm` Phase-1 gate).
  - Conditioning (Empty-Center Roll Station):
      * While the table center is completely empty, conditions Bar 2 (Left Arm) and Bars `3, 4, 1, 5`
        (Right Arm) into their exact Phase-2 UP face & axis yaw using cuRobo-verified roll stations.
  - Phase 2 (Full Reassembly in Statically Gravity-Locked `+Y_lock`-UP, `yaw = +55 deg`):
      * Left Arm holds Bar 2's exposed `-Z_lock` stub rock-steady at `C_asm = (+0.07, -0.19, table_z + 0.130)`.
      * Right Arm inserts Bars `3 -> 4 -> 1 -> 5`, gently un-tilts Left Arm 8.5 mm so Bar 4 rests flat on the
        tabletop, taps Bar 1 flush if needed, computes the live chimney center, and inserts Bar 6 cleanly.
      * Both arms release and park cleanly -> `env_server` auto-terminates (`world_condition_met -> SUCCESS`).
"""
from __future__ import annotations

import math
from typing import Any

from .common import (
    OracleClient,
    fold90,
    mat_mul,
    mat_T,
    mat_vec,
    nat_yaw,
    rot_rpy,
    rotmat_to_rpy_deg,
    vec_add,
    vec_sub,
    wrap180,
)

U_UNIT = 0.024  # 24 mm half-bar lattice unit (46.6 x 46.6 x 238.6 mm bars)
ASM_YAW_DEG = 55.0
ASM_CENTER_XY = (0.07, -0.19)  # Real-physics verified 6/6 Phase-2 assembly center (max_err <= 1.9 mm)!

# Exact assembled bar centers in canonical lock frame (in units of U_UNIT)
ASSEMBLED_OFFSETS: dict[int, list[float]] = {
    1: [0.0, 0.0, +U_UNIT],
    2: [0.0, -U_UNIT, 0.0],
    3: [0.0, 0.0, -U_UNIT],
    4: [-U_UNIT, 0.0, 0.0],
    5: [0.0, +U_UNIT, 0.0],
    6: [+U_UNIT, 0.0, 0.0],
}

# Exact voxel-verified collision-free pre-insert offsets in canonical lock frame
PRE_INSERT_OFFSETS: dict[int, list[float]] = {
    2: [0.0, 0.0, 0.0],
    3: [0.0, +0.130, 0.0],   # drops straight down -Y_lock (-Z_world)
    4: [-0.140, 0.0, 0.0],   # slides horizontally +X_lock
    1: [0.0, +0.130, 0.0],   # drops straight down -Y_lock (-Z_world)
    5: [+0.070, 0.0, 0.0],   # slides horizontally -X_lock (clear of Bar 4!)
    6: [0.0, +0.160, 0.0],   # drops straight down -Y_lock (-Z_world) through vertical chimney
}

# Exact 8-element SO(3) symmetry group of Bar 6 (un-notched Y-axis square prism)
BAR6_SYMMETRIES: list[list[list[float]]] = [
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
    [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
    [[0, 0, -1], [0, 1, 0], [1, 0, 0]],
    [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
    [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
    [[0, 0, 1], [0, -1, 0], [1, 0, 0]],
    [[0, 0, -1], [0, -1, 0], [-1, 0, 0]],
]


def _cross(a: list[float], b: list[float]) -> list[float]:
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _dot(a: list[float], b: list[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(v: list[float]) -> list[float]:
    n = math.sqrt(_dot(v, v))
    return [x / n for x in v] if n > 1e-12 else [0.0, 0.0, 0.0]


def _col(R: list[list[float]], j: int) -> list[float]:
    return [R[0][j], R[1][j], R[2][j]]


def _cols_to_R(c0: list[float], c1: list[float], c2: list[float]) -> list[list[float]]:
    return [
        [c0[0], c1[0], c2[0]],
        [c0[1], c1[1], c2[1]],
        [c0[2], c1[2], c2[2]],
    ]


def _rotmat_to_quat(R: list[list[float]]) -> list[float]:
    tr = R[0][0] + R[1][1] + R[2][2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (R[2][1] - R[1][2]) / s, (R[0][2] - R[2][0]) / s, (R[1][0] - R[0][1]) / s
    elif R[0][0] > R[1][1] and R[0][0] > R[2][2]:
        s = math.sqrt(1.0 + R[0][0] - R[1][1] - R[2][2]) * 2.0
        w, x, y, z = (R[2][1] - R[1][2]) / s, 0.25 * s, (R[0][1] + R[1][0]) / s, (R[0][2] + R[2][0]) / s
    elif R[1][1] > R[2][2]:
        s = math.sqrt(1.0 + R[1][1] - R[0][0] - R[2][2]) * 2.0
        w, x, y, z = (R[0][2] - R[2][0]) / s, (R[0][1] + R[1][0]) / s, 0.25 * s, (R[1][2] + R[2][1]) / s
    else:
        s = math.sqrt(1.0 + R[2][2] - R[0][0] - R[1][1]) * 2.0
        w, x, y, z = (R[1][0] - R[0][1]) / s, (R[0][2] + R[2][0]) / s, (R[1][2] + R[2][1]) / s, 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    return [w / n, x / n, y / n, z / n]


def _quat_to_rotmat(q: list[float]) -> list[list[float]]:
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n > 1e-12:
        w, x, y, z = w / n, x / n, y / n, z / n
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]


def _quat_slerp(q0: list[float], q1: list[float], t: float) -> list[float]:
    dot = sum(a * b for a, b in zip(q0, q1))
    if dot < 0.0:
        q1 = [-v for v in q1]
        dot = -dot
    if dot > 0.9995:
        out = [a + t * (b - a) for a, b in zip(q0, q1)]
        n = math.sqrt(sum(v * v for v in out))
        return [v / n for v in out]
    th0 = math.acos(max(-1.0, min(1.0, dot)))
    s0, s1 = math.sin((1.0 - t) * th0) / math.sin(th0), math.sin(t * th0) / math.sin(th0)
    out = [s0 * a + s1 * b for a, b in zip(q0, q1)]
    n = math.sqrt(sum(v * v for v in out))
    return [v / n for v in out]


def _rot_angle_deg(R1: list[list[float]], R2: list[list[float]]) -> float:
    Rd = mat_mul(mat_T(R1), R2)
    tr = max(-1.0, min(3.0, Rd[0][0] + Rd[1][1] + Rd[2][2]))
    return math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0)))))


def _get_bar(st: dict[str, Any], bid: int) -> dict[str, Any]:
    name = f"LubanBar_{bid}"
    return next(t for t in st["targets"] if t["name"] == name)


def _bar_axis_w(bar: dict[str, Any]) -> list[float]:
    ax_map = {"X": [1.0, 0.0, 0.0], "Y": [0.0, 1.0, 0.0], "Z": [0.0, 0.0, 1.0]}
    return mat_vec(rot_rpy(*bar["rpy_deg"]), ax_map[bar["local_axis"]])


def _seg_seg_dist_3d(a0: list[float], a1: list[float], b0: list[float], b1: list[float]) -> float:
    u = [a1[i] - a0[i] for i in range(3)]
    v = [b1[i] - b0[i] for i in range(3)]
    w = [a0[i] - b0[i] for i in range(3)]
    a, b, c = _dot(u, u), _dot(u, v), _dot(v, v)
    d, e = _dot(u, w), _dot(v, w)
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
        best = min(best, _seg_seg_dist_3d(a0, a1, b0, b1))
    return best


def run_luban_lock(client: OracleClient, seed: int = 0) -> dict[str, Any]:
    """Full dual-arm Luban Lock disassemble (Phase 1) + reassemble (Phase 2) oracle demo."""
    mv = client.mv_arm
    grip_bar = 0.014  # firm squeeze across 46.6 mm hardwood bar (half-width = 23.3 mm)
    grip_open = 0.044

    client.reset()
    client.observe()
    st0 = client.priv()
    table_z = float(st0["table_z"])

    # Statically gravity-locked +Y_lock-UP assembly frame at yaw = +55 deg
    M_y_up = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    R_asm = mat_mul(rot_rpy(0.0, 0.0, ASM_YAW_DEG), M_y_up)
    X_l, Y_l, Z_l = _col(R_asm, 0), _col(R_asm, 1), _col(R_asm, 2)
    C_asm = [ASM_CENTER_XY[0], ASM_CENTER_XY[1], table_z + 0.138]

    R_l_p18 = rot_rpy(0.0, 18.0, ASM_YAW_DEG)                 # rpy=(0, 18, 55), y_ee=+X_l
    R_r_p18 = rot_rpy(0.0, 18.0, ASM_YAW_DEG + 90.0)          # rpy=(0, 18, 145), y_ee=-Z_l
    R_r_b1 = rot_rpy(0.0, 12.0, ASM_YAW_DEG + 90.0)           # Zero-flip under +/-5 deg droop at stub=82mm
    R_r_top = rot_rpy(0.0, 86.0, ASM_YAW_DEG + 90.0)          # cuRobo-verified 0 unr for Bar 4 under +/-2.5 deg B2 tilt!
    R_r_b6 = rot_rpy(0.0, 88.0, ASM_YAW_DEG + 90.0)           # Clears Bar 4 all the way to y=0 at off=+110mm
    # Bar 5 verified IK grasp (pitch=75 deg, y_ee=+X_l -> smooth live free-channel slide!)
    y5 = X_l
    rad5 = math.radians(15.0)
    x5 = _norm([-math.cos(rad5) * Y_l[i] + math.sin(rad5) * Z_l[i] for i in range(3)])
    R_r_b5 = _cols_to_R(x5, y5, _norm(_cross(x5, y5)))
    S1_SYM = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]

    # Real-physics verified staging slots (GLOBAL min_seg = 84.2 mm >> 60 mm Phase-1 gate!)
    # Bars 3,4,1,6 align along yaw=145 deg (+X_l); Bars 2,5 align along yaw=55 deg (+Z_l)!
    STAGE_SLOTS: dict[int, tuple[float, float]] = {
        2: (-0.28, -0.04),
        3: (+0.27, -0.22),
        4: (+0.29, -0.09),
        1: (+0.29, +0.05),
        6: (+0.36, +0.13),
        5: (+0.49, -0.15),
    }
    ROLL_STATION_R = (+0.02, -0.04)  # 100% empty table center (25+ cm clear of all right-side staged bars!)
    ROLL_STATION_L = (-0.26, +0.00)
    FLIP_XY_R = (+0.02, -0.04)       # Empty center sweet spot (~0.41 m from Right Arm base, zero bar interference!)
    FLIP_YAW_R = 118.0

    def mv_safe(arm: str, x: float, y: float, z: float, rl: float, pt: float, yw: float, g: float, tag: str, dur: float = 0.55):
        res = mv(arm, x, y, max(table_z + 0.022, z), rl, pt, yw, g, tag, duration_s=dur)
        if res.get("unreachable"):
            for pt_fb in (78.0, 72.0, 64.0, 56.0, 48.0):
                if abs(pt_fb - pt) < 1.0:
                    continue
                res = mv(arm, x, y, max(table_z + 0.026, z), rl, pt_fb, yw, g, f"{tag}f", duration_s=dur)
                if not res.get("unreachable"):
                    break
        return res

    def mv_pad_R(arm: str, pad_xyz: list[float], R_ee: list[list[float]], g: float, tag: str, dur: float = 0.55):
        x_e = _col(R_ee, 0)
        tip = [pad_xyz[i] - 0.026 * x_e[i] for i in range(3)]
        rl, pt, yw = rotmat_to_rpy_deg(R_ee)
        return mv(arm, tip[0], tip[1], max(table_z + 0.031, tip[2]), rl, pt, yw, g, tag, is_tip=False, duration_s=dur)

    def park(arm: str, tag: str):
        px = -0.34 if arm == "left" else 0.34
        mv(arm, px, -0.26, table_z + 0.22, 0.0, 52.0, 90.0, grip_open, f"{tag}-pk", duration_s=0.45)

    def _measure_bar_grasp(arm: str, bid: int):
        st = client.priv()
        b = _get_bar(st, bid)
        prop = st["proprioception"]
        p_b, R_b = b["xyz"], rot_rpy(*b["rpy_deg"])
        p_e = prop["left_tip_xyz"] if arm == "left" else prop["right_tip_xyz"]
        R_e = rot_rpy(*(prop["left_tip_rpy_deg"] if arm == "left" else prop["right_tip_rpy_deg"]))
        return p_b, R_b, mat_vec(mat_T(R_b), vec_sub(p_e, p_b)), mat_mul(mat_T(R_b), R_e)

    def _move_held_bar(
        arm: str,
        p_bar_s: list[float],
        R_bar_s: list[list[float]],
        p_bar_e: list[float],
        R_bar_e: list[list[float]],
        p_b_ee: list[float],
        R_b_ee: list[list[float]],
        tag: str,
        max_step_m: float = 0.045,
        max_step_deg: float = 22.0,
        dur: float = 0.45,
    ):
        d = math.dist(p_bar_s, p_bar_e)
        a = _rot_angle_deg(R_bar_s, R_bar_e)
        n_sub = max(1, int(math.ceil(max(d / max_step_m, a / max_step_deg))))
        qs, qe = _rotmat_to_quat(R_bar_s), _rotmat_to_quat(R_bar_e)
        for k in range(1, n_sub + 1):
            if client.terminated:
                return
            u = k / float(n_sub)
            pi = [p_bar_s[j] + u * (p_bar_e[j] - p_bar_s[j]) for j in range(3)]
            Ri = _quat_to_rotmat(_quat_slerp(qs, qe, u))
            tip_i = vec_add(pi, mat_vec(Ri, p_b_ee))
            Ree_i = mat_mul(Ri, R_b_ee)
            rl, pt, yw = rotmat_to_rpy_deg(Ree_i)
            mv(arm, tip_i[0], tip_i[1], max(table_z + 0.031, tip_i[2]), rl, pt, yw, grip_bar, f"{tag}.{k}/{n_sub}", is_tip=False, duration_s=dur)

    def _place_flat_held_bar(arm: str, bid: int, dst_xy: tuple[float, float], target_yaw_deg: float, tag: str, drop_z_off: float = 0.032):
        """Carry currently held horizontal bar to dst_xy at exact target_yaw_deg, keeping it flat!"""
        pb, Rb, p_b_ee, R_b_ee = _measure_bar_grasp(arm, bid)
        ax_now = _bar_axis_w(_get_bar(client.priv(), bid))
        cur_yw = math.degrees(math.atan2(ax_now[1], ax_now[0]))
        dyaw = fold90(target_yaw_deg - cur_yw)
        R_dst = mat_mul(rot_rpy(0.0, 0.0, dyaw), Rb)
        p_over = [dst_xy[0], dst_xy[1], max(pb[2], table_z + 0.17)]
        p_dn = [dst_xy[0], dst_xy[1], table_z + drop_z_off]
        _move_held_bar(arm, pb, Rb, p_over, R_dst, p_b_ee, R_b_ee, f"{tag}-ov")
        _move_held_bar(arm, p_over, R_dst, p_dn, R_dst, p_b_ee, R_b_ee, f"{tag}-dn")
        st = client.priv()
        prop = st["proprioception"]
        tip_e = prop["left_tip_xyz"] if arm == "left" else prop["right_tip_xyz"]
        rpy_e = prop["left_tip_rpy_deg"] if arm == "left" else prop["right_tip_rpy_deg"]
        mv(arm, tip_e[0], tip_e[1], tip_e[2], rpy_e[0], rpy_e[1], rpy_e[2], grip_open, f"{tag}-rel", is_tip=False, duration_s=0.45)
        mv(arm, tip_e[0], tip_e[1], min(table_z + 0.25, tip_e[2] + 0.13), rpy_e[0], rpy_e[1], rpy_e[2], grip_open, f"{tag}-up", is_tip=False, duration_s=0.50)
        park(arm, tag)

    def _pick_solid_end(arm: str, b: dict[str, Any], dst_xy: tuple[float, float] | None = None, dyaw_deg: float = 0.0, off_m: float = 0.078):
        """Choose the +/-off_m SOLID 46.6mm full-width bar end (never hollow center notch!) best inside arm reach."""
        bx, by = (-0.30, -0.45) if arm == "left" else (0.30, -0.45)
        ax_w = _bar_axis_w(b)
        cx, cy = b["xyz"][0], b["xyz"][1]
        rad = math.radians(dyaw_deg)
        c_r, s_r = math.cos(rad), math.sin(rad)
        best = None
        for sgn in (+1.0, -1.0):
            px = cx + sgn * off_m * ax_w[0]
            py = cy + sgn * off_m * ax_w[1]
            dp = math.hypot(px - bx, py - by)
            if dst_xy is not None:
                dx_off = sgn * off_m * (ax_w[0] * c_r - ax_w[1] * s_r)
                dy_off = sgn * off_m * (ax_w[0] * s_r + ax_w[1] * c_r)
                qx, qy = dst_xy[0] + dx_off, dst_xy[1] + dy_off
                dq = math.hypot(qx - bx, qy - by)
                # Proportional overshoot penalty so an out-of-reach end (e.g. x=0.67) NEVER beats an in-reach end (x=0.52)!
                def _edge_pen(xx: float, yy: float) -> float:
                    return 8.0 * (max(0.0, abs(xx) - 0.50) + max(0.0, -0.33 - yy) + max(0.0, yy - 0.06))
                pen = _edge_pen(px, py) + _edge_pen(qx, qy)
                score = pen + max(dp, dq)
            else:
                qx, qy = px, py
                pen = 8.0 * (max(0.0, abs(px) - 0.50) + max(0.0, -0.33 - py) + max(0.0, py - 0.06))
                score = pen + dp
            if best is None or score < best[0]:
                best = (score, px, py, qx, qy)
        _, px, py, qx, qy = best
        return px, py, qx, qy

    def _topdown_move_bar(arm: str, bid: int, dst_xy: tuple[float, float], target_yaw_deg: float, tag: str, fold_180: bool = True):
        """Pick flat bar top-down at its SOLID full-width end (pitch=78 deg) and set center neatly at dst_xy."""
        b = _get_bar(client.priv(), bid)
        ax_w = _bar_axis_w(b)
        cur_yw = math.degrees(math.atan2(ax_w[1], ax_w[0]))
        dyaw = fold90(target_yaw_deg - cur_yw) if fold_180 else wrap180(target_yaw_deg - cur_yw)
        px, py, qx, qy = _pick_solid_end(arm, b, dst_xy=dst_xy, dyaw_deg=dyaw)
        yw_p = nat_yaw(arm, px, py)
        rl_p = fold90(yw_p - cur_yw)
        yw_d = nat_yaw(arm, qx, qy)
        rl_d = wrap180(rl_p + (yw_d - yw_p) - dyaw)
        z_hi_p = table_z + (0.14 if (py > 0.04 or (arm == "right" and px < 0.08 and py > -0.05)) else 0.17)
        pt_hi_p = 56.0 if py > 0.07 else (64.0 if (py > 0.04 or (arm == "right" and px < 0.08 and py > -0.05)) else 78.0)
        pt_dn_p = 72.0 if py > 0.07 else 78.0
        z_hi_d = table_z + (0.14 if (qy > 0.04 or (arm == "right" and qx < 0.08 and qy > -0.05)) else 0.17)
        pt_hi_d = 56.0 if qy > 0.07 else (64.0 if (qy > 0.04 or (arm == "right" and qx < 0.08 and qy > -0.05)) else 78.0)
        mv_safe(arm, px, py, z_hi_p, rl_p, pt_hi_p, yw_p, grip_open, f"{tag}-h", dur=0.45)
        mv_safe(arm, px, py, table_z + 0.026, rl_p, pt_dn_p, yw_p, grip_open, f"{tag}-d", dur=0.50)
        mv_safe(arm, px, py, table_z + 0.026, rl_p, pt_dn_p, yw_p, grip_bar, f"{tag}-c", dur=0.45)
        mv_safe(arm, px, py, z_hi_p, rl_p, pt_hi_p, yw_p, grip_bar, f"{tag}-u", dur=0.45)
        mv_safe(arm, qx, qy, z_hi_d, rl_d, pt_hi_d, yw_d, grip_bar, f"{tag}-m", dur=0.55)
        mv_safe(arm, qx, qy, table_z + 0.032, rl_d, 78.0, yw_d, grip_bar, f"{tag}-dn", dur=0.50)
        mv_safe(arm, qx, qy, table_z + 0.032, rl_d, 78.0, yw_d, grip_open, f"{tag}-o", dur=0.40)
        mv_safe(arm, qx, qy, z_hi_d, 0.0, min(72.0, pt_hi_d), yw_d, grip_open, f"{tag}-up", dur=0.45)

    # =========================================================================
    # PHASE 1: Zero-Collision Cooperative Disassembly (6 -> 5 -> 1 -> 4 -> 3 -> 2)
    # =========================================================================
    # Step 1.0: Left Arm stabilizes Bar 1's exposed -X stub (pitch=78 deg, zero collision)
    b1 = _get_bar(client.priv(), 1)
    ax1 = _bar_axis_w(b1)
    s1 = [b1["xyz"][i] - 0.088 * ax1[i] for i in range(3)]
    yw1 = nat_yaw("left", s1[0], s1[1])
    rl1 = fold90(yw1 - math.degrees(math.atan2(ax1[1], ax1[0])))
    mv_safe("left", s1[0], s1[1], s1[2] + 0.080, rl1, 78.0, yw1, grip_open, "hold-hov", dur=0.55)
    mv_safe("left", s1[0], s1[1], s1[2] - 0.002, rl1, 78.0, yw1, grip_open, "hold-dn", dur=0.55)
    mv_safe("left", s1[0], s1[1], s1[2] - 0.002, rl1, 78.0, yw1, grip_bar, "hold-cl", dur=0.50)

    # Step 1.1: Extract Bar 6 (RosewoodKey) via 2-stage zero-slip push + top-down pull:
    #   Stage 1 (closed-jaw back push at x=b6x+0.010): narrow 16mm closed fingers push straight -Y behind
    #           Bar 6's flat back face (y=+0.015 -> -0.104, clear of Bar 4 & Bar 5 & stopping before Bar 1!),
    #           sliding Bar 6 ~92mm out the front so its nose protrudes ~92mm completely in front of Bar 4!
    #   Stage 2 (top-down pitch=78): grabs unobstructed front nose (y<=-0.280), pulls -Y to y=-0.348,
    #           slides +35mm in +X to clear Bar 2's corner, lifts straight up, and places onto STAGE_SLOTS[6]!
    print("\n=== [P1 b6] Bar_6 RosewoodKey (S1 back-push -95mm + wide retract + S2 top-down pull & place) ===", flush=True)
    b6 = _get_bar(client.priv(), 6)
    b6x, b6y, b6z = b6["xyz"]
    x_psh = b6x + 0.004  # centered on Bar 6 (+0.018): zero twist torque, proven [b6 staged] 100% clean in v5l/v5m!
    yw_p0 = nat_yaw("right", x_psh, b6y + 0.155)
    rl_p0 = fold90(yw_p0 - 90.0)
    mv_safe("right", x_psh, b6y + 0.155, b6z + 0.045, rl_p0, 64.0, yw_p0, 0.002, "b6-psh-h", dur=0.50)
    mv_safe("right", x_psh, b6y + 0.155, b6z,         rl_p0, 68.0, yw_p0, 0.002, "b6-psh-d", dur=0.50)
    yw_p1 = nat_yaw("right", x_psh, b6y + 0.105)
    mv_safe("right", x_psh, b6y + 0.105, b6z,         fold90(yw_p1 - 90.0), 68.0, yw_p1, 0.002, "b6-psh1", dur=0.50)
    yw_p2 = nat_yaw("right", x_psh, b6y + 0.065)
    mv_safe("right", x_psh, b6y + 0.065, b6z,         fold90(yw_p2 - 90.0), 68.0, yw_p2, 0.002, "b6-psh2", dur=0.55)
    mv_safe("right", x_psh, b6y + 0.155, b6z + 0.040, rl_p0, 64.0, yw_p0, 0.002, "b6-psh-b", dur=0.50)
    mv_safe("right", +0.220, b6y + 0.155, table_z + 0.180, 0.0, 68.0, nat_yaw("right", +0.220, b6y + 0.155), 0.002, "b6-psh-r", dur=0.50)
    park("right", "b6s1")

    # Stage 2 (2-stroke top-down pull 2A + 2B): guarantees Bar 6 back end < -0.205 < -0.188 (100% clear of Bar 5 & Bar 2!)
    b6 = _get_bar(client.priv(), 6)
    print(f"  [b6 after S1] xyz={[round(v, 3) for v in b6['xyz']]} rpy={[round(v, 1) for v in b6['rpy_deg']]}", flush=True)
    for stroke_i in (1, 2):
        b6 = _get_bar(client.priv(), 6)
        b6x2, b6y2, b6z2 = b6["xyz"]
        ax6 = _bar_axis_w(b6)
        if ax6[1] < 0:
            ax6 = [-v for v in ax6]
        yw6 = math.degrees(math.atan2(ax6[1], ax6[0]))
        # Stroke 1 grabs front nose (~-0.278, >=18mm in front of Bar 4); Stroke 2 grabs near newly exposed middle!
        target_y = max(-0.305, min(-0.278, b6y2 - (0.055 if stroke_i == 1 else 0.015)))
        t_nose = max(-0.095, min(+0.020, (target_y - b6y2) / max(0.3, ax6[1])))
        grb2_x = b6x2 + t_nose * ax6[0]
        grb2_y = b6y2 + t_nose * ax6[1]
        grb2_z = max(table_z + 0.028, b6z2 + t_nose * ax6[2])
        yw_g2 = nat_yaw("right", grb2_x, grb2_y)
        rl_g2 = fold90(yw_g2 - yw6)
        mv_safe("right", grb2_x, grb2_y, grb2_z + 0.085, rl_g2, 78.0, yw_g2, grip_open, f"b6-h2{stroke_i}", dur=0.50)
        mv_safe("right", grb2_x, grb2_y, grb2_z,         rl_g2, 78.0, yw_g2, grip_open, f"b6-g2{stroke_i}", dur=0.55)
        mv_safe("right", grb2_x, grb2_y, grb2_z,         rl_g2, 78.0, yw_g2, grip_bar,  f"b6-c2{stroke_i}", dur=0.50)
        # Pull along Bar 6's live -ax6 axis so the lock isn't torqued in yaw!
        pull_dy = max(0.030, grb2_y - (-0.346))
        pul2_x = max(-0.080, min(+0.080, grb2_x - pull_dy * (ax6[0] / max(0.5, ax6[1]))))
        pul2_y = -0.346
        yw_p2 = nat_yaw("right", pul2_x, pul2_y)
        rl_p2 = wrap180(rl_g2 + (yw_p2 - yw_g2))
        mv_safe("right", pul2_x, pul2_y, grb2_z, rl_p2, 78.0, yw_p2, grip_bar, f"b6-p2{stroke_i}", dur=0.65)
        if stroke_i == 1:
            mv_safe("right", pul2_x, pul2_y, grb2_z,         rl_p2, 78.0, yw_p2, grip_open, "b6-o21", dur=0.45)
            mv_safe("right", pul2_x, pul2_y, grb2_z + 0.085, rl_p2, 78.0, yw_p2, grip_open, "b6-u21", dur=0.45)
            b6_mid = _get_bar(client.priv(), 6)
            print(f"  [b6 after S2.1] xyz={[round(v, 3) for v in b6_mid['xyz']]}", flush=True)
            # If Bar 6 is already completely clear of the lock (y_center <= -0.315), skip stroke 2!
            if b6_mid["xyz"][1] <= -0.315:
                mv_safe("right", pul2_x, pul2_y, grb2_z, rl_p2, 78.0, yw_p2, grip_open, "b6-g2s", dur=0.45)
                mv_safe("right", pul2_x, pul2_y, grb2_z, rl_p2, 78.0, yw_p2, grip_bar,  "b6-c2s", dur=0.45)
                break
    # Bar 6 is now 100% clear of the lock: drop onto open right tabletop then align cleanly onto STAGE_SLOTS[6]!
    mv_safe("right", pul2_x, pul2_y, table_z + 0.190, rl_p2, 78.0, yw_p2, grip_bar, "b6-lft2", dur=0.55)
    dyaw6 = fold90((ASM_YAW_DEG + 90.0) - yw6)
    drop6_xy = (0.280, -0.080)
    yw_d6 = nat_yaw("right", drop6_xy[0], drop6_xy[1])
    rl_d6 = wrap180(rl_g2 + (yw_d6 - yw_g2) - dyaw6)
    mv_safe("right", 0.180, -0.160, table_z + 0.185, 0.5 * (rl_p2 + rl_d6), 78.0, nat_yaw("right", 0.180, -0.160), grip_bar, "b6-mid2", dur=0.55)
    mv_safe("right", drop6_xy[0], drop6_xy[1], table_z + 0.165, rl_d6, 72.0, yw_d6, grip_bar, "b6-ov6", dur=0.50)
    mv_safe("right", drop6_xy[0], drop6_xy[1], table_z + 0.032, rl_d6, 78.0, yw_d6, grip_bar, "b6-dn6", dur=0.50)
    mv_safe("right", drop6_xy[0], drop6_xy[1], table_z + 0.032, rl_d6, 78.0, yw_d6, grip_open, "b6-op6", dur=0.45)
    mv_safe("right", drop6_xy[0], drop6_xy[1], table_z + 0.165, 0.0, 72.0, yw_d6, grip_open, "b6-up6", dur=0.45)
    _topdown_move_bar("right", 6, STAGE_SLOTS[6], ASM_YAW_DEG + 90.0, "b6-aln", fold_180=True)
    park("right", "b6")
    b6_end = _get_bar(client.priv(), 6)
    print(f"  [b6 staged] xyz={[round(v, 3) for v in b6_end['xyz']]}", flush=True)

    # Step 1.2: Extract Bar 5 (SmokedWalnut, vertical) via TOP-DOWN +-X_lock grasp (yaw-invariant, zero Bar 2 collision!):
    #   At z = b5.z + 102mm (~0.987m), Bar 5's +-X_lock faces are 100% open air (+40mm above Bar 1!), while
    #   finger width along Y_lock (~18mm) stays +14mm clear of Bar 2! Clamping +-X_lock gives zero-slip pull
    #   strictly along +X_lock to +160mm (> 142.6mm Bar 1/3 right end) before lifting & laying flat!
    print("\n=== [P1 b5] Bar_5 SmokedWalnut (top-down +-X_lock grasp, +160mm pull & lay flat) ===", flush=True)
    b5 = _get_bar(client.priv(), 5)
    print(f"  [b5 before P1] xyz={[round(v, 3) for v in b5['xyz']]} rpy={[round(v, 1) for v in b5['rpy_deg']]}", flush=True)
    ax5 = _bar_axis_w(b5)
    if ax5[2] < 0:
        ax5 = [-v for v in ax5]
    s5 = [b5["xyz"][i] + 0.095 * ax5[i] for i in range(3)]
    R_b5 = rot_rpy(*b5["rpy_deg"])
    b5_x = _col(R_b5, 0)
    d5_out = _norm([b5_x[0], b5_x[1], 0.0])
    if d5_out[0] < 0.0:
        d5_out = [-v for v in d5_out]
    raw5 = math.degrees(math.atan2(d5_out[1], d5_out[0]))
    yw5 = nat_yaw("right", s5[0], s5[1])
    rl5 = fold90(yw5 - (raw5 + 90.0))  # y_ee parallel to d5_out (+-X_lock faces)!
    # Approach from right-above at pitch=52 deg (100% inside ARX X5 reach sphere, zero horizontal sweep into Bar 5!)
    mv_safe("right", s5[0] + 0.14, s5[1] - 0.05, s5[2] + 0.045, rl5, 52.0, nat_yaw("right", s5[0] + 0.14, s5[1] - 0.05), grip_open, "b5-app", dur=0.50)
    mv_safe("right", s5[0], s5[1], s5[2] + 0.042, rl5, 52.0, yw5, grip_open, "b5-pre", dur=0.50)
    mv_safe("right", s5[0], s5[1], s5[2],         rl5, 52.0, yw5, grip_open, "b5-grb", dur=0.50)
    mv_safe("right", s5[0], s5[1], s5[2],         rl5, 52.0, yw5, grip_bar,  "b5-cl",  dur=0.45)
    p5_pul1 = [s5[0] + 0.085 * d5_out[0], s5[1] + 0.085 * d5_out[1], s5[2]]
    yw5_1 = nat_yaw("right", p5_pul1[0], p5_pul1[1])
    rl5_1 = wrap180(rl5 + (yw5_1 - yw5))
    mv_safe("right", p5_pul1[0], p5_pul1[1], p5_pul1[2], rl5_1, 52.0, yw5_1, grip_bar, "b5-pul", dur=0.60)
    p5_pul2 = [s5[0] + 0.160 * d5_out[0], s5[1] + 0.160 * d5_out[1], s5[2]]
    yw5_2 = nat_yaw("right", p5_pul2[0], p5_pul2[1])
    rl5_2 = wrap180(rl5 + (yw5_2 - yw5))
    mv_safe("right", p5_pul2[0], p5_pul2[1], p5_pul2[2], rl5_2, 52.0, yw5_2, grip_bar, "b5-pul2", dur=0.60)
    b5_clr = _get_bar(client.priv(), 5)
    b1_clr = _get_bar(client.priv(), 1)
    print(f"  [b5 after pul2] b5={[round(v, 3) for v in b5_clr['xyz']]} b1={[round(v, 3) for v in b1_clr['xyz']]}", flush=True)
    # Move cleanly into open right zone while staying clear in +X_lock, then tilt pitch 78->45->12 to lay flat!
    mv_safe("right", 0.34, -0.05, table_z + 0.24, 0.0, 72.0, nat_yaw("right", 0.34, -0.05), grip_bar, "b5-cry1", dur=0.55)
    mv_safe("right", 0.38, -0.18, table_z + 0.23, 0.0, 78.0, 110.0, grip_bar, "b5-cry2", dur=0.55)
    mv_safe("right", 0.38, -0.18, table_z + 0.18, 0.0, 45.0, 110.0, grip_bar, "b5-t45",  dur=0.60)
    mv_safe("right", 0.38, -0.18, table_z + 0.075, 0.0, 12.0, 110.0, grip_bar, "b5-t12", dur=0.65)
    mv_safe("right", 0.38, -0.18, table_z + 0.075, 0.0, 12.0, 110.0, grip_open, "b5-op", dur=0.45)
    mv_safe("right", 0.38, -0.18, table_z + 0.22, 0.0, 64.0, 110.0, grip_open, "b5-up", dur=0.50)
    _topdown_move_bar("right", 5, STAGE_SLOTS[5], ASM_YAW_DEG, "b5-aln", fold_180=True)
    park("right", "b5")
    b5_end = _get_bar(client.priv(), 5)
    print(f"  [b5 staged] xyz={[round(v, 3) for v in b5_end['xyz']]}", flush=True)

    # Release Left Arm hold on Bar 1 now that Bars 6 & 5 are cleanly out!
    mv_safe("left", s1[0], s1[1], s1[2] - 0.002, rl1, 78.0, yw1, grip_open, "hold-rel", dur=0.45)
    mv_safe("left", s1[0], s1[1], s1[2] + 0.085, rl1, 72.0, yw1, grip_open, "hold-up", dur=0.50)
    park("left", "hold")

    # Step 1.3: Extract Bar 1 (Cherry, top X-bar) via yaw-invariant top-down +X stub grasp & live +Y_lock slide!
    print("\n=== [P1 b1] Bar_1 Cherry (top-down +X stub, live +Y_lock slide -> Stage 1) ===", flush=True)
    b1 = _get_bar(client.priv(), 1)
    ax1 = _bar_axis_w(b1)
    if ax1[0] < 0:
        ax1 = [-v for v in ax1]
    s1r = [b1["xyz"][i] + 0.088 * ax1[i] for i in range(3)]
    yaw_ax1 = math.degrees(math.atan2(ax1[1], ax1[0]))
    yw1r = nat_yaw("right", s1r[0], s1r[1])
    rl1r = fold90(yw1r - yaw_ax1)
    pt1_hi = 64.0 if (s1r[0] < 0.10 and s1r[1] > -0.04) else 78.0
    pt1_dn = 72.0 if (s1r[0] < 0.10 and s1r[1] > -0.04) else 78.0
    mv_safe("right", s1r[0], s1r[1], s1r[2] + 0.085, rl1r, pt1_hi, yw1r, grip_open, "b1-pre", dur=0.50)
    mv_safe("right", s1r[0], s1r[1], s1r[2] - 0.002, rl1r, pt1_dn, yw1r, grip_open, "b1-grb", dur=0.50)
    mv_safe("right", s1r[0], s1r[1], s1r[2] - 0.002, rl1r, pt1_dn, yw1r, grip_bar,  "b1-cl",  dur=0.45)
    d1_out = _norm([-ax1[1], ax1[0], 0.0])  # Bar 1 live +Y_lock exit direction
    if d1_out[1] < 0.0:
        d1_out = [-v for v in d1_out]
    p1_pul = [s1r[0] + 0.095 * d1_out[0], s1r[1] + 0.095 * d1_out[1], s1r[2] - 0.002]
    yw1_p = nat_yaw("right", p1_pul[0], p1_pul[1])
    rl1_p = wrap180(rl1r + (yw1_p - yw1r))
    pt1_p = 56.0 if (p1_pul[0] < 0.08 and p1_pul[1] > 0.02) else (72.0 if p1_pul[1] > 0.02 else 78.0)
    mv_safe("right", p1_pul[0], p1_pul[1], p1_pul[2], rl1_p, pt1_p, yw1_p, grip_bar, "b1-pulY", dur=0.60)
    mv_safe("right", p1_pul[0], p1_pul[1], min(table_z + 0.21, p1_pul[2] + 0.080), rl1_p, 48.0 if p1_pul[0] < 0.08 else 68.0, yw1_p, grip_bar, "b1-lft", dur=0.50)
    yw1_d = nat_yaw("right", 0.30, -0.06)
    mv_safe("right", 0.30, -0.06, table_z + 0.17, 0.0, 72.0, yw1_d, grip_bar, "b1-ov1", dur=0.55)
    mv_safe("right", 0.30, -0.06, table_z + 0.036, 0.0, 78.0, yw1_d, grip_bar, "b1-dn1", dur=0.55)
    mv_safe("right", 0.30, -0.06, table_z + 0.036, 0.0, 78.0, yw1_d, grip_open, "b1-op1", dur=0.45)
    mv_safe("right", 0.30, -0.06, table_z + 0.17, 0.0, 72.0, yw1_d, grip_open, "b1-up1", dur=0.50)
    _topdown_move_bar("right", 1, STAGE_SLOTS[1], ASM_YAW_DEG + 90.0, "b1-aln", fold_180=True)
    park("right", "b1")
    print(f"  [b1 staged] xyz={[round(v, 3) for v in _get_bar(client.priv(), 1)['xyz']]}", flush=True)

    # Step 1.4: Extract Bar 4 (Maple, Y-bar) via yaw-invariant Left Arm top-down -Y stub & live -X_lock slide!
    print("\n=== [P1 b4] Bar_4 Maple (Left top-down -Y stub, live -X_lock slide -> handoff -> Stage 4) ===", flush=True)
    b4 = _get_bar(client.priv(), 4)
    ax4 = _bar_axis_w(b4)
    if ax4[1] < 0:
        ax4 = [-v for v in ax4]
    s4 = [b4["xyz"][i] - 0.088 * ax4[i] for i in range(3)]
    yaw_ax4 = math.degrees(math.atan2(ax4[1], ax4[0]))
    yw4 = nat_yaw("left", s4[0], s4[1])
    rl4 = fold90(yw4 - yaw_ax4)
    mv_safe("left", s4[0], s4[1], s4[2] + 0.085, rl4, 78.0, yw4, grip_open, "b4-pre", dur=0.50)
    mv_safe("left", s4[0], s4[1], max(table_z + 0.026, s4[2] - 0.002), rl4, 78.0, yw4, grip_open, "b4-grb", dur=0.50)
    mv_safe("left", s4[0], s4[1], max(table_z + 0.026, s4[2] - 0.002), rl4, 78.0, yw4, grip_bar,  "b4-cl",  dur=0.45)
    d4_out = _norm([-ax4[1], ax4[0], 0.0])  # Bar 4 live -X_lock exit direction
    if d4_out[0] > 0.0:
        d4_out = [-v for v in d4_out]
    p4_pul = [s4[0] + 0.115 * d4_out[0], s4[1] + 0.115 * d4_out[1], max(table_z + 0.026, s4[2] - 0.002)]
    yw4_p = nat_yaw("left", p4_pul[0], p4_pul[1])
    rl4_p = wrap180(rl4 + (yw4_p - yw4))
    mv_safe("left", p4_pul[0], p4_pul[1], p4_pul[2], rl4_p, 78.0, yw4_p, grip_bar, "b4-pulX", dur=0.60)
    mv_safe("left", p4_pul[0], p4_pul[1], min(table_z + 0.21, p4_pul[2] + 0.085), rl4_p, 72.0, yw4_p, grip_bar, "b4-lft", dur=0.50)
    yw4_h = nat_yaw("left", +0.04, -0.14)
    mv_safe("left", +0.04, -0.14, table_z + 0.17, 0.0, 72.0, yw4_h, grip_bar, "b4-ovh", dur=0.55)
    mv_safe("left", +0.04, -0.14, table_z + 0.036, 0.0, 78.0, yw4_h, grip_bar, "b4-dnh", dur=0.55)
    mv_safe("left", +0.04, -0.14, table_z + 0.036, 0.0, 78.0, yw4_h, grip_open, "b4-oph", dur=0.45)
    mv_safe("left", +0.04, -0.14, table_z + 0.17, 0.0, 72.0, yw4_h, grip_open, "b4-uph", dur=0.50)
    park("left", "b4L")
    _topdown_move_bar("right", 4, STAGE_SLOTS[4], ASM_YAW_DEG + 90.0, "b4R", fold_180=True)
    park("right", "b4R")
    print(f"  [b4 staged] xyz={[round(v, 3) for v in _get_bar(client.priv(), 4)['xyz']]}", flush=True)

    # Step 1.5: Extract Bar 3 (HoneyOak, bottom X-bar) via yaw-invariant top-down +X stub & live +Y_lock slide!
    print("\n=== [P1 b3] Bar_3 HoneyOak (top-down +X stub, live +Y_lock slide -> Stage 3) ===", flush=True)
    b3 = _get_bar(client.priv(), 3)
    ax3 = _bar_axis_w(b3)
    if ax3[0] < 0:
        ax3 = [-v for v in ax3]
    s3 = [b3["xyz"][i] + 0.088 * ax3[i] for i in range(3)]
    yaw_ax3 = math.degrees(math.atan2(ax3[1], ax3[0]))
    yw3 = nat_yaw("right", s3[0], s3[1])
    rl3 = fold90(yw3 - yaw_ax3)
    mv_safe("right", s3[0], s3[1], s3[2] + 0.085, rl3, 78.0, yw3, grip_open, "b3-pre", dur=0.50)
    mv_safe("right", s3[0], s3[1], max(table_z + 0.026, s3[2] - 0.002), rl3, 78.0, yw3, grip_open, "b3-grb", dur=0.50)
    mv_safe("right", s3[0], s3[1], max(table_z + 0.026, s3[2] - 0.002), rl3, 78.0, yw3, grip_bar,  "b3-cl",  dur=0.45)
    d3_out = _norm([-ax3[1], ax3[0], 0.0])  # Bar 3 live +Y_lock exit direction
    if d3_out[1] < 0.0:
        d3_out = [-v for v in d3_out]
    p3_pul = [s3[0] + 0.095 * d3_out[0], s3[1] + 0.095 * d3_out[1], max(table_z + 0.026, s3[2] - 0.002)]
    yw3_p = nat_yaw("right", p3_pul[0], p3_pul[1])
    rl3_p = wrap180(rl3 + (yw3_p - yw3))
    mv_safe("right", p3_pul[0], p3_pul[1], p3_pul[2], rl3_p, 72.0 if p3_pul[1] > 0.02 else 78.0, yw3_p, grip_bar, "b3-pulY", dur=0.60)
    mv_safe("right", p3_pul[0], p3_pul[1], min(table_z + 0.21, p3_pul[2] + 0.090), rl3_p, 64.0 if p3_pul[1] > 0.0 else 72.0, yw3_p, grip_bar, "b3-lft", dur=0.50)
    # Move +X clear behind standing vertical Bar 2 BEFORE swinging -Y toward Stage 3!
    yw3_c = nat_yaw("right", 0.22, max(0.0, p3_pul[1]))
    mv_safe("right", 0.22, max(0.0, p3_pul[1]), table_z + 0.19, 0.0, 64.0, yw3_c, grip_bar, "b3-clr", dur=0.50)
    yw3_d = nat_yaw("right", 0.25, -0.24)
    mv_safe("right", 0.25, -0.24, table_z + 0.17, 0.0, 72.0, yw3_d, grip_bar, "b3-ov3", dur=0.55)
    mv_safe("right", 0.25, -0.24, table_z + 0.036, 0.0, 78.0, yw3_d, grip_bar, "b3-dn3", dur=0.55)
    mv_safe("right", 0.25, -0.24, table_z + 0.036, 0.0, 78.0, yw3_d, grip_open, "b3-op3", dur=0.45)
    mv_safe("right", 0.25, -0.24, table_z + 0.17, 0.0, 72.0, yw3_d, grip_open, "b3-up3", dur=0.50)
    _topdown_move_bar("right", 3, STAGE_SLOTS[3], ASM_YAW_DEG + 90.0, "b3-aln", fold_180=True)
    park("right", "b3")
    print(f"  [b3 staged] xyz={[round(v, 3) for v in _get_bar(client.priv(), 3)['xyz']]}", flush=True)

    # Step 1.6: Extract Bar 2 (Walnut, alone) -> lay flat if still vertical, then align onto Stage 2!
    print("\n=== [P1 b2] Bar_2 Walnut (lay flat if vertical -> Stage 2) ===", flush=True)
    b2 = _get_bar(client.priv(), 2)
    ax2 = _bar_axis_w(b2)
    if abs(ax2[2]) > 0.7:
        if ax2[2] < 0:
            ax2 = [-v for v in ax2]
        s2 = [b2["xyz"][i] + 0.102 * ax2[i] for i in range(3)]
        R_b2 = rot_rpy(*b2["rpy_deg"])
        b2_x = _col(R_b2, 0)
        raw2 = math.degrees(math.atan2(b2_x[1], b2_x[0]))
        yw2 = nat_yaw("left", s2[0], s2[1])
        rl2 = fold90(yw2 - raw2)
        mv_safe("left", s2[0], s2[1], s2[2] + 0.085, rl2, 78.0, yw2, grip_open, "b2-pre", dur=0.50)
        mv_safe("left", s2[0], s2[1], s2[2],         rl2, 78.0, yw2, grip_open, "b2-grb", dur=0.50)
        mv_safe("left", s2[0], s2[1], s2[2],         rl2, 78.0, yw2, grip_bar,  "b2-cl",  dur=0.45)
        mv_safe("left", -0.26, -0.14, table_z + 0.23, 0.0, 78.0, 70.0, grip_bar, "b2-cry", dur=0.60)
        mv_safe("left", -0.26, -0.14, table_z + 0.18, 0.0, 45.0, 70.0, grip_bar, "b2-t45", dur=0.60)
        mv_safe("left", -0.26, -0.14, table_z + 0.075, 0.0, 12.0, 70.0, grip_bar, "b2-t12", dur=0.65)
        mv_safe("left", -0.26, -0.14, table_z + 0.075, 0.0, 12.0, 70.0, grip_open, "b2-op", dur=0.45)
        mv_safe("left", -0.26, -0.14, table_z + 0.21, 0.0, 64.0, 70.0, grip_open, "b2-up", dur=0.50)
    b2_flat = _get_bar(client.priv(), 2)
    if b2_flat["xyz"][0] > +0.06:
        print(f"  [P1 b2] Bar_2 on right side (x={b2_flat['xyz'][0]:+.2f}) -> Right-to-Left handoff at table center!", flush=True)
        _topdown_move_bar("right", 2, (0.00, -0.14), 0.0, "b2-hR", fold_180=True)
        park("right", "b2-hR")
    _topdown_move_bar("left", 2, STAGE_SLOTS[2], ASM_YAW_DEG, "b2-aln", fold_180=True)
    park("left", "b2")

    # Verify Phase-1 separation (>= 60 mm threshold -> latches phase1_disassembled=True!)
    bars_p1 = client.priv()["targets"]
    print("\n=== PHASE 1 COMPLETE CHECK ===", flush=True)
    for b in bars_p1:
        ms = _bar_min_seg_dist(b, bars_p1)
        print(f"  {b['name']}: xyz={[round(v, 3) for v in b['xyz']]} min_seg={ms * 1000:.1f}mm", flush=True)

    # =========================================================================
    # CONDITIONING: Orient Bars 2, 3, 4, 1, 5 on the EMPTY CENTER ROLL/FLIP STATION
    #               before Bar 2 moves to C_asm (zero collisions!)
    # =========================================================================
    def _ensure_flat_stage_pose(
        arm: str,
        bid: int,
        want_up_loc: list[float],
        want_ax_loc: list[float],
        want_ax_yaw: float,
        dst_xy: tuple[float, float],
        roll_xy: tuple[float, float],
        symmetric_yaw: bool = False,
        symmetric_up: bool = False,
    ):
        """Closed-loop conditioning using SOLID-END grasps, 1-shot Joint-6 180-deg flip & empty-center roll station."""
        rx, ry = roll_xy
        yw_r = nat_yaw(arm, rx, ry)
        handoff_used = False
        for attempt in range(6):
            if client.terminated:
                return
            st_c = client.priv()
            if "targets" not in st_c:
                return
            b = _get_bar(st_c, bid)
            R_b = rot_rpy(*b["rpy_deg"])
            up_w = mat_vec(R_b, want_up_loc)
            ax_w = mat_vec(R_b, want_ax_loc)
            cur_yaw = math.degrees(math.atan2(ax_w[1], ax_w[0]))
            yaw_err = abs(fold90(want_ax_yaw - cur_yaw)) if symmetric_yaw else abs(wrap180(want_ax_yaw - cur_yaw))
            pos_err = math.hypot(b["xyz"][0] - dst_xy[0], b["xyz"][1] - dst_xy[1])
            up_ok = True if symmetric_up else (up_w[2] > 0.72)
            if up_ok and yaw_err < 12.0 and pos_err < 0.05:
                print(
                    f"  [COND B{bid}] READY (up_z={up_w[2]:+.2f}, yaw_err={yaw_err:.1f}deg, pos_err={pos_err * 100:.1f}cm)",
                    flush=True,
                )
                return

            # Auto-handoff guard if bar rolled onto the opposite arm's side of the table (at most once per bar)!
            # Place at shared center (0.00, -0.14) with yaw=0 deg so Left grabs x=-0.078 and Right grabs x=+0.078 cleanly!
            if not handoff_used:
                if arm == "left" and b["xyz"][0] > +0.06:
                    handoff_used = True
                    print(f"  [COND B{bid}] Auto-handoff Right -> Left (bar at x={b['xyz'][0]:+.2f})", flush=True)
                    _topdown_move_bar("right", bid, (0.00, -0.14), 0.0, f"c{bid}hR", fold_180=True)
                    park("right", f"c{bid}hR")
                    continue
                if arm == "right" and b["xyz"][0] < -0.06:
                    handoff_used = True
                    print(f"  [COND B{bid}] Auto-handoff Left -> Right (bar at x={b['xyz'][0]:+.2f})", flush=True)
                    _topdown_move_bar("left", bid, (0.00, -0.14), 0.0, f"c{bid}hL", fold_180=True)
                    park("left", f"c{bid}hL")
                    continue

            # Case 1A: Right-arm upside-down bar (up_z < -0.72) -> zero-drop 1-shot mid-air Joint-6 180-deg flip!
            if (not up_ok) and arm == "right" and up_w[2] < -0.72:
                print(f"  [COND B{bid}] 1-shot mid-air Joint-6 180-deg flip (up_z={up_w[2]:+.2f})!", flush=True)
                _topdown_move_bar("right", bid, FLIP_XY_R, FLIP_YAW_R, f"c{bid}fp{attempt}", fold_180=True)
                if client.terminated:
                    return
                bf = _get_bar(client.priv(), bid)
                d_f = [math.cos(math.radians(FLIP_YAW_R)), math.sin(math.radians(FLIP_YAW_R)), 0.0]
                pad_pkf = [bf["xyz"][0] - 0.090 * d_f[0], bf["xyz"][1] - 0.090 * d_f[1], table_z + 0.025]
                pad_midf = [pad_pkf[0] - 0.030 * d_f[0], pad_pkf[1] - 0.030 * d_f[1], pad_pkf[2]]
                pad_pref = [pad_pkf[0] - 0.060 * d_f[0], pad_pkf[1] - 0.060 * d_f[1], pad_pkf[2]]
                R_f0 = rot_rpy(0.0, 18.0, FLIP_YAW_R)
                R_f175 = rot_rpy(175.0, 18.0, FLIP_YAW_R)
                mv_pad_R("right", vec_add(pad_pref, [0.0, 0.0, 0.085]), R_f0, grip_open, f"c{bid}f-h{attempt}", dur=0.45)
                mv_pad_R("right", pad_pref, R_f0, grip_open, f"c{bid}f-p{attempt}", dur=0.45)
                mv_pad_R("right", pad_midf, R_f0, grip_open, f"c{bid}f-m{attempt}", dur=0.45)
                mv_pad_R("right", pad_pkf, R_f0, grip_open, f"c{bid}f-d{attempt}", dur=0.45)
                mv_pad_R("right", pad_pkf, R_f0, grip_bar, f"c{bid}f-c{attempt}", dur=0.45)
                pad_upf = vec_add(pad_pkf, [0.0, 0.0, 0.14])
                mv_pad_R("right", pad_upf, R_f0, grip_bar, f"c{bid}f-u{attempt}", dur=0.45)
                mv_pad_R("right", pad_upf, rot_rpy(60.0, 18.0, FLIP_YAW_R), grip_bar, f"c{bid}f-r1{attempt}", dur=0.45)
                mv_pad_R("right", pad_upf, rot_rpy(120.0, 18.0, FLIP_YAW_R), grip_bar, f"c{bid}f-r2{attempt}", dur=0.45)
                mv_pad_R("right", pad_upf, R_f175, grip_bar, f"c{bid}f-r3{attempt}", dur=0.45)
                mv_pad_R("right", vec_add(pad_pkf, [0.0, 0.0, 0.005]), R_f175, grip_bar, f"c{bid}f-s{attempt}", dur=0.45)
                mv_pad_R("right", vec_add(pad_pkf, [0.0, 0.0, 0.005]), R_f175, grip_open, f"c{bid}f-o{attempt}", dur=0.40)
                mv_pad_R("right", vec_add(pad_pref, [0.0, 0.0, 0.005]), R_f175, grip_open, f"c{bid}f-rt{attempt}", dur=0.40)
                mv_pad_R("right", vec_add(pad_pref, [0.0, 0.0, 0.12]), rot_rpy(90.0, 18.0, FLIP_YAW_R), grip_open, f"c{bid}f-u9{attempt}", dur=0.45)
                park("right", f"c{bid}f{attempt}")
                continue

            # Case 1B: Needs 90-deg roll!
            # ALWAYS pick the SOLID 46.6mm full-width end whose overhanging 197mm body points INTO THE EMPTY CENTER!
            if not up_ok:
                bx, by = (-0.30, -0.45) if arm == "left" else (0.30, -0.45)
                cx, cy = b["xyz"][0], b["xyz"][1]
                best_roll = None
                for sgn in (+1.0, -1.0):
                    px_c = cx + sgn * 0.078 * ax_w[0]
                    py_c = cy + sgn * 0.078 * ax_w[1]
                    yw_c = nat_yaw(arm, px_c, py_c)
                    dp_c = math.hypot(px_c - bx, py_c - by)
                    pen_c = 1.5 if (abs(px_c) > 0.50 or py_c < -0.33 or py_c > 0.06 or dp_c > 0.52) else 0.0
                    if abs(up_w[2]) < 0.65:
                        th_up = math.degrees(math.atan2(up_w[1], up_w[0]))
                        rl_pos = wrap180(yw_c + 90.0 - th_up)
                        rl_neg = wrap180(yw_c - 90.0 - th_up)
                        rlp_c, rlr_c = (rl_pos, +90.0) if abs(rl_pos) <= abs(rl_neg) else (rl_neg, -90.0)
                    else:
                        rl0 = wrap180(yw_c - cur_yaw)
                        cands = []
                        for rlp_t in (rl0, wrap180(rl0 + 180.0)):
                            Rp_c = rot_rpy(rlp_t, 78.0, yw_c)
                            u_loc = mat_vec(mat_T(Rp_c), up_w)
                            for rlr_t in (+90.0, -90.0):
                                drl = abs(wrap180(rlr_t - rlp_t))
                                uz_end = mat_vec(rot_rpy(rlr_t, 0.0, yw_r), u_loc)[2]
                                cands.append((uz_end, drl, abs(rlp_t), rlp_t, rlr_t))
                        good = [c for c in cands if c[1] <= 155.0 and c[0] >= 0.0] or [c for c in cands if c[1] <= 155.0] or cands
                        best_c = max(good, key=lambda c: (c[0], -c[2]))
                        rlp_c, rlr_c = best_c[3], best_c[4]
                    v_body = [-sgn * ax_w[0], -sgn * ax_w[1], 0.0]
                    v_end = mat_vec(rot_rpy(rlr_c, 0.0, yw_r), mat_vec(mat_T(rot_rpy(rlp_c, 78.0, yw_c)), v_body))
                    dir_ok = (v_end[0] < -0.15) if arm == "right" else (v_end[0] > +0.15)
                    sc = pen_c + (0.0 if dir_ok else 0.6) + 0.3 * dp_c
                    if best_roll is None or sc < best_roll[0]:
                        best_roll = (sc, px_c, py_c, yw_c, rlp_c, rlr_c, v_end)
                _, px, py, yw_p, rl_pick, rl_roll, v_end = best_roll
                sl_u = _norm([-v_end[0], -v_end[1], 0.0])
                sl1_x, sl1_y = rx + 0.055 * sl_u[0], ry + 0.055 * sl_u[1]
                sl2_x, sl2_y = rx + 0.095 * sl_u[0], ry + 0.095 * sl_u[1]
                z_hi_p = table_z + (0.14 if py > 0.04 else 0.17)
                pt_hi_p = 64.0 if py > 0.04 else 78.0
                print(
                    f"  [COND B{bid}] 90-deg roll attempt {attempt}: up_z={up_w[2]:+.2f} end=({px:+.3f},{py:+.3f}) rl_pick={rl_pick:+.1f} rl_roll={rl_roll:+.0f} body_x={v_end[0]:+.2f}",
                    flush=True,
                )
                mv_safe(arm, px, py, z_hi_p, rl_pick, pt_hi_p, yw_p, grip_open, f"c{bid}r-h{attempt}", dur=0.45)
                mv_safe(arm, px, py, table_z + 0.026, rl_pick, 78.0, yw_p, grip_open, f"c{bid}r-d{attempt}", dur=0.50)
                mv_safe(arm, px, py, table_z + 0.026, rl_pick, 78.0, yw_p, grip_bar, f"c{bid}r-c{attempt}", dur=0.45)
                mv_safe(arm, px, py, z_hi_p, rl_pick, pt_hi_p, yw_p, grip_bar, f"c{bid}r-u{attempt}", dur=0.45)
                mv_safe(arm, rx, ry, table_z + 0.16, rl_roll, 76.0, yw_r, grip_bar, f"c{bid}r-a{attempt}", dur=0.55)
                mv_safe(arm, rx, ry, table_z + 0.135, rl_roll, 42.0, yw_r, grip_bar, f"c{bid}r-p1{attempt}", dur=0.50)
                mv_safe(arm, rx, ry, table_z + 0.085, rl_roll, 0.0, yw_r, grip_bar, f"c{bid}r-p2{attempt}", dur=0.50)
                mv_safe(arm, rx, ry, table_z + 0.085, rl_roll, 0.0, yw_r, grip_open, f"c{bid}r-o{attempt}", dur=0.45)
                mv_safe(arm, sl1_x, sl1_y, table_z + 0.085, rl_roll, 0.0, yw_r, grip_open, f"c{bid}r-s1{attempt}", dur=0.40)
                mv_safe(arm, sl2_x, sl2_y, table_z + 0.085, rl_roll, 0.0, yw_r, grip_open, f"c{bid}r-s2{attempt}", dur=0.40)
                mv_safe(arm, sl2_x, sl2_y, table_z + 0.105, rl_roll, 22.0, yw_r, grip_open, f"c{bid}r-b2{attempt}", dur=0.40)
                mv_safe(arm, sl2_x, sl2_y, table_z + 0.180, 0.0, 58.0, yw_r, grip_open, f"c{bid}r-r{attempt}", dur=0.45)
                if not client.terminated:
                    st_after = client.priv()
                    if "targets" in st_after:
                        b_af = _get_bar(st_after, bid)
                        up_af = mat_vec(rot_rpy(*b_af["rpy_deg"]), want_up_loc)
                        print(f"    -> after roll {attempt}: up_z={up_af[2]:+.2f} xyz={[round(v, 3) for v in b_af['xyz']]}", flush=True)
                continue

            # Case 2: Right-side UP! Rotate yaw & place bar CENTER cleanly at dst_xy using SOLID-END grasp!
            dyaw_need = fold90(want_ax_yaw - cur_yaw) if symmetric_yaw else wrap180(want_ax_yaw - cur_yaw)
            px, py, qx, qy = _pick_solid_end(arm, b, dst_xy=dst_xy, dyaw_deg=dyaw_need)
            yw_p = nat_yaw(arm, px, py)
            rl_p = fold90(yw_p - cur_yaw)
            yw_d = nat_yaw(arm, qx, qy)
            rl_d = wrap180(rl_p + (yw_d - yw_p) - dyaw_need)
            z_hi_p = table_z + (0.14 if (py > 0.04 or (arm == "right" and px < 0.08 and py > -0.05)) else 0.17)
            pt_hi_p = 64.0 if (py > 0.04 or (arm == "right" and px < 0.08 and py > -0.05)) else 78.0
            z_hi_d = table_z + (0.14 if (qy > 0.04 or (arm == "right" and qx < 0.08 and qy > -0.05)) else 0.17)
            pt_hi_d = 64.0 if (qy > 0.04 or (arm == "right" and qx < 0.08 and qy > -0.05)) else 78.0
            if abs(rl_d) > 145.0:
                step_dyaw = 85.0 if dyaw_need >= 0.0 else -85.0
                step_rl = wrap180(rl_p + (yw_r - yw_p) - step_dyaw)
                if abs(step_rl) > 145.0:
                    step_dyaw = 65.0 if dyaw_need >= 0.0 else -65.0
                    step_rl = wrap180(rl_p + (yw_r - yw_p) - step_dyaw)
                mv_safe(arm, px, py, z_hi_p, rl_p, pt_hi_p, yw_p, grip_open, f"c{bid}y-h{attempt}", dur=0.45)
                mv_safe(arm, px, py, table_z + 0.026, rl_p, 78.0, yw_p, grip_open, f"c{bid}y-d{attempt}", dur=0.50)
                mv_safe(arm, px, py, table_z + 0.026, rl_p, 78.0, yw_p, grip_bar, f"c{bid}y-c{attempt}", dur=0.45)
                mv_safe(arm, px, py, z_hi_p, rl_p, pt_hi_p, yw_p, grip_bar, f"c{bid}y-u{attempt}", dur=0.45)
                mv_safe(arm, rx, ry, table_z + 0.17, step_rl, 78.0, yw_r, grip_bar, f"c{bid}y-m{attempt}", dur=0.50)
                mv_safe(arm, rx, ry, table_z + 0.032, step_rl, 78.0, yw_r, grip_bar, f"c{bid}y-md{attempt}", dur=0.50)
                mv_safe(arm, rx, ry, table_z + 0.032, step_rl, 78.0, yw_r, grip_open, f"c{bid}y-mo{attempt}", dur=0.40)
                mv_safe(arm, rx, ry, table_z + 0.17, 0.0, 72.0, yw_r, grip_open, f"c{bid}y-mu{attempt}", dur=0.40)
                continue
            mv_safe(arm, px, py, z_hi_p, rl_p, pt_hi_p, yw_p, grip_open, f"c{bid}a-h{attempt}", dur=0.45)
            mv_safe(arm, px, py, table_z + 0.026, rl_p, 78.0, yw_p, grip_open, f"c{bid}a-d{attempt}", dur=0.50)
            mv_safe(arm, px, py, table_z + 0.026, rl_p, 78.0, yw_p, grip_bar, f"c{bid}a-c{attempt}", dur=0.45)
            mv_safe(arm, px, py, z_hi_p, rl_p, pt_hi_p, yw_p, grip_bar, f"c{bid}a-u{attempt}", dur=0.45)
            mv_safe(arm, qx, qy, z_hi_d, rl_d, pt_hi_d, yw_d, grip_bar, f"c{bid}a-m{attempt}", dur=0.55)
            mv_safe(arm, qx, qy, table_z + 0.032, rl_d, 78.0, yw_d, grip_bar, f"c{bid}a-dn{attempt}", dur=0.50)
            mv_safe(arm, qx, qy, table_z + 0.032, rl_d, 78.0, yw_d, grip_open, f"c{bid}a-o{attempt}", dur=0.40)
            mv_safe(arm, qx, qy, z_hi_d, 0.0, min(72.0, pt_hi_d), yw_d, grip_open, f"c{bid}a-up{attempt}", dur=0.40)

    # Pre-condition Bars 2 (left) and 3, 4, 1, 5 (right) while table center is completely EMPTY!
    print("\n=== PRE-CONDITIONING ALL BARS ON EMPTY CENTER ROLL/FLIP STATION ===", flush=True)
    _ensure_flat_stage_pose("left",  2, [0.0, 1.0, 0.0],  [0.0, 0.0, 1.0], ASM_YAW_DEG,        STAGE_SLOTS[2], ROLL_STATION_L)
    park("left", "cond2")
    _ensure_flat_stage_pose("right", 3, [0.0, 1.0, 0.0],  [1.0, 0.0, 0.0], ASM_YAW_DEG + 90.0, STAGE_SLOTS[3], ROLL_STATION_R)
    _ensure_flat_stage_pose("right", 4, [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], ASM_YAW_DEG + 90.0, STAGE_SLOTS[4], ROLL_STATION_R)
    _ensure_flat_stage_pose("right", 1, [0.0, 0.0, 1.0],  [1.0, 0.0, 0.0], ASM_YAW_DEG + 90.0, STAGE_SLOTS[1], ROLL_STATION_R, symmetric_yaw=True, symmetric_up=False)
    _ensure_flat_stage_pose("right", 5, [0.0, 1.0, 0.0],  [0.0, 0.0, 1.0], ASM_YAW_DEG,        STAGE_SLOTS[5], ROLL_STATION_R)
    park("right", "condR")

    # Verify all 6 conditioned bars satisfy Phase-1 separation (>= 60 mm -> phase1_disassembled latched True!)
    if not client.terminated:
        st_pc = client.priv()
        bars_post_cond = st_pc.get("targets", [])
        print("\n=== POST-CONDITIONING SEPARATION CHECK ===", flush=True)
        min_all_mm = 999.0
        for b in bars_post_cond:
            ms = _bar_min_seg_dist(b, bars_post_cond)
            min_all_mm = min(min_all_mm, ms * 1000.0)
            print(f"  {b['name']}: xyz={[round(v, 3) for v in b['xyz']]} min_seg={ms * 1000:.1f}mm", flush=True)
        if min_all_mm < 65.0 and not client.terminated:
            print(f"  [SEP-FIX] min_seg={min_all_mm:.1f}mm < 65mm -> re-seating Bar 5 & Bar 6 to guarantee Phase-1 latch!", flush=True)
            _topdown_move_bar("right", 5, STAGE_SLOTS[5], ASM_YAW_DEG, "sep-b5", fold_180=True)
            _topdown_move_bar("right", 6, STAGE_SLOTS[6], ASM_YAW_DEG + 90.0, "sep-b6", fold_180=True)
            park("right", "sepR")

    # =========================================================================
    # PHASE 2: Dual-Arm Precision Reassembly (2 -> 3 -> 4 -> 1 -> 5 -> 6)
    # =========================================================================
    def _get_b2_frame():
        b2 = _get_bar(client.priv(), 2)
        R2 = rot_rpy(*b2["rpy_deg"])
        C2 = vec_sub(b2["xyz"], mat_vec(R2, ASSEMBLED_OFFSETS[2]))
        return C2, R2

    def _get_bars_dloc_in_b2(bids: tuple[int, ...]):
        st_all = client.priv()
        b2 = _get_bar(st_all, 2)
        R2 = rot_rpy(*b2["rpy_deg"])
        C2 = vec_sub(b2["xyz"], mat_vec(R2, ASSEMBLED_OFFSETS[2]))
        out: dict[int, list[float]] = {}
        for xid in bids:
            bx = _get_bar(st_all, xid)
            rel = mat_vec(mat_T(R2), vec_sub(bx["xyz"], C2))
            nom = ASSEMBLED_OFFSETS[xid]
            out[xid] = [rel[j] - nom[j] for j in range(3)]
        return C2, R2, out

    def _tap_bar1_flush_right():
        """If Bar 1 drifted < -1.0mm in X_lock, gently tap its exposed -X end face back to dx=0!"""
        C2, R2, dloc = _get_bars_dloc_in_b2((1,))
        dx1 = dloc[1][0]
        if dx1 >= -0.0010:
            return
        print(f"  [B1 TAP-FLUSH] Bar_1 drifted dx={dx1 * 1000:+.1f}mm -> tapping exposed -X stub back to 0mm!", flush=True)
        R_tap = R_r_b1
        p_b1_nom = vec_add(C2, mat_vec(R2, [0.0, dloc[1][1] + 0.004, ASSEMBLED_OFFSETS[1][2] + dloc[1][2]]))
        p_pre = vec_add(p_b1_nom, mat_vec(R2, [-0.175, 0.0, 0.0]))
        mv_pad_R("right", vec_add(p_pre, [0.0, 0.0, 0.07]), R_tap, 0.002, "b1tap-hov", dur=0.45)
        mv_pad_R("right", p_pre, R_tap, 0.002, "b1tap-pre", dur=0.45)
        for ti, pad_x in enumerate((-0.130, -0.124, -0.120, -0.116, -0.112, -0.108)):
            if client.terminated:
                return
            C2, R2, dloc = _get_bars_dloc_in_b2((1,))
            if dloc[1][0] >= -0.0005:
                break
            p_b1_c = vec_add(C2, mat_vec(R2, [0.0, dloc[1][1] + 0.004, ASSEMBLED_OFFSETS[1][2] + dloc[1][2]]))
            p_t = vec_add(p_b1_c, mat_vec(R2, [pad_x, 0.0, 0.0]))
            mv_pad_R("right", p_t, R_tap, 0.002, f"b1tap-{ti}", dur=0.40)
            _, _, dloc_af = _get_bars_dloc_in_b2((1,))
            print(f"    [b1tap-{ti} pad_x={pad_x * 1000:.0f}mm] dx1={dloc_af[1][0] * 1000:+.2f}mm", flush=True)
            if dloc_af[1][0] >= -0.0005:
                break
        mv_pad_R("right", p_pre, R_tap, 0.002, "b1tap-ret", dur=0.45)
        mv_pad_R("right", vec_add(p_pre, [0.0, 0.0, 0.07]), R_tap, 0.002, "b1tap-up", dur=0.45)
        park("right", "b1tap")

    def _tap_bar_flush_z(bid_t: int, sign_out: int):
        """Gently nudge Bar 3 (sign_out=-1, -Z face toward +Z) or Bar 1 (sign_out=+1, +Z face toward -Z) flush to dz=0!"""
        C2, R2, dloc = _get_bars_dloc_in_b2((bid_t,))
        dz0 = dloc[bid_t][2]
        if (sign_out < 0 and dz0 >= -0.0010) or (sign_out > 0 and dz0 <= +0.0010):
            return
        print(f"  [B{bid_t} Z-FLUSH] Bar_{bid_t} drifted dz={dz0 * 1000:+.2f}mm -> nudging exposed {'-Z' if sign_out < 0 else '+Z'} stub back to 0mm!", flush=True)
        R_tap = R_r_p18  # cuRobo-verified 0 unr, max_dq <= 0.55 rad on both -Z and +Z faces!
        x_stub = -0.082
        p_pre = vec_add(C2, mat_vec(R2, [x_stub, dloc[bid_t][1], sign_out * 0.095]))
        mv_pad_R("right", vec_add(p_pre, [0.0, 0.0, 0.075]), R_tap, 0.002, f"b{bid_t}z-hov", dur=0.45)
        mv_pad_R("right", p_pre, R_tap, 0.002, f"b{bid_t}z-pre", dur=0.45)
        for ti, z_abs in enumerate((0.072, 0.066, 0.062, 0.059, 0.056, 0.053, 0.050)):
            if client.terminated:
                return
            C2, R2, dloc = _get_bars_dloc_in_b2((bid_t,))
            dz_now = dloc[bid_t][2]
            if (sign_out < 0 and dz_now >= -0.0004) or (sign_out > 0 and dz_now <= +0.0004):
                break
            p_t = vec_add(C2, mat_vec(R2, [x_stub, dloc[bid_t][1], sign_out * z_abs]))
            mv_pad_R("right", p_t, R_tap, 0.002, f"b{bid_t}z-{ti}", dur=0.40)
            _, _, dloc_af = _get_bars_dloc_in_b2((bid_t,))
            dz_af = dloc_af[bid_t][2]
            print(f"    [b{bid_t}z-{ti} z={sign_out * z_abs * 1000:+.0f}mm] dz{bid_t}={dz_af * 1000:+.2f}mm", flush=True)
            if (sign_out < 0 and dz_af >= -0.0004) or (sign_out > 0 and dz_af <= +0.0004):
                break
        mv_pad_R("right", p_pre, R_tap, 0.002, f"b{bid_t}z-ret", dur=0.45)
        mv_pad_R("right", vec_add(p_pre, [0.0, 0.0, 0.075]), R_tap, 0.002, f"b{bid_t}z-up", dur=0.45)
        park("right", f"b{bid_t}z")

    def _compute_live_chimney(tag: str) -> tuple[float, float]:
        _, R2_c, dloc5 = _get_bars_dloc_in_b2((2, 3, 4, 1, 5))
        b2_rot = _rot_angle_deg(R2_c, R_asm)
        print(f"  [CHIMNEY 5-BAR AUDIT @ {tag}] B2_rot={b2_rot:.2f}deg:", flush=True)
        for chk_id in (2, 3, 4, 1, 5):
            dl = dloc5[chk_id]
            print(f"    Bar_{chk_id}: d_loc=({dl[0] * 1000:+.1f}, {dl[1] * 1000:+.1f}, {dl[2] * 1000:+.1f})mm", flush=True)
        x_left = max(dloc5[2][0], dloc5[3][0], dloc5[4][0], dloc5[5][0]) - 0.0007
        x_right = min(dloc5[1][0], dloc5[3][0]) + 0.0487
        z_back = max(dloc5[2][2], dloc5[3][2], dloc5[5][2]) - 0.0247
        z_front = min(dloc5[1][2], dloc5[2][2], dloc5[5][2]) + 0.0247
        cx_raw = 0.5 * (x_left + x_right) - 0.0240
        cx_hole = max(-0.0025, min(+0.0025, max(dloc5[5][0] - 0.0008, cx_raw)))
        cz_hole = max(-0.0028, min(+0.0028, 0.5 * (z_back + z_front)))
        clr_x = (x_right - x_left - 0.0466) * 1000.0
        clr_z = (z_front - z_back - 0.0466) * 1000.0
        print(
            f"  [CHIMNEY APERTURE @ {tag}] x=[{x_left * 1000:+.2f},{x_right * 1000:+.2f}] (clr={clr_x:+.2f}mm) "
            f"z=[{z_back * 1000:+.2f},{z_front * 1000:+.2f}] (clr={clr_z:+.2f}mm) -> offset=({cx_hole * 1000:+.2f},{cz_hole * 1000:+.2f})mm",
            flush=True,
        )
        return cx_hole, cz_hole

    # Step 2.0: Left Arm grabs Bar 2's exposed -Z_lock stub with 2-step axial pre-grasp and holds it at C_asm!
    if not client.terminated:
        b2_st = _get_bar(client.priv(), 2)
        pad_b2 = vec_add(b2_st["xyz"], mat_vec(rot_rpy(*b2_st["rpy_deg"]), [0.0, 0.0, -0.090]))
        pad_b2[2] = table_z + 0.025
        x2h = _norm([_col(R_l_p18, 0)[0], _col(R_l_p18, 0)[1], 0.0])
        pre_b2 = [pad_b2[0] - 0.060 * x2h[0], pad_b2[1] - 0.060 * x2h[1], pad_b2[2]]
        mid_b2 = [pad_b2[0] - 0.030 * x2h[0], pad_b2[1] - 0.030 * x2h[1], pad_b2[2]]
        mv_pad_R("left", vec_add(pre_b2, [0.0, 0.0, 0.085]), R_l_p18, grip_open, "p2-b2-hov", dur=0.45)
        mv_pad_R("left", pre_b2, R_l_p18, grip_open, "p2-b2-pre", dur=0.45)
        mv_pad_R("left", mid_b2, R_l_p18, grip_open, "p2-b2-mid", dur=0.45)
        mv_pad_R("left", pad_b2, R_l_p18, grip_open, "p2-b2-dn", dur=0.45)
        mv_pad_R("left", pad_b2, R_l_p18, grip_bar, "p2-b2-cl", dur=0.45)
        p2_c, R2_c, pb2_ee, Rb2_ee = _measure_bar_grasp("left", 2)
        p2_asm = vec_add(C_asm, mat_vec(R_asm, ASSEMBLED_OFFSETS[2]))
        _move_held_bar("left", p2_c, R2_c, [p2_c[0], p2_c[1], p2_asm[2] + 0.02], R_asm, pb2_ee, Rb2_ee, "p2-b2-up")
        p2_air, R2_air, pb2_ee, Rb2_ee = _measure_bar_grasp("left", 2)
        _move_held_bar("left", p2_air, R2_air, p2_asm, R_asm, pb2_ee, Rb2_ee, "p2-b2-set")
        b2_now = _get_bar(client.priv(), 2)
        print(
            f"\n=== [P2 B2 ANCHOR] xyz={[round(v, 4) for v in b2_now['xyz']]} "
            f"rot_err={_rot_angle_deg(rot_rpy(*b2_now['rpy_deg']), R_asm):.2f}deg ===",
            flush=True,
        )

    ins_chains: dict[int, tuple[tuple[list[float], ...], list[int]]] = {
        3: (([0.0, +0.130, 0.0], [0.0, 0.0, 0.0]), [6]),
        4: (([-0.080, 0.0, +0.014], [0.0, 0.0, +0.014], [+0.0006, -0.0010, +0.0004]), [3, 2]),
        1: (([-0.015, +0.072, +0.055], [-0.015, +0.032, +0.055], [-0.015, +0.032, 0.0], [-0.015, 0.0, 0.0], [0.0, 0.0, 0.0]), [2, 3, 2, 2]),
        5: (([+0.036, +0.042, 0.0], [+0.036, -0.0007, +0.0010], [+0.018, -0.0007, +0.0010], [0.0, -0.0007, +0.0010]), [3, 2, 2]),
        6: (([0.0, +0.172, 0.0], [0.0, +0.145, 0.0], [0.0, +0.115, 0.0], [0.0, 0.0, 0.0]), [1, 1, 5]),
    }

    p2_right_specs = [
        # (bid, stub_loc, R_pick, ret_loc, is_vertical_asm, lift_dz, hov_dz)
        (3, [-0.090, 0.0, 0.0], R_r_p18, [-0.045, +0.055, 0.0], False, 0.145, 0.075),
        (4, [0.0, +0.095, 0.0], R_r_top, [-0.060, 0.0, 0.0],    True,  0.145, 0.090),
        (1, [-0.082, 0.0, 0.0], R_r_b1,  [0.0, 0.0, +0.055],    False, 0.19, 0.075),
        (5, [0.0, 0.0, +0.100], R_r_b5,  [0.0, +0.075, 0.0],    False, 0.076, 0.080),
        (6, [0.0, +0.110, 0.0], R_r_b6,  [-0.060, 0.0, 0.0],    True,  0.11, 0.090),
    ]
    for bid, stub_loc, R_pk, ret_loc, is_v_asm, lift_dz, hov_dz in p2_right_specs:
        if client.terminated:
            break
        st_loop = client.priv()
        if "targets" not in st_loop:
            break
        print(f"\n=== [P2 INSERT Bar_{bid}] ===", flush=True)
        b6_hole_xz = [0.0, 0.0]

        if bid == 1:
            # Table-support the 3-bar lock on Bar 4's flat bottom right after Bar 4 seats!
            # Eliminates cantilever droop for Bars 1, 5, and 6 (B2_rot stays <= 2 deg rock-solid!).
            _, R2_pre = _get_b2_frame()
            prev_rot = _rot_angle_deg(R2_pre, R_asm)
            for li in range(12):
                if client.terminated:
                    break
                st_ul = client.priv()
                b4_ul = _get_bar(st_ul, 4)
                pl_u = st_ul["proprioception"]["left_tip_xyz"]
                rl_u = st_ul["proprioception"]["left_tip_rpy_deg"]
                if b4_ul["xyz"][2] <= table_z + 0.1198 and prev_rot <= 2.0:
                    break
                step_dz = 0.0040 if b4_ul["xyz"][2] > table_z + 0.1210 else 0.0030
                mv("left", pl_u[0], pl_u[1], pl_u[2] - step_dz, rl_u[0], rl_u[1], rl_u[2], grip_bar, f"p2-b2-td{li}", is_tip=False, duration_s=0.45)
                _, R2_now = _get_b2_frame()
                cur_rot = _rot_angle_deg(R2_now, R_asm)
                b4_z_now = _get_bar(client.priv(), 4)["xyz"][2]
                print(f"  [TABLE-TOUCHDOWN {li}] b4_z={b4_z_now - table_z:.4f} B2_rot: {prev_rot:.2f} -> {cur_rot:.2f}deg", flush=True)
                if cur_rot > prev_rot + 0.35 and b4_z_now <= table_z + 0.1202:
                    break
                prev_rot = cur_rot
        elif bid == 5:
            # Closed-loop pre-Bar-5 audit & auto-flush so Bar 5 ALWAYS sees >= 2.0mm Z-channel clearance!
            _, _, dloc4_pre = _get_bars_dloc_in_b2((2, 3, 4, 1))
            print(
                f"  [PRE-B5 AUDIT] d1=({dloc4_pre[1][0]*1000:+.1f},{dloc4_pre[1][1]*1000:+.1f},{dloc4_pre[1][2]*1000:+.1f})mm "
                f"d3=({dloc4_pre[3][0]*1000:+.1f},{dloc4_pre[3][1]*1000:+.1f},{dloc4_pre[3][2]*1000:+.1f})mm "
                f"z_clr={2.80 - (dloc4_pre[1][2] - dloc4_pre[3][2])*1000:+.2f}mm",
                flush=True,
            )
            if dloc4_pre[1][0] < -0.0015:
                _tap_bar1_flush_right()
            if not client.terminated:
                _, _, dloc4_z = _get_bars_dloc_in_b2((3, 1))
                if dloc4_z[3][2] < -0.0010:
                    _tap_bar_flush_z(3, -1)
                if not client.terminated and dloc4_z[1][2] > +0.0010:
                    _tap_bar_flush_z(1, +1)
            if client.terminated:
                break
            # Compute live free-channel from settled Bars 2, 3, 4, 1!
            _, _, dloc4 = _get_bars_dloc_in_b2((2, 3, 4, 1))
            y_ceil = dloc4[4][1] + 0.0014
            y_floor = max(-0.0014, dloc4[1][1] - 0.0014, dloc4[3][1] - 0.0014)
            y5_mid = max(-0.0012, min(+0.0003, 0.5 * (y_ceil + y_floor)))
            z5_mid = max(-0.0025, min(+0.0025, 0.5 * (dloc4[1][2] + dloc4[3][2])))
            print(
                f"  [B5 LIVE CHANNEL] d4_y={dloc4[4][1] * 1000:+.2f} d1_x={dloc4[1][0] * 1000:+.2f} d1_z={dloc4[1][2] * 1000:+.2f} "
                f"d3_z={dloc4[3][2] * 1000:+.2f} (z_clr={2.80 - (dloc4[1][2] - dloc4[3][2])*1000:+.2f}mm) "
                f"-> y5_mid={y5_mid * 1000:+.2f}mm z5_mid={z5_mid * 1000:+.2f}mm",
                flush=True,
            )
            ins_chains[5] = (
                ([+0.036, +0.042, z5_mid], [+0.036, y5_mid, z5_mid], [+0.018, y5_mid, z5_mid], [0.0, y5_mid, z5_mid]),
                [3, 2, 2],
            )
        elif bid == 6:
            # 1. Closed-loop Left Arm un-tilt if B2 tilted > 2.5 deg during Bar 5 insertion!
            _, R2_pre = _get_b2_frame()
            prev_rot = _rot_angle_deg(R2_pre, R_asm)
            for li in range(5):
                if client.terminated or prev_rot <= 2.5:
                    break
                st_ul = client.priv()
                pl_u = st_ul["proprioception"]["left_tip_xyz"]
                rl_u = st_ul["proprioception"]["left_tip_rpy_deg"]
                mv("left", pl_u[0], pl_u[1], pl_u[2] - 0.0032, rl_u[0], rl_u[1], rl_u[2], grip_bar, f"p2-b2-lvl{li}", is_tip=False, duration_s=0.45)
                _, R2_now = _get_b2_frame()
                cur_rot = _rot_angle_deg(R2_now, R_asm)
                print(f"  [LEFT UN-TILT {li}] B2_rot: {prev_rot:.2f}deg -> {cur_rot:.2f}deg", flush=True)
                if cur_rot >= prev_rot - 0.15:
                    break
                prev_rot = cur_rot
            # 2. Tap Bar 1 flush right to dx=0mm if Bar 5 dragged it left!
            _tap_bar1_flush_right()
            if client.terminated:
                break
            # 3. Stage Bar 6 onto Bar 4's vacated slot first, then measure settled 5-bar chimney!
            _topdown_move_bar("right", 6, STAGE_SLOTS[4], ASM_YAW_DEG + 90.0, "b6mv", fold_180=True)
            if client.terminated:
                break
            cx_hole, cz_hole = _compute_live_chimney("PRE-PICK")
            b6_hole_xz = [cx_hole, cz_hole]
            ins_chains[6] = (
                ([cx_hole, +0.172, cz_hole], [cx_hole, +0.145, cz_hole], [cx_hole, +0.115, cz_hole], [cx_hole, 0.0, cz_hole]),
                [1, 1, 5],
            )

        b_cur = _get_bar(client.priv(), bid)
        R_cur = rot_rpy(*b_cur["rpy_deg"])
        b1_flipped = False
        if bid == 1:
            ax1_w = mat_vec(R_cur, [1.0, 0.0, 0.0])
            b1_flipped = (ax1_w[0] * X_l[0] + ax1_w[1] * X_l[1] < 0.0)
            pad_pk = vec_add(b_cur["xyz"], mat_vec(R_cur, [+0.082, 0.0, 0.0] if b1_flipped else [-0.082, 0.0, 0.0]))
            pad_pk[2] = table_z + 0.028
        elif bid == 6:
            # Use Bar 6's LIVE axis & yaw so fingers straddle its flat sides squarely with 0.0mm lateral error!
            dir145 = [math.cos(math.radians(ASM_YAW_DEG + 90.0)), math.sin(math.radians(ASM_YAW_DEG + 90.0)), 0.0]
            ax6_live = _bar_axis_w(b_cur)
            if ax6_live[0] * dir145[0] + ax6_live[1] * dir145[1] < 0.0:
                ax6_live = [-v for v in ax6_live]
            ax6_xy = _norm([ax6_live[0], ax6_live[1], 0.0])
            yw6_live = math.degrees(math.atan2(ax6_xy[1], ax6_xy[0]))
            R_pk = rot_rpy(0.0, 88.0, yw6_live)
            pad_pk = vec_add(b_cur["xyz"], [0.105 * v for v in ax6_xy])
            pad_pk[2] = table_z + 0.026
        else:
            pad_pk = vec_add(b_cur["xyz"], mat_vec(R_cur, stub_loc))
            pad_pk[2] = table_z + 0.026 if is_v_asm else (table_z + 0.028 if bid == 3 else table_z + 0.025)

        x_pk = _col(R_pk, 0)
        stub_dir = vec_sub(pad_pk, b_cur["xyz"])
        if (not is_v_asm) and (bid != 5) and (x_pk[0] * stub_dir[0] + x_pk[1] * stub_dir[1] < 0.0):
            xh = _norm([x_pk[0], x_pk[1], 0.0])
            pad_pre = [pad_pk[0] - 0.060 * xh[0], pad_pk[1] - 0.060 * xh[1], pad_pk[2]]
            pad_mid = [pad_pk[0] - 0.030 * xh[0], pad_pk[1] - 0.030 * xh[1], pad_pk[2]]
            mv_pad_R("right", vec_add(pad_pre, [0.0, 0.0, 0.085]), R_pk, grip_open, f"p2-b{bid}-hov", dur=0.45)
            mv_pad_R("right", pad_pre, R_pk, grip_open, f"p2-b{bid}-pre", dur=0.45)
            mv_pad_R("right", pad_mid, R_pk, grip_open, f"p2-b{bid}-mid", dur=0.45)
            mv_pad_R("right", pad_pk, R_pk, grip_open, f"p2-b{bid}-dn", dur=0.45)
        else:
            mv_pad_R("right", vec_add(pad_pk, [0.0, 0.0, hov_dz]), R_pk, grip_open, f"p2-b{bid}-hov", dur=0.45)
            mv_pad_R("right", pad_pk, R_pk, grip_open, f"p2-b{bid}-dn", dur=0.45)
        mv_pad_R("right", pad_pk, R_pk, grip_bar, f"p2-b{bid}-cl", dur=0.45)
        if client.terminated:
            break

        pb_c, Rb_c, pb_ee, Rb_ee = _measure_bar_grasp("right", bid)
        chain_loc, seg_counts = ins_chains[bid]
        C_live, R_live = _get_b2_frame()
        p_asm_t = vec_add(C_live, mat_vec(R_live, ASSEMBLED_OFFSETS[bid]))
        p_pre_t = vec_add(p_asm_t, mat_vec(R_live, chain_loc[0]))
        if bid == 6:
            all_syms = [mat_mul(R_live, S) for S in BAR6_SYMMETRIES]
            up_syms = [Rt for Rt in all_syms if mat_vec(Rt, pb_ee)[2] > 0.05] or all_syms
            R_tgt = min(up_syms, key=lambda Rt: _rot_angle_deg(Rb_c, Rt))
        elif b1_flipped:
            R_tgt = mat_mul(R_live, S1_SYM)
        else:
            R_tgt = R_live

        p_lift = [pb_c[0], pb_c[1], pb_c[2] + lift_dz]
        _move_held_bar("right", pb_c, Rb_c, p_lift, Rb_c, pb_ee, Rb_ee, f"p2-b{bid}-up")
        pb_a, Rb_a, pb_ee, Rb_ee = _measure_bar_grasp("right", bid)
        if bid == 5:
            dC = vec_sub(C_live, [ASM_CENTER_XY[0], ASM_CENTER_XY[1], table_z + 0.130])
            b5_wps = [
                (vec_add([0.365, -0.129, 0.863], dC), mat_mul(rot_rpy(0.0, 0.0, -30.0), R_tgt)),
                (vec_add([0.297, -0.132, 0.923], dC), mat_mul(rot_rpy(0.0, 0.0, -60.0), R_tgt)),
                (vec_add([0.237, -0.132, 0.973], dC), mat_mul(rot_rpy(0.0, 0.0, -60.0), R_tgt)),
                (vec_add([0.117, -0.132, 0.973], dC), mat_mul(rot_rpy(0.0, 0.0, -60.0), R_tgt)),
                (vec_add([0.065, -0.129, 0.973], dC), mat_mul(rot_rpy(0.0, 0.0, -30.0), R_tgt)),
                (p_pre_t, R_tgt),
            ]
            p_prev, R_prev = pb_a, Rb_a
            for wi, (pw_i, Rw_i) in enumerate(b5_wps):
                _move_held_bar("right", p_prev, R_prev, pw_i, Rw_i, pb_ee, Rb_ee, f"p2-b5-w{wi}")
                p_prev, R_prev = pw_i, Rw_i
        elif bid == 6:
            # Rotate vertical IN PLACE at pickup slot (fixed proven height table_z+0.304 = 1.069m),
            # translate HIGH (+3mm extra +X clearance past Bar 4 top), pause 0.6s, then re-measure LIVE chimney!
            p_rot6 = [pb_a[0], pb_a[1], table_z + 0.1193 + 0.185]
            p_hi1 = vec_add(p_asm_t, mat_vec(R_live, [+0.025, +0.188, +0.120]))
            p_hi2 = vec_add(p_asm_t, mat_vec(R_live, [b6_hole_xz[0] + 0.003, +0.188, b6_hole_xz[1]]))
            _move_held_bar("right", pb_a, Rb_a, p_rot6, R_tgt, pb_ee, Rb_ee, "p2-b6-rot")
            _move_held_bar("right", p_rot6, R_tgt, p_hi1, R_tgt, pb_ee, Rb_ee, "p2-b6-hi1")
            _move_held_bar("right", p_hi1, R_tgt, p_hi2, R_tgt, pb_ee, Rb_ee, "p2-b6-hi2")
            _move_held_bar("right", p_hi2, R_tgt, p_pre_t, R_tgt, pb_ee, Rb_ee, "p2-b6-pre", dur=0.60)
            st_h6 = client.priv()
            pr_h6 = st_h6["proprioception"]["right_tip_xyz"]
            rr_h6 = st_h6["proprioception"]["right_tip_rpy_deg"]
            mv("right", pr_h6[0], pr_h6[1], pr_h6[2], rr_h6[0], rr_h6[1], rr_h6[2], grip_bar, "p2-b6-calm", is_tip=False, duration_s=0.60)
            cx_live, cz_live = _compute_live_chimney("AFTER-CALM")
            b6_hole_xz = [cx_live, cz_live]
            chain_loc = ([cx_live, +0.172, cz_live], [cx_live, +0.145, cz_live], [cx_live, +0.115, cz_live], [cx_live, 0.0, cz_live])
            ins_chains[6] = (chain_loc, seg_counts)
        elif bid == 3:
            # cuRobo-verified 0 unr (max_dq<=0.54rad): lift +145mm (+17mm above Bar 2), transit via p_mid3 (+54mm above Bar 2)!
            p_mid3 = [0.18, -0.16, max(pb_a[2] + 0.035, table_z + 0.205)]
            _move_held_bar("right", pb_a, Rb_a, p_mid3, R_tgt, pb_ee, Rb_ee, "p2-b3-mid")
            _move_held_bar("right", p_mid3, R_tgt, p_pre_t, R_tgt, pb_ee, Rb_ee, "p2-b3-pre")
        else:
            _move_held_bar("right", pb_a, Rb_a, p_pre_t, R_tgt, pb_ee, Rb_ee, f"p2-b{bid}-pre")

        # CLOSED-LOOP PRE-INSERTION ALIGNMENT in 100% FREE AIR!
        C_live, R_live = _get_b2_frame()
        p_asm_t = vec_add(C_live, mat_vec(R_live, ASSEMBLED_OFFSETS[bid]))
        p_pre_t = vec_add(p_asm_t, mat_vec(R_live, chain_loc[0]))
        if bid == 6:
            all_syms = [mat_mul(R_live, S) for S in BAR6_SYMMETRIES]
            up_syms = [Rt for Rt in all_syms if mat_vec(Rt, pb_ee)[2] > 0.05] or all_syms
            R_tgt = min(up_syms, key=lambda Rt: _rot_angle_deg(Rb_a, Rt))
        elif b1_flipped:
            R_tgt = mat_mul(R_live, S1_SYM)
        else:
            R_tgt = R_live

        aln_iters = 3 if bid == 6 else 2
        aln_mm_tol = 0.25 if bid == 6 else 0.80
        aln_deg_tol = 0.15 if bid == 6 else 0.50
        for aln_i in range(aln_iters):
            if client.terminated:
                break
            pb_now, Rb_now, pb_ee_air, Rb_ee_air = _measure_bar_grasp("right", bid)
            err_mm = math.dist(pb_now, p_pre_t) * 1000.0
            ang_d = _rot_angle_deg(Rb_now, R_tgt)
            print(f"  [PRE-ALN B{bid}.{aln_i}] err={err_mm:.2f}mm rot={ang_d:.2f}deg", flush=True)
            if err_mm < aln_mm_tol and ang_d < aln_deg_tol:
                break
            if ang_d > 15.0:
                pb_ee_air, Rb_ee_air = pb_ee, Rb_ee
            tip_aln = vec_add(p_pre_t, mat_vec(R_tgt, pb_ee_air))
            rl, pt, yw = rotmat_to_rpy_deg(mat_mul(R_tgt, Rb_ee_air))
            res_a = mv("right", tip_aln[0], tip_aln[1], max(table_z + 0.031, tip_aln[2]), rl, pt, yw, grip_bar, f"p2-b{bid}-aln{aln_i}", is_tip=False, duration_s=0.45)
            if res_a.get("unreachable"):
                break

        _, Rb_chk_air, pb_ee_air, Rb_ee_air = _measure_bar_grasp("right", bid)
        if _rot_angle_deg(Rb_chk_air, R_tgt) > 15.0:
            pb_ee_air, Rb_ee_air = pb_ee, Rb_ee

        step_idx = 0
        b6_dxz = [0.0, 0.0]
        pi = p_pre_t
        R_tgt_k = R_tgt
        for seg_i, n_sub in enumerate(seg_counts):
            loc_a, loc_b = chain_loc[seg_i], chain_loc[seg_i + 1]
            for k in range(1, n_sub + 1):
                if client.terminated:
                    break
                step_idx += 1
                u = k / float(n_sub)
                loc_i = [loc_a[j] + u * (loc_b[j] - loc_a[j]) for j in range(3)]
                if bid == 6:
                    loc_i = [loc_i[0] + b6_dxz[0], loc_i[1], loc_i[2] + b6_dxz[1]]
                Ck, Rk = _get_b2_frame()
                p_asm_k = vec_add(Ck, mat_vec(Rk, ASSEMBLED_OFFSETS[bid]))
                if bid == 6:
                    all_syms = [mat_mul(Rk, S) for S in BAR6_SYMMETRIES]
                    R_tgt_k = min(all_syms, key=lambda Rt: _rot_angle_deg(R_tgt, Rt))
                elif b1_flipped:
                    R_tgt_k = mat_mul(Rk, S1_SYM)
                else:
                    R_tgt_k = Rk
                pi = vec_add(p_asm_k, mat_vec(Rk, loc_i))
                tip_i = vec_add(pi, mat_vec(R_tgt_k, pb_ee_air))
                rl, pt, yw = rotmat_to_rpy_deg(mat_mul(R_tgt_k, Rb_ee_air))
                mv("right", tip_i[0], tip_i[1], max(table_z + 0.031, tip_i[2]), rl, pt, yw, grip_bar, f"p2-b{bid}-ins.{step_idx}", is_tip=False, duration_s=0.45)
                if client.terminated:
                    break
                b_k_af = _get_bar(client.priv(), bid)
                ek = math.dist(b_k_af["xyz"], pi) * 1000.0
                ak = _rot_angle_deg(rot_rpy(*b_k_af["rpy_deg"]), R_tgt_k)
                print(f"    [ins.{step_idx}] bar_err={ek:.1f}mm rot={ak:.1f}deg", flush=True)

                # Jaw-slip-aware sharp-rim recovery fallback for Bar 6 if z ever stalled > 6mm!
                if bid == 6 and step_idx <= 4 and (b_k_af["xyz"][2] - pi[2]) > 0.006:
                    print(f"    [B6 RIM-RECOVERY] z_stall={(b_k_af['xyz'][2] - pi[2]) * 1000:.1f}mm at ins.{step_idx}", flush=True)
                    y_clear = loc_i[1] + 0.025
                    p_clr0 = vec_add(p_asm_k, mat_vec(Rk, [loc_i[0], y_clear, loc_i[2]]))
                    t_clr0 = vec_add(p_clr0, mat_vec(R_tgt_k, pb_ee_air))
                    r0, p0, y0 = rotmat_to_rpy_deg(mat_mul(R_tgt_k, Rb_ee_air))
                    mv("right", t_clr0[0], t_clr0[1], max(table_z + 0.031, t_clr0[2]), r0, p0, y0, grip_bar, "p2-b6-clr", is_tip=False, duration_s=0.35)
                    _, Rb_cl, pb_new, Rb_new = _measure_bar_grasp("right", 6)
                    pb_ee_air = pb_new
                    if _rot_angle_deg(Rb_cl, R_tgt_k) < 2.0:
                        Rb_ee_air = Rb_new
                    for ni, (dx_n, dz_n) in enumerate([
                        (+0.0012, 0.0), (-0.0012, 0.0), (0.0, +0.0012), (0.0, -0.0012),
                        (+0.0012, +0.0012), (+0.0012, -0.0012), (-0.0012, +0.0012), (-0.0012, -0.0012),
                    ]):
                        if client.terminated:
                            break
                        Ck_n, Rk_n = _get_b2_frame()
                        p_asm_n = vec_add(Ck_n, mat_vec(Rk_n, ASSEMBLED_OFFSETS[6]))
                        R_tgt_n = min([mat_mul(Rk_n, S) for S in BAR6_SYMMETRIES], key=lambda Rt: _rot_angle_deg(R_tgt, Rt))
                        p_up_n = vec_add(p_asm_n, mat_vec(Rk_n, [loc_i[0] + dx_n, y_clear, loc_i[2] + dz_n]))
                        t_up = vec_add(p_up_n, mat_vec(R_tgt_n, pb_ee_air))
                        r_n, p_n, y_n = rotmat_to_rpy_deg(mat_mul(R_tgt_n, Rb_ee_air))
                        mv("right", t_up[0], t_up[1], max(table_z + 0.031, t_up[2]), r_n, p_n, y_n, grip_bar, f"p2-b6-nu{ni}", is_tip=False, duration_s=0.35)
                        p_dn_n = vec_add(p_asm_n, mat_vec(Rk_n, [loc_i[0] + dx_n, loc_i[1], loc_i[2] + dz_n]))
                        t_dn = vec_add(p_dn_n, mat_vec(R_tgt_n, pb_ee_air))
                        mv("right", t_dn[0], t_dn[1], max(table_z + 0.031, t_dn[2]), r_n, p_n, y_n, grip_bar, f"p2-b6-nd{ni}", is_tip=False, duration_s=0.40)
                        b_try = _get_bar(client.priv(), 6)
                        if (b_try["xyz"][2] - p_dn_n[2]) * 1000.0 < 5.0:
                            b6_dxz[0] += dx_n
                            b6_dxz[1] += dz_n
                            pi = p_dn_n
                            R_tgt_k = R_tgt_n
                            break

        if client.terminated:
            break
        b_k_af = _get_bar(client.priv(), bid)
        rem_mm = math.dist(b_k_af["xyz"], pi) * 1000.0
        if 1.5 < rem_mm < 15.0:
            tip_s = vec_add(pi, mat_vec(R_tgt_k, pb_ee_air))
            rl, pt, yw = rotmat_to_rpy_deg(mat_mul(R_tgt_k, Rb_ee_air))
            mv("right", tip_s[0], tip_s[1], max(table_z + 0.031, tip_s[2]), rl, pt, yw, grip_bar, f"p2-b{bid}-seat", is_tip=False, duration_s=0.45)

        if client.terminated:
            break
        # Open Right gripper cleanly & retract!
        st_r = client.priv()
        if "proprioception" not in st_r:
            break
        pr_end = st_r["proprioception"]["right_tip_xyz"]
        rr_end = st_r["proprioception"]["right_tip_rpy_deg"]
        mv("right", pr_end[0], pr_end[1], pr_end[2], rr_end[0], rr_end[1], rr_end[2], grip_open, f"p2-b{bid}-open", is_tip=False, duration_s=0.45)
        if bid == 6:
            x_ee6 = _col(rot_rpy(*rr_end), 0)
            ret_w = [-0.060 * x_ee6[0], -0.060 * x_ee6[1], +0.055]
        else:
            ret_w = mat_vec(R_live, ret_loc)
        mv("right", pr_end[0] + ret_w[0], pr_end[1] + ret_w[1], max(table_z + 0.05, pr_end[2] + ret_w[2]), rr_end[0], rr_end[1], rr_end[2], grip_open, f"p2-b{bid}-ret", is_tip=False, duration_s=0.45)
        ret_end = ret_w
        if bid == 1 and not client.terminated:
            ret_end = mat_vec(R_live, [0.0, +0.050, +0.055])
            mv("right", pr_end[0] + ret_end[0], pr_end[1] + ret_end[1], max(table_z + 0.05, pr_end[2] + ret_end[2]), rr_end[0], rr_end[1], rr_end[2], grip_open, f"p2-b{bid}-ret2", is_tip=False, duration_s=0.45)
        if not client.terminated:
            st_chk = client.priv()
            if "targets" in st_chk:
                b_set = _get_bar(st_chk, bid)
                C_chk, R_chk = _get_b2_frame()
                p_asm_chk = vec_add(C_chk, mat_vec(R_chk, ASSEMBLED_OFFSETS[bid]))
                d_mm = math.dist(b_set["xyz"], p_asm_chk) * 1000.0
                a_deg = _rot_angle_deg(rot_rpy(*b_set["rpy_deg"]), R_tgt_k)
                print(f"  [P2 Bar_{bid} SEATED] pos_err={d_mm:.1f}mm rot_err={a_deg:.1f}deg xyz={[round(v, 3) for v in b_set['xyz']]}", flush=True)
        if rr_end[1] < 10.0 and not client.terminated:
            mv("right", pr_end[0] + ret_end[0] + 0.05, pr_end[1] + ret_end[1] - 0.03, min(table_z + 0.30, pr_end[2] + ret_end[2] + 0.04), 0.0, 35.0, 120.0, grip_open, f"p2-b{bid}-unp", is_tip=False, duration_s=0.50)
        if not client.terminated:
            park("right", f"p2-b{bid}")

    # Final release of Left Arm anchor (all 6 bars are now geometrically interlocked!)
    if not client.terminated:
        st_l = client.priv()
        if "proprioception" in st_l:
            pl_end = st_l["proprioception"]["left_tip_xyz"]
            rl_end = st_l["proprioception"]["left_tip_rpy_deg"]
            mv("left", pl_end[0], pl_end[1], pl_end[2], rl_end[0], rl_end[1], rl_end[2], grip_open, "p2-b2-open", is_tip=False, duration_s=0.50)
            ret2 = mat_vec(R_asm, [0.0, 0.0, -0.055])
            mv("left", pl_end[0] + ret2[0], pl_end[1] + ret2[1], max(table_z + 0.06, pl_end[2] + ret2[2]), rl_end[0], rl_end[1], rl_end[2], grip_open, "p2-b2-ret", is_tip=False, duration_s=0.50)
            if not client.terminated:
                park("left", "p2-end")
    if not client.terminated:
        mv("left", -0.34, -0.26, table_z + 0.24, 0.0, 52.0, 90.0, grip_open, "p2-settle", duration_s=0.85)
    if not client.terminated:
        client.observe()

    fin = client.finalize(agent_meta={"mode": "oracle_demo", "oracle": "luban_lock", "seed": seed})
    return fin["summary"]
