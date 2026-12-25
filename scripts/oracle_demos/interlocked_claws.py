"""Reproducible Dual-Arm Oracle Demo for interlocked_claws (M-Shaped Wire Claws).

Uses ONLY real-physics atomic `move_arm` / `observe` calls through `env_server.py`:
  1. Both ARX X5 arms grip the dedicated 30x28x24 mm knurled grasp blocks across their flat 24 mm faces
     (perpendicular to the AlignBand), avoiding tabletop collision.
  2. Measures the live rigid grasp transforms (`T_claw_to_ee`) and lifts the interlocked pair cleanly
     to canonical mid-air height.
  3. Executes the cuRobo-v2 branch-continuous 16-waypoint FCL-verified unlinking path
     (`scripts/assets_src/mclaw/mclaw_unlink_clean.json`):
       - Segment 1 (`wp01..wp09`): smooth dual-arm weave (`max_dq <= 0.63 rad`).
       - Single closed-loop mid-air Right-Arm regrip at `wp09` while Left Arm holds `Claw_0` steady.
       - Segment 2 (`wp10..wp15`): smooth dual-arm weave through full topological separation.
  4. Places `Claw_0` cleanly inside `LeftDropZone` and `Claw_1` inside `RightDropZone`, opens both
     grippers, retracts, and lets `env_server` auto-terminate with `world_condition_met -> SUCCESS`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .common import (
    OracleClient,
    mat_mul,
    mat_T,
    mat_vec,
    nat_yaw,
    rot_rpy,
    rotmat_to_rpy_deg,
    vec_add,
    vec_sub,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
UNLINK_SPEC_PATH = REPO_ROOT / "scripts" / "assets_src" / "mclaw" / "mclaw_unlink_clean.json"
TABLETOP_SPEC_PATH = REPO_ROOT / "scripts" / "assets_src" / "mclaw" / "mclaw_tabletop_spec.json"

# cuRobo v2 branch-continuous dual-arm unlinking schedule (max_dq <= 0.63 rad on every sub-step)
LEFT_GRASP_SPEC = (2, +1.0, 320.0)     # (col_idx=2 -> 24mm flat face, sgn, approach angle deg; outward=+0.53)
RIGHT_GRASP_1_SPEC = (2, -1.0, 60.0)   # Segment 1 (wp00 -> wp09b; outward=+0.28)
RIGHT_GRASP_2_SPEC = (2, -1.0, 20.0)   # Segment 2 (wp09b -> wp15; outward=+0.76, >=94.4mm dual-gripper clearance!)

SEG1_PLAN: list[tuple[int, list[float], list[float]]] = [
    (1, [0.0, -0.12, 0.975], [0.609259, -0.083387, 0.107295, -0.781241]),
    (2, [0.0, -0.12, 1.015], [-0.348967, -0.370461, -0.388055, 0.768371]),
    (3, [0.0, -0.12, 0.975], [-0.181588, -0.443047, -0.302551, 0.824134]),
    (4, [0.0, -0.12, 1.015], [0.110223, -0.256286, -0.664275, 0.693474]),
    (5, [0.0, -0.12, 0.975], [0.552711, -0.129243, -0.679445, 0.464932]),
    (6, [0.0, -0.12, 0.975], [0.637298, -0.267683, -0.637726, 0.339857]),
    (7, [0.0, -0.12, 1.015], [-0.493900, 0.313860, 0.806533, 0.084018]),
    (8, [0.0, -0.12, 1.015], [-0.493900, 0.313860, 0.806533, 0.084018]),
    (9, [0.0, -0.12, 1.015], [0.500575, -0.139314, -0.854164, 0.020505]),
]

WP09B_CTR = [0.0, -0.12, 1.015]
WP09B_R0_QUAT = [-0.051581, 0.203419, 0.905994, -0.367608]

SEG2_PLAN: list[tuple[int, list[float], list[float]]] = [
    (10, [0.0, -0.12, 0.975], [0.027260, -0.212454, 0.790311, -0.574046]),
    (11, [0.0, -0.12, 1.015], [0.530547, -0.035396, 0.647666, -0.545707]),
    (12, [0.0, -0.12, 1.015], [0.530547, -0.035396, 0.647666, -0.545707]),
    (13, [0.0, -0.12, 1.015], [0.772920, 0.310819, 0.392921, -0.389358]),
    (14, [0.0, -0.12, 1.015], [0.772920, 0.310819, 0.392921, -0.389358]),
    (15, [0.0, -0.12, 1.015], [0.772920, 0.310819, 0.392921, -0.389358]),
]


def _cross(a: list[float], b: list[float]) -> list[float]:
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _norm(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n > 1e-12 else [0.0, 0.0, 0.0]


def _col(R: list[list[float]], j: int) -> list[float]:
    return [R[0][j], R[1][j], R[2][j]]


def _cols_to_R(c0: list[float], c1: list[float], c2: list[float]) -> list[list[float]]:
    return [
        [c0[0], c1[0], c2[0]],
        [c0[1], c1[1], c2[1]],
        [c0[2], c1[2], c2[2]],
    ]


def _quat_to_rotmat(q: list[float]) -> list[list[float]]:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n > 1e-12:
        w, x, y, z = w / n, x / n, y / n, z / n
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]


def _rotmat_to_quat(R: list[list[float]]) -> list[float]:
    tr = R[0][0] + R[1][1] + R[2][2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2][1] - R[1][2]) / s
        y = (R[0][2] - R[2][0]) / s
        z = (R[1][0] - R[0][1]) / s
    elif R[0][0] > R[1][1] and R[0][0] > R[2][2]:
        s = math.sqrt(1.0 + R[0][0] - R[1][1] - R[2][2]) * 2.0
        w = (R[2][1] - R[1][2]) / s
        x = 0.25 * s
        y = (R[0][1] + R[1][0]) / s
        z = (R[0][2] + R[2][0]) / s
    elif R[1][1] > R[2][2]:
        s = math.sqrt(1.0 + R[1][1] - R[0][0] - R[2][2]) * 2.0
        w = (R[0][2] - R[2][0]) / s
        x = (R[0][1] + R[1][0]) / s
        y = 0.25 * s
        z = (R[1][2] + R[2][1]) / s
    else:
        s = math.sqrt(1.0 + R[2][2] - R[0][0] - R[1][1]) * 2.0
        w = (R[1][0] - R[0][1]) / s
        x = (R[0][2] + R[2][0]) / s
        y = (R[1][2] + R[2][1]) / s
        z = 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    return [w / n, x / n, y / n, z / n]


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
    s0 = math.sin((1.0 - t) * th0) / math.sin(th0)
    s1 = math.sin(t * th0) / math.sin(th0)
    out = [s0 * a + s1 * b for a, b in zip(q0, q1)]
    n = math.sqrt(sum(v * v for v in out))
    return [v / n for v in out]


def _rot_angle_deg(R1: list[list[float]], R2: list[list[float]]) -> float:
    Rd = mat_mul(mat_T(R1), R2)
    tr = max(-1.0, min(3.0, Rd[0][0] + Rd[1][1] + Rd[2][2]))
    return math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0)))))


def _get_claw(st: dict[str, Any], name: str) -> dict[str, Any]:
    return next(t for t in st["targets"] if t["name"] == name)


def _grasp_frame_from_block(
    g_pos: list[float],
    R_g: list[list[float]],
    col_idx: int,
    sgn: float,
    deg: float,
    pre_dist: float = 0.070,
) -> tuple[list[float], list[float], list[list[float]]]:
    """Compute exact (pre_tip_xyz, grip_tip_xyz, R_ee) pinching flat block faces perpendicular to AlignBand."""
    y_ee = [sgn * v for v in _col(R_g, col_idx)]
    u1 = _col(R_g, 0)
    u2 = _norm(_cross(y_ee, u1))
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    x_ee = _norm([c * u1[i] + s * u2[i] for i in range(3)])
    z_ee = _norm(_cross(x_ee, y_ee))
    R_ee = _cols_to_R(x_ee, y_ee, z_ee)
    # ARX X5 rubber finger pads sit 26 mm ahead of link6 tip_pose along +x_ee
    tip_pos = [g_pos[i] - 0.026 * x_ee[i] for i in range(3)]
    pre_pos = [tip_pos[i] - pre_dist * x_ee[i] for i in range(3)]
    return pre_pos, tip_pos, R_ee


def run_interlocked_claws(client: OracleClient, seed: int = 0) -> dict[str, Any]:
    """Dual-arm cooperative unlinking & left/right drop-zone placement for interlocked_claws."""
    unlink_data = json.loads(UNLINK_SPEC_PATH.read_text(encoding="utf-8"))
    tspec = json.loads(TABLETOP_SPEC_PATH.read_text(encoding="utf-8"))
    waypoints = unlink_data["waypoints"]
    grip_closed = 0.005  # firm squeeze across 24 mm flat knurled faces (half-width = 12 mm)
    grip_open = 0.044

    client.reset()
    client.observe()
    st0 = client.priv()
    table_z = float(st0["table_z"])
    c0_init = _get_claw(st0, "Claw_0")
    c1_init = _get_claw(st0, "Claw_1")
    lz = st0["delivery_zones"]["left"]["center_xyz"]
    rz = st0["delivery_zones"]["right"]["center_xyz"]
    print(f"\n=== [interlocked_claws seed={seed}] LeftArm->Claw_0, RightArm->Claw_1 ===", flush=True)

    # Step 1: Approach & clamp BOTH 24 mm flat knurled faces cleanly (perpendicular to AlignBand!)
    pre_l0, tip_l0, Rl0 = _grasp_frame_from_block(
        c0_init["grasp_block_center_xyz"],
        rot_rpy(*c0_init["grasp_block_rpy_deg"]),
        *LEFT_GRASP_SPEC,
        pre_dist=0.075,
    )
    pre_r0, tip_r0, Rr0 = _grasp_frame_from_block(
        c1_init["grasp_block_center_xyz"],
        rot_rpy(*c1_init["grasp_block_rpy_deg"]),
        *RIGHT_GRASP_1_SPEC,
        pre_dist=0.075,
    )
    rpy_l0 = rotmat_to_rpy_deg(Rl0)
    rpy_r0 = rotmat_to_rpy_deg(Rr0)

    client.mv_dual(
        left=(pre_l0[0], pre_l0[1], pre_l0[2], rpy_l0[0], rpy_l0[1], rpy_l0[2], grip_open),
        right=(pre_r0[0], pre_r0[1], pre_r0[2], rpy_r0[0], rpy_r0[1], rpy_r0[2], grip_open),
        label="grasp-pre",
        is_tip=False,
        duration_s=0.90,
    )
    client.mv_dual(
        left=(tip_l0[0], tip_l0[1], tip_l0[2], rpy_l0[0], rpy_l0[1], rpy_l0[2], grip_open),
        right=(tip_r0[0], tip_r0[1], tip_r0[2], rpy_r0[0], rpy_r0[1], rpy_r0[2], grip_open),
        label="grasp-in",
        is_tip=False,
        duration_s=0.75,
    )
    client.mv_dual(
        left=(tip_l0[0], tip_l0[1], tip_l0[2], rpy_l0[0], rpy_l0[1], rpy_l0[2], grip_closed),
        right=(tip_r0[0], tip_r0[1], tip_r0[2], rpy_r0[0], rpy_r0[1], rpy_r0[2], grip_closed),
        label="grasp-clamp",
        is_tip=False,
        duration_s=0.60,
    )

    def _measure_live_pair():
        st = client.priv()
        prop = st["proprioception"]
        c0 = _get_claw(st, "Claw_0")
        c1 = _get_claw(st, "Claw_1")
        p0, R0 = c0["center_xyz"], rot_rpy(*c0["rpy_deg"])
        p1, R1 = c1["center_xyz"], rot_rpy(*c1["rpy_deg"])
        pl, Rl = prop["left_tip_xyz"], rot_rpy(*prop["left_tip_rpy_deg"])
        pr, Rr = prop["right_tip_xyz"], rot_rpy(*prop["right_tip_rpy_deg"])
        pc0_ee = mat_vec(mat_T(R0), vec_sub(pl, p0))
        Rc0_ee = mat_mul(mat_T(R0), Rl)
        pc1_ee = mat_vec(mat_T(R1), vec_sub(pr, p1))
        Rc1_ee = mat_mul(mat_T(R1), Rr)
        return p0, R0, p1, R1, pc0_ee, Rc0_ee, pc1_ee, Rc1_ee

    p0_cur, R0_cur, p1_cur, R1_cur, p_c0_ee, R_c0_ee, p_c1_ee, R_c1_ee = _measure_live_pair()

    def _move_pair(
        p0_tgt: list[float],
        R0_tgt: list[list[float]],
        p1_tgt: list[float],
        R1_tgt: list[list[float]],
        tag: str,
        max_step_m: float = 0.025,
        max_step_deg: float = 15.0,
        dur_per_sub: float = 0.36,
    ):
        nonlocal p0_cur, R0_cur, p1_cur, R1_cur
        d0 = math.dist(p0_cur, p0_tgt)
        d1 = math.dist(p1_cur, p1_tgt)
        a0 = _rot_angle_deg(R0_cur, R0_tgt)
        a1 = _rot_angle_deg(R1_cur, R1_tgt)
        n_sub = max(1, int(math.ceil(max(d0 / max_step_m, d1 / max_step_m, a0 / max_step_deg, a1 / max_step_deg))))
        q0_s, q0_e = _rotmat_to_quat(R0_cur), _rotmat_to_quat(R0_tgt)
        q1_s, q1_e = _rotmat_to_quat(R1_cur), _rotmat_to_quat(R1_tgt)
        for k in range(1, n_sub + 1):
            if client.terminated:
                return
            u = k / float(n_sub)
            p0_i = [p0_cur[d] + u * (p0_tgt[d] - p0_cur[d]) for d in range(3)]
            p1_i = [p1_cur[d] + u * (p1_tgt[d] - p1_cur[d]) for d in range(3)]
            R0_i = _quat_to_rotmat(_quat_slerp(q0_s, q0_e, u))
            R1_i = _quat_to_rotmat(_quat_slerp(q1_s, q1_e, u))
            pl_i = vec_add(p0_i, mat_vec(R0_i, p_c0_ee))
            Rl_i = mat_mul(R0_i, R_c0_ee)
            pr_i = vec_add(p1_i, mat_vec(R1_i, p_c1_ee))
            Rr_i = mat_mul(R1_i, R_c1_ee)
            rl, pt, yw = rotmat_to_rpy_deg(Rl_i)
            rr, ptr, ywr = rotmat_to_rpy_deg(Rr_i)
            client.mv_dual(
                left=(pl_i[0], pl_i[1], pl_i[2], rl, pt, yw, grip_closed),
                right=(pr_i[0], pr_i[1], pr_i[2], rr, ptr, ywr, grip_closed),
                label=f"{tag}.{k}/{n_sub}",
                is_tip=False,
                duration_s=dur_per_sub,
            )
        p0_cur, R0_cur, p1_cur, R1_cur = p0_tgt, R0_tgt, p1_tgt, R1_tgt

    def _wp_targets(wi: int, ctr: list[float], R0_quat: list[float]):
        wp = waypoints[wi]
        R0 = _quat_to_rotmat(R0_quat)
        dp_w = mat_vec(R0, [float(v) for v in wp["pos_rel"]])
        p0 = [ctr[d] - 0.5 * dp_w[d] for d in range(3)]
        p1 = [ctr[d] + 0.5 * dp_w[d] for d in range(3)]
        R1 = mat_mul(R0, _quat_to_rotmat(wp["quat_rel_wxyz"]))
        return p0, R0, p1, R1

    # Step 2: Lift cleanly to canonical wp00 mid-air pose
    p0_0, R0_0, p1_0, R1_0 = _wp_targets(0, [0.0, -0.12, table_z + 0.25], tspec["claw_0"]["quat_wxyz"])
    _move_pair(p0_0, R0_0, p1_0, R1_0, "lift00", max_step_m=0.030, max_step_deg=15.0, dur_per_sub=0.40)

    # Step 3: Segment 1 (wp01 -> wp09)
    for wi, ctr, r0q in SEG1_PLAN:
        if client.terminated:
            break
        p0_t, R0_t, p1_t, R1_t = _wp_targets(wi, ctr, r0q)
        _move_pair(p0_t, R0_t, p1_t, R1_t, f"wp{wi:02d}")

    # Step 4: Wire-Free Outward Single Right-Arm Regrip at wp09b (dot_out=+0.76, >=94.4mm dual-gripper clearance!)
    if not client.terminated:
        print("\n=== [REGRIP at wp09b] Tilting wp09 -> wp09b & lowering to ctr_z=0.910 for wire-free outward Right-Arm regrip ===", flush=True)
        # 4a. Smoothly tilt wp09 -> wp09b (orienting Claw_1 grasp block outward right/up!) then lower to ctr_z=0.910
        p0_9b, R0_9b, p1_9b, R1_9b = _wp_targets(9, WP09B_CTR, WP09B_R0_QUAT)
        _move_pair(p0_9b, R0_9b, p1_9b, R1_9b, "rg-tilt9b", max_step_m=0.025, max_step_deg=15.0, dur_per_sub=0.40)
        p0_low, R0_low, p1_low, R1_low = _wp_targets(9, [0.0, -0.12, table_z + 0.145], WP09B_R0_QUAT)
        _move_pair(p0_low, R0_low, p1_low, R1_low, "rg-lower", max_step_m=0.030, max_step_deg=15.0, dur_per_sub=0.40)

        # 4b. Left Arm holds Claw_0 steady; Right Arm opens COMPLETELY FIRST, then backs straight out 7 cm into open right air!
        st_reg = client.priv()
        prop_r = st_reg["proprioception"]
        pr_now = list(prop_r["right_tip_xyz"])
        pr_open_z = max(table_z + 0.038, pr_now[2])
        Rr_now = rot_rpy(*prop_r["right_tip_rpy_deg"])
        x_ee_r = _col(Rr_now, 0)
        rpy_r_now = prop_r["right_tip_rpy_deg"]
        res_open = client.mv_arm("right", pr_now[0], pr_now[1], pr_open_z, rpy_r_now[0], rpy_r_now[1], rpy_r_now[2], grip_open, "rg-open", is_tip=False, duration_s=0.55)
        if res_open.get("unreachable"):
            client.mv_arm("right", pr_now[0], pr_now[1], pr_open_z + 0.012, rpy_r_now[0], rpy_r_now[1], rpy_r_now[2], grip_open, "rg-open-fb", is_tip=False, duration_s=0.55)
        pr_back = [pr_now[0] - 0.075 * x_ee_r[0], pr_now[1] - 0.075 * x_ee_r[1], max(table_z + 0.042, pr_open_z - 0.075 * x_ee_r[2])]
        client.mv_arm("right", pr_back[0], pr_back[1], pr_back[2], rpy_r_now[0], rpy_r_now[1], rpy_r_now[2], grip_open, "rg-back", is_tip=False, duration_s=0.65)

        # 4c. Read LIVE Claw_1 grasp block & re-clamp strictly from OUTSIDE (deg=20 -> dot_out=+0.76, zero wire collision!)
        st_live = client.priv()
        c1_live = _get_claw(st_live, "Claw_1")
        g1_live = c1_live["grasp_block_center_xyz"]
        Rg1_live = rot_rpy(*c1_live["grasp_block_rpy_deg"])
        out_live = _norm(vec_sub(g1_live, c1_live["center_xyz"]))
        print(f"  [rg-live] Claw_1 center={[round(v,4) for v in c1_live['center_xyz']]} grip={[round(v,4) for v in g1_live]}", flush=True)

        chosen_r2 = None
        for deg_try in (20.0, 10.0, 30.0, 0.0, 40.0, 350.0, 50.0, 340.0):
            pre_try, tip_try, Rr_try = _grasp_frame_from_block(g1_live, Rg1_live, 2, -1.0, deg_try, pre_dist=0.075)
            x_e = _col(Rr_try, 0)
            dot_out = sum(-x_e[i] * out_live[i] for i in range(3))
            if dot_out < 0.25 or x_e[2] > 0.20 or x_e[1] < -0.35 or tip_try[2] < table_z + 0.036:
                continue
            rpy_try = rotmat_to_rpy_deg(Rr_try)
            res_pre = client.mv_arm("right", pre_try[0], pre_try[1], pre_try[2], rpy_try[0], rpy_try[1], rpy_try[2], grip_open, f"rg-pre2({int(deg_try)})", is_tip=False, duration_s=0.80)
            if not res_pre.get("unreachable"):
                chosen_r2 = (tip_try, rpy_try)
                break

        if chosen_r2 is not None:
            tip_r2, rpy_r2 = chosen_r2
            client.mv_arm("right", tip_r2[0], tip_r2[1], tip_r2[2], rpy_r2[0], rpy_r2[1], rpy_r2[2], grip_open, "rg-in2", is_tip=False, duration_s=0.70)
            client.mv_arm("right", tip_r2[0], tip_r2[1], tip_r2[2], rpy_r2[0], rpy_r2[1], rpy_r2[2], grip_closed, "rg-cl2", is_tip=False, duration_s=0.60)

        # 4d. Keep Left Arm's steady grasp transform; re-measure Right Arm's new grasp transform & lift back to wp09b!
        p0_cur, R0_cur, p1_cur, R1_cur, _, _, p_c1_ee, R_c1_ee = _measure_live_pair()
        _move_pair(p0_9b, R0_9b, p1_9b, R1_9b, "rg-lift9b", max_step_m=0.025, max_step_deg=15.0, dur_per_sub=0.40)

    # Step 5: Segment 2 (wp10 -> wp15) -> Full Topological Unlinking!
    for wi, ctr, r0q in SEG2_PLAN:
        if client.terminated:
            break
        p0_t, R0_t, p1_t, R1_t = _wp_targets(wi, ctr, r0q)
        _move_pair(p0_t, R0_t, p1_t, R1_t, f"wp{wi:02d}")

    # Step 6: Carry each unlinked claw directly over LeftDropZone / RightDropZone, lower & release!
    if not client.terminated:
        print("\n=== [DELIVER] Placing unlinked claws into LeftDropZone & RightDropZone ===", flush=True)
        # 6a. Smoothly pull apart horizontally while unwinding wrists into natural top-down pitch=72 deg!
        client.mv_dual(
            left=(-0.22, -0.12, table_z + 0.25, 0.0, 68.0, nat_yaw("left", -0.22, -0.12), grip_closed),
            right=(+0.22, -0.12, table_z + 0.25, 0.0, 68.0, nat_yaw("right", +0.22, -0.12), grip_closed),
            label="zone-sep1",
            is_tip=False,
            duration_s=0.90,
        )
        # 6b. Re-measure claw center offset once wrists are top-down, then move dead-center over zones!
        st_z = client.priv()
        prop_z = st_z["proprioception"]
        c0_z = _get_claw(st_z, "Claw_0")
        c1_z = _get_claw(st_z, "Claw_1")
        l_dx = max(-0.46, min(-0.22, lz[0] + (prop_z["left_tip_xyz"][0] - c0_z["center_xyz"][0])))
        l_dy = max(-0.24, min(0.06, lz[1] + (prop_z["left_tip_xyz"][1] - c0_z["center_xyz"][1])))
        r_dx = max(0.22, min(0.46, rz[0] + (prop_z["right_tip_xyz"][0] - c1_z["center_xyz"][0])))
        r_dy = max(-0.24, min(0.06, rz[1] + (prop_z["right_tip_xyz"][1] - c1_z["center_xyz"][1])))
        yw_ld = nat_yaw("left", l_dx, l_dy)
        yw_rd = nat_yaw("right", r_dx, r_dy)

        client.mv_dual(
            left=(l_dx, l_dy, table_z + 0.16, 0.0, 72.0, yw_ld, grip_closed),
            right=(r_dx, r_dy, table_z + 0.16, 0.0, 72.0, yw_rd, grip_closed),
            label="zone-over",
            is_tip=False,
            duration_s=0.80,
        )
        # Re-center XY right before gentle drop (after any yaw change!)
        st_z2 = client.priv()
        prop_z2 = st_z2["proprioception"]
        c0_z2 = _get_claw(st_z2, "Claw_0")
        c1_z2 = _get_claw(st_z2, "Claw_1")
        l_dx2 = max(-0.48, min(-0.20, lz[0] + (prop_z2["left_tip_xyz"][0] - c0_z2["center_xyz"][0])))
        l_dy2 = max(-0.24, min(0.06, lz[1] + (prop_z2["left_tip_xyz"][1] - c0_z2["center_xyz"][1])))
        r_dx2 = max(0.20, min(0.48, rz[0] + (prop_z2["right_tip_xyz"][0] - c1_z2["center_xyz"][0])))
        r_dy2 = max(-0.24, min(0.06, rz[1] + (prop_z2["right_tip_xyz"][1] - c1_z2["center_xyz"][1])))
        client.mv_dual(
            left=(l_dx2, l_dy2, table_z + 0.095, 0.0, 72.0, yw_ld, grip_closed),
            right=(r_dx2, r_dy2, table_z + 0.095, 0.0, 72.0, yw_rd, grip_closed),
            label="zone-down",
            is_tip=False,
            duration_s=0.70,
        )
        client.mv_dual(
            left=(l_dx2, l_dy2, table_z + 0.095, 0.0, 72.0, yw_ld, grip_open),
            right=(r_dx2, r_dy2, table_z + 0.095, 0.0, 72.0, yw_rd, grip_open),
            label="zone-release",
            is_tip=False,
            duration_s=0.55,
        )
        if not client.terminated:
            client.mv_dual(
                left=(l_dx2, l_dy2, table_z + 0.25, 0.0, 62.0, yw_ld, grip_open),
                right=(r_dx2, r_dy2, table_z + 0.25, 0.0, 62.0, yw_rd, grip_open),
                label="zone-retract",
                is_tip=False,
                duration_s=0.80,
            )
        if not client.terminated:
            # Extra settle pause in case claw is still rocking slightly on tabletop
            client.mv_dual(
                left=(l_dx2, l_dy2, table_z + 0.26, 0.0, 60.0, yw_ld, grip_open),
                right=(r_dx2, r_dy2, table_z + 0.26, 0.0, 60.0, yw_rd, grip_open),
                label="zone-settle",
                is_tip=False,
                duration_s=0.85,
            )

    if not client.terminated:
        client.observe()
    fin = client.finalize(agent_meta={"mode": "oracle_demo", "oracle": "interlocked_claws", "seed": seed})
    return fin["summary"]
