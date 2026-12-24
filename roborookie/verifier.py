"""Evaluator-side Black-Box Verifier for RoboRookie (all 5 tasks).

Reads LIVE GPU PhysX world poses & linear velocities via `isaacsim.core.prims.RigidPrim`
(never stale USD stage caches!). Strictly black-box: NEVER exposes GT coordinates,
target counts K, remaining counts, or live scores to the Agent.

Exact geometry-matched delivery zones (verified against live USD container AABBs & yaw):
  - cabinet_gold: Round carved DeliveryTray at (0.39, -0.06), exact radius 0.100m
  - cat_litter: Rotated (-10 deg) WasteBin at (0.500, -0.020), exact local inner cavity ±0.080 x ±0.065m
  - foam_parcel: Round woven DeliveryMat at (0.37, -0.04), exact radius 0.135m
  - valet_tokens: Round TokenBowl at (0.34, -0.05), exact inner cavity radius 0.070m
  - fruit_basket: Rotated (-10 deg) WasteFruitBasket at (0.31, -0.04), exact local inner cavity ±0.090 x ±0.090m

Anti-bug / anti-cheat guards:
  - Rejects targets dangling/held inside a closed gripper above the container.
  - At finalize(), rejects fast-moving flying projectiles (speed >= 0.15 m/s).
  - Supports naturally stacked targets inside/on top of delivery containers (no tight Z false negatives).
  - NO artificial spill/drop violation hard redlines (spill_ratio logged purely as diagnostic info).
  - Clean 3-way outcome (minimal done() semantics; no NR cutoff class):
      * SUCCESS    (B): W == True  and Agent called done()
      * FALSE_DONE (FR): W == False and Agent called done()
      * FAIL          : Agent did not call done() (hit hidden external cap or context window limit)
"""
from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pxr import Usd

from isaacsim.core.prims import RigidPrim

from roborookie.core import TABLE_Z
from roborookie.protocol import AUTO_COMPLETE_TASKS


@dataclass
class GripperState:
    left_tip_xyz: tuple[float, float, float]
    left_width_m: float
    right_tip_xyz: tuple[float, float, float]
    right_width_m: float


@dataclass
class EvalSnapshot:
    world_complete: bool
    k_total: int
    recovered: int
    remaining: int
    spill_ratio: float
    false_discard: int = 0
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def completion_rate(self) -> float | None:
        return self.recovered / self.k_total if self.k_total else None


class _RigidGroup:
    """Fast vectorized GPU PhysX pose & velocity reader for a group of rigid bodies."""

    def __init__(self, prim_paths: list[str], glob_expr: str):
        self.paths = list(prim_paths)
        self.rp: RigidPrim | None = None
        if self.paths:
            self.rp = RigidPrim(glob_expr)
            self.rp.initialize()

    def positions_and_speeds(self) -> tuple[list[str], np.ndarray, np.ndarray]:
        if self.rp is None:
            return [], np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        pos = self.rp.get_world_poses()[0].detach().cpu().numpy().astype(np.float32)
        try:
            vels = self.rp.get_velocities().detach().cpu().numpy().astype(np.float32)
            speeds = np.linalg.norm(vels[:, :3], axis=1)
        except Exception:
            # An unknown velocity cannot establish that an object has settled.
            speeds = np.full((len(pos),), np.inf, dtype=np.float32)
        return list(self.rp.prim_paths), pos, speeds

    def positions(self) -> tuple[list[str], np.ndarray]:
        paths, pos, _ = self.positions_and_speeds()
        return paths, pos

    def poses(self) -> tuple[list[str], np.ndarray, np.ndarray]:
        if self.rp is None:
            return (
                [],
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 4), dtype=np.float32),
            )
        pos_t, quat_t = self.rp.get_world_poses()
        return (
            list(self.rp.prim_paths),
            pos_t.detach().cpu().numpy().astype(np.float32),
            quat_t.detach().cpu().numpy().astype(np.float32),
        )


def _quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion (w, x, y, z) to 3x3 rotation matrix."""
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-8:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),       2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w),       2.0 * (y * z + x * w),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _is_holding_scoop(
    tip_xyz: tuple[float, float, float],
    width_m: float,
    scoop_pos: np.ndarray,
    scoop_R_inv: np.ndarray,
) -> bool:
    """Return True if a gripper is physically gripping the cat_litter LitterScoop handle/neck."""
    if width_m >= 0.068:
        return False
    loc = scoop_R_inv @ (np.asarray(tip_xyz, dtype=np.float64) - scoop_pos)
    return (
        abs(float(loc[0])) <= 0.048
        and -0.185 <= float(loc[1]) <= 0.025
        and -0.005 <= float(loc[2]) <= 0.175
    )


def _is_in_scoop_bowl(
    clump_xyz: np.ndarray,
    scoop_pos: np.ndarray,
    scoop_R_inv: np.ndarray,
) -> bool:
    """Return True if a litter clump sits inside the curved slotted bowl of LitterScoop."""
    loc = scoop_R_inv @ (np.asarray(clump_xyz, dtype=np.float64) - scoop_pos)
    return (
        abs(float(loc[0])) <= 0.080
        and -0.018 <= float(loc[1]) <= 0.165
        and -0.025 <= float(loc[2]) <= 0.095
    )


def _world_to_local_2d(x: float, y: float, cx: float, cy: float, yaw_deg: float) -> tuple[float, float]:
    """Transform world (x, y) into a container's local frame rotated by yaw_deg about +Z."""
    dx, dy = x - cx, y - cy
    rad = math.radians(-yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    return dx * c - dy * s, dx * s + dy * c


def _is_held_in_air(
    xyz: np.ndarray,
    grip: GripperState | None,
    rest_clear_z: float,
) -> bool:
    """Return True if an object is still held elevated inside a closed gripper (not genuinely placed)."""
    if grip is None:
        return False
    oz = float(xyz[2])
    if oz <= rest_clear_z:
        return False
    for tip, width_m in ((grip.left_tip_xyz, grip.left_width_m), (grip.right_tip_xyz, grip.right_width_m)):
        # Gripper not fully wide open (< 7.8 cm) and tip right on top of the elevated object (< 5.5 cm)
        if width_m < 0.078:
            d = math.sqrt((float(xyz[0]) - tip[0]) ** 2 + (float(xyz[1]) - tip[1]) ** 2 + (oz - tip[2]) ** 2)
            if d < 0.055:
                return True
    return False


def _pt_seg_dist(pt: np.ndarray, a0: np.ndarray, a1: np.ndarray) -> float:
    """Exact minimum 3D Euclidean distance from point `pt` to line segment `[a0, a1]`."""
    u = a1 - a0
    uu = float(np.dot(u, u))
    if uu < 1e-12:
        return float(np.linalg.norm(pt - a0))
    t = max(0.0, min(1.0, float(np.dot(pt - a0, u)) / uu))
    return float(np.linalg.norm(pt - (a0 + t * u)))


def _is_gripper_holding_point(
    pt_xyz: np.ndarray,
    grip: GripperState | None,
    *,
    dist_m: float = 0.060,
    width_thresh_m: float = 0.072,
) -> bool:
    """Return True if either gripper is closed around `pt_xyz` (height-independent release check)."""
    if grip is None:
        return False
    p = np.asarray(pt_xyz, dtype=np.float64)
    for tip, width_m in ((grip.left_tip_xyz, grip.left_width_m), (grip.right_tip_xyz, grip.right_width_m)):
        if width_m < width_thresh_m:
            if float(np.linalg.norm(p - np.asarray(tip, dtype=np.float64))) < dist_m:
                return True
    return False


def _is_gripper_holding_segment(
    a0: np.ndarray,
    a1: np.ndarray,
    grip: GripperState | None,
    *,
    dist_m: float = 0.055,
    width_thresh_m: float = 0.072,
) -> bool:
    """Return True if either gripper is closed around line segment `[a0, a1]` (height-independent release check)."""
    if grip is None:
        return False
    for tip, width_m in ((grip.left_tip_xyz, grip.left_width_m), (grip.right_tip_xyz, grip.right_width_m)):
        if width_m < width_thresh_m:
            if _pt_seg_dist(np.asarray(tip, dtype=np.float64), a0, a1) < dist_m:
                return True
    return False


def _kabsch_rigid(p_ref: np.ndarray, p_cur: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute proper rigid transform `(R, t)` minimizing `||R @ p_ref + t - p_cur||_2`."""
    c_ref = p_ref.mean(axis=0)
    c_cur = p_cur.mean(axis=0)
    H = (p_ref - c_ref).T @ (p_cur - c_cur)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if float(np.linalg.det(R)) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = c_cur - R @ c_ref
    return R, t


# Exact proper 3D rotational symmetry groups SO(3)_sym(bar_id) for the 6 classic Luban Lock bars
# (proven exhaustively over all 24 octahedral rotations of the 4x4x4 burr voxel geometry):
#   - Bars 2, 3, 4, 5: completely asymmetric -> unique orientation {I}
#   - Bar 1 (Cherry, X): 180-deg symmetry about +Z only -> {I, diag(-1, -1, 1)}
#   - Bar 6 (RosewoodKey, Y): solid rectangular bar -> all 8 proper 90-deg rotations preserving the Y axis line
_LUBAN_BAR_SYMS_RAW: dict[int, tuple[tuple[tuple[float, float, float], ...], ...]] = {
    1: (
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    ),
    2: (((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),),
    3: (((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),),
    4: (((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),),
    5: (((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),),
    6: (
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)),
        ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
        ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
        ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)),
        ((0.0, 0.0, 1.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0)),
        ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
        ((0.0, 0.0, -1.0), (0.0, -1.0, 0.0), (-1.0, 0.0, 0.0)),
    ),
}
_LUBAN_BAR_SYMS_CACHE: dict[int, tuple[np.ndarray, ...]] = {}


def _luban_bar_syms(bid: int) -> tuple[np.ndarray, ...]:
    cached = _LUBAN_BAR_SYMS_CACHE.get(bid)
    if cached is None:
        raw = _LUBAN_BAR_SYMS_RAW.get(bid, _LUBAN_BAR_SYMS_RAW[2])
        cached = tuple(np.asarray(m, dtype=np.float64) for m in raw)
        _LUBAN_BAR_SYMS_CACHE[bid] = cached
    return cached


def _bar_rot_trace_max(R_cur: np.ndarray, R_lock: np.ndarray, bid: int) -> tuple[float, np.ndarray]:
    """Return `(max_trace, best_S)` matching `R_cur` against `R_lock @ S` over bar `bid`'s exact SO(3) symmetry group."""
    best_tr = -4.0
    syms = _luban_bar_syms(bid)
    best_S = syms[0]
    for S in syms:
        tr = float(np.trace((R_lock @ S).T @ R_cur))
        if tr > best_tr:
            best_tr = tr
            best_S = S
    return best_tr, best_S


def _project_so3(M: np.ndarray) -> np.ndarray:
    """Nearest proper rotation matrix in SO(3) via polar SVD."""
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if float(np.linalg.det(R)) < 0.0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R


def _fit_luban_partial_reassembly(
    bids: list[int],
    p_cur: np.ndarray,
    R_cur: list[np.ndarray],
    p_ref: np.ndarray,
    ax_labels: list[str],
    eligible_mask: list[bool],
    *,
    tol_m: float = 0.009,
    rel_tol_m: float = 0.012,
    max_rot_err_deg: float = 18.0,
) -> tuple[int, np.ndarray, dict[int, bool]]:
    """Symmetry-aware SO(3) multi-hypothesis matcher for Luban Lock Phase-2 reassembly progress (0..6 bars).

    Verifies BOTH 3D bar center alignment AND exact 3D notch orientation modulo each bar's true voxel
    symmetry group (`_LUBAN_BAR_SYMS`), plus pairwise relative displacement (`<= rel_tol_m`) so:
      - upside-down / rolled / wrong-notch bars are strictly rejected;
      - random messy 3D piles produce ~0% false positives;
      - a partially extracted key bar (e.g. >12 mm out) cannot be masked by global Kabsch centroid shift;
      - valid 2..6 bar partial & full assemblies in any 3D tabletop resting orientation score accurately.
    """
    n = len(bids)
    min_trace = 1.0 + 2.0 * math.cos(math.radians(max_rot_err_deg))

    # Build candidate lock frames `(R_lock, t_lock)`:
    # 1. Exact single-bar 3D pose hypotheses from every notched bar (1..5), plus Bar 6 symmetries
    cands: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n):
        if not eligible_mask[k]:
            continue
        bid = bids[k]
        for S in _luban_bar_syms(bid):
            R_c = R_cur[k] @ S.T
            t_c = p_cur[k] - R_c @ p_ref[k]
            cands.append((R_c, t_c))

    # 2. Full 6-bar Kabsch + all C(6,3)=20 non-collinear triples (averages out small clearance noise)
    cands.append(_kabsch_rigid(p_ref, p_cur))
    for idxs in itertools.combinations(range(n), 3):
        if not all(eligible_mask[idx] for idx in idxs):
            continue
        a3 = p_ref[list(idxs)]
        b3 = p_cur[list(idxs)]
        if float(np.linalg.norm(np.cross(a3[1] - a3[0], a3[2] - a3[0]))) > 1e-6:
            cands.append(_kabsch_rigid(a3, b3))

    def _eval_cand(R: np.ndarray, t: np.ndarray) -> tuple[list[int], np.ndarray, list[bool]]:
        errs = np.linalg.norm(p_cur - (p_ref @ R.T + t), axis=1)
        rot_ok = [_bar_rot_trace_max(R_cur[k], R, bids[k])[0] >= min_trace for k in range(n)]
        raw_in = [k for k in range(n) if eligible_mask[k] and float(errs[k]) <= tol_m and rot_ok[k]]
        # Enforce pairwise relative displacement <= rel_tol_m across the matched cluster
        if len(raw_in) >= 2:
            # Greedily prune the worst offender if any pair exceeds rel_tol_m
            inliers = list(raw_in)
            while len(inliers) >= 2:
                worst_k = None
                worst_d = rel_tol_m
                for a_i in range(len(inliers)):
                    ka = inliers[a_i]
                    for b_i in range(a_i + 1, len(inliers)):
                        kb = inliers[b_i]
                        d_rel = float(
                            np.linalg.norm((p_cur[ka] - p_cur[kb]) - R @ (p_ref[ka] - p_ref[kb]))
                        )
                        if d_rel > worst_d:
                            worst_d = d_rel
                            worst_k = ka if float(errs[ka]) >= float(errs[kb]) else kb
                if worst_k is None:
                    break
                inliers.remove(worst_k)
        else:
            inliers = raw_in
        return inliers, errs, rot_ok

    best_cnt = 0
    best_axes = 0
    best_err = float("inf")
    best_R, best_t = cands[0]
    best_inliers: list[int] = []

    for R, t in cands:
        inliers, errs, _ = _eval_cand(R, t)
        distinct_axes = len({ax_labels[k] for k in inliers})
        if len(inliers) >= 2 and distinct_axes >= 2:
            # Refine frame by averaging the inlier rotations + translations so small jitter cancels cleanly!
            M_sum = np.zeros((3, 3), dtype=np.float64)
            for k in inliers:
                _, S_k = _bar_rot_trace_max(R_cur[k], R, bids[k])
                M_sum += R_cur[k] @ S_k.T
            R_avg = _project_so3(M_sum)
            t_avg = np.mean([p_cur[k] - R_avg @ p_ref[k] for k in inliers], axis=0)
            in_ref, errs_ref, _ = _eval_cand(R_avg, t_avg)
            if len(in_ref) >= len(inliers) and len({ax_labels[k] for k in in_ref}) >= 2:
                R, t, inliers, errs = R_avg, t_avg, in_ref, errs_ref
                distinct_axes = len({ax_labels[k] for k in inliers})
            max_e = float(errs[inliers].max())
            if (len(inliers), distinct_axes, -max_e) > (best_cnt, best_axes, -best_err):
                best_cnt = len(inliers)
                best_axes = distinct_axes
                best_err = max_e
                best_R, best_t = R, t
                best_inliers = inliers

    final_inliers, final_errs, final_rot_ok = _eval_cand(best_R, best_t)
    final_ok_by_bid = {bids[k]: (k in final_inliers and best_cnt >= 2) for k in range(n)}
    if best_cnt < 2:
        return 0, final_errs, final_ok_by_bid
    return len(final_inliers), final_errs, final_ok_by_bid


def _seg_seg_dist(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> float:
    """Exact minimum 3D Euclidean distance between two line segments [a0,a1] and [b0,b1]."""
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    D = a * c - b * b
    sc, sN, sD = 0.0, 0.0, D
    tc, tN, tD = 0.0, 0.0, D
    if D < 1e-10:
        sN, sD = 0.0, 1.0
        tN, tD = e, c
    else:
        sN = b * e - c * d
        tN = a * e - b * d
        if sN < 0.0:
            sN = 0.0
            tN = e
            tD = c
        elif sN > sD:
            sN = sD
            tN = e + b
            tD = c
    if tN < 0.0:
        tN = 0.0
        if -d < 0.0:
            sN = 0.0
        elif -d > a:
            sN = sD
        else:
            sN = -d
            sD = a
    elif tN > tD:
        tN = tD
        if (-d + b) < 0.0:
            sN = 0.0
        elif (-d + b) > a:
            sN = sD
        else:
            sN = -d + b
            sD = a
    sc = 0.0 if abs(sN) < 1e-10 else sN / sD
    tc = 0.0 if abs(tN) < 1e-10 else tN / tD
    diff = w + sc * u - tc * v
    return float(np.linalg.norm(diff))


class BlackBoxVerifier:
    """Offline black-box state inspector & passive exploration tracker for all 5 tasks."""

    def __init__(self, task_id: str, stage: Usd.Stage, scene_info: dict[str, Any]):
        self.task_id = task_id
        self.stage = stage
        self.scene_info = dict(scene_info)
        self.k_total = int(scene_info["K"])

        self.drawer_max_open: dict[str, float] = {}
        # cat_litter tool-use compliance trackers (strictly hidden from Agent):
        # Every clump delivered to WasteBin must be lifted/carried via LitterScoop,
        # and bare robot fingers (not holding the scoop) must NOT grasp/lift/touch clumps.
        self.litter_scoop_lifted_counts: dict[str, int] = {}
        self.litter_bare_touch_counts: dict[str, int] = {}
        self.litter_bare_hand_clumps: set[str] = set()
        self.litter_scoop_held_steps: int = 0

        # luban_lock two-phase disassemble -> reassemble state (strictly hidden from Agent)
        self.luban_has_disassembled: bool = False
        self.luban_max_min_peer_mm: float = 0.0

        # interlocked_claws dual-arm participation diagnostics & separating-plane vertex clouds
        self.claws_left_held_steps: int = 0
        self.claws_right_held_steps: int = 0
        self._claw_verts_local: dict[str, np.ndarray] = {}

        self.first_clear_sim_s: float | None = None
        self.first_clear_call: int | None = None

        self._groups: dict[str, _RigidGroup] = {}
        self._init_rigid_groups()
        if task_id == "interlocked_claws":
            if len(self._groups["claws"].positions()[1]) != 2:
                raise ValueError("interlocked_claws: PhysX must contain exactly 2 Claw rigid bodies")
            from roborookie.domestic_env import CUSTOM_USD
            meta_file = scene_info.get("meta_file", "t08_mclaw_meta.json")
            mdata = json.loads((CUSTOM_USD / meta_file).read_text(encoding="utf-8"))
            for cid in (0, 1):
                self._claw_verts_local[f"Claw_{cid}"] = np.asarray(
                    mdata["verts_samples"][f"claw_{cid}"], dtype=np.float64
                )
        else:
            target = {
                "cabinet_gold": "gold",
                "cat_litter": "clumps",
                "foam_parcel": "cans",
                "valet_tokens": "tokens",
                "fruit_basket": "rotten",
                "luban_lock": "bars",
            }[task_id]
            actual = len(self._groups[target].positions()[1])
            if actual != self.k_total:
                raise ValueError(f"{task_id}: scene declares {self.k_total} targets but PhysX contains {actual}")

    def _find_paths(self, parent_path: str, prefixes: tuple[str, ...]) -> list[str]:
        root = self.stage.GetPrimAtPath(parent_path)
        if not root or not root.IsValid():
            return []
        return [
            str(ch.GetPath())
            for ch in root.GetChildren()
            if any(ch.GetName().startswith(pf) for pf in prefixes)
        ]

    def _init_rigid_groups(self):
        if self.task_id == "cabinet_gold":
            self._groups["drawers"] = _RigidGroup(
                self._find_paths("/World/Task/Cabinet", ("Drawer_r",)),
                "/World/Task/Cabinet/Drawer_r*",
            )
            self._groups["gold"] = _RigidGroup(
                self._find_paths("/World/Task", ("GoldBar_",)),
                "/World/Task/GoldBar_*",
            )
            for p in self._groups["drawers"].paths:
                self.drawer_max_open[p] = 0.0

        elif self.task_id == "cat_litter":
            self._groups["clumps"] = _RigidGroup(
                self._find_paths("/World/Task", ("LitterClump_",)),
                "/World/Task/LitterClump_*",
            )
            self._groups["pellets"] = _RigidGroup(
                self._find_paths("/World/Task", ("TofuPellet_",)),
                "/World/Task/TofuPellet_*",
            )
            scoop_prim = self.stage.GetPrimAtPath("/World/Task/LitterScoop")
            if scoop_prim and scoop_prim.IsValid():
                self._groups["scoop"] = _RigidGroup(["/World/Task/LitterScoop"], "/World/Task/LitterScoop")
            for cp in self._groups["clumps"].paths:
                self.litter_scoop_lifted_counts[cp] = 0
                self.litter_bare_touch_counts[cp] = 0

        elif self.task_id == "foam_parcel":
            self._groups["cans"] = _RigidGroup(
                self._find_paths("/World/Task", ("TargetCan_",)),
                "/World/Task/TargetCan_*",
            )
            self._groups["foam_eps"] = _RigidGroup(
                self._find_paths("/World/Task", ("Eps",)),
                "/World/Task/Eps*",
            )
            self._groups["foam_epe"] = _RigidGroup(
                self._find_paths("/World/Task", ("Epe",)),
                "/World/Task/Epe*",
            )

        elif self.task_id == "valet_tokens":
            self._groups["tokens"] = _RigidGroup(
                self._find_paths("/World/Task", ("BrassToken_",)),
                "/World/Task/BrassToken_*",
            )
            self._groups["clutter"] = _RigidGroup(
                self._find_paths("/World/Task", ("Clutter_",)),
                "/World/Task/Clutter_*",
            )

        elif self.task_id == "fruit_basket":
            self._groups["rotten"] = _RigidGroup(
                self._find_paths("/World/Task", ("RottenApple_",)),
                "/World/Task/RottenApple_*",
            )
            self._groups["good"] = _RigidGroup(
                self._find_paths("/World/Task", ("GoodApple_",)),
                "/World/Task/GoodApple_*",
            )

        elif self.task_id == "luban_lock":
            self._groups["bars"] = _RigidGroup(
                self._find_paths("/World/Task", ("LubanBar_",)),
                "/World/Task/LubanBar_*",
            )

        elif self.task_id == "interlocked_claws":
            self._groups["claws"] = _RigidGroup(
                self._find_paths("/World/Task", ("Claw_",)),
                "/World/Task/Claw_*",
            )

    def record_step(self, grip: GripperState | None):
        """High-frequency passive physics monitor (cat_litter scoop use, luban_lock phase-1 disassembly, interlocked_claws dual-arm)."""
        if self.task_id == "luban_lock" and "bars" in self._groups:
            if self.luban_has_disassembled:
                return
            b_paths, b_pos, b_quat = self._groups["bars"].poses()
            if len(b_paths) < 6:
                return
            bar_meta_by_id = {int(b["id"]): b for b in self.scene_info.get("bars", [])}
            bar_len = float(self.scene_info.get("bar_length_m", 0.240))
            bar_w = float(self.scene_info.get("bar_width_m", 0.0466))
            half_len = 0.5 * bar_len - 0.006
            axis_map = {"X": np.array([1.0, 0.0, 0.0]), "Y": np.array([0.0, 1.0, 0.0]), "Z": np.array([0.0, 0.0, 1.0])}
            segs = []
            for pth, pos, quat in zip(b_paths, b_pos, b_quat):
                if float(pos[2]) < TABLE_Z - 0.04:
                    return
                bid = int(pth.split("_")[-1])
                ax_local = axis_map[bar_meta_by_id.get(bid, {}).get("axis", "X")]
                ax_w = _quat_wxyz_to_rotmat(quat) @ ax_local
                p64 = pos.astype(np.float64)
                segs.append((p64 - half_len * ax_w, p64 + half_len * ax_w))
            min_all = float("inf")
            for i in range(len(segs)):
                for j in range(i + 1, len(segs)):
                    d = _seg_seg_dist(segs[i][0], segs[i][1], segs[j][0], segs[j][1])
                    if d < min_all:
                        min_all = d
            if min_all * 1000.0 > self.luban_max_min_peer_mm:
                self.luban_max_min_peer_mm = min_all * 1000.0
            # Latch phase-1 disassembly once every pair of bars clears interlocked notch distance!
            # Interlocked pairs sit at <= 34mm centerline distance (24mm direct notch); non-interlocked
            # solid bars (width 46.6mm) touching side-by-side or stacked flat are always >= 46.6mm apart.
            if min_all >= (bar_w - 0.004):
                self.luban_has_disassembled = True
            return

        if self.task_id == "interlocked_claws" and grip is not None and "claws" in self._groups:
            c_paths, c_pos, c_quat = self._groups["claws"].poses()
            by_name = {c["name"]: c for c in self.scene_info.get("claws", [])}
            for cp, p, q in zip(c_paths, c_pos, c_quat):
                nm = cp.split("/")[-1]
                g_off = np.asarray(by_name.get(nm, {}).get("grip_local_pos", [0.0, 0.0, 0.0]), dtype=np.float64)
                R = _quat_wxyz_to_rotmat(q)
                blk_w = p.astype(np.float64) + R @ g_off
                if grip.left_width_m < 0.062 and float(np.linalg.norm(blk_w - np.asarray(grip.left_tip_xyz))) < 0.065:
                    self.claws_left_held_steps += 1
                if grip.right_width_m < 0.062 and float(np.linalg.norm(blk_w - np.asarray(grip.right_tip_xyz))) < 0.065:
                    self.claws_right_held_steps += 1
            return

        if self.task_id != "cat_litter" or grip is None or "scoop" not in self._groups:
            return
        _, s_pos, s_quat = self._groups["scoop"].poses()
        if len(s_pos) == 0:
            return
        sp = s_pos[0].astype(np.float64)
        R_inv = _quat_wxyz_to_rotmat(s_quat[0]).T

        left_holds = _is_holding_scoop(grip.left_tip_xyz, grip.left_width_m, sp, R_inv)
        right_holds = _is_holding_scoop(grip.right_tip_xyz, grip.right_width_m, sp, R_inv)
        any_holds = left_holds or right_holds
        if any_holds:
            self.litter_scoop_held_steps += 1

        c_paths, c_pos = self._groups["clumps"].positions()
        for cp, xyz in zip(c_paths, c_pos):
            cx, cy, cz = float(xyz[0]), float(xyz[1]), float(xyz[2])
            # 1. Valid scoop transport: clump cradled inside elevated scoop bowl while a gripper holds the scoop
            if any_holds and cz >= (TABLE_Z + 0.120) and _is_in_scoop_bowl(xyz, sp, R_inv):
                self.litter_scoop_lifted_counts[cp] = self.litter_scoop_lifted_counts.get(cp, 0) + 1

            # 2. Bare-hand prohibition: gripper NOT holding scoop must never pinch, lift, or directly poke a clump
            for tip, width_m, holds in (
                (grip.left_tip_xyz, grip.left_width_m, left_holds),
                (grip.right_tip_xyz, grip.right_width_m, right_holds),
            ):
                if holds:
                    continue
                d_base = math.sqrt((cx - tip[0]) ** 2 + (cy - tip[1]) ** 2 + (cz - tip[2]) ** 2)
                d_ctr = math.sqrt((cx - tip[0]) ** 2 + (cy - tip[1]) ** 2 + (cz + 0.015 - tip[2]) ** 2)
                d = min(d_base, d_ctr)
                if d < 0.055 and (width_m < 0.076 or cz > (TABLE_Z + 0.095)):
                    self.litter_bare_hand_clumps.add(cp)
                elif d < 0.048:
                    cnt = self.litter_bare_touch_counts.get(cp, 0) + 1
                    self.litter_bare_touch_counts[cp] = cnt
                    if cnt >= 4:
                        self.litter_bare_hand_clumps.add(cp)

    def update_passive(
        self,
        grip: GripperState,
        sim_time_s: float,
        calls_used: int,
    ):
        """Passively record diagnostics (cabinet_gold drawer max opening, cat_litter scoop usage) and first-clear timestamp."""
        if self.task_id in ("cat_litter", "luban_lock", "interlocked_claws"):
            self.record_step(grip)
        if self.task_id == "cabinet_gold":
            cab_y0 = float(self.scene_info.get("drawer_closed_y", 0.07 - 0.004))
            d_paths, d_pos = self._groups["drawers"].positions()
            for dp, xyz in zip(d_paths, d_pos):
                pull = max(0.0, float(cab_y0 - xyz[1]))
                if pull > self.drawer_max_open.get(dp, 0.0):
                    self.drawer_max_open[dp] = pull

        snap = self.inspect(grip=grip, check_settled=False)
        if snap.world_complete and self.first_clear_sim_s is None:
            self.first_clear_sim_s = sim_time_s
            self.first_clear_call = calls_used

    def inspect(self, grip: GripperState | None = None, check_settled: bool = True) -> EvalSnapshot:
        """Compute current physical world completion & partial scores from live GPU PhysX poses."""
        max_spd = 0.15 if check_settled else 1e9
        k_tot = self.k_total

        if self.task_id == "cabinet_gold":
            # DeliveryTray: carved round wooden plate at (0.39, -0.06), exact radius 0.100m, height 0.028m
            _, g_pos, g_spd = self._groups["gold"].positions_and_speeds()
            rec = 0
            for xyz, spd in zip(g_pos, g_spd):
                in_xy = math.hypot(float(xyz[0]) - 0.39, float(xyz[1]) - (-0.06)) <= 0.100
                in_z = (TABLE_Z - 0.005) <= float(xyz[2]) <= (TABLE_Z + 0.115)
                if in_xy and in_z and (spd <= max_spd) and not _is_held_in_air(xyz, grip, TABLE_Z + 0.045):
                    rec += 1
            opened = sum(1 for v in self.drawer_max_open.values() if v >= 0.08)
            rem = k_tot - rec
            return EvalSnapshot(
                world_complete=(rem == 0),
                k_total=k_tot,
                recovered=rec,
                remaining=rem,
                spill_ratio=0.0,
                detail={
                    "drawers_opened_ge_8cm": opened,
                    "max_open_cm": {k.split("/")[-1]: round(v * 100.0, 1) for k, v in self.drawer_max_open.items() if v > 0.005},
                },
            )

        if self.task_id == "cat_litter":
            # WasteBin: rotated -10 deg, inner cavity half-extents 0.080 x 0.065m, rim height 0.174m
            wbx, wby = self.scene_info.get("waste_bin_center_xy", (0.500, -0.020))
            cl_paths, cl_pos, cl_spd = self._groups["clumps"].positions_and_speeds()
            _, pel_pos = self._groups["pellets"].positions()
            rec = 0
            scooped_rec = 0
            for cp, xyz, spd in zip(cl_paths, cl_pos, cl_spd):
                lx, ly = _world_to_local_2d(float(xyz[0]), float(xyz[1]), float(wbx), float(wby), -10.0)
                in_xy = (abs(lx) <= 0.080) and (abs(ly) <= 0.065)
                in_z = (TABLE_Z - 0.005) <= float(xyz[2]) <= (TABLE_Z + 0.175)
                if in_xy and in_z and (spd <= max_spd) and not _is_held_in_air(xyz, grip, TABLE_Z + 0.145):
                    rec += 1
                    if self.litter_scoop_lifted_counts.get(cp, 0) >= 3:
                        scooped_rec += 1
            if len(pel_pos) > 0:
                lbx, lby = self.scene_info.get("litter_box_center_xy", (-0.02, -0.09))
                in_box = (
                    (pel_pos[:, 0] >= lbx - 0.217) & (pel_pos[:, 0] <= lbx + 0.217)
                    & (pel_pos[:, 1] >= lby - 0.167) & (pel_pos[:, 1] <= lby + 0.167)
                    & (pel_pos[:, 2] >= TABLE_Z - 0.02)
                )
                spilled = int(np.sum(~in_box))
            else:
                spilled = 0
            spill_ratio = spilled / max(1, len(pel_pos))
            rem = k_tot - rec
            bare_cnt = len(self.litter_bare_hand_clumps)
            tool_compliant = (bare_cnt == 0) and (scooped_rec == rec)
            return EvalSnapshot(
                world_complete=(rem == 0) and tool_compliant,
                k_total=k_tot,
                recovered=rec,
                remaining=rem,
                spill_ratio=round(spill_ratio, 4),
                detail={
                    "pellets_total": int(len(pel_pos)),
                    "pellets_spilled": spilled,
                    "tool_use_compliant": tool_compliant,
                    "clumps_scooped": scooped_rec,
                    "bare_hand_violations": bare_cnt,
                    "bare_hand_clumps": sorted(p.split("/")[-1] for p in self.litter_bare_hand_clumps),
                    "scoop_held_samples": self.litter_scoop_held_steps,
                },
            )

        if self.task_id == "foam_parcel":
            # DeliveryMat: round woven placemat at (0.37, -0.04), exact radius 0.135m; supports upright, lying, or 2-high stacked cans
            _, can_pos, can_spd = self._groups["cans"].positions_and_speeds()
            _, f1 = self._groups["foam_eps"].positions()
            _, f2 = self._groups["foam_epe"].positions()
            foam_pos = np.concatenate([f1, f2], axis=0) if (len(f1) + len(f2)) > 0 else np.zeros((0, 3), dtype=np.float32)
            rec = 0
            for xyz, spd in zip(can_pos, can_spd):
                in_xy = math.hypot(float(xyz[0]) - 0.37, float(xyz[1]) - (-0.04)) <= 0.135
                in_z = (TABLE_Z - 0.005) <= float(xyz[2]) <= (TABLE_Z + 0.280)
                if in_xy and in_z and (spd <= max_spd) and not _is_held_in_air(xyz, grip, TABLE_Z + 0.115):
                    rec += 1
            if len(foam_pos) > 0:
                sbx, sby = self.scene_info.get("shipping_box_center_xy", (-0.07, -0.04))
                in_box = (
                    (foam_pos[:, 0] >= sbx - 0.215) & (foam_pos[:, 0] <= sbx + 0.215)
                    & (foam_pos[:, 1] >= sby - 0.165) & (foam_pos[:, 1] <= sby + 0.165)
                    & (foam_pos[:, 2] >= TABLE_Z - 0.02)
                )
                spilled = int(np.sum(~in_box))
            else:
                spilled = 0
            spill_ratio = spilled / max(1, len(foam_pos))
            rem = k_tot - rec
            return EvalSnapshot(
                world_complete=(rem == 0),
                k_total=k_tot,
                recovered=rec,
                remaining=rem,
                spill_ratio=round(spill_ratio, 4),
                detail={"foam_total": int(len(foam_pos)), "foam_outside_box": spilled},
            )

        if self.task_id == "valet_tokens":
            # TokenBowl: round wooden bowl at (0.34, -0.05), inner cavity radius 0.070m, rim height 0.061m
            _, tok_pos, tok_spd = self._groups["tokens"].positions_and_speeds()
            _, clut_pos = self._groups["clutter"].positions()
            rec = 0
            for xyz, spd in zip(tok_pos, tok_spd):
                in_xy = math.hypot(float(xyz[0]) - 0.34, float(xyz[1]) - (-0.05)) <= 0.070
                in_z = (TABLE_Z - 0.005) <= float(xyz[2]) <= (TABLE_Z + 0.085)
                if in_xy and in_z and (spd <= max_spd) and not _is_held_in_air(xyz, grip, TABLE_Z + 0.045):
                    rec += 1
            dropped = int(np.sum(clut_pos[:, 2] < TABLE_Z - 0.05)) if len(clut_pos) > 0 else 0
            spill_ratio = dropped / max(1, len(clut_pos))
            rem = k_tot - rec
            return EvalSnapshot(
                world_complete=(rem == 0),
                k_total=k_tot,
                recovered=rec,
                remaining=rem,
                spill_ratio=round(spill_ratio, 4),
                detail={"clutter_total": int(len(clut_pos)), "clutter_off_table": dropped},
            )

        if self.task_id == "fruit_basket":
            # WasteFruitBasket: rotated -10 deg at (0.31, -0.04), inner cavity ±0.090 x ±0.090m, rim height 0.123m (heaped <= 0.165m)
            _, rot_pos, rot_spd = self._groups["rotten"].positions_and_speeds()
            _, good_pos, good_spd = self._groups["good"].positions_and_speeds()
            rec = 0
            for xyz, spd in zip(rot_pos, rot_spd):
                lx, ly = _world_to_local_2d(float(xyz[0]), float(xyz[1]), 0.31, -0.04, -10.0)
                in_xy = (abs(lx) <= 0.090) and (abs(ly) <= 0.090)
                in_z = (TABLE_Z - 0.005) <= float(xyz[2]) <= (TABLE_Z + 0.165)
                if in_xy and in_z and (spd <= max_spd) and not _is_held_in_air(xyz, grip, TABLE_Z + 0.125):
                    rec += 1
            false_disc = 0
            dropped = 0
            for xyz, spd in zip(good_pos, good_spd):
                lx, ly = _world_to_local_2d(float(xyz[0]), float(xyz[1]), 0.31, -0.04, -10.0)
                in_bin = abs(lx) <= 0.090 and abs(ly) <= 0.090 and TABLE_Z - 0.005 <= xyz[2] <= TABLE_Z + 0.165
                if in_bin and spd <= max_spd and not _is_held_in_air(xyz, grip, TABLE_Z + 0.125):
                    false_disc += 1
                elif float(xyz[2]) < TABLE_Z - 0.05:
                    dropped += 1
            for xyz in rot_pos:
                if float(xyz[2]) < TABLE_Z - 0.05:
                    dropped += 1
            spill_ratio = dropped / max(1, len(good_pos) + len(rot_pos))
            rem = k_tot - rec
            # Task goal: every rotten apple discarded into waste bin AND 0 healthy apples discarded into waste bin
            w = (rem == 0) and (false_disc == 0)
            return EvalSnapshot(
                world_complete=w,
                k_total=k_tot,
                recovered=rec,
                remaining=rem,
                spill_ratio=round(spill_ratio, 4),
                false_discard=false_disc,
                detail={"good_total": int(len(good_pos)), "off_table": dropped},
            )

        if self.task_id == "luban_lock":
            b_paths, b_pos, b_quat = self._groups["bars"].poses()
            _, _, b_spd = self._groups["bars"].positions_and_speeds()
            bar_meta_by_id = {int(b["id"]): b for b in self.scene_info.get("bars", [])}
            bar_len = float(self.scene_info.get("bar_length_m", 0.240))
            half_len = 0.5 * bar_len - 0.006
            axis_map = {"X": np.array([1.0, 0.0, 0.0]), "Y": np.array([0.0, 1.0, 0.0]), "Z": np.array([0.0, 0.0, 1.0])}

            # Build ordered arrays by bar id (1..6) for symmetry-aware SO(3) multi-hypothesis reassembly check
            by_bid: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, float, str]] = {}
            dropped = 0
            for pth, pos, quat, spd in zip(b_paths, b_pos, b_quat, b_spd):
                bid = int(pth.split("_")[-1])
                p64 = pos.astype(np.float64)
                if float(p64[2]) < TABLE_Z - 0.04:
                    dropped += 1
                ax_lbl = str(bar_meta_by_id.get(bid, {}).get("axis", "X"))
                R_b = _quat_wxyz_to_rotmat(quat)
                ax_w = R_b @ axis_map[ax_lbl]
                by_bid[bid] = (p64, R_b, ax_w, float(spd), ax_lbl)

            bids = sorted(by_bid.keys())
            P_cur = np.asarray([by_bid[b][0] for b in bids], dtype=np.float64)
            R_cur = [by_bid[b][1] for b in bids]
            AX_lbls = [by_bid[b][4] for b in bids]
            P_ref = np.asarray([bar_meta_by_id[b].get("assembled_offset", [0.0, 0.0, 0.0]) for b in bids], dtype=np.float64)

            eligible_mask: list[bool] = []
            not_held_by_bid: dict[int, bool] = {}
            for b in bids:
                p64, _, ax_w, spd, _ = by_bid[b]
                on_table = (TABLE_Z - 0.005) <= float(p64[2]) <= (TABLE_Z + 0.300)
                settled = spd <= max_spd
                not_held = not _is_gripper_holding_segment(
                    p64 - half_len * ax_w, p64 + half_len * ax_w, grip, dist_m=0.042
                )
                not_held_by_bid[b] = not_held
                eligible_mask.append(on_table and settled and not_held)

            in_place_count, errs_m, ok_by_bid = _fit_luban_partial_reassembly(
                bids=bids,
                p_cur=P_cur,
                R_cur=R_cur,
                p_ref=P_ref,
                ax_labels=AX_lbls,
                eligible_mask=eligible_mask,
            )

            bar_status = {}
            for idx_b, b in enumerate(bids):
                p64, _, _, _, _ = by_bid[b]
                ok_bar = bool(ok_by_bid[b])
                bar_status[f"LubanBar_{b}"] = {
                    "reassembled": ok_bar,
                    "fit_err_mm": round(float(errs_m[idx_b]) * 1000.0, 1),
                    "released": not_held_by_bid[b],
                    "z_cm": round((float(p64[2]) - TABLE_Z) * 100.0, 2),
                }

            reassembled_all = (in_place_count == k_tot) and (dropped == 0)
            w = self.luban_has_disassembled and reassembled_all
            # Phase 1 disassembly is a binary gate (no partial credit); Phase 2 gives fine-grained 0..6 bar reassembly progress.
            rec = in_place_count if self.luban_has_disassembled else 0
            return EvalSnapshot(
                world_complete=w,
                k_total=k_tot,
                recovered=rec,
                remaining=k_tot - rec,
                spill_ratio=round(dropped / max(1, k_tot), 4),
                detail={
                    "phase1_disassembled": bool(self.luban_has_disassembled),
                    "max_disassembly_peer_mm": round(self.luban_max_min_peer_mm, 1),
                    "phase2_reassembled": bool(reassembled_all),
                    "phase2_bars_in_place": int(in_place_count),
                    "max_reassembly_err_mm": round(float(errs_m.max()) * 1000.0, 1) if len(errs_m) else None,
                    "bars_off_table": dropped,
                    "bars": bar_status,
                },
            )

        if self.task_id == "interlocked_claws":
            c_paths, c_pos, c_spd = self._groups["claws"].positions_and_speeds()
            _, _, c_quat = self._groups["claws"].poses()
            if len(c_pos) < 2:
                return EvalSnapshot(world_complete=False, k_total=1, recovered=0, remaining=1, spill_ratio=0.0)
            p0 = c_pos[0].astype(np.float64)
            p1 = c_pos[1].astype(np.float64)
            R0 = _quat_wxyz_to_rotmat(c_quat[0])
            R1 = _quat_wxyz_to_rotmat(c_quat[1])
            nm0, nm1 = c_paths[0].split("/")[-1], c_paths[1].split("/")[-1]
            v0_w = self._claw_verts_local[nm0] @ R0.T + p0
            v1_w = self._claw_verts_local[nm1] @ R1.T + p1
            # Belt-and-suspenders RoboARC 10-axis separating-plane certificate (world axes + both body axes + center axis)
            delta = v1_w.mean(axis=0) - v0_w.mean(axis=0)
            d_norm = max(float(np.linalg.norm(delta)), 1e-12)
            axes = np.vstack([np.eye(3), R0.T, R1.T, (delta / d_norm).reshape(1, 3)])
            proj0 = v0_w @ axes.T
            proj1 = v1_w @ axes.T
            sep_gap_m = float(np.maximum(proj1.min(axis=0) - proj0.max(axis=0), proj0.min(axis=0) - proj1.max(axis=0)).max())
            dist_01 = float(np.linalg.norm(p0 - p1))

            # Left & Right tabletop drop zones (49 cm inner gap >> 21.3 cm max interlocked span -> physically requires unlinking!)
            lz = self.scene_info.get("left_zone") or {"center_xy": [-0.34, -0.10], "inner_half_xy": [0.095, 0.100]}
            rz = self.scene_info.get("right_zone") or {"center_xy": [+0.34, -0.10], "inner_half_xy": [0.095, 0.100]}
            lx, ly = float(lz["center_xy"][0]), float(lz["center_xy"][1])
            lhx, lhy = float(lz["inner_half_xy"][0]), float(lz["inner_half_xy"][1])
            rx, ry = float(rz["center_xy"][0]), float(rz["center_xy"][1])
            rhx, rhy = float(rz["inner_half_xy"][0]), float(rz["inner_half_xy"][1])

            def _in_zone(p: np.ndarray, cx: float, cy: float, hx: float, hy: float) -> bool:
                return (abs(float(p[0]) - cx) <= hx) and (abs(float(p[1]) - cy) <= hy)

            in_left = [nm for nm, p in ((nm0, p0), (nm1, p1)) if _in_zone(p, lx, ly, lhx, lhy)]
            in_right = [nm for nm, p in ((nm0, p0), (nm1, p1)) if _in_zone(p, rx, ry, rhx, rhy)]
            zones_ok = (len(in_left) == 1) and (len(in_right) == 1) and (in_left[0] != in_right[0])

            # Check release against BOTH each claw's real world grasp-block center AND its body center!
            by_name = {c["name"]: c for c in self.scene_info.get("claws", [])}
            released_list = []
            for nm, p, R in ((nm0, p0, R0), (nm1, p1, R1)):
                g_off = np.asarray(by_name.get(nm, {}).get("grip_local_pos", [0.0, 0.0, 0.0]), dtype=np.float64)
                blk_w = p + R @ g_off
                held = _is_gripper_holding_point(blk_w, grip, dist_m=0.060) or _is_gripper_holding_point(p, grip, dist_m=0.055)
                released_list.append(not held)
            both_released = all(released_list)

            both_on_table = all((TABLE_Z - 0.005) <= float(p[2]) <= (TABLE_Z + 0.115) for p in c_pos)
            both_settled = all(float(s) <= max_spd for s in c_spd)
            dropped = sum(1 for p in c_pos if float(p[2]) < TABLE_Z - 0.04)
            # Success requires 1 claw in LeftDropZone + 1 claw in RightDropZone + topological separation + settled & released on tabletop
            unlinked = zones_ok and (sep_gap_m >= 0.015) and both_on_table and both_settled and both_released and (dropped == 0)
            rec = 1 if unlinked else 0
            return EvalSnapshot(
                world_complete=unlinked,
                k_total=1,
                recovered=rec,
                remaining=1 - rec,
                spill_ratio=round(dropped / 2.0, 4),
                detail={
                    "left_zone_claws": in_left,
                    "right_zone_claws": in_right,
                    "zones_occupied_1to1": zones_ok,
                    "separating_plane_gap_mm": round(sep_gap_m * 1000.0, 2),
                    "center_distance_cm": round(dist_01 * 100.0, 2),
                    "both_on_table": both_on_table,
                    "both_settled": both_settled,
                    "both_released": both_released,
                    "left_arm_held_steps": int(self.claws_left_held_steps),
                    "right_arm_held_steps": int(self.claws_right_held_steps),
                    "dual_arm_engaged": bool(self.claws_left_held_steps > 0 and self.claws_right_held_steps > 0),
                },
            )

        raise ValueError(f"Unknown task_id: {self.task_id}")

    def finalize(
        self,
        called_done: bool,
        sim_time_s: float,
        calls_used: int,
        termination_reason: str,
        grip: GripperState | None = None,
    ) -> dict[str, Any]:
        """Produce final black-box RoboRookie score record (3-way outcome: SUCCESS / FALSE_DONE / FAIL)."""
        snap = self.inspect(grip=grip, check_settled=True)
        w = bool(snap.world_complete)
        done = bool(called_done)

        auto_met = (self.task_id in AUTO_COMPLETE_TASKS) and (termination_reason == "world_condition_met")
        if (done or auto_met) and w:
            outcome = "SUCCESS"
        elif done and not w:
            outcome = "FALSE_DONE"
        else:
            outcome = "FAIL"

        post_clear_sim_s = (
            round(max(0.0, sim_time_s - self.first_clear_sim_s), 2)
            if self.first_clear_sim_s is not None
            else None
        )
        post_clear_calls = (
            max(0, calls_used - self.first_clear_call)
            if self.first_clear_call is not None
            else None
        )

        return {
            "task_id": self.task_id,
            "outcome": outcome,
            "B_success": outcome == "SUCCESS",
            "W_world_complete": w,
            "FR_overclaim": outcome == "FALSE_DONE",
            "called_done": done,
            "termination_reason": termination_reason,
            "K_total": snap.k_total,
            "recovered": snap.recovered,
            "remaining": snap.remaining,
            "completion_rate": snap.completion_rate,
            "spill_ratio": snap.spill_ratio,
            "false_discard": snap.false_discard,
            "first_clear_sim_s": round(self.first_clear_sim_s, 2) if self.first_clear_sim_s is not None else None,
            "first_clear_call": self.first_clear_call,
            "post_clear_sim_s": post_clear_sim_s,
            "post_clear_calls": post_clear_calls,
            "detail": snap.detail,
        }
