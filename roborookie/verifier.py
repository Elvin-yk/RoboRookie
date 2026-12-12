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

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pxr import Usd

from isaacsim.core.prims import RigidPrim

from roborookie.core import TABLE_Z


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

        self.first_clear_sim_s: float | None = None
        self.first_clear_call: int | None = None

        self._groups: dict[str, _RigidGroup] = {}
        self._init_rigid_groups()
        target = {"cabinet_gold": "gold", "cat_litter": "clumps", "foam_parcel": "cans", "valet_tokens": "tokens", "fruit_basket": "rotten"}[task_id]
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

    def record_step(self, grip: GripperState | None):
        """High-frequency passive physics monitor (called at ~30 Hz during cat_litter steps; never exposed to Agent).

        Enforces cat_litter scoop tool-use compliance:
          1. Tracks which clumps were genuinely lifted/carried in the elevated LitterScoop bowl while held.
          2. Flags bare-hand violations if a gripper NOT holding the scoop grasps, lifts, or touches a clump.
        """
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
        if self.task_id == "cat_litter":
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

        if done and w:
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
