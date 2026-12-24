#!/usr/bin/env python3
"""Real-PhysX Theoretical Solvability Proof Videos for RoboRookie High-Precision Puzzles.

Runs in Isaac Sim 5.1 with 100% REAL PhysX collisions enabled (PhysX SDF res=256 for
interlocked_claws M-claws; exact 25 compound ColBoxes for 2.0x luban_lock) and drives
target objects EXCLUSIVELY via velocity-servo control (NEVER teleporting set_world_poses
during motion, NEVER disabling collisions!).

Outputs for each task:
  - <task>_solvable_proof.mp4       (1280x540 Hero + Close-Up side-by-side video)
  - <task>_proof_filmstrip.jpg      (6-tile keyframe summary)
  - <task>_proof_report.json        (BlackBoxVerifier outcome + max tracking error)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True, choices=["interlocked_claws", "luban_lock"])
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out_dir", type=str, default="/tmp/hp_proof")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import carb.settings
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from roborookie.core import TABLE_Z
from roborookie.domestic_env import CUSTOM_USD
from roborookie.scenes.interlocked_claws import build_interlocked_claws_scene
from roborookie.scenes.luban_lock import build_luban_lock_scene
from roborookie.verifier import BlackBoxVerifier

settings = carb.settings.get_settings()
settings.set("/rtx/rendermode", "RayTracedLighting")
settings.set("/rtx/ambientOcclusion/enabled", True)
settings.set("/rtx/reflections/enabled", True)
settings.set("/rtx/directLighting/sampledLighting/enabled", True)


def _rot_xyz_deg(rx: float, ry: float, rz: float) -> np.ndarray:
    rx, ry, rz = math.radians(rx), math.radians(ry), math.radians(rz)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n > 1e-12:
        q = q / n
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        out = q0 + t * (q1 - q0)
        return out / np.linalg.norm(out)
    th0 = math.acos(min(1.0, max(-1.0, dot)))
    th = th0 * t
    s0 = math.sin(th0 - th) / math.sin(th0)
    s1 = math.sin(th) / math.sin(th0)
    out = s0 * q0 + s1 * q1
    return out / np.linalg.norm(out)


def _rot_err_vec(q_cur: np.ndarray, q_tgt: np.ndarray) -> np.ndarray:
    """World-frame angular error vector (rad) rotating q_cur -> q_tgt."""
    qc = q_cur / np.linalg.norm(q_cur)
    qt = q_tgt / np.linalg.norm(q_tgt)
    if float(np.dot(qc, qt)) < 0.0:
        qt = -qt
    qe = _quat_mul(qt, _quat_conj(qc))
    if qe[0] < 0.0:
        qe = -qe
    sin_half = float(np.linalg.norm(qe[1:]))
    if sin_half < 1e-7:
        return np.zeros(3, dtype=np.float64)
    ang = 2.0 * math.atan2(sin_half, float(qe[0]))
    return (ang / sin_half) * qe[1:]


class ProofRecorder:
    def __init__(self, env, title: str):
        self.env = env
        self.title = title
        self.frames: list[np.ndarray] = []

    def capture(self, banner: str):
        self.env.sim.render()
        self.env.cam_hero.update(dt=1.0 / 60.0)
        self.env.cam_closeup.update(dt=1.0 / 60.0)
        h = cv2.resize(self.env.read_rgb(self.env.cam_hero), (640, 360), interpolation=cv2.INTER_AREA)
        c = cv2.resize(self.env.read_rgb(self.env.cam_closeup), (640, 360), interpolation=cv2.INTER_AREA)
        comb = np.concatenate([h, c], axis=1)  # 1280 x 360
        bar = np.full((44, 1280, 3), (20, 22, 26), dtype=np.uint8)
        frame = np.concatenate([bar, comb], axis=0)  # 1280 x 404
        im = Image.fromarray(frame)
        dr = ImageDraw.Draw(im)
        dr.text((14, 14), f"{self.title}  |  {banner}", fill=(242, 244, 248))
        dr.text((14, 52), "Hero 3/4 View", fill=(250, 225, 130))
        dr.text((654, 52), "Macro Close-Up (Real PhysX Collisions ON)", fill=(150, 228, 255))
        self.frames.append(np.asarray(im))

    def save(self, out_dir: Path, prefix: str, fps: int = 24):
        out_dir.mkdir(parents=True, exist_ok=True)
        mp4_path = out_dir / f"{prefix}_solvable_proof.mp4"
        h, w = self.frames[0].shape[:2]
        # Ensure H264-friendly even dimensions
        writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for f in self.frames:
            writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        writer.release()

        # Re-encode to H.264 via ffmpeg if available for universal browser/app playback
        h264_path = out_dir / f"{prefix}_solvable_proof_h264.mp4"
        rc = os.system(f"ffmpeg -y -loglevel error -i '{mp4_path}' -c:v libx264 -pix_fmt yuv420p -crf 21 '{h264_path}'")
        if rc == 0 and h264_path.exists():
            os.replace(h264_path, mp4_path)

        idxs = np.linspace(0, len(self.frames) - 1, min(6, len(self.frames))).astype(int)
        rows = []
        for r in range(0, len(idxs), 3):
            tiles = [cv2.resize(self.frames[i], (520, int(520 * h / w))) for i in idxs[r:r + 3]]
            while len(tiles) < 3:
                tiles.append(np.zeros_like(tiles[0]))
            rows.append(np.concatenate(tiles, axis=1))
        strip = np.concatenate(rows, axis=0)
        strip_path = out_dir / f"{prefix}_proof_filmstrip.jpg"
        Image.fromarray(strip).save(strip_path, quality=92)
        print(f"[PROOF SAVED] {len(self.frames)} frames -> {mp4_path} & {strip_path}", flush=True)


def prove_interlocked_claws(seed: int, out_dir: Path) -> dict:
    """Real-PhysX SDF (res=256) gravity-compensated velocity-servo solvability proof for M-Shaped Interlocked Claws."""
    env, info = build_interlocked_claws_scene(seed=seed, demo_reveal=False)
    ver = BlackBoxVerifier("interlocked_claws", env.stage, info)
    sim = env.sim
    rp = ver._groups["claws"].rp
    idx = {p.split("/")[-1]: i for i, p in enumerate(rp.prim_paths)}
    i0, i1 = idx["Claw_0"], idx["Claw_1"]
    dev = rp.get_world_poses()[0].device

    meta = json.loads((CUSTOM_USD / info["meta_file"]).read_text(encoding="utf-8"))
    waypoints = meta["unlink_clean"]["waypoints"]
    dt = 1.0 / 60.0
    g_comp = np.array([0.0, 0.0, 9.81 * dt], dtype=np.float64)

    mx, my = info["pair_center_xy"]
    # Frame both Hero and Macro Close-Up cameras so the entire tabletop -> mid-air weave -> desk settle stays dead-center!
    env.cam_hero.set_world_poses_from_view(
        torch.tensor([[-0.04, -0.78, TABLE_Z + 0.50]], device="cuda:0"),
        torch.tensor([[mx, my, TABLE_Z + 0.135]], device="cuda:0"),
    )
    env.cam_closeup.set_world_poses_from_view(
        torch.tensor([[mx - 0.12, my - 0.50, TABLE_Z + 0.31]], device="cuda:0"),
        torch.tensor([[mx, my, TABLE_Z + 0.150]], device="cuda:0"),
    )

    snap0 = ver.inspect(grip=None, check_settled=True)
    rec = ProofRecorder(env, f"Interlocked M-Claws (MIT RoboARC Geometry, PhysX SDF-256)")
    for _ in range(10):
        rec.capture(f"Initial Interlocked State (Settled on Desk, sep_gap={snap0.detail['separating_plane_gap_mm']}mm)")

    def get_pq():
        pos_t, quat_t = rp.get_world_poses()
        return (
            pos_t.detach().cpu().numpy().astype(np.float64),
            quat_t.detach().cpu().numpy().astype(np.float64),
        )

    def servo_pair(
        p0_tgt: np.ndarray,
        q0_tgt: np.ndarray,
        p1_tgt: np.ndarray,
        q1_tgt: np.ndarray,
        steps: int,
        banner: str,
        cap_every: int = 3,
        max_v: float = 0.35,
        max_w: float = 3.2,
    ) -> float:
        p_init, q_init = get_pq()
        p0_s, q0_s = p_init[i0].copy(), q_init[i0].copy()
        p1_s, q1_s = p_init[i1].copy(), q_init[i1].copy()
        p0_prev, q0_prev = p0_s.copy(), q0_s.copy()
        p1_prev, q1_prev = p1_s.copy(), q1_s.copy()
        max_err_mm = 0.0
        for s in range(1, steps + 1):
            u = s / float(steps)
            u_s = 0.5 - 0.5 * math.cos(math.pi * u)
            p0_d = p0_s + u_s * (p0_tgt - p0_s)
            p1_d = p1_s + u_s * (p1_tgt - p1_s)
            q0_d = _quat_slerp(q0_s, q0_tgt, u_s)
            q1_d = _quat_slerp(q1_s, q1_tgt, u_s)

            v0_ff = (p0_d - p0_prev) / dt
            v1_ff = (p1_d - p1_prev) / dt
            w0_ff = _rot_err_vec(q0_prev, q0_d) / dt
            w1_ff = _rot_err_vec(q1_prev, q1_d) / dt

            pc, qc = get_pq()
            v0 = np.clip(v0_ff + 18.0 * (p0_d - pc[i0]) + g_comp, -max_v, max_v)
            v1 = np.clip(v1_ff + 18.0 * (p1_d - pc[i1]) + g_comp, -max_v, max_v)
            w0 = np.clip(w0_ff + 16.0 * _rot_err_vec(qc[i0], q0_d), -max_w, max_w)
            w1 = np.clip(w1_ff + 16.0 * _rot_err_vec(qc[i1], q1_d), -max_w, max_w)

            vels = torch.zeros((len(rp.prim_paths), 6), dtype=torch.float32, device=dev)
            vels[i0, 0:3] = torch.tensor(v0, dtype=torch.float32, device=dev)
            vels[i0, 3:6] = torch.tensor(w0, dtype=torch.float32, device=dev)
            vels[i1, 0:3] = torch.tensor(v1, dtype=torch.float32, device=dev)
            vels[i1, 3:6] = torch.tensor(w1, dtype=torch.float32, device=dev)
            rp.set_velocities(vels)
            sim.step(render=False)

            p0_prev, q0_prev = p0_d, q0_d
            p1_prev, q1_prev = p1_d, q1_d
            pc2, _ = get_pq()
            err = max(float(np.linalg.norm(pc2[i0] - p0_d)), float(np.linalg.norm(pc2[i1] - p1_d))) * 1000.0
            max_err_mm = max(max_err_mm, err)
            if s % cap_every == 0 or s == steps:
                rec.capture(f"{banner}  (err={err:.1f}mm)")
        return round(max_err_mm, 2)

    ctr_lift = np.array([mx, my, TABLE_Z + 0.205], dtype=np.float64)
    q0_init = np.asarray(info["claws"][0]["init_quat_wxyz"], dtype=np.float64)
    q1_init = np.asarray(info["claws"][1]["init_quat_wxyz"], dtype=np.float64)
    R0_lift = _quat_to_rotmat(q0_init)

    def wp_poses(wp: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pos_rel = np.asarray(wp["pos_rel"], dtype=np.float64)
        R_rel = _quat_to_rotmat(np.asarray(wp["quat_rel_wxyz"], dtype=np.float64))
        dp = R0_lift @ pos_rel
        p0 = ctr_lift - 0.5 * dp
        p1 = ctr_lift + 0.5 * dp
        R1 = R0_lift @ R_rel
        return p0, q0_init.copy(), p1, _rotmat_to_quat_wxyz(R1)

    errs: dict[str, float] = {}
    # Step 1: Lift straight up off wooden tabletop while preserving interlocked pose!
    p0_0, q0_0, p1_0, q1_0 = wp_poses(waypoints[0])
    errs["lift"] = servo_pair(
        p0_0, q0_0, p1_0, q1_0,
        steps=60, banner="Step 1: Lift Interlocked M-Claws Off Tabletop", max_v=0.45,
    )

    # Step 2: Replay all FCL-verified zero-collision 3D unlinking waypoints under 100% real PhysX SDF!
    prev_p = np.asarray(waypoints[0]["pos_rel"], dtype=np.float64)
    prev_q = np.asarray(waypoints[0]["quat_rel_wxyz"], dtype=np.float64)
    n_wps = len(waypoints) - 1
    for wi in range(1, len(waypoints)):
        wp = waypoints[wi]
        p0_w, q0_w, p1_w, q1_w = wp_poses(wp)
        cur_p = np.asarray(wp["pos_rel"], dtype=np.float64)
        cur_q = np.asarray(wp["quat_rel_wxyz"], dtype=np.float64)
        dp_m = float(np.linalg.norm(cur_p - prev_p))
        dr_r = float(np.linalg.norm(_rot_err_vec(prev_q, cur_q)))
        n_st = max(24, min(72, int(round(max(dp_m / 0.0022, dr_r / 0.032)))))
        stage_lbl = (
            f"Step 2: 3D Unlinking Weave ({wi}/{n_wps}, gap={wp['sep_gap_mm']:+.0f}mm)"
            if wp["sep_gap_mm"] < 15.0
            else f"Step 3: Unlinked Clear Separation ({wi}/{n_wps}, gap={wp['sep_gap_mm']:+.0f}mm)"
        )
        errs[f"wp_{wi:02d}"] = servo_pair(
            p0_w, q0_w, p1_w, q1_w,
            steps=n_st, banner=stage_lbl, cap_every=3, max_v=0.30, max_w=2.8,
        )
        prev_p, prev_q = cur_p, cur_q

    # Step 3: Move each unlinked claw over its dedicated left/right tabletop drop zone and lower gently onto desk!
    z0_tab = float(info["claws"][0]["init_xyz"][2])
    z1_tab = float(info["claws"][1]["init_xyz"][2])
    lx, ly = info["left_zone"]["center_xy"]
    rx, ry = info["right_zone"]["center_xy"]
    errs["separate"] = servo_pair(
        np.array([lx, ly, TABLE_Z + 0.16]), q0_init,
        np.array([rx, ry, TABLE_Z + 0.16]), q1_init,
        steps=65, banner="Step 4: Move Unlinked M-Claws Over Left & Right Drop Zones",
    )
    errs["lower"] = servo_pair(
        np.array([lx, ly, z0_tab + 0.006]), q0_init,
        np.array([rx, ry, z1_tab + 0.006]), q1_init,
        steps=40, banner="Step 5: Lower Unlinked M-Claws into Left & Right Drop Zones",
    )

    # Step 4: Release completely to pure gravity & verify BlackBoxVerifier!
    rp.set_velocities(torch.zeros((len(rp.prim_paths), 6), dtype=torch.float32, device=dev))
    for s in range(80):
        sim.step(render=False)
        if s % 4 == 0:
            rec.capture("Settled Under Pure Gravity (Completely Unlinked!)")

    snap = ver.inspect(grip=None, check_settled=True)
    for _ in range(14):
        rec.capture(
            f"VERIFIED: world_complete={snap.world_complete} | "
            f"sep_gap={snap.detail['separating_plane_gap_mm']}mm | dist={snap.detail['center_distance_cm']}cm"
        )

    rec.save(out_dir, "mclaw_unlink")
    rep = {
        "task_id": "interlocked_claws",
        "world_complete": snap.world_complete,
        "initial_sep_gap_mm": snap0.detail["separating_plane_gap_mm"],
        "final_detail": snap.detail,
        "max_servo_errs_mm": errs,
        "peak_servo_err_mm": max(errs.values()) if errs else 0.0,
    }
    (out_dir / "mclaw_proof_report.json").write_text(json.dumps(rep, indent=2))
    print("[MCLAW PROOF REPORT]", json.dumps(rep), flush=True)
    return rep


def prove_luban_lock(seed: int, out_dir: Path) -> dict:
    """Real-PhysX (25 compound ColBoxes) velocity-servo full Disassemble -> Reassemble proof for 2.0x Luban Lock."""
    env, info = build_luban_lock_scene(seed=seed, demo_reveal=False)
    ver = BlackBoxVerifier("luban_lock", env.stage, info)
    sim = env.sim
    rp = ver._groups["bars"].rp
    idx_by_bid = {int(p.split("_")[-1]): i for i, p in enumerate(rp.prim_paths)}
    dev = rp.get_world_poses()[0].device
    n_bars = len(rp.prim_paths)

    init_pos = {int(b["id"]): np.array(b["init_xyz"], dtype=np.float64) for b in info["bars"]}
    yaw_deg = float(info["lock_yaw_deg"])
    R_lock = _rot_xyz_deg(0.0, 0.0, yaw_deg)
    q_lock = _rotmat_to_quat_wxyz(R_lock)
    q_flat_z = _rotmat_to_quat_wxyz(R_lock @ _rot_xyz_deg(0.0, 90.0, 0.0))

    rec = ProofRecorder(env, "2.0x Mat-Free Luban Lock (Full Disassemble -> Reassemble Proof)")
    for _ in range(8):
        rec.capture("Initial Assembled 6-Piece Luban Lock on Wooden Tabletop")

    def get_pq():
        pos_t, quat_t = rp.get_world_poses()
        return (
            pos_t.detach().cpu().numpy().astype(np.float64),
            quat_t.detach().cpu().numpy().astype(np.float64),
        )

    def servo_bar(
        bid: int,
        p_tgt: np.ndarray,
        q_tgt: np.ndarray,
        steps: int,
        banner: str,
        hold_bids: list[int],
        cap_every: int = 3,
        max_v: float = 0.40,
        max_w: float = 4.5,
        exact_holds: bool = False,
    ) -> float:
        pc0, qc0 = get_pq()
        ib = idx_by_bid[bid]
        p0, q0 = pc0[ib].copy(), qc0[ib].copy()
        if exact_holds:
            hold_targets = {hb: (init_pos[hb].copy(), q_lock.copy()) for hb in hold_bids}
        else:
            hold_targets = {hb: (pc0[idx_by_bid[hb]].copy(), qc0[idx_by_bid[hb]].copy()) for hb in hold_bids}
        dt = 1.0 / 60.0
        g_comp = np.array([0.0, 0.0, 9.81 * dt], dtype=np.float64)
        pd_prev = p0.copy()
        max_err_mm = 0.0
        for s in range(1, steps + 1):
            u = s / float(steps)
            u_s = 0.5 - 0.5 * math.cos(math.pi * u)
            pd = p0 + u_s * (p_tgt - p0)
            v_ff = (pd - pd_prev) / dt
            pd_prev = pd.copy()
            qd = _quat_slerp(q0, q_tgt, u_s)

            pc, qc = get_pq()
            vels = rp.get_velocities().clone()
            # Keep held/stabilized bars steady (gravity-compensated, like a second hand / fixture)
            for hb, (hp, hq) in hold_targets.items():
                ih = idx_by_bid[hb]
                vh = np.clip(32.0 * (hp - pc[ih]) + g_comp, -0.25, 0.25)
                wh = np.clip(24.0 * _rot_err_vec(qc[ih], hq), -3.0, 3.0)
                vels[ih, 0:3] = torch.tensor(vh, dtype=torch.float32, device=dev)
                vels[ih, 3:6] = torch.tensor(wh, dtype=torch.float32, device=dev)

            vb = np.clip(v_ff + 32.0 * (pd - pc[ib]) + g_comp, -max_v, max_v)
            wb = np.clip(24.0 * _rot_err_vec(qc[ib], qd), -max_w, max_w)
            vels[ib, 0:3] = torch.tensor(vb, dtype=torch.float32, device=dev)
            vels[ib, 3:6] = torch.tensor(wb, dtype=torch.float32, device=dev)
            rp.set_velocities(vels)
            sim.step(render=False)

            if s % 4 == 0:
                ver.record_step(None)

            pc2, _ = get_pq()
            err = float(np.linalg.norm(pc2[ib] - pd)) * 1000.0
            max_err_mm = max(max_err_mm, err)
            if s % cap_every == 0 or s == steps:
                rec.capture(f"{banner}  (err={err:.1f}mm)")
        return round(max_err_mm, 2)

    def loc_shift(bid: int, d_local: tuple[float, float, float]) -> np.ndarray:
        return init_pos[bid] + R_lock @ np.array(d_local, dtype=np.float64)

    # Neat tabletop staging slots for all 6 disassembled bars (well within ARX X5 workspace!)
    mx, my = info["mat_center_xy"]
    lay_z = TABLE_Z + 0.025
    # Lay bars cleanly separated (oriented along Y or X so zero overlap!)
    q_along_y = _rotmat_to_quat_wxyz(_rot_xyz_deg(0.0, 0.0, 0.0))
    q_x_to_y = _rotmat_to_quat_wxyz(_rot_xyz_deg(0.0, 0.0, 90.0))
    q_z_to_y = _rotmat_to_quat_wxyz(_rot_xyz_deg(90.0, 0.0, 0.0))
    lay_q = {1: q_x_to_y, 2: q_z_to_y, 3: q_x_to_y, 4: q_along_y, 5: q_z_to_y, 6: q_along_y}
    lay_xy = {
        6: (mx + 0.24, my - 0.04),
        5: (mx + 0.16, my - 0.04),
        1: (mx - 0.24, my - 0.04),
        4: (mx - 0.16, my - 0.04),
        3: (mx + 0.08, my - 0.04),
        2: (mx - 0.08, my - 0.04),
    }

    errs = {}
    # === PHASE 1: FULL DISASSEMBLY (Mathematically verified +1.400mm swept clearance: 6 -> 5 -> 1 -> 4 -> 3 -> 2) ===
    disasm_plan = [
        (6, (0.0, -0.260, 0.0), [1, 2, 3, 4, 5], "Phase 1 [1/6]: Slide Out Rosewood Key Bar (Bar 6)"),
        (5, (+0.160, 0.0, 0.0), [1, 2, 3, 4],    "Phase 1 [2/6]: Slide Out SmokedWalnut (Bar 5)"),
        (1, (0.0, +0.160, 0.0), [2, 3, 4],       "Phase 1 [3/6]: Slide Out Cherry (Bar 1)"),
        (4, (-0.160, 0.0, 0.0), [2, 3],          "Phase 1 [4/6]: Slide Out Maple (Bar 4)"),
        (3, (0.0, +0.160, 0.0), [2],             "Phase 1 [5/6]: Slide Out HoneyOak (Bar 3)"),
        (2, (0.0, 0.0, +0.080), [],              "Phase 1 [6/6]: Lay Down Walnut (Bar 2)"),
    ]
    z_high = TABLE_Z + 0.40
    for bid, d_ext, holds, lbl in disasm_plan:
        p_ext = loc_shift(bid, d_ext)
        errs[f"dis_ext_{bid}"] = servo_bar(bid, p_ext, q_lock, steps=44, banner=lbl, hold_bids=holds, max_v=0.35, exact_holds=True)
        # Lift high above standing lock (z=+0.40m), fly cleanly to staging slot, then lower flat!
        sx, sy = lay_xy[bid]
        errs[f"dis_up_{bid}"]  = servo_bar(bid, np.array([p_ext[0], p_ext[1], z_high]), q_lock, steps=30, banner=lbl, hold_bids=holds, max_v=0.60, exact_holds=True)
        errs[f"dis_mov_{bid}"] = servo_bar(bid, np.array([sx, sy, z_high]), lay_q[bid], steps=32, banner=lbl, hold_bids=holds, max_v=0.60, exact_holds=True)
        errs[f"dis_put_{bid}"] = servo_bar(bid, np.array([sx, sy, lay_z]), lay_q[bid], steps=30, banner=lbl, hold_bids=holds, max_v=0.60, exact_holds=True)

    # Settle all 6 separated bars on the wooden desk & verify Phase 1 latch!
    rp.set_velocities(torch.zeros((n_bars, 6), dtype=torch.float32, device=dev))
    for s in range(30):
        sim.step(render=False)
        ver.record_step(None)
        if s % 5 == 0:
            rec.capture("Phase 1 COMPLETE: All 6 Bars Disassembled on Wooden Tabletop!")
    snap_mid = ver.inspect(grip=None, check_settled=True)
    print("[LUBAN MID CHECK]", snap_mid.detail["phase1_disassembled"], snap_mid.detail["max_disassembly_peer_mm"], flush=True)

    # === PHASE 2: FULL REASSEMBLY (Exact +1.400mm Swept-Clearance Reverse Order: 2 -> 3 -> 4 -> 1 -> 5 -> 6!) ===
    reasm_plan = [
        (2, (0.0, 0.0, +0.080), [],              "Phase 2 [1/6]: Stand Walnut Base (Bar 2)"),
        (3, (0.0, +0.160, 0.0), [2],             "Phase 2 [2/6]: Slide In HoneyOak (Bar 3)"),
        (4, (-0.160, 0.0, 0.0), [2, 3],          "Phase 2 [3/6]: Slide In Maple (Bar 4)"),
        (1, (0.0, +0.160, 0.0), [2, 3, 4],       "Phase 2 [4/6]: Slide In Cherry (Bar 1)"),
        (5, (+0.160, 0.0, 0.0), [1, 2, 3, 4],    "Phase 2 [5/6]: Slide In SmokedWalnut (Bar 5)"),
        (6, (0.0, -0.260, 0.0), [1, 2, 3, 4, 5], "Phase 2 [6/6]: Insert Rosewood Key Bar (Bar 6) -> LOCK!"),
    ]
    for bid, d_pre, holds, lbl in reasm_plan:
        p_pre = loc_shift(bid, d_pre)
        p_asm = init_pos[bid]
        # Lift high above standing lock -> fly over p_pre -> descend vertically to p_pre -> slide straight into notch!
        pc_now, _ = get_pq()
        p_up = np.array([pc_now[idx_by_bid[bid]][0], pc_now[idx_by_bid[bid]][1], z_high], dtype=np.float64)
        p_over = np.array([p_pre[0], p_pre[1], z_high], dtype=np.float64)
        errs[f"asm_up_{bid}"]   = servo_bar(bid, p_up, q_lock, steps=34, banner=lbl, hold_bids=holds, max_v=0.60, exact_holds=True)
        errs[f"asm_over_{bid}"] = servo_bar(bid, p_over, q_lock, steps=30, banner=lbl, hold_bids=holds, max_v=0.60, exact_holds=True)
        errs[f"asm_pre_{bid}"]  = servo_bar(bid, p_pre, q_lock, steps=32, banner=lbl, hold_bids=holds, max_v=0.60, exact_holds=True)
        errs[f"asm_in_{bid}"]   = servo_bar(bid, p_asm, q_lock, steps=54, banner=lbl, hold_bids=holds, max_v=0.32, exact_holds=True)

    # Release ALL 6 bars to pure PhysX gravity & verify BlackBoxVerifier!
    rp.set_velocities(torch.zeros((n_bars, 6), dtype=torch.float32, device=dev))
    for s in range(60):
        sim.step(render=False)
        if s % 4 == 0:
            rec.capture("Phase 2 COMPLETE: Released to Pure Gravity (Interlocked!)")

    snap_fin = ver.inspect(grip=None, check_settled=True)
    for _ in range(14):
        rec.capture(
            f"VERIFIED: world_complete={snap_fin.world_complete} | "
            f"phase1={snap_fin.detail['phase1_disassembled']} | err={snap_fin.detail['max_reassembly_err_mm']}mm"
        )

    rec.save(out_dir, "luban_disasm_reasm")
    rep = {
        "task_id": "luban_lock",
        "world_complete": snap_fin.world_complete,
        "phase1_disassembled": snap_fin.detail["phase1_disassembled"],
        "max_disassembly_peer_mm": snap_fin.detail["max_disassembly_peer_mm"],
        "phase2_reassembled": snap_fin.detail["phase2_reassembled"],
        "max_reassembly_err_mm": snap_fin.detail["max_reassembly_err_mm"],
        "bars_off_table": snap_fin.detail["bars_off_table"],
        "max_servo_errs_mm": errs,
    }
    (out_dir / "luban_proof_report.json").write_text(json.dumps(rep, indent=2))
    print("[LUBAN PROOF REPORT]", json.dumps(rep), flush=True)
    return rep


def main():
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.task == "interlocked_claws":
        prove_interlocked_claws(args.seed, out_dir)
    else:
        prove_luban_lock(args.seed, out_dir)
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        os._exit(1)
