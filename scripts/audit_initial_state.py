"""Check the first playable frame (t=0) and repeat after two seconds with idle arms for any RoboRookie task."""
import argparse
import os
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument(
    "--task",
    default="fruit_basket",
    choices=[
        "cabinet_gold",
        "cat_litter",
        "foam_parcel",
        "valet_tokens",
        "fruit_basket",
        "luban_lock",
        "interlocked_claws",
    ],
)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", type=Path)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roborookie.agent_env import RoboRookieAgentEnv
from roborookie.core import PHYSICS_DT, TABLE_Z


def _read_group(env, key):
    grp = env.verifier._groups[key]
    if grp.rp is None:
        return [], np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return grp.positions_and_speeds()


def check_cabinet_gold(env, prev=None):
    info = env.scene_info
    cab_y0 = float(info.get("drawer_closed_y", 0.066))
    _, d_pos, d_spd = _read_group(env, "drawers")
    _, g_pos, g_spd = _read_group(env, "gold")
    max_open_mm = float(np.max(np.abs(cab_y0 - d_pos[:, 1])) * 1000.0)
    max_spd_mm = float(max(d_spd.max(initial=0.0), g_spd.max(initial=0.0)) * 1000.0)
    min_g_z = float(g_pos[:, 2].min()) if len(g_pos) else TABLE_Z + 0.05
    print(f"[cabinet_gold seed={env.seed} t={env.sim_time_s:.2f}] drawers={len(d_pos)} gold={len(g_pos)} "
          f"max_open_mm={max_open_mm:.2f} min_gold_z={min_g_z:.4f} max_spd_mm_s={max_spd_mm:.2f}", flush=True)
    assert max_open_mm <= 6.0, f"cabinet_gold drawer drifted open at idle: {max_open_mm:.2f}mm"
    assert min_g_z >= TABLE_Z + 0.015, f"cabinet_gold gold bar fell below cabinet: {min_g_z:.4f}"
    if prev is not None:
        assert max_spd_mm <= 30.0, f"cabinet_gold unstable velocity after 2s idle: {max_spd_mm:.2f}mm/s"
    return g_pos


def check_cat_litter(env, prev=None):
    info = env.scene_info
    bx, by = info.get("litter_box_center_xy", (-0.10, -0.02))
    _, c_pos, c_spd = _read_group(env, "clumps")
    _, p_pos, p_spd = _read_group(env, "pellets")
    in_c = (np.abs(c_pos[:, 0] - bx) <= 0.210) & (np.abs(c_pos[:, 1] - by) <= 0.160) & (c_pos[:, 2] >= TABLE_Z + 0.012)
    in_p = (np.abs(p_pos[:, 0] - bx) <= 0.217) & (np.abs(p_pos[:, 1] - by) <= 0.167) & (p_pos[:, 2] >= TABLE_Z + 0.010)
    c_out = int(np.sum(~in_c)) if len(c_pos) else 0
    p_out = int(np.sum(~in_p)) if len(p_pos) else 0
    c_spd_mm = float(c_spd.max(initial=0.0) * 1000.0)
    p95_spd_mm = float(np.percentile(p_spd, 95) * 1000.0) if len(p_spd) else 0.0
    drift_mm = float(np.percentile(np.linalg.norm(p_pos - prev, axis=1), 95) * 1000.0) if prev is not None else 0.0
    print(f"[cat_litter seed={env.seed} t={env.sim_time_s:.2f}] clumps={len(c_pos)} (out={c_out}, max_spd={c_spd_mm:.1f}mm/s) "
          f"pellets={len(p_pos)} (out={p_out}, p95_spd={p95_spd_mm:.1f}mm/s, p95_drift={drift_mm:.2f}mm)", flush=True)
    assert c_out == 0, f"cat_litter clumps escaped tub at idle: {c_out}"
    assert p_out == 0, f"cat_litter pellets spilled out of tub at idle: {p_out}/{len(p_pos)}"
    if prev is not None:
        assert c_spd_mm <= 60.0, f"cat_litter clump unstable after 2s idle: {c_spd_mm:.1f}mm/s"
        assert p95_spd_mm <= 150.0 and drift_mm <= 10.0, f"cat_litter litter bed unstable after 2s idle: p95_spd={p95_spd_mm:.1f}mm/s drift={drift_mm:.2f}mm"
    return p_pos


def check_foam_parcel(env, prev=None):
    info = env.scene_info
    bx, by = info.get("shipping_box_center_xy", (-0.07, -0.04))
    _, can_pos, can_spd = _read_group(env, "cans")
    _, f1_pos, f1_spd = _read_group(env, "foam_eps")
    _, f2_pos, f2_spd = _read_group(env, "foam_epe")
    f_pos = np.concatenate([f1_pos, f2_pos], axis=0) if (len(f1_pos) + len(f2_pos)) else np.zeros((0, 3), dtype=np.float32)
    f_spd = np.concatenate([f1_spd, f2_spd], axis=0) if (len(f1_spd) + len(f2_spd)) else np.zeros((0,), dtype=np.float32)
    in_c = (np.abs(can_pos[:, 0] - bx) <= 0.210) & (np.abs(can_pos[:, 1] - by) <= 0.160) & (can_pos[:, 2] >= TABLE_Z)
    in_f = (np.abs(f_pos[:, 0] - bx) <= 0.215) & (np.abs(f_pos[:, 1] - by) <= 0.165) & (f_pos[:, 2] >= TABLE_Z)
    c_out = int(np.sum(~in_c)) if len(can_pos) else 0
    f_out = int(np.sum(~in_f)) if len(f_pos) else 0
    c_spd_mm = float(can_spd.max(initial=0.0) * 1000.0)
    p95_spd_mm = float(np.percentile(f_spd, 95) * 1000.0) if len(f_spd) else 0.0
    drift_mm = float(np.percentile(np.linalg.norm(f_pos - prev, axis=1), 95) * 1000.0) if prev is not None else 0.0
    print(f"[foam_parcel seed={env.seed} t={env.sim_time_s:.2f}] cans={len(can_pos)} (out={c_out}, max_spd={c_spd_mm:.1f}mm/s) "
          f"foam={len(f_pos)} (out={f_out}, p95_spd={p95_spd_mm:.1f}mm/s, p95_drift={drift_mm:.2f}mm)", flush=True)
    assert c_out == 0, f"foam_parcel cans escaped carton at idle: {c_out}"
    assert f_out == 0, f"foam_parcel foam spilled out of carton at idle: {f_out}/{len(f_pos)}"
    if prev is not None:
        assert c_spd_mm <= 60.0, f"foam_parcel can unstable after 2s idle: {c_spd_mm:.1f}mm/s"
        assert p95_spd_mm <= 150.0 and drift_mm <= 10.0, f"foam_parcel foam unstable after 2s idle: p95_spd={p95_spd_mm:.1f}mm/s drift={drift_mm:.2f}mm"
    return f_pos


def check_valet_tokens(env, prev=None):
    info = env.scene_info
    tx, ty = info.get("valet_tray_center_xy", (-0.07, -0.03))
    t_paths, t_pos, t_spd = _read_group(env, "tokens")
    _, c_pos, c_spd = _read_group(env, "clutter")
    in_t = (np.abs(t_pos[:, 0] - tx) <= 0.215) & (np.abs(t_pos[:, 1] - ty) <= 0.155)
    t_out = int(np.sum(~in_t)) if len(t_pos) else 0
    min_rel_z_mm = float((t_pos[:, 2].min() - TABLE_Z) * 1000.0) if len(t_pos) else 15.0
    c_drop = int(np.sum(c_pos[:, 2] < TABLE_Z - 0.02)) if len(c_pos) else 0
    t_spd_mm = float(t_spd.max(initial=0.0) * 1000.0)
    c_p95_mm = float(np.percentile(c_spd, 95) * 1000.0) if len(c_spd) else 0.0
    t_drift_mm = float(np.linalg.norm(t_pos - prev, axis=1).max() * 1000.0) if prev is not None and len(t_pos) else 0.0
    print(f"[valet_tokens seed={env.seed} t={env.sim_time_s:.2f}] tokens={len(t_pos)} (out={t_out}, min_rel_z={min_rel_z_mm:.2f}mm, max_spd={t_spd_mm:.1f}mm/s, drift={t_drift_mm:.2f}mm) "
          f"clutter={len(c_pos)} (dropped={c_drop}, p95_spd={c_p95_mm:.1f}mm/s)", flush=True)
    for pth, xyz in zip(t_paths, t_pos):
        if xyz[2] < TABLE_Z + 0.011:
            print(f"  !! SUNK TOKEN: {pth.split('/')[-1]} z={xyz[2]:.4f} (rel={(xyz[2]-TABLE_Z)*1000:.2f}mm)", flush=True)
    assert t_out == 0, f"valet_tokens tokens escaped tray at idle: {t_out}"
    assert min_rel_z_mm >= 11.5, f"valet_tokens token sunk below felt floor (13mm): {min_rel_z_mm:.2f}mm"
    assert c_drop == 0, f"valet_tokens clutter fell off table at idle: {c_drop}"
    if prev is not None:
        assert t_drift_mm <= 8.0 and c_p95_mm <= 160.0, f"valet_tokens unstable after 2s idle: tok_drift={t_drift_mm:.2f}mm clut_p95={c_p95_mm:.1f}mm/s"
    return t_pos


def _apple_state(env):
    info = env.scene_info
    centers, radii, speeds = [], [], []
    for group in ("good", "rotten"):
        view = env.verifier._groups[group].rp
        if view is None:
            continue
        positions = view.get_world_poses()[0].cpu().numpy()
        vels = view.get_velocities().cpu().numpy()
        centers.extend(positions)
        speeds.extend(np.linalg.norm(vels[:, :3], axis=1))
        radii.extend(info["apple_radii"][path] for path in view.prim_paths)
    assert len(centers) == info["total_apples"] == 12
    return np.array(centers), np.array(radii), np.array(speeds)


def check_fruit_basket(env, prev_centers=None):
    info = env.scene_info
    c, r, spd = _apple_state(env)
    bx, by = info["basket_center_xy"]
    z_rel = c[:, 2] - TABLE_Z
    frac = np.clip((z_rel - 0.030) / 0.090, 0.0, 1.0)
    hx = 0.121 + 0.014 * frac
    hy = 0.092 + 0.012 * frac
    wall_margin_x = hx - np.abs(c[:, 0] - bx) - r * 0.85
    wall_margin_y = hy - np.abs(c[:, 1] - by) - r * 0.85
    min_wall_mm = float(min(wall_margin_x.min(), wall_margin_y.min()) * 1000.0)
    min_floor_mm = float((z_rel - r - 0.005).min() * 1000.0)
    drift_mm = float(np.linalg.norm(c - prev_centers, axis=1).max() * 1000.0) if prev_centers is not None else 0.0
    max_spd_mm = float(spd.max() * 1000.0)
    print(f"[fruit_basket seed={env.seed} t={env.sim_time_s:.2f}] fruit={len(c)} "
          f"min_wall_mm={min_wall_mm:.2f} min_floor_mm={min_floor_mm:.2f} "
          f"max_spd_mm_s={max_spd_mm:.2f} max_drift_mm={drift_mm:.2f}", flush=True)
    assert min_wall_mm >= -2.0, f"Apple outside flared basket wall: {min_wall_mm:.2f}mm"
    assert min_floor_mm >= 0.0, f"Apple below woven basket floor: {min_floor_mm:.2f}mm"
    if prev_centers is not None:
        assert max_spd_mm <= 50.0, f"Unstable velocity after 2s idle: {max_spd_mm:.2f}mm/s"
    return c


def check_luban_lock(env, prev=None):
    _, b_pos, b_spd = _read_group(env, "bars")
    assert len(b_pos) == 6, f"luban_lock expected 6 bars, got {len(b_pos)}"
    snap = env.verifier.inspect(grip=None, check_settled=True)
    max_spd_mm = float(b_spd.max(initial=0.0) * 1000.0)
    drift_mm = float(np.linalg.norm(b_pos - prev, axis=1).max() * 1000.0) if prev is not None else 0.0
    min_z = float(b_pos[:, 2].min())
    print(
        f"[luban_lock seed={env.seed} t={env.sim_time_s:.2f}] bars={len(b_pos)} "
        f"min_z={min_z:.4f} max_spd={max_spd_mm:.2f}mm/s drift={drift_mm:.2f}mm world_complete={snap.world_complete}",
        flush=True,
    )
    assert not snap.world_complete, "luban_lock must not start complete at t=0"
    assert min_z >= TABLE_Z - 0.005, f"luban_lock bar fell below tabletop: {min_z:.4f}"
    if prev is not None:
        assert max_spd_mm <= 40.0 and drift_mm <= 8.0, f"luban_lock unstable after 2s idle: spd={max_spd_mm:.2f} drift={drift_mm:.2f}"
    return b_pos


def check_interlocked_claws(env, prev=None):
    _, c_pos, c_spd = _read_group(env, "claws")
    assert len(c_pos) == 2, f"interlocked_claws expected 2 claws, got {len(c_pos)}"
    snap = env.verifier.inspect(grip=None, check_settled=True)
    max_spd_mm = float(c_spd.max(initial=0.0) * 1000.0)
    drift_mm = float(np.linalg.norm(c_pos - prev, axis=1).max() * 1000.0) if prev is not None else 0.0
    sep_mm = snap.detail.get("separating_plane_gap_mm")
    print(
        f"[interlocked_claws seed={env.seed} t={env.sim_time_s:.2f}] claws={len(c_pos)} "
        f"sep_gap={sep_mm}mm max_spd={max_spd_mm:.2f}mm/s drift={drift_mm:.2f}mm world_complete={snap.world_complete}",
        flush=True,
    )
    assert not snap.world_complete, "interlocked_claws must not start complete at t=0"
    assert sep_mm is not None and sep_mm < 0.0, f"interlocked_claws not interlocked at t=0: sep_gap={sep_mm}mm"
    if prev is not None:
        assert max_spd_mm <= 40.0 and drift_mm <= 8.0, f"interlocked_claws unstable after 2s idle: spd={max_spd_mm:.2f} drift={drift_mm:.2f}"
    return c_pos


CHECKERS = {
    "cabinet_gold": check_cabinet_gold,
    "cat_litter": check_cat_litter,
    "foam_parcel": check_foam_parcel,
    "valet_tokens": check_valet_tokens,
    "fruit_basket": check_fruit_basket,
    "luban_lock": check_luban_lock,
    "interlocked_claws": check_interlocked_claws,
}


def main():
    task = args.task
    env = RoboRookieAgentEnv(task, seed=args.seed, out_dir=args.out or f"/tmp/{task.lower()}-audit", record_video=False)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for name in ("head", "closeup"):
            cam = getattr(env.env, "cam_" + name)
            Image.fromarray(env.env.read_rgb(cam)).save(args.out / f"{task}_seed{args.seed}_{name}.jpg", quality=95)
    checker = CHECKERS[task]
    c0 = checker(env)
    for _ in range(round(2.0 / PHYSICS_DT)):
        env.env.ik_l.hold_current()
        env.env.ik_r.hold_current()
        env._step_physics()
    checker(env, c0)
    print(f"[{task} seed={args.seed}] INITIAL-STATE & 2s-IDLE AUDIT PASSED!", flush=True)


try:
    main()
except Exception:
    traceback.print_exc()
    os._exit(1)
os._exit(0)
