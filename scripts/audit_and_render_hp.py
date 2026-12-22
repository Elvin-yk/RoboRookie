#!/usr/bin/env python3
"""Single-boot Physics Settling Audit + RTX PathTracing Multi-View Render for High-Precision Tasks."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True, choices=["luban_lock", "interlocked_claws"])
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out_dir", type=str, default="/tmp/hp_out")
parser.add_argument("--demo_reveal", action="store_true")
parser.add_argument("--pathtrace", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import carb.settings
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Usd, UsdGeom

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from roborookie.scenes import SCENE_BUILDERS
from roborookie.verifier import BlackBoxVerifier


def _get_font(size: int):
    for fp in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def compose_sheet(task_id: str, tag: str, hero: np.ndarray, head: np.ndarray, closeup: np.ndarray, lw: np.ndarray, rw: np.ndarray, render_label: str = "RTX RayTracedLighting") -> Image.Image:
    pad, hdr_h, lbl_h = 12, 46, 26
    top_w, top_h = 800, 450
    bot_w, bot_h = 528, 396
    total_w = max(pad * 3 + top_w * 2, pad * 4 + bot_w * 3)
    total_h = hdr_h + (lbl_h + top_h) + pad + (lbl_h + bot_h) + pad
    sheet = Image.new("RGB", (total_w, total_h), (18, 20, 24))
    dr = ImageDraw.Draw(sheet)
    dr.text((pad, 10), f"RoboRookie {task_id} ({tag}) — Native Aspect-Ratio Audit ({render_label})", fill=(242, 244, 248), font=_get_font(22))
    f_lbl = _get_font(15)
    top_x0 = (total_w - (top_w * 2 + pad)) // 2
    y_top = hdr_h
    for idx, (label, img) in enumerate([
        ("1. Hero 3/4 Domestic Overview (1280x720, native 16:9)", hero),
        ("2. Macro Close-Up (1280x720, native 16:9)", closeup),
    ]):
        x = top_x0 + idx * (top_w + pad)
        dr.rectangle([x, y_top, x + top_w, y_top + lbl_h], fill=(28, 31, 38))
        dr.text((x + 8, y_top + 4), label, fill=(248, 224, 140), font=f_lbl)
        sheet.paste(Image.fromarray(img).resize((top_w, top_h), Image.Resampling.LANCZOS), (x, y_top + lbl_h))
    bot_x0 = (total_w - (bot_w * 3 + pad * 2)) // 2
    y_bot = y_top + lbl_h + top_h + pad
    for idx, (label, img) in enumerate([
        ("3. Official cam_head (640x480, native 4:3)", head),
        ("4. cam_left_wrist (640x480, native 4:3)", lw),
        ("5. cam_right_wrist (640x480, native 4:3)", rw),
    ]):
        x = bot_x0 + idx * (bot_w + pad)
        dr.rectangle([x, y_bot, x + bot_w, y_bot + lbl_h], fill=(28, 31, 38))
        dr.text((x + 8, y_bot + 4), label, fill=(166, 226, 255), font=f_lbl)
        sheet.paste(Image.fromarray(img).resize((bot_w, bot_h), Image.Resampling.LANCZOS), (x, y_bot + lbl_h))
    return sheet

settings = carb.settings.get_settings()
if args.pathtrace:
    settings.set("/rtx/rendermode", "PathTracing")
    settings.set("/rtx/pathtracing/spp", 48)
    settings.set("/rtx/pathtracing/totalSpp", 48)
    settings.set("/rtx/pathtracing/maxBounces", 6)
    # Optix denoiser weights (/usr/share/nvidia/nvoptix.bin) are not bundled in headless Docker; disable to avoid 1s/frame error stall!
    settings.set("/rtx/pathtracing/optixDenoiser/enabled", False)
else:
    settings.set("/rtx/rendermode", "RayTracedLighting")
    settings.set("/rtx/ambientOcclusion/enabled", True)
    settings.set("/rtx/reflections/enabled", True)
    settings.set("/rtx/directLighting/sampledLighting/enabled", True)


def main():
    import time as _t
    t0 = _t.monotonic()
    task = args.task
    seed = args.seed
    reveal = bool(args.demo_reveal)
    tag = f"seed{seed}_reveal" if reveal else f"seed{seed}"
    out_dir = Path(args.out_dir) / task
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[TIMING] Building scene {task} seed={seed} reveal={reveal} pathtrace={args.pathtrace}...", flush=True)
    env, info = SCENE_BUILDERS[task](seed=seed, demo_reveal=reveal)
    print(f"[TIMING] Scene built & settled in {_t.monotonic() - t0:.1f}s!", flush=True)
    stage = env.stage

    # 1. Physics settling & verifier sanity check (non-reveal mode)
    audit_errors: list[str] = []
    if not reveal:
        ver = BlackBoxVerifier(task, stage, info)
        ver.record_step(None)
        snap = ver.inspect(grip=None, check_settled=True)
        print(f"[AUDIT {task} s={seed}] world_complete={snap.world_complete} detail={snap.detail}", flush=True)
        if snap.world_complete:
            audit_errors.append("settled_into_complete_at_t0")
        if task == "luban_lock":
            bp, bpos, bspd = ver._groups["bars"].positions_and_speeds()
            by_name = {f"LubanBar_{int(b['id'])}": b["init_xyz"] for b in info["bars"]}
            max_drift = 0.0
            max_spd = float(bspd.max()) if len(bspd) else 0.0
            for pth, pos in zip(bp, bpos):
                nm = pth.split("/")[-1]
                d_mm = math.dist(pos.tolist(), by_name[nm]) * 1000.0
                max_drift = max(max_drift, d_mm)
                print(f"  [SETTLE luban_lock] {nm}: pos={pos.round(4).tolist()} drift={d_mm:.2f}mm", flush=True)
            if max_drift > 18.0 or max_spd > 0.05:
                audit_errors.append(f"lock_drift={max_drift:.1f}mm_spd={max_spd:.3f}")
        elif task == "interlocked_claws":
            cp, cpos, cspd = ver._groups["claws"].positions_and_speeds()
            dist_cm = math.dist(cpos[0].tolist(), cpos[1].tolist()) * 100.0
            max_spd = float(cspd.max()) if len(cspd) else 0.0
            for pth, pos in zip(cp, cpos):
                print(f"  [SETTLE interlocked_claws] {pth.split('/')[-1]}: pos={pos.round(4).tolist()}", flush=True)
            print(
                f"  [SETTLE interlocked_claws] center_dist={dist_cm:.2f}cm "
                f"sep_gap={snap.detail.get('separating_plane_gap_mm')}mm max_spd={max_spd:.4f}m/s",
                flush=True,
            )
            if dist_cm > 19.0 or max_spd > 0.08 or any(float(p[2]) < 0.76 for p in cpos):
                audit_errors.append(f"claws_dist={dist_cm:.1f}cm_spd={max_spd:.3f}")

    # 2. RTX PathTracing multi-view renders
    if args.pathtrace:
        for _ in range(18):
            env.sim.render()
        for cam in (env.cam_head, env.cam_left_wrist, env.cam_right_wrist, env.cam_hero, env.cam_closeup):
            cam.update(dt=1.0 / 60.0)

    hero = env.read_rgb(env.cam_hero)
    head = env.read_rgb(env.cam_head)
    closeup = env.read_rgb(env.cam_closeup)
    lw = env.read_rgb(env.cam_left_wrist)
    rw = env.read_rgb(env.cam_right_wrist)

    Image.fromarray(hero).save(out_dir / f"{task}_{tag}_hero.jpg", quality=92)
    Image.fromarray(head).save(out_dir / f"{task}_{tag}_head.jpg", quality=92)
    Image.fromarray(closeup).save(out_dir / f"{task}_{tag}_closeup.jpg", quality=92)
    render_label = "RTX PathTracing" if args.pathtrace else "RTX RayTracedLighting"
    sheet = compose_sheet(task, tag, hero, head, closeup, lw, rw, render_label=render_label)
    sheet_path = out_dir / f"{task}_{tag}_sheet.jpg"
    sheet.save(sheet_path, quality=92)
    (out_dir / f"{task}_{tag}_meta.json").write_text(json.dumps(info, indent=2))
    print(f"[RENDER OK] {task} ({tag}) -> {sheet_path} | audit_errors={audit_errors}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        os._exit(1)
