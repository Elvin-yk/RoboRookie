#!/usr/bin/env python3
"""Render native-aspect-ratio multi-view RTX PathTracing showcase shots & audit contact sheets for RoboRookie all 5 tasks."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument(
    "--task",
    type=str,
    required=True,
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
parser.add_argument("--out_dir", type=str, default="./renders_v2")
parser.add_argument("--pathtrace", action="store_true", help="Use RTX PathTracing (photorealistic GI) for final stills")
parser.add_argument("--demo_reveal", action="store_true", help="Render first-target-revealed state for occlusion/readability audit")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import carb.settings
import numpy as np
from PIL import Image, ImageDraw, ImageFont

settings = carb.settings.get_settings()
if args.pathtrace:
    settings.set("/rtx/rendermode", "PathTracing")
    settings.set("/rtx/pathtracing/spp", 32)
    settings.set("/rtx/pathtracing/totalSpp", 32)
    settings.set("/rtx/pathtracing/maxBounces", 6)
    settings.set("/rtx/pathtracing/optixDenoiser/enabled", True)
else:
    settings.set("/rtx/rendermode", "RayTracedLighting")
    settings.set("/rtx/ambientOcclusion/enabled", True)
    settings.set("/rtx/reflections/enabled", True)
    settings.set("/rtx/directLighting/sampledLighting/enabled", True)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from roborookie.scenes import SCENE_BUILDERS


def get_font(size: int):
    for fp in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def compose_sheet(task_id: str, tag: str, hero: np.ndarray, head: np.ndarray, closeup: np.ndarray, lw: np.ndarray, rw: np.ndarray) -> Image.Image:
    """Native-aspect-ratio 5-panel audit sheet (ZERO stretching, ZERO cropping!).

    Top row:  2 x 16:9 panels (800x450 each) -> Hero 3/4 Overview | Macro Close-Up
    Bottom row: 3 x 4:3 panels (528x396 each) -> Official cam_head | cam_left_wrist | cam_right_wrist
    """
    pad = 12
    hdr_h = 46
    lbl_h = 26
    top_w, top_h = 800, 450      # Exact 16:9 (1280x720 scaled uniformly by 0.625)
    bot_w, bot_h = 528, 396      # Exact 4:3  (640x480  scaled uniformly by 0.825)
    total_w = max(pad * 3 + top_w * 2, pad * 4 + bot_w * 3)
    total_h = hdr_h + (lbl_h + top_h) + pad + (lbl_h + bot_h) + pad

    sheet = Image.new("RGB", (total_w, total_h), (18, 20, 24))
    dr = ImageDraw.Draw(sheet)
    f_hdr = get_font(22)
    f_lbl = get_font(15)

    dr.text((pad, 10), f"RoboRookie {task_id} ({tag}) — Native Aspect-Ratio Audit (16:9 Hero/Closeup + 4:3 Head/Wrists)", fill=(242, 244, 248), font=f_hdr)

    # Top row (exact 16:9)
    top_x0 = (total_w - (top_w * 2 + pad)) // 2
    y_top = hdr_h
    for idx, (label, img) in enumerate([
        ("1. Hero 3/4 Domestic Overview (1280x720, native 16:9)", hero),
        ("2. Macro Close-Up (1280x720, native 16:9)", closeup),
    ]):
        x = top_x0 + idx * (top_w + pad)
        dr.rectangle([x, y_top, x + top_w, y_top + lbl_h], fill=(28, 31, 38))
        dr.text((x + 8, y_top + 4), label, fill=(248, 224, 140), font=f_lbl)
        im = Image.fromarray(img).resize((top_w, top_h), Image.Resampling.LANCZOS)
        sheet.paste(im, (x, y_top + lbl_h))

    # Bottom row (exact 4:3 — zero stretching or cropping!)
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
        im = Image.fromarray(img).resize((bot_w, bot_h), Image.Resampling.LANCZOS)
        sheet.paste(im, (x, y_bot + lbl_h))

    return sheet


def main():
    out_dir = Path(args.out_dir) / args.task
    out_dir.mkdir(parents=True, exist_ok=True)
    reveal = bool(args.demo_reveal)
    tag = f"seed{args.seed}_reveal" if reveal else f"seed{args.seed}"

    builder = SCENE_BUILDERS[args.task]
    if args.task == "cabinet_gold":
        env, info = builder(seed=args.seed, demo_open_drawer=(1, 1) if reveal else None)
    else:
        env, info = builder(seed=args.seed, demo_reveal=reveal)

    if args.pathtrace:
        for _ in range(16):
            env.sim.render()
        for cam in (env.cam_head, env.cam_left_wrist, env.cam_right_wrist, env.cam_hero, env.cam_closeup):
            cam.update(dt=1.0 / 60.0)

    hero = env.read_rgb(env.cam_hero)
    head = env.read_rgb(env.cam_head)
    closeup = env.read_rgb(env.cam_closeup)
    lw = env.read_rgb(env.cam_left_wrist)
    rw = env.read_rgb(env.cam_right_wrist)

    Image.fromarray(hero).save(out_dir / f"{args.task}_{tag}_hero.jpg", quality=92)
    Image.fromarray(head).save(out_dir / f"{args.task}_{tag}_head.jpg", quality=92)
    Image.fromarray(closeup).save(out_dir / f"{args.task}_{tag}_closeup.jpg", quality=92)
    sheet = compose_sheet(args.task, tag, hero, head, closeup, lw, rw)
    sheet_path = out_dir / f"{args.task}_{tag}_sheet.jpg"
    sheet.save(sheet_path, quality=92)

    (out_dir / f"{args.task}_{tag}_meta.json").write_text(json.dumps(info, indent=2))
    print(f"[RENDER OK] {args.task} ({tag}) -> {sheet_path} | info={info}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
