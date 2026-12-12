#!/usr/bin/env python3
"""Generate specialized high-res PBR texture maps and photorealistic same-cultivar localized-rot apple SimReady USD variants."""
from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

_DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "assets"
ASSETS_ROOT = Path(os.environ.get("ROBOROOKIE_ASSETS_DIR", str(_DEFAULT_ROOT))).expanduser().resolve()
SIMREADY_DIR = ASSETS_ROOT / "simready"
OUT_ROOT = ASSETS_ROOT / "custom_usd"
TEX_OUT = OUT_ROOT / "textures"
TEX_OUT.mkdir(parents=True, exist_ok=True)


def _get_font(size: int):
    for fp in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def _value_noise_2d(h: int, w: int, grid: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coarse = rng.random((grid, grid), dtype=np.float32)
    im = Image.fromarray((coarse * 255).astype(np.uint8), mode="L").resize((w, h), Image.Resampling.BICUBIC)
    return np.asarray(im, dtype=np.float32) / 255.0


def _fbm_2d(h: int, w: int, octaves=(8, 16, 32, 64, 128), seed: int = 0) -> np.ndarray:
    acc = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    total = 0.0
    for i, g in enumerate(octaves):
        acc += amp * _value_noise_2d(h, w, g, seed + i * 97)
        total += amp
        amp *= 0.52
    return acc / total


def generate_procedural_pbr_maps():
    # 1. Beaded EPS Styrofoam (crisp Voronoi melt-bead pattern, matte cellular seams)
    S = 512
    rng = np.random.default_rng(42)
    n_pts = 950
    pts = rng.uniform(0, S, size=(n_pts, 2))
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    d1 = np.full((S, S), 1e9, dtype=np.float32)
    d2 = np.full((S, S), 1e9, dtype=np.float32)
    for ox in (-S, 0, S):
        for oy in (-S, 0, S):
            px = pts[:, 0] + ox
            py = pts[:, 1] + oy
            for k in range(0, n_pts, 190):
                dx = xx[:, :, None] - px[None, None, k:k + 190]
                dy = yy[:, :, None] - py[None, None, k:k + 190]
                dist = np.sqrt(dx * dx + dy * dy)
                part = np.partition(dist, 1, axis=-1)
                m1, m2 = part[:, :, 0], part[:, :, 1]
                swap = m1 < d1
                d2 = np.where(swap, np.minimum(d1, m2), np.minimum(d2, m1))
                d1 = np.where(swap, m1, d1)
    seam = np.clip((d2 - d1) / 2.8, 0.0, 1.0)
    dome = np.clip(1.0 - (d1 / 13.0) ** 2, 0.0, 1.0)
    micro = _fbm_2d(S, S, (32, 64, 128), seed=7)
    # Visible dark micro-crevices between fused white EPS beads!
    base = 232 + 16 * dome - 36 * (1.0 - seam) - 8 * micro
    albedo = np.stack([base, base - 2, base - 5], axis=-1)
    Image.fromarray(np.clip(albedo, 0, 255).astype(np.uint8)).save(TEX_OUT / "eps_foam_albedo.png")
    rough = np.clip(0.74 + 0.16 * (1.0 - seam) + 0.06 * micro, 0.55, 0.96)
    Image.fromarray((rough * 255).astype(np.uint8), mode="L").save(TEX_OUT / "eps_foam_rough.png")

    # 1B. Smooth Fine-Cell EPE Pearl-Cotton Foam (珍珠棉 — soft silky closed-cell micro-pores, distinct from beaded EPS!)
    S = 512
    epe_fine = _fbm_2d(S, S, (32, 64, 128, 256), seed=45)
    epe_sheen = _fbm_2d(S, S, (8, 16, 32), seed=46)
    eb = 240 + 10 * (epe_sheen - 0.5) - 7 * epe_fine
    Image.fromarray(np.clip(np.stack([eb, eb, eb + 2], axis=-1), 0, 255).astype(np.uint8)).save(TEX_OUT / "epe_pearl_albedo.png")
    er = np.clip(0.46 + 0.14 * epe_fine, 0.34, 0.68)
    Image.fromarray((er * 255).astype(np.uint8), mode="L").save(TEX_OUT / "epe_pearl_rough.png")

    # 1C. Frosted Translucent LDPE Air-Pillow Film (充气缓冲气袋 — pale icy satin sheen + light crinkle reflections!)
    S = 512
    ap_n = _fbm_2d(S, S, (6, 12, 24, 48), seed=48)
    ap_c = np.abs(ap_n - 0.5) * 2.0
    ap_alb = np.stack([224 + 18 * ap_c, 232 + 16 * ap_c, 238 + 14 * ap_c], axis=-1)
    Image.fromarray(np.clip(ap_alb, 0, 255).astype(np.uint8)).save(TEX_OUT / "air_pillow_albedo.png")
    ap_r = np.clip(0.18 + 0.16 * ap_c, 0.10, 0.40)
    Image.fromarray((ap_r * 255).astype(np.uint8), mode="L").save(TEX_OUT / "air_pillow_rough.png")

    # 1D. Crumpled Brown Kraft Void-Fill Packing Paper (揉皱牛皮缓冲纸团 — sharp light/dark fold creases!)
    S = 512
    kp_n = _fbm_2d(S, S, (6, 14, 28, 64, 128), seed=51)
    kp_fold = np.abs(kp_n - 0.5) * 2.0
    kr = 166 + 26 * kp_fold - 18 * (1.0 - kp_fold)
    kg = 132 + 22 * kp_fold - 16 * (1.0 - kp_fold)
    kb = 94 + 16 * kp_fold - 12 * (1.0 - kp_fold)
    Image.fromarray(np.clip(np.stack([kr, kg, kb], axis=-1), 0, 255).astype(np.uint8)).save(TEX_OUT / "kraft_paper_albedo.png")
    kpr = np.clip(0.84 + 0.10 * (1.0 - kp_fold), 0.72, 0.96)
    Image.fromarray((kpr * 255).astype(np.uint8), mode="L").save(TEX_OUT / "kraft_paper_rough.png")
    print("[PBR] eps_foam + epe_pearl + air_pillow + crumpled kraft_paper OK", flush=True)

    # 2. Corrugated Kraft Cardboard + Corrugated Cut-Edge Flute Core texture!
    S = 1024
    fbm = _fbm_2d(S, S, (8, 16, 32, 64, 128, 256), seed=101)
    y = np.linspace(0, 1, S, dtype=np.float32)[:, None]
    flute = 0.5 + 0.5 * np.sin(2.0 * math.pi * 56.0 * y)
    flecks = (_value_noise_2d(S, S, 256, 202) > 0.85).astype(np.float32) * 0.16
    r = 174 + 26 * (fbm - 0.5) - 11 * (1.0 - flute) - 38 * flecks
    g = 134 + 22 * (fbm - 0.5) - 9 * (1.0 - flute) - 30 * flecks
    b = 92 + 16 * (fbm - 0.5) - 7 * (1.0 - flute) - 22 * flecks
    Image.fromarray(np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)).save(TEX_OUT / "cardboard_kraft_albedo.png")
    rough = np.clip(0.80 + 0.14 * (fbm - 0.5) + 0.05 * flecks, 0.60, 0.97)
    Image.fromarray((rough * 255).astype(np.uint8), mode="L").save(TEX_OUT / "cardboard_kraft_rough.png")

    # Corrugated cut edge showing alternating kraft linerboard & dark hollow sinusoidal flute channels!
    ew, eh = 512, 128
    u = np.linspace(0, 1, ew, dtype=np.float32)[None, :]
    v = np.linspace(0, 1, eh, dtype=np.float32)[:, None]
    liner = (v < 0.20) | (v > 0.80)
    wave_y = 0.50 + 0.26 * np.sin(2.0 * math.pi * 34.0 * u)
    flute_paper = np.abs(v - wave_y) < 0.085
    edge = np.zeros((eh, ew, 3), dtype=np.float32)
    # Dark hollow cavities between flutes
    edge[:, :] = np.array([52.0, 38.0, 25.0], dtype=np.float32)
    # Kraft flute paper & outer liners
    edge[flute_paper] = np.array([154.0, 118.0, 80.0], dtype=np.float32)
    edge[liner[:, 0], :] = np.array([170.0, 132.0, 90.0], dtype=np.float32)
    noise_e = _fbm_2d(eh, ew, (16, 32, 64), seed=108)[:, :, None]
    edge = edge + 16.0 * (noise_e - 0.5)
    Image.fromarray(np.clip(edge, 0, 255).astype(np.uint8)).save(TEX_OUT / "cardboard_flute_albedo.png")
    print("[PBR] cardboard_kraft + corrugated flute cut-edge OK", flush=True)

    # 3. Printed Courier Shipping Label (crisp bold font)
    W, H = 512, 340
    im = Image.new("RGB", (W, H), (244, 242, 236))
    dr = ImageDraw.Draw(im)
    f_lg = _get_font(22)
    f_md = _get_font(16)
    dr.rectangle([10, 10, W - 10, H - 10], outline=(30, 30, 32), width=4)
    dr.rectangle([10, 10, W - 10, 66], fill=(28, 30, 34))
    dr.text((24, 22), "HOME PARCEL  |  PRIORITY", fill=(248, 248, 246), font=f_lg)
    dr.line([10, 132, W - 10, 132], fill=(35, 35, 35), width=2)
    dr.text((24, 78), "TO: APT 4B, MAPLE ST", fill=(25, 25, 28), font=f_md)
    dr.text((24, 104), "WT: 1.8 KG  |  HANDLE WITH CARE", fill=(65, 65, 68), font=f_md)
    dr.rectangle([W - 140, 76, W - 22, 120], outline=(185, 42, 36), width=3)
    dr.text((W - 124, 88), "FRAGILE", fill=(185, 42, 36), font=f_md)
    rng = np.random.default_rng(77)
    x = 34
    while x < W - 38:
        bw = int(rng.choice([2, 3, 5, 7]))
        if rng.random() > 0.35:
            dr.rectangle([x, 148, min(W - 34, x + bw), 280], fill=(18, 18, 20))
        x += bw + int(rng.choice([2, 3, 4]))
    dr.text((118, 292), "TRK# 8492-0194-7731-05", fill=(28, 28, 30), font=f_md)
    im.save(TEX_OUT / "shipping_label_albedo.png")

    # 4. Tofu Cat Litter Pellets (powdery dry soy fiber) & Wet Pasted Agglomerated Clump Core/Fused Crumbs
    for tag, rgb_base, seed, rough_base in [
        ("tofu_litter_a", (218, 206, 180), 301, 0.91),
        ("tofu_litter_b", (205, 191, 162), 302, 0.93),
        ("tofu_litter_c", (226, 216, 194), 303, 0.90),
    ]:
        S = 512
        fbm = _fbm_2d(S, S, (16, 32, 64, 128, 256), seed=seed)
        speck = _value_noise_2d(S, S, 256, seed + 55)
        albedo = np.stack([
            rgb_base[0] + 34 * (fbm - 0.5) - 28 * (speck > 0.80),
            rgb_base[1] + 32 * (fbm - 0.5) - 26 * (speck > 0.80),
            rgb_base[2] + 28 * (fbm - 0.5) - 22 * (speck > 0.80),
        ], axis=-1)
        Image.fromarray(np.clip(albedo, 0, 255).astype(np.uint8)).save(TEX_OUT / f"{tag}_albedo.png")
        rough = np.clip(rough_base + 0.08 * (fbm - 0.5), 0.78, 0.99)
        Image.fromarray((rough * 255).astype(np.uint8), mode="L").save(TEX_OUT / f"{tag}_rough.png")

    # 4B. High-Res Wet-Pasted Soy Cat Litter Clump Core (1024x1024):
    # Unmistakable wet-clumped paste texture: darker damp urine-soaked ochre patches (rough 0.44-0.56)
    # transitioning into fine curdled soy-crumb paste & pale powdery dry-crust edges (rough 0.88-0.96)!
    S = 1024
    wet_patch = _fbm_2d(S, S, (4, 8, 16, 32), seed=314)
    wet_mask = np.clip((wet_patch - 0.36) / 0.34, 0.0, 1.0)
    crumb = _fbm_2d(S, S, (32, 64, 128, 256, 512), seed=319)
    fine_sand = _value_noise_2d(S, S, 512, 327)
    # Dry-crusted soy paste (~164, 146, 114) -> soaked damp dark-ochre paste (~94, 78, 54) + fine powder flecks
    r = 162 * (1.0 - wet_mask) + 92 * wet_mask + 38 * (crumb - 0.5) + 18 * (fine_sand > 0.78) - 22 * (fine_sand < 0.18)
    g = 144 * (1.0 - wet_mask) + 77 * wet_mask + 34 * (crumb - 0.5) + 16 * (fine_sand > 0.78) - 20 * (fine_sand < 0.18)
    b = 112 * (1.0 - wet_mask) + 52 * wet_mask + 26 * (crumb - 0.5) + 12 * (fine_sand > 0.78) - 16 * (fine_sand < 0.18)
    Image.fromarray(np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)).save(TEX_OUT / "litter_clump_albedo.png")
    # Spatially varying damp roughness: wet saturated patches have lower satin roughness (~0.45), powdery dry crust ~0.92!
    clump_rough = np.clip(0.92 * (1.0 - wet_mask) + 0.46 * wet_mask + 0.14 * (crumb - 0.5), 0.36, 0.98)
    Image.fromarray((clump_rough * 255).astype(np.uint8), mode="L").save(TEX_OUT / "litter_clump_rough.png")

    # 4C. Dampened Half-Dissolved Fused Tofu Crumbs bridging wet paste & dry loose pellets
    S = 512
    fbm_cp = _fbm_2d(S, S, (8, 16, 32, 64, 128), seed=333)
    wet_cp = np.clip((fbm_cp - 0.40) / 0.35, 0.0, 1.0)
    grain_cp = _value_noise_2d(S, S, 256, 339)
    cr = 178 * (1.0 - wet_cp) + 122 * wet_cp + 26 * (grain_cp - 0.5)
    cg = 162 * (1.0 - wet_cp) + 106 * wet_cp + 24 * (grain_cp - 0.5)
    cb = 132 * (1.0 - wet_cp) + 78 * wet_cp + 18 * (grain_cp - 0.5)
    Image.fromarray(np.clip(np.stack([cr, cg, cb], axis=-1), 0, 255).astype(np.uint8)).save(TEX_OUT / "clump_pellet_albedo.png")
    cp_rough = np.clip(0.88 * (1.0 - wet_cp) + 0.54 * wet_cp + 0.10 * (grain_cp - 0.5), 0.44, 0.96)
    Image.fromarray((cp_rough * 255).astype(np.uint8), mode="L").save(TEX_OUT / "clump_pellet_rough.png")

    # 4D. Standing Resealable Natural Tofu Cat Litter Refill Pouch (kraft + muted sage home pet-care packaging)
    W, H = 512, 768
    kf = _fbm_2d(H, W, (16, 32, 64, 128), seed=361)
    bag_arr = np.stack([
        214 + 14 * (kf - 0.5),
        200 + 14 * (kf - 0.5),
        174 + 12 * (kf - 0.5),
    ], axis=-1)
    im_tb = Image.fromarray(np.clip(bag_arr, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(im_tb)
    # Soft sage-green botanical mid band + muted cream badge
    dr.rectangle([0, 220, W, 560], fill=(108, 134, 120))
    dr.rounded_rectangle([46, 260, W - 46, 510], radius=24, fill=(240, 236, 224))
    dr.line([0, 74, W, 74], fill=(168, 152, 128), width=4)  # zip-lock crease line
    dr.text((112, 126), "PAW & HOME", fill=(86, 78, 66), font=_get_font(42))
    dr.text((92, 296), "NATURAL TOFU", fill=(62, 86, 74), font=_get_font(40))
    dr.text((120, 356), "CAT LITTER", fill=(62, 86, 74), font=_get_font(44))
    dr.line([110, 424, W - 110, 424], fill=(160, 174, 162), width=3)
    dr.text((116, 444), "FAST CLUMPING  |  6L", fill=(108, 114, 104), font=_get_font(24))
    dr.text((144, 622), "100% PLANT FIBER", fill=(116, 104, 86), font=_get_font(24))
    im_tb.save(TEX_OUT / "tofu_bag_albedo.png")
    tb_r = np.clip(0.76 + 0.10 * (kf - 0.5), 0.62, 0.90)
    Image.fromarray((tb_r * 255).astype(np.uint8), mode="L").save(TEX_OUT / "tofu_bag_rough.png")

    # 5. Matte Molded Plastics (warmer oatmeal cream so never blows out white!) + Washable Litter Mat
    for tag, rgb_base, seed, r_base in [
        ("plastic_cream", (214, 208, 197), 401, 0.44),
        ("plastic_sage",  (118, 136, 127), 402, 0.40),
        ("plastic_slate", (70, 82, 88),    403, 0.42),
    ]:
        S = 512
        grain = _fbm_2d(S, S, (32, 64, 128, 256), seed=seed)
        albedo = np.stack([
            rgb_base[0] + 10 * (grain - 0.5),
            rgb_base[1] + 10 * (grain - 0.5),
            rgb_base[2] + 10 * (grain - 0.5),
        ], axis=-1)
        Image.fromarray(np.clip(albedo, 0, 255).astype(np.uint8)).save(TEX_OUT / f"{tag}_albedo.png")
        rough = np.clip(r_base + 0.10 * (grain - 0.5), 0.28, 0.62)
        Image.fromarray((rough * 255).astype(np.uint8), mode="L").save(TEX_OUT / f"{tag}_rough.png")

    # Washable ribbed/honeycomb charcoal-gray silicone cat litter trapping mat
    S = 512
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    rib_x = 0.5 + 0.5 * np.sin(2.0 * math.pi * xx / 18.0)
    rib_y = 0.5 + 0.5 * np.sin(2.0 * math.pi * yy / 18.0)
    waffle = np.minimum(rib_x, rib_y)
    fbm = _fbm_2d(S, S, (32, 64, 128), seed=415)
    mval = 82 + 28 * waffle + 10 * (fbm - 0.5)
    Image.fromarray(np.clip(np.stack([mval, mval + 2, mval + 4], axis=-1), 0, 255).astype(np.uint8)).save(TEX_OUT / "litter_mat_albedo.png")
    mrough = np.clip(0.76 - 0.12 * waffle + 0.06 * fbm, 0.55, 0.94)
    Image.fromarray((mrough * 255).astype(np.uint8), mode="L").save(TEX_OUT / "litter_mat_rough.png")

    # 6A. Antique Satin Brushed Dark-Bronze/Brass (for cabinet_gold drawer pulls — COMPLETELY distinct from 24K gold!)
    S = 512
    fbm = _fbm_2d(S, S, (16, 32, 64, 128), seed=511)
    streaks = np.repeat(np.random.default_rng(512).random((S, 1), dtype=np.float32), S, axis=1)
    streaks = np.asarray(Image.fromarray((streaks * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32) / 255.0
    ab_r = 128 + 20 * (fbm - 0.5) + 12 * (streaks - 0.5)
    ab_g = 102 + 16 * (fbm - 0.5) + 10 * (streaks - 0.5)
    ab_b = 62 + 10 * (fbm - 0.5) + 6 * (streaks - 0.5)
    Image.fromarray(np.clip(np.stack([ab_r, ab_g, ab_b], axis=-1), 0, 255).astype(np.uint8)).save(TEX_OUT / "aged_brass_albedo.png")
    ab_rough = np.clip(0.42 + 0.14 * streaks + 0.08 * (fbm - 0.5), 0.30, 0.62)
    Image.fromarray((ab_rough * 255).astype(np.uint8), mode="L").save(TEX_OUT / "aged_brass_rough.png")

    # 6B. Stamped Cast 24K Gold Bullion (with authentic cast surface ripples & hallmark engraving!)
    S = 512
    fbm = _fbm_2d(S, S, (16, 32, 64, 128, 256), seed=501)
    albedo = np.stack([234 + 16 * (fbm - 0.5), 182 + 16 * (fbm - 0.5), 58 + 12 * (fbm - 0.5)], axis=-1)
    im_g = Image.fromarray(np.clip(albedo, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(im_g)
    # Recessed dark-gold hallmark stamp border + crisp bullion text on top face UV!
    dr.rounded_rectangle([72, 132, 440, 380], radius=16, outline=(142, 102, 26), width=5)
    dr.text((130, 178), "FINE GOLD", fill=(134, 96, 22), font=_get_font(42))
    dr.text((168, 240), "999.9", fill=(130, 92, 20), font=_get_font(56))
    dr.text((196, 316), "100g", fill=(146, 106, 28), font=_get_font(34))
    im_g.save(TEX_OUT / "gold_bullion_albedo.png")
    rough = np.clip(0.24 + 0.14 * fbm, 0.14, 0.44)
    im_gr = Image.fromarray((rough * 255).astype(np.uint8), mode="L")
    dr_r = ImageDraw.Draw(im_gr)
    dr_r.rounded_rectangle([72, 132, 440, 380], radius=16, outline=135, width=5)
    dr_r.text((130, 178), "FINE GOLD", fill=145, font=_get_font(42))
    dr_r.text((168, 240), "999.9", fill=145, font=_get_font(56))
    dr_r.text((196, 316), "100g", fill=140, font=_get_font(34))
    im_gr.save(TEX_OUT / "gold_bullion_rough.png")

    # 7. Embossed Antique Brass Token
    S = 512
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    cx = cy = S / 2.0
    dx, dy = (xx - cx) / (S * 0.46), (yy - cy) / (S * 0.46)
    rr = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)
    rim = np.clip(1.0 - np.abs(rr - 0.90) / 0.08, 0.0, 1.0)
    ring = np.clip(1.0 - np.abs(rr - 0.68) / 0.035, 0.0, 1.0)
    star_r = 0.42 + 0.16 * np.cos(8.0 * ang)
    star = np.clip((star_r - rr) * 14.0, 0.0, 1.0) * 0.75
    fbm = _fbm_2d(S, S, (16, 32, 64, 128), seed=601)
    height = np.clip(0.45 * rim + 0.35 * ring + 0.45 * star + 0.08 * fbm, 0.0, 1.0)
    patina = 0.76 + 0.30 * height
    albedo = np.stack([224 * patina + 10 * (fbm - 0.5), 158 * patina + 10 * (fbm - 0.5), 58 * patina + 8 * (fbm - 0.5)], axis=-1)
    Image.fromarray(np.clip(albedo, 0, 255).astype(np.uint8)).save(TEX_OUT / "brass_token_albedo.png")
    rough = np.clip(0.36 - 0.14 * height + 0.08 * fbm, 0.16, 0.54)
    Image.fromarray((rough * 255).astype(np.uint8), mode="L").save(TEX_OUT / "brass_token_rough.png")

    # 8. Thin Crinkled Matte-Satin Dark LDPE Trash Bag Liner (irregular micro-crinkles, NOT glossy rubber!)
    S = 512
    crinkle = _fbm_2d(S, S, (6, 14, 28, 64, 128), seed=701)
    creases = np.abs(crinkle - 0.5) * 2.0
    albedo = np.stack([26 + 16 * creases, 28 + 16 * creases, 31 + 17 * creases], axis=-1)
    Image.fromarray(np.clip(albedo, 0, 255).astype(np.uint8)).save(TEX_OUT / "trash_bag_albedo.png")
    rough = np.clip(0.50 + 0.24 * creases, 0.40, 0.78)
    Image.fromarray((rough * 255).astype(np.uint8), mode="L").save(TEX_OUT / "trash_bag_rough.png")

    # 9. Plush Forest-Green Short-Nap Valet Felt Liner
    S = 512
    fbm = _fbm_2d(S, S, (32, 64, 128, 256), seed=801)
    nap = _value_noise_2d(S, S, 256, 809)
    albedo = np.stack([28 + 18 * fbm + 8 * nap, 64 + 24 * fbm + 10 * nap, 46 + 18 * fbm + 8 * nap], axis=-1)
    Image.fromarray(np.clip(albedo, 0, 255).astype(np.uint8)).save(TEX_OUT / "felt_green_albedo.png")
    rough = np.clip(0.91 + 0.07 * (fbm - 0.5), 0.84, 0.99)
    Image.fromarray((rough * 255).astype(np.uint8), mode="L").save(TEX_OUT / "felt_green_rough.png")

    # 10. Warm Woven Linen Lamp Shade Texture (for valet_tokens / cabinet_gold domestic reading lamp)
    S = 512
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    weave = 0.5 * (0.5 + 0.5 * np.sin(2.0 * math.pi * xx / 4.0)) + 0.5 * (0.5 + 0.5 * np.sin(2.0 * math.pi * yy / 4.0))
    fbm = _fbm_2d(S, S, (16, 32, 64), seed=850)
    r = 236 + 10 * (weave - 0.5) + 8 * (fbm - 0.5)
    g = 226 + 10 * (weave - 0.5) + 8 * (fbm - 0.5)
    b = 205 + 10 * (weave - 0.5) + 8 * (fbm - 0.5)
    Image.fromarray(np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)).save(TEX_OUT / "linen_shade_albedo.png")
    lrough = np.clip(0.86 + 0.08 * weave, 0.78, 0.96)
    Image.fromarray((lrough * 255).astype(np.uint8), mode="L").save(TEX_OUT / "linen_shade_rough.png")

    print("[PBR] All specialized Round-6 PBR maps ready.", flush=True)


def _deform_apple_rot_cavity(usd_dir: Path, uv_center: tuple[float, float], uv_rad: float) -> list[float] | None:
    """Apply subtle 3D sunken rot indentation directly onto the cloned SimReady apple geometry USD aligned to its UV lesion, returning Z-up 3D lesion direction!"""
    try:
        from pxr import Gf, Usd, UsdGeom
    except Exception:
        return None
    geom_files = list((usd_dir / "payloads").glob("geometry*.usd*")) + list(usd_dir.glob("*.usd*"))
    lesion_dir_zup = None
    for gf in geom_files:
        try:
            st = Usd.Stage.Open(str(gf))
            if st is None:
                continue
            up_axis = str(UsdGeom.GetStageUpAxis(st) or "Z").upper()
            modified = False
            for p in st.Traverse():
                if not p.IsA(UsdGeom.Mesh):
                    continue
                mesh = UsdGeom.Mesh(p)
                pts_attr = mesh.GetPointsAttr()
                pts = pts_attr.Get()
                if not pts or len(pts) < 50:
                    continue
                arr = np.array([[v[0], v[1], v[2]] for v in pts], dtype=np.float64)
                ctr = arr.mean(axis=0)
                radii = np.linalg.norm(arr - ctr, axis=1)
                mean_r = float(np.median(radii))
                if mean_r <= 1e-6:
                    continue
                pv = UsdGeom.PrimvarsAPI(mesh)
                st_pv = pv.GetPrimvar("st") or pv.GetPrimvar("UVMap")
                if not st_pv or not st_pv.HasValue():
                    continue
                uvs = st_pv.Get()
                interp = st_pv.GetInterpolation()
                v_mask = np.zeros(len(arr), dtype=np.float64)
                if interp == UsdGeom.Tokens.vertex and len(uvs) == len(arr):
                    u_arr = np.array([[u[0] % 1.0, u[1] % 1.0] for u in uvs], dtype=np.float64)
                    du = np.minimum(np.abs(u_arr[:, 0] - uv_center[0]), 1.0 - np.abs(u_arr[:, 0] - uv_center[0]))
                    dv = np.minimum(np.abs(u_arr[:, 1] - uv_center[1]), 1.0 - np.abs(u_arr[:, 1] - uv_center[1]))
                    d = np.sqrt(du * du + dv * dv)
                    v_mask = np.clip(1.0 - (d / (uv_rad * 0.95)) ** 2, 0.0, 1.0)
                elif interp == UsdGeom.Tokens.faceVarying:
                    fvi = mesh.GetFaceVertexIndicesAttr().Get()
                    if fvi and len(fvi) == len(uvs):
                        u_arr = np.array([[u[0] % 1.0, u[1] % 1.0] for u in uvs], dtype=np.float64)
                        du = np.minimum(np.abs(u_arr[:, 0] - uv_center[0]), 1.0 - np.abs(u_arr[:, 0] - uv_center[0]))
                        dv = np.minimum(np.abs(u_arr[:, 1] - uv_center[1]), 1.0 - np.abs(u_arr[:, 1] - uv_center[1]))
                        d = np.sqrt(du * du + dv * dv)
                        w = np.clip(1.0 - (d / (uv_rad * 0.95)) ** 2, 0.0, 1.0)
                        for idx_v, val_w in zip(fvi, w):
                            if val_w > v_mask[idx_v]:
                                v_mask[idx_v] = val_w
                if v_mask.max() > 0.15:
                    dirs = (arr - ctr) / np.maximum(radii[:, None], 1e-6)
                    # Record exact 3D lesion centroid direction in Z-up space!
                    ld = (dirs * (v_mask[:, None] ** 2)).sum(axis=0)
                    ln = float(np.linalg.norm(ld))
                    if ln > 1e-6:
                        ld = ld / ln
                        if up_axis == "Y":
                            ld = np.array([ld[0], -ld[2], ld[1]], dtype=np.float64)
                        lesion_dir_zup = [float(ld[0]), float(ld[1]), float(ld[2])]
                    # Indent inward by up to 10% of apple radius + subtle wrinkling inside rot spot!
                    wrinkle = 1.0 + 0.25 * np.sin(radii * 90.0 + arr[:, 0] * 120.0)
                    indent = (0.105 * mean_r) * (v_mask ** 1.5) * wrinkle
                    new_arr = arr - dirs * indent[:, None]
                    pts_attr.Set([Gf.Vec3f(float(x), float(y), float(z)) for x, y, z in new_arr])
                    modified = True
            if modified:
                st.GetRootLayer().Save()
                print(f"[ROTTEN-3D] Sculpted sunken 3D rot cavity in {gf.relative_to(ASSETS_ROOT)} | dir={lesion_dir_zup}", flush=True)
        except Exception as e:
            print(f"[ROTTEN-3D] skip {gf.name}: {e}", flush=True)
    return lesion_dir_zup


def synthesize_rotten_apples():
    """Clone real NVIDIA SimReady photogrammetry apples and create SAME-CULTIVAR localized sunken rot lesions!

    CRITICAL (Astra fruit_basket P0): Preserves ~60-65% healthy original glossy red/yellow skin on the apple,
    with localized sunken dark-brown bruised/necrotic rot patches + wrinkled gradient border + pinpoint mold
    ONLY on one hemisphere — eliminating the whole-apple gray-brown classification shortcut!
    """
    # Clone from bright red-and-gold striped apples (b01, c01, d01) so the ~60% healthy cultivar skin
    # contrasts crisply with the ~40% localized sunken dark-brown bruised/necrotic rot cavity!
    src_apples = [
        ("food_produce_apple_b01", (0.36, 0.52), 0.27),
        ("food_produce_apple_c01", (0.60, 0.48), 0.28),
        ("food_produce_apple_d01", (0.46, 0.54), 0.27),
    ]
    out_base = ASSETS_ROOT / "rotten_apples"
    out_base.mkdir(parents=True, exist_ok=True)
    lesion_dirs: dict[str, list[float]] = {}

    for idx, (name, uv_ctr, uv_rad) in enumerate(src_apples):
        src_dir = SIMREADY_DIR / name / "simready_usd"
        if not src_dir.exists():
            print(f"[ROTTEN] WARN missing {src_dir}", flush=True)
            continue
        dst_dir = out_base / f"rotten_apple_{idx}"
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        shutil.copytree(src_dir, dst_dir, symlinks=False)

        tex_dir = dst_dir / "Textures"
        src_assets_dir = dst_dir / "source_assets"
        src_assets_dir.mkdir(parents=True, exist_ok=True)
        if not tex_dir.exists():
            continue

        # Precompute localized organic lesion mask (u in [0,1], v in [0,1]; note PIL y=0 is top -> v = 1 - y/H!)
        for img_p in sorted(tex_dir.glob("*")):
            if img_p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                continue
            low = img_p.name.lower()
            im = Image.open(img_p)
            H, W = im.height, im.width
            uu = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
            vv = np.linspace(1.0, 0.0, H, dtype=np.float32)[:, None]  # OpenUSD v=0 at bottom!
            du = np.minimum(np.abs(uu - uv_ctr[0]), 1.0 - np.abs(uu - uv_ctr[0]))
            dv = np.minimum(np.abs(vv - uv_ctr[1]), 1.0 - np.abs(vv - uv_ctr[1]))
            fbm_shape = _fbm_2d(H, W, (8, 16, 32, 64), seed=900 + idx * 37)
            fbm_tex = _fbm_2d(H, W, (16, 32, 64, 128), seed=940 + idx * 37)
            # Organic jagged lesion distance
            dist = np.sqrt(du * du + dv * dv) + 0.065 * (fbm_shape - 0.5)
            # Smoothly graded bruise halo (0..1.35*R) -> dark mushy necrotic rot (<0.90*R) -> pinpoint mold specks (<0.42*R)
            bruise_halo = np.clip((uv_rad * 1.38 - dist) / (uv_rad * 0.55), 0.0, 1.0)
            rot_core = np.clip((uv_rad * 0.92 - dist) / (uv_rad * 0.36), 0.0, 1.0)
            wrinkle_rings = 0.5 + 0.5 * np.sin(dist * 175.0 + fbm_tex * 6.0)
            mold_noise = _fbm_2d(H, W, (24, 48, 96), seed=980 + idx * 37)
            mold_specks = np.clip((uv_rad * 0.55 - dist) / (uv_rad * 0.25), 0.0, 1.0) * np.clip((mold_noise - 0.62) * 8.0, 0.0, 1.0)

            if any(k in low for k in ("albedo", "basecolor", "diffuse", "color", "_bc", "_alb")):
                arr = np.asarray(im.convert("RGB"), dtype=np.float32)
                # 1. Outer bruised amber-tan gradient preserving underlying fruit texture!
                bruised = arr * np.array([0.62, 0.48, 0.30], dtype=np.float32)
                out = arr * (1.0 - 0.85 * bruise_halo[:, :, None]) + bruised * (0.85 * bruise_halo[:, :, None])
                # 2. Inner dark chestnut/umber sunken necrotic rot with concentric dehydration wrinkle shading!
                necrotic = np.stack([
                    38.0 + 28.0 * fbm_tex + 16.0 * wrinkle_rings,
                    24.0 + 18.0 * fbm_tex + 10.0 * wrinkle_rings,
                    14.0 + 10.0 * fbm_tex + 6.0 * wrinkle_rings,
                ], axis=-1)
                out = out * (1.0 - 0.94 * rot_core[:, :, None]) + necrotic * (0.94 * rot_core[:, :, None])
                # 3. Subtle pale off-white/sage mold speckles strictly inside deepest center
                mold_col = np.array([178.0, 182.0, 152.0], dtype=np.float32)
                out = out * (1.0 - 0.72 * mold_specks[:, :, None]) + mold_col * (0.72 * mold_specks[:, :, None])
                Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(img_p)
                print(f"[ROTTEN] Painted same-cultivar localized rot lesion -> {img_p.relative_to(out_base)}", flush=True)
            elif any(k in low for k in ("rough", "orm", "arm")):
                # Keep healthy skin glossy wax; ONLY raise matte roughness inside the rot lesion!
                if im.mode == "RGB":
                    arr = np.asarray(im, dtype=np.float32)
                    arr[:, :, 1] = arr[:, :, 1] * (1.0 - 0.85 * bruise_halo) + 235.0 * (0.85 * bruise_halo)
                    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(img_p)
                else:
                    arr = np.asarray(im.convert("L"), dtype=np.float32)
                    arr = arr * (1.0 - 0.85 * bruise_halo) + 238.0 * (0.85 * bruise_halo)
                    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L").save(img_p)
                print(f"[ROTTEN] Localized matte roughness inside rot spot -> {img_p.relative_to(out_base)}", flush=True)

            # Sync modified texture into source_assets/ as well (SimReady materials.usda resolves ../source_assets/)
            sa_dst = src_assets_dir / img_p.name
            if sa_dst.exists() or sa_dst.is_symlink():
                sa_dst.unlink()
            shutil.copy2(img_p, sa_dst)

        # Sculpt true 3D sunken physical cavity aligned with the UV lesion & save exact 3D lesion direction!
        ldir = _deform_apple_rot_cavity(dst_dir, uv_ctr, uv_rad)
        if ldir is not None:
            lesion_dirs[f"rotten_apple_{idx}"] = ldir

    (out_base / "lesion_dirs.json").write_text(json.dumps(lesion_dirs, indent=2))
    print(f"[ROTTEN] Saved lesion_dirs.json: {lesion_dirs}", flush=True)


if __name__ == "__main__":
    generate_procedural_pbr_maps()
    synthesize_rotten_apples()
