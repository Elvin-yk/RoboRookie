#!/usr/bin/env python3
"""Download curated NVIDIA SimReady USD + PolyHaven CC0 USD/HDRI/PBR assets to ROBOROOKIE_ASSETS_DIR (default ./assets)."""
from __future__ import annotations

import concurrent.futures
import json
import os
import socket
import sys
import urllib.request
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

socket.setdefaulttimeout(30)

_DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "assets"
ROOT = Path(os.environ.get("ROBOROOKIE_ASSETS_DIR", str(_DEFAULT_ROOT))).expanduser().resolve()
SIMREADY_DIR = ROOT / "simready"
PH_HDRI_DIR = ROOT / "polyhaven" / "hdris"
PH_TEX_DIR = ROOT / "polyhaven" / "textures"
PH_MOD_DIR = ROOT / "polyhaven" / "models"
for d in (SIMREADY_DIR, PH_HDRI_DIR, PH_TEX_DIR, PH_MOD_DIR):
    d.mkdir(parents=True, exist_ok=True)

SIMREADY_ASSETS = [
    # fruit_basket: real photogrammetry apples
    "food_produce_apple_redDelicous_a01",
    "food_produce_apple_b01",
    "food_produce_apple_c01",
    "food_produce_apple_d01",
    "food_produce_apple_e01",
    "food_produce_apple_f01",
    # foam_parcel: real retail goods targets & woven placemat
    "food_can_tomatoSoup_a01",
    "cleaning_bathproduct_a01",
    "cleaning_dishSoap_a01",
    "decor_placeMat_table_woven_a01",
    # valet_tokens: everyday household clutter (rich same-category varied-material/size sets!)
    "toys_rubiksCube_a01",
    "tape_dispenser_a02",
    "tape_dispenser_a03",
    "tape_clear_a01",
    "tape_clear_a02",
    "utensils_scissors_a01",
    "utensils_scissors_c01",
    "stationery_scissors_metal_a01",
    "stationery_pen_metal_a01",
    "stationery_pen_plastic_a01",
    "stationery_marker_large_a01",
    "stationery_marker_alcohol_chromeOrange_a01",
    "stationery_marker_thin_blue_a01",
    "stationery_pencil_watercolor_yellow_a01",
    "stationery_notePad_leather_a01",
    "accessory_eyeglasses_a01",
    "cleaning_barSoap_b01",
    "cleaning_sponge_b01",
    "tool_tape_duct_a02",
    "tool_pliers_a01",
    "decor_candle_a01",
    "decor_candle_c01",
    "utensil_tin_taiwaneseOld_a01",
    # cat_litter: realistic bathroom/utility backdrop
    "cleaning_spray_a01",
    "cleaning_towel_folded_a01",
    "cleaning_towel_folded_b01",
    # Domestic interior backdrop props (kitchen, study, living room)
    "blinds_window_2m_open_a01",
    "decor_plant_big_potted_c01",
    "decor_plant_dried_vase_a01",
    "decor_plant_dried_vase_b01",
    "decor_painting_a01",
    "decor_photoFrame_a01",
    "decor_wallClock_a01",
    "decor_book_b02",
    "decor_book_b05",
    "decor_book_cooking_a01",
    "decor_book_cooking_a02",
    "decor_vase_a01",
    "dishware_mug_a01",
    "dishware_mug_coffee_a01",
    "appliance_toaster_a01",
    "fixture_cabinet_top_a01",
]

POLYHAVEN_HDRIS = [
    "lythwood_lounge",         # cabinet_gold warm study/lounge
    "modern_bathroom",         # cat_litter bright clean bathroom/utility
    "photo_studio_loft_hall",  # foam_parcel sunny wood apartment loft
    "anniversary_lounge",      # valet_tokens cozy living room
    "blinds",                  # fruit_basket sunlit home kitchen
    "wooden_lounge",           # backup warm domestic room
]

POLYHAVEN_TEXTURES = [
    "american_walnut_veneer",
    "kitchen_wood",
    "wood_table_001",
    "oak_wood_planks",
    "herringbone_parquet",
    "terrazzo_tiles",
    "white_plaster_02",
    "plaster_grey_04",
    "marble_mosaic_tiles",
    "granite_tile_02",
]

POLYHAVEN_MODELS = [
    # fruit_basket baskets
    "wicker_basket_01",
    # valet_tokens token bowl & ultra-real same-category multi-variant clutter
    "wooden_bowl_01",
    "measuring_tape_01",
    "medical_tape",
    "rubber_duck_toy",
    "magnifying_glass_01",
    "alarm_clock_01",
    "screwdriver",
    "flathead_screwdriver",
    "adjustable_wrench",
    "combination_wrench",
    "round_spectacles",
    "digital_wrist_watch",
    "vintage_stapler",
    "office_notepads",
    "cigarette_case",
    "food_apple_01",
    # cabinet_gold tray & study backdrop
    "carved_wooden_plate",
    "book_encyclopedia_set_01",
    # Home interior backdrop props
    "potted_plant_01",
    "potted_plant_02",
    "potted_plant_04",
    "ceramic_vase_01",
    "wall_clock",
]


def http_get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "RoboRookie/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def download_file(url: str, dst: Path) -> bool:
    if dst.exists() and dst.stat().st_size > 100:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "RoboRookie/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1024 * 256)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dst)
    return True


def fetch_polyhaven_hdri(aid: str):
    if list(PH_HDRI_DIR.glob(f"{aid}_*")):
        print(f"[PH-HDRI] CACHED {aid}", flush=True)
        return
    try:
        files = http_get_json(f"https://api.polyhaven.com/files/{aid}")
        hdri_info = files.get("hdri", {})
        for res in ("2k", "4k", "1k"):
            if res in hdri_info:
                for fmt in ("hdr", "exr"):
                    if fmt in hdri_info[res]:
                        url = hdri_info[res][fmt]["url"]
                        dst = PH_HDRI_DIR / f"{aid}_{res}.{fmt}"
                        download_file(url, dst)
                        print(f"[PH-HDRI] OK {aid} -> {dst.name}", flush=True)
                        return
        print(f"[PH-HDRI] WARN no hdr/exr for {aid}", flush=True)
    except Exception as e:
        print(f"[PH-HDRI] ERR {aid}: {e}", flush=True)


def fetch_polyhaven_texture(aid: str):
    out = PH_TEX_DIR / aid
    if out.exists() and len(list(out.glob("*.*"))) >= 3:
        print(f"[PH-TEX] CACHED {aid}", flush=True)
        return
    try:
        files = http_get_json(f"https://api.polyhaven.com/files/{aid}")
        out = PH_TEX_DIR / aid
        out.mkdir(parents=True, exist_ok=True)
        for ch in ("Diffuse", "Rough", "nor_gl", "Metal", "AO", "arm"):
            if ch not in files:
                continue
            for res in ("2k", "1k"):
                if res in files[ch]:
                    for fmt in ("jpg", "png"):
                        if fmt in files[ch][res]:
                            url = files[ch][res][fmt]["url"]
                            dst = out / f"{ch.lower()}.{fmt}"
                            download_file(url, dst)
                            break
                    break
        print(f"[PH-TEX] OK {aid} ({len(list(out.glob('*')))} maps)", flush=True)
    except Exception as e:
        print(f"[PH-TEX] ERR {aid}: {e}", flush=True)


def fetch_polyhaven_model(aid: str):
    out = PH_MOD_DIR / aid
    if out.exists() and (list(out.glob("*.usd*")) or list(out.glob("*.gltf"))):
        print(f"[PH-MOD] CACHED {aid}", flush=True)
        return
    try:
        files = http_get_json(f"https://api.polyhaven.com/files/{aid}")
        out = PH_MOD_DIR / aid
        out.mkdir(parents=True, exist_ok=True)
        # Prefer native USD (2k -> 1k), fallback to gltf
        for kind in ("usd", "gltf"):
            if kind not in files:
                continue
            for res in ("2k", "1k"):
                if res in files[kind]:
                    entry = files[kind][res]
                    # entry has sub-key like 'usd' or 'gltf'
                    for subfmt, info in entry.items():
                        if not isinstance(info, dict) or "url" not in info:
                            continue
                        main_url = info["url"]
                        main_name = Path(main_url.split("?")[0]).name
                        download_file(main_url, out / main_name)
                        # download all included relative dependencies (textures, sub-usds, bins)
                        for rel_path, inc in (info.get("include") or {}).items():
                            if isinstance(inc, dict) and "url" in inc:
                                download_file(inc["url"], out / rel_path)
                        print(f"[PH-MOD] OK {aid} ({kind}/{res}: {main_name})", flush=True)
                        return
        print(f"[PH-MOD] WARN no usd/gltf for {aid}", flush=True)
    except Exception as e:
        print(f"[PH-MOD] ERR {aid}: {e}", flush=True)


def fetch_simready_asset(api: HfApi, asset: str):
    try:
        prefix = f"{asset}/simready_usd"
        marker = SIMREADY_DIR / asset / ".done_v2"
        if marker.exists():
            print(f"[SIMREADY] CACHED {asset}", flush=True)
            return
        files = list(api.list_repo_tree("nvidia/simready-assets", path_in_repo=prefix, repo_type="dataset", recursive=True))
        n_dl = 0
        for f in files:
            p = getattr(f, "path", None)
            if not p or not hasattr(f, "size") or f.size is None:
                continue
            if any(bad in p for bad in ("/.thumbs/", "/payloads/MuJoCo/", "/payloads/Newton/")):
                continue
            # Inside source_assets/, keep all .mdl shaders and textures (.png/.jpg/.exr), skip huge .fbx/.blend raw files
            if "/source_assets/" in p and not p.lower().endswith((".mdl", ".png", ".jpg", ".jpeg", ".exr", ".mtlx")):
                continue
            dst = SIMREADY_DIR / p
            if dst.exists() and dst.stat().st_size > 0:
                n_dl += 1
                continue
            hf_hub_download(
                repo_id="nvidia/simready-assets",
                repo_type="dataset",
                filename=p,
                local_dir=str(SIMREADY_DIR),
            )
            n_dl += 1
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(str(n_dl))
        print(f"[SIMREADY] OK {asset} ({n_dl} files)", flush=True)
    except Exception as e:
        print(f"[SIMREADY] ERR {asset}: {e}", flush=True)


def main():
    print(f"=== 1. Downloading {len(POLYHAVEN_HDRIS)} PolyHaven HDRIs, {len(POLYHAVEN_TEXTURES)} PBR textures, {len(POLYHAVEN_MODELS)} USD models ===", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = []
        for aid in POLYHAVEN_HDRIS:
            futs.append(ex.submit(fetch_polyhaven_hdri, aid))
        for aid in POLYHAVEN_TEXTURES:
            futs.append(ex.submit(fetch_polyhaven_texture, aid))
        for aid in POLYHAVEN_MODELS:
            futs.append(ex.submit(fetch_polyhaven_model, aid))
        for f in concurrent.futures.as_completed(futs):
            f.result()

    print(f"\n=== 2. Downloading {len(SIMREADY_ASSETS)} NVIDIA SimReady OpenUSD assets (targeted per-asset tree) ===", flush=True)
    api = HfApi()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fetch_simready_asset, api, a) for a in SIMREADY_ASSETS]
        for f in concurrent.futures.as_completed(futs):
            f.result()
    print(f"=== ALL DOWNLOADS COMPLETE -> {ROOT} ===", flush=True)


if __name__ == "__main__":
    main()
