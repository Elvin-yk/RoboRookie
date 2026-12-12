#!/usr/bin/env python3
"""True 3D-object-space seamless multi-pathology rotten apple baker for RoboRookie fruit_basket.

Generates 5 genuinely distinct, real-world household spoiled/rotten apple species & 3D deformations
on 5 different photogrammetry apple meshes (zero UV-island seam artifacts, zero single-template look):
  0. bitter_rot   (apple_b01): Deep concave bull's-eye saucer rot + concentric dehydration rings & warm spore specks
  1. blue_mold    (apple_c01): Penicillium expansum soft sunken collapse + white mycelium halo + powdery sage-teal mold
  2. soft_split   (apple_d01): Broad flattened dark brown soft-rot collapse + sculpted weeping skin-split fissure
  3. shriveled    (apple_e01): Dehydrated old puckered/wrinkled leathery shrunken apple + oxidized dark bruise patches
  4. wormhole_scab(apple_f01): Deep dark punctured wormhole cavity + multiple scattered sunken corky scab/bruise craters
"""
from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from isaaclab.app import AppLauncher

app = AppLauncher({"headless": True}).app

from pxr import Gf, Usd, UsdGeom
import isaacsim

_DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "assets"
ASSETS_ROOT = Path(os.environ.get("ROBOROOKIE_ASSETS_DIR", str(_DEFAULT_ROOT))).expanduser().resolve()
SIMREADY_DIR = ASSETS_ROOT / "simready"
OUT_BASE = ASSETS_ROOT / "rotten_apples"
MDL_SRC = Path(os.environ.get("ISAAC_MDL_BASE_DIR", str(Path(isaacsim.__file__).resolve().parent / "kit" / "mdl" / "core" / "Base")))


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rasterize_3d_dir_map(pts: np.ndarray, dirs: np.ndarray, tris_v: np.ndarray, tris_uv: np.ndarray, S: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize interpolated 3D surface unit directions into an (S, S, 3) texture-space map (zero UV seams!)."""
    dir_map = np.zeros((S, S, 3), dtype=np.float32)
    hit = np.zeros((S, S), dtype=bool)

    px = (tris_uv[:, :, 0] % 1.0) * (S - 1)
    py = (1.0 - (tris_uv[:, :, 1] % 1.0)) * (S - 1)

    for t in range(len(tris_v)):
        x0, x1, x2 = px[t, 0], px[t, 1], px[t, 2]
        y0, y1, y2 = py[t, 0], py[t, 1], py[t, 2]
        if max(abs(x1 - x0), abs(x2 - x0), abs(x2 - x1)) > S * 0.45:
            continue
        if max(abs(y1 - y0), abs(y2 - y0), abs(y2 - y1)) > S * 0.45:
            continue
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-6:
            continue
        xmin = max(0, int(math.floor(min(x0, x1, x2))))
        xmax = min(S - 1, int(math.ceil(max(x0, x1, x2))))
        ymin = max(0, int(math.floor(min(y0, y1, y2))))
        ymax = min(S - 1, int(math.ceil(max(y0, y1, y2))))
        if xmax < xmin or ymax < ymin:
            continue
        gx = np.arange(xmin, xmax + 1, dtype=np.float32)[None, :]
        gy = np.arange(ymin, ymax + 1, dtype=np.float32)[:, None]
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / denom
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
        if not np.any(inside):
            continue
        d0, d1, d2 = dirs[tris_v[t, 0]], dirs[tris_v[t, 1]], dirs[tris_v[t, 2]]
        interp = w0[:, :, None] * d0 + w1[:, :, None] * d1 + w2[:, :, None] * d2
        sub_d = dir_map[ymin:ymax + 1, xmin:xmax + 1]
        sub_h = hit[ymin:ymax + 1, xmin:xmax + 1]
        sub_d[inside] = interp[inside]
        sub_h[inside] = True

    for _ in range(6):
        miss = ~hit
        if not np.any(miss):
            break
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            shifted_h = np.roll(np.roll(hit, dy, axis=0), dx, axis=1)
            fill = miss & shifted_h
            if np.any(fill):
                shifted_d = np.roll(np.roll(dir_map, dy, axis=0), dx, axis=1)
                dir_map[fill] = shifted_d[fill]
                hit[fill] = True
                miss = ~hit

    norms = np.linalg.norm(dir_map, axis=-1, keepdims=True)
    dir_map = np.where(norms > 1e-6, dir_map / np.maximum(norms, 1e-6), 0.0)
    return dir_map, hit


def _make_tangent_basis(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = np.array([0.0, 0.0, 1.0]) if abs(v[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    t1 = np.cross(v, ref)
    t1 = t1 / max(np.linalg.norm(t1), 1e-8)
    t2 = np.cross(v, t1)
    t2 = t2 / max(np.linalg.norm(t2), 1e-8)
    return t1, t2


def bake_one_rotten_apple(
    idx: int,
    src_name: str,
    pathology: str,
    lesion_zup: tuple[float, float, float],
    rot_rad: float,
    seed: int,
) -> list[float]:
    src_dir = SIMREADY_DIR / src_name / "simready_usd"
    dst_dir = OUT_BASE / f"rotten_apple_{idx}"
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir, symlinks=False)

    sa_dir = dst_dir / "source_assets"
    sa_dir.mkdir(parents=True, exist_ok=True)
    for m in MDL_SRC.glob("*.mdl"):
        dst_m = sa_dir / m.name
        if not dst_m.exists():
            os.symlink(m, dst_m)

    lz = np.asarray(lesion_zup, dtype=np.float64)
    lz = lz / np.linalg.norm(lz)

    # Inspect TOP-LEVEL USD stage upAxis & Mesh world transform (including instance proxies!)
    top_usds = [p for p in sorted(dst_dir.iterdir()) if p.is_file() and p.suffix.lower() in (".usd", ".usda", ".usdc")]
    top_st = Usd.Stage.Open(str(top_usds[0])) if top_usds else None
    top_up = str(UsdGeom.GetStageUpAxis(top_st) or "Z").upper() if top_st else "Z"
    mesh_world_R = np.eye(3, dtype=np.float64)
    if top_st is not None:
        xc = UsdGeom.XformCache(Usd.TimeCode.Default())
        for tp in Usd.PrimRange.Stage(top_st, Usd.TraverseInstanceProxies()):
            if tp.IsA(UsdGeom.Mesh):
                M = xc.GetLocalToWorldTransform(tp).RemoveScaleShear().ExtractRotationMatrix()
                mesh_world_R = np.array([[M[j][i] for j in range(3)] for i in range(3)], dtype=np.float64)
                break

    def _zup_to_local(vec_zup: np.ndarray) -> np.ndarray:
        v = vec_zup / max(np.linalg.norm(vec_zup), 1e-8)
        vs = np.array([v[0], v[2], -v[1]], dtype=np.float64) if top_up == "Y" else v.copy()
        vl = mesh_world_R.T @ vs
        return vl / max(np.linalg.norm(vl), 1e-8)

    lesion_local = _zup_to_local(lz)
    t1_loc, t2_loc = _make_tangent_basis(lesion_local)

    # Secondary lesion satellites for multi-spot / wormhole_scab & shriveled varieties
    sat1_local = _zup_to_local(lz + np.array([-0.22, 0.58, 0.18]))
    sat2_local = _zup_to_local(lz + np.array([-0.15, -0.52, -0.24]))

    geom_files = (
        sorted((dst_dir / "payloads").glob("geometr*.usd*"))
        + sorted((dst_dir / "source_assets").glob("*.usd*"))
        + top_usds
    )
    S_MAP = 512
    dir_map_final = None
    hit_final = None

    for gf in geom_files:
        st = Usd.Stage.Open(str(gf))
        if st is None:
            continue

        modified = False
        for p in st.Traverse():
            if not p.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(p)
            pts_raw = mesh.GetPointsAttr().Get()
            fvc = mesh.GetFaceVertexCountsAttr().Get()
            fvi = mesh.GetFaceVertexIndicesAttr().Get()
            if not pts_raw or not fvc or not fvi or len(pts_raw) < 100:
                continue
            pv = UsdGeom.PrimvarsAPI(mesh)
            st_pv = pv.GetPrimvar("st") or pv.GetPrimvar("UVMap")
            if not st_pv or not st_pv.HasValue():
                for cand in pv.GetPrimvars():
                    if "texcoord" in str(cand.GetTypeName()).lower() or "float2" in str(cand.GetTypeName()).lower():
                        st_pv = cand
                        break
            if not st_pv or not st_pv.HasValue():
                continue
            uvs_raw = st_pv.ComputeFlattened()
            if not uvs_raw:
                continue
            interp = st_pv.GetInterpolation()

            pts = np.array([[v[0], v[1], v[2]] for v in pts_raw], dtype=np.float64)
            ctr = pts.mean(axis=0)
            rel = pts - ctr
            radii = np.linalg.norm(rel, axis=1)
            mean_r = float(np.median(radii))
            dirs = rel / np.maximum(radii[:, None], 1e-8)

            uvs_arr = np.array([[u[0], u[1]] for u in uvs_raw], dtype=np.float32)
            tris_v_list = []
            tris_uv_list = []
            off = 0
            for cnt in fvc:
                for k in range(1, cnt - 1):
                    v0, v1, v2 = fvi[off], fvi[off + k], fvi[off + k + 1]
                    tris_v_list.append((v0, v1, v2))
                    if interp == UsdGeom.Tokens.faceVarying:
                        tris_uv_list.append((uvs_arr[off], uvs_arr[off + k], uvs_arr[off + k + 1]))
                    else:
                        tris_uv_list.append((uvs_arr[v0], uvs_arr[v1], uvs_arr[v2]))
                off += cnt

            tris_v = np.asarray(tris_v_list, dtype=np.int32)
            tris_uv = np.asarray(tris_uv_list, dtype=np.float32)
            dir_map_final, hit_final = _rasterize_3d_dir_map(pts, dirs.astype(np.float32), tris_v, tris_uv, S=S_MAP)

            # Pathology-specific 3D mesh deformation (distinct real-world physical shapes!)
            cos_a = np.clip(dirs @ lesion_local, -1.0, 1.0)
            v_ang = np.arccos(cos_a)
            n_v = 0.06 * np.sin(7.0 * dirs[:, 0] + 5.0 * dirs[:, 1] + seed) * np.cos(6.0 * dirs[:, 2] - 4.0 * dirs[:, 0])

            if pathology == "bitter_rot":
                # Deep saucer-shaped concave rot dish
                dent = _smoothstep(rot_rad * 1.04, 0.05, v_ang + n_v)
                indent = (0.115 * mean_r) * (dent ** 1.35)
                new_pts = pts - dirs * indent[:, None]
            elif pathology == "blue_mold":
                # Soft sunken mushy bowl + subtle raised powdery fungal cushion bump in center
                dent = _smoothstep(rot_rad * 1.08, 0.08, v_ang + n_v)
                puff = _smoothstep(rot_rad * 0.45, 0.05, v_ang + 0.5 * n_v) * (0.5 + 0.5 * np.sin(24.0 * dirs[:, 0] + 19.0 * dirs[:, 1]))
                indent = (0.105 * mean_r) * (dent ** 1.3) - (0.022 * mean_r) * puff
                new_pts = pts - dirs * indent[:, None]
            elif pathology == "soft_split":
                # Broad flattened soft-rot collapse + sharp weeping vertical-diagonal skin-split fissure crease!
                dent = _smoothstep(rot_rad * 1.15, 0.08, v_ang + n_v)
                u_t = dirs @ t1_loc
                v_t = dirs @ t2_loc
                crack_line = np.abs(u_t + 0.08 * np.sin(9.0 * v_t))
                crack_m = _smoothstep(0.11, 0.015, crack_line) * _smoothstep(rot_rad * 0.72, 0.12, np.abs(v_t)) * (cos_a > 0.25)
                indent = (0.108 * mean_r) * (dent ** 1.25) + (0.085 * mean_r) * crack_m
                new_pts = pts - dirs * indent[:, None]
            elif pathology == "shriveled":
                # Dehydrated old puckered/wrinkled shrunken apple: whole-cheek longitudinal & radial skin wrinkles + slumped flats!
                pole_axis = _zup_to_local(np.array([0.0, 0.0, 1.0]))
                p_t1, p_t2 = _make_tangent_basis(pole_axis)
                az = np.arctan2(dirs @ p_t2, dirs @ p_t1)
                lat = dirs @ pole_axis
                # Crisp realistic dehydration puckering ribs + uneven slumped dry hollows
                wrinkle1 = np.sin(13.0 * az + 4.5 * lat + seed) * np.cos(7.5 * lat - 2.0 * az)
                wrinkle2 = np.sin(23.0 * az - 9.0 * lat + 1.4)
                equator_w = np.clip(1.0 - 0.55 * (lat ** 2), 0.35, 1.0)
                cheek_slump = _smoothstep(rot_rad * 1.45, 0.10, v_ang + n_v)
                indent = (0.042 * mean_r) * equator_w * (0.5 + 0.35 * wrinkle1 + 0.15 * wrinkle2) + (0.085 * mean_r) * (cheek_slump ** 1.3)
                # Slightly shrunken overall scale (~93%) like a moisture-lost old apple!
                new_pts = ctr + (rel * 0.93) - dirs * indent[:, None]
            else:  # wormhole_scab
                # Deep narrow punctured wormhole tunnel + 2 secondary sunken corky scab/bitter-pit craters!
                v_ang1 = np.arccos(np.clip(dirs @ sat1_local, -1.0, 1.0))
                v_ang2 = np.arccos(np.clip(dirs @ sat2_local, -1.0, 1.0))
                hole = _smoothstep(0.24, 0.03, v_ang + 0.3 * n_v)
                rim_dent = _smoothstep(rot_rad * 0.85, 0.12, v_ang + n_v)
                c1 = _smoothstep(0.42, 0.06, v_ang1 + n_v)
                c2 = _smoothstep(0.36, 0.05, v_ang2 + n_v)
                indent = (0.165 * mean_r) * (hole ** 1.5) + (0.058 * mean_r) * rim_dent + (0.075 * mean_r) * c1 + (0.068 * mean_r) * c2
                new_pts = pts - dirs * indent[:, None]

            mesh.GetPointsAttr().Set([Gf.Vec3f(float(x), float(y), float(z)) for x, y, z in new_pts])

            # Recompute outward smooth area-weighted vertex normals so dents/wrinkles/cracks catch real PathTracing light!
            v_norms = np.zeros_like(new_pts)
            p0 = new_pts[tris_v[:, 0]]
            p1 = new_pts[tris_v[:, 1]]
            p2 = new_pts[tris_v[:, 2]]
            fn = np.cross(p1 - p0, p2 - p0)
            np.add.at(v_norms, tris_v[:, 0], fn)
            np.add.at(v_norms, tris_v[:, 1], fn)
            np.add.at(v_norms, tris_v[:, 2], fn)
            vn_len = np.linalg.norm(v_norms, axis=1, keepdims=True)
            v_norms = np.where(vn_len > 1e-10, v_norms / np.maximum(vn_len, 1e-10), dirs)
            if float((v_norms * dirs).sum()) < 0.0:
                v_norms = -v_norms
            mesh.GetNormalsAttr().Set([Gf.Vec3f(float(x), float(y), float(z)) for x, y, z in v_norms])
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            modified = True
            break

        if modified:
            st.GetRootLayer().Save()
            print(f"[ROTTEN-3D] Baked [{pathology}] in {gf.relative_to(ASSETS_ROOT)} (top_up={top_up}, local={lesion_local.round(3)})", flush=True)
            break

    if dir_map_final is None:
        raise RuntimeError(f"Failed to rasterize 3D dir map for {src_name}")

    # Evaluate 100% 3D-CONTINUOUS pathology-specific texture fields on dir_map_final (ZERO UV seams!)
    dx, dy, dz = dir_map_final[:, :, 0], dir_map_final[:, :, 1], dir_map_final[:, :, 2]
    hf = hit_final.astype(np.float32)

    dot_l = np.clip(dx * lesion_local[0] + dy * lesion_local[1] + dz * lesion_local[2], -1.0, 1.0)
    ang3d = np.arccos(dot_l)
    n1 = np.sin(6.5 * dx + 5.2 * dy + seed) * np.cos(5.8 * dz - 4.1 * dx + 0.7 * seed)
    n2 = np.sin(14.3 * dy - 12.7 * dz + 8.9 * dx + 1.3 * seed) * np.cos(11.1 * dx + 13.5 * dz)
    n3 = np.sin(29.0 * dx + 23.0 * dy - 21.0 * dz + 2.1 * seed)
    n4 = np.sin(54.0 * dx - 47.0 * dy + 39.0 * dz + 3.4 * seed)
    ang_pert = ang3d + 0.095 * n1 + 0.048 * n2 + 0.022 * n3

    # Satellite angles for multi-spot wormhole_scab
    ang_s1 = np.arccos(np.clip(dx * sat1_local[0] + dy * sat1_local[1] + dz * sat1_local[2], -1.0, 1.0)) + 0.07 * n1 + 0.03 * n2
    ang_s2 = np.arccos(np.clip(dx * sat2_local[0] + dy * sat2_local[1] + dz * sat2_local[2], -1.0, 1.0)) + 0.07 * n2 + 0.03 * n3

    # Fissure crack mask for soft_split
    u_t = dx * t1_loc[0] + dy * t1_loc[1] + dz * t1_loc[2]
    v_t = dx * t2_loc[0] + dy * t2_loc[1] + dz * t2_loc[2]
    crack_m = _smoothstep(0.095, 0.015, np.abs(u_t + 0.08 * np.sin(9.0 * v_t) + 0.025 * n3)) * _smoothstep(rot_rad * 0.74, 0.10, np.abs(v_t)) * (dot_l > 0.25).astype(np.float32) * hf

    # Wrinkle field for shriveled old apple
    pole_axis = _zup_to_local(np.array([0.0, 0.0, 1.0]))
    p_t1, p_t2 = _make_tangent_basis(pole_axis)
    az_m = np.arctan2(dx * p_t2[0] + dy * p_t2[1] + dz * p_t2[2], dx * p_t1[0] + dy * p_t1[1] + dz * p_t1[2])
    lat_m = dx * pole_axis[0] + dy * pole_axis[1] + dz * pole_axis[2]
    wrinkle_m = (0.5 + 0.5 * np.sin(13.0 * az_m + 4.5 * lat_m + seed) * np.cos(7.5 * lat_m - 2.0 * az_m)) * hf

    tex_dir = dst_dir / "Textures"
    for img_p in sorted(tex_dir.glob("*")):
        if img_p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        low = img_p.name.lower()
        im = Image.open(img_p)
        W, H = im.size

        def _up(m_arr: np.ndarray) -> np.ndarray:
            return np.asarray(
                Image.fromarray(np.clip(m_arr * 255.0, 0, 255).astype(np.uint8)).resize((W, H), Image.Resampling.BICUBIC),
                dtype=np.float32,
            ) / 255.0

        if any(k in low for k in ("albedo", "basecolor", "diffuse", "color", "_bc", "_alb")):
            orig = np.asarray(im.convert("RGB"), dtype=np.float32)
            lum = np.clip(orig.mean(axis=-1, keepdims=True) / 140.0, 0.62, 1.35)

            if pathology == "bitter_rot":
                halo = _up(_smoothstep(rot_rad * 1.48, rot_rad * 0.56, ang_pert) * hf)
                core = _up(_smoothstep(rot_rad * 0.90, rot_rad * 0.24, ang_pert) * hf)
                rings = _up(0.5 + 0.5 * np.sin(ang_pert * 56.0 + 2.2 * n2))
                speck = _up(_smoothstep(rot_rad * 0.52, rot_rad * 0.08, ang_pert) * np.clip((n4 - 0.45) * 3.8, 0.0, 1.0) * hf)
                out = orig * (1.0 - 0.86 * halo[:, :, None]) + (orig * np.array([0.64, 0.45, 0.26])) * (0.86 * halo[:, :, None])
                rot_col = np.stack([(82 + 26 * rings) * lum[:, :, 0], (48 + 18 * rings) * lum[:, :, 0], (24 + 10 * rings) * lum[:, :, 0]], axis=-1)
                out = out * (1.0 - 0.86 * core[:, :, None]) + rot_col * (0.86 * core[:, :, None])
                # Creamy-orange/tan bitter-rot spore pustule pinpoints in concentric rings
                out = out * (1.0 - 0.55 * speck[:, :, None]) + np.array([196.0, 162.0, 118.0]) * (0.55 * speck[:, :, None])

            elif pathology == "blue_mold":
                # Penicillium expansum: soft organic watery brown bruised halo -> delicate dusty cream-gray mycelium mist -> velvety matte sage-teal mold core (ZERO sharp serrated white sticker edge!)
                ang_soft = ang3d + 0.042 * n1 + 0.024 * n2 + 0.016 * n3
                halo = _up(_smoothstep(rot_rad * 1.50, rot_rad * 0.58, ang_soft) * hf)
                soft_tan = _up(_smoothstep(rot_rad * 1.12, rot_rad * 0.42, ang_soft) * hf)
                dust_stipple = _up(np.clip(0.55 + 0.30 * n3 + 0.25 * n4, 0.0, 1.0))
                mycel_w = _up(_smoothstep(rot_rad * 0.78, rot_rad * 0.44, ang_soft) * (1.0 - _smoothstep(rot_rad * 0.48, rot_rad * 0.20, ang_soft)) * hf) * dust_stipple
                mold_core = _up(_smoothstep(rot_rad * 0.62, rot_rad * 0.20, ang_soft) * hf)
                fuzz = _up(0.5 + 0.28 * n3 + 0.22 * n4)
                out = orig * (1.0 - 0.85 * halo[:, :, None]) + (orig * np.array([0.66, 0.49, 0.30])) * (0.85 * halo[:, :, None])
                tan_col = np.stack([(104 + 22 * fuzz) * lum[:, :, 0], (74 + 16 * fuzz) * lum[:, :, 0], (44 + 10 * fuzz) * lum[:, :, 0]], axis=-1)
                out = out * (1.0 - 0.80 * soft_tan[:, :, None]) + tan_col * (0.80 * soft_tan[:, :, None])
                # Delicate powdery off-white/beige fungal frost fading softly into brown rot (NOT harsh white paint!)
                frost_col = np.stack([186 + 24 * fuzz, 182 + 22 * fuzz, 168 + 20 * fuzz], axis=-1)
                out = out * (1.0 - 0.66 * mycel_w[:, :, None]) + frost_col * (0.66 * mycel_w[:, :, None])
                # Authentic velvety matte bluish-sage Penicillium spore cluster with dusty mottling
                mold_col = np.stack([82 + 34 * fuzz, 108 + 32 * fuzz, 92 + 28 * fuzz], axis=-1)
                out = out * (1.0 - 0.86 * mold_core[:, :, None]) + mold_col * (0.86 * mold_core[:, :, None])

            elif pathology == "soft_split":
                halo = _up(_smoothstep(rot_rad * 1.55, rot_rad * 0.62, ang_pert) * hf)
                core = _up(_smoothstep(rot_rad * 0.96, rot_rad * 0.26, ang_pert) * hf)
                crk = _up(crack_m)
                mott = _up(0.5 + 0.3 * n2 + 0.2 * n3)
                out = orig * (1.0 - 0.88 * halo[:, :, None]) + (orig * np.array([0.58, 0.40, 0.24])) * (0.88 * halo[:, :, None])
                rot_col = np.stack([(74 + 24 * mott) * lum[:, :, 0], (44 + 15 * mott) * lum[:, :, 0], (24 + 9 * mott) * lum[:, :, 0]], axis=-1)
                out = out * (1.0 - 0.86 * core[:, :, None]) + rot_col * (0.86 * core[:, :, None])
                # Dark wet split-skin fissure exposing oxidized brown inner flesh
                split_col = np.array([34.0, 20.0, 12.0], dtype=np.float32)
                out = out * (1.0 - 0.92 * crk[:, :, None]) + split_col * (0.92 * crk[:, :, None])

            elif pathology == "shriveled":
                # Dehydrated old puckered apple: muted dull ochre-russet creases across fruit + bruised darkened dry-rot cheek!
                wr = _up(wrinkle_m)
                cheek = _up(_smoothstep(rot_rad * 1.45, rot_rad * 0.40, ang_pert) * hf)
                mott = _up(0.5 + 0.3 * n1 + 0.2 * n3)
                # Desaturate & age the whole fruit slightly into dull leathery ochre-red with darkened wrinkle valleys!
                gray = orig.mean(axis=-1, keepdims=True)
                aged = orig * 0.62 + gray * np.array([0.38, 0.32, 0.22])
                aged = aged * (0.76 + 0.26 * wr[:, :, None])
                bruise_c = np.stack([(94 + 24 * mott) * lum[:, :, 0], (64 + 16 * mott) * lum[:, :, 0], (36 + 10 * mott) * lum[:, :, 0]], axis=-1)
                out = aged * (1.0 - 0.82 * cheek[:, :, None]) + bruise_c * (0.82 * cheek[:, :, None])

            else:  # wormhole_scab
                # Deep dark wormhole pit + warm corky frass collar + 2 scattered sunken dark scab/bitter-pit spots!
                hole = _up(_smoothstep(0.24, 0.06, ang_pert) * hf)
                frass_ring = _up(_smoothstep(0.42, 0.20, ang_pert) * (1.0 - _smoothstep(0.20, 0.09, ang_pert)) * hf)
                halo = _up(_smoothstep(rot_rad * 1.15, 0.26, ang_pert) * hf)
                scab1 = _up(_smoothstep(0.44, 0.14, ang_s1) * hf)
                scab2 = _up(_smoothstep(0.38, 0.12, ang_s2) * hf)
                scab_all = np.clip(scab1 + scab2, 0.0, 1.0)
                mott = _up(0.5 + 0.3 * n3 + 0.2 * n4)
                out = orig * (1.0 - 0.78 * halo[:, :, None]) + (orig * np.array([0.62, 0.46, 0.28])) * (0.78 * halo[:, :, None])
                # Corky olive-brown scab lesions
                scab_col = np.stack([(64 + 26 * mott) * lum[:, :, 0], (50 + 20 * mott) * lum[:, :, 0], (30 + 12 * mott) * lum[:, :, 0]], axis=-1)
                out = out * (1.0 - 0.88 * scab_all[:, :, None]) + scab_col * (0.88 * scab_all[:, :, None])
                # Granular tan frass collar around wormhole entry
                frass_col = np.stack([142 + 32 * mott, 108 + 24 * mott, 66 + 16 * mott], axis=-1)
                out = out * (1.0 - 0.76 * frass_ring[:, :, None]) + frass_col * (0.76 * frass_ring[:, :, None])
                # Deep dark tunnel interior
                out = out * (1.0 - 0.96 * hole[:, :, None]) + np.array([22.0, 14.0, 10.0]) * (0.96 * hole[:, :, None])

            Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(img_p)
            print(f"[ROTTEN-3D] Baked [{pathology}] albedo -> {img_p.relative_to(OUT_BASE)}", flush=True)

        elif any(k in low for k in ("rough", "orm", "arm")):
            if pathology == "shriveled":
                # Entire dehydrated apple turns dull leathery matte (0.82-0.94)
                matte_w = np.full((H, W), 0.78, dtype=np.float32)
                target_r = 228.0
            elif pathology == "blue_mold":
                # Ultra-matte velvety mold (0.97) + matte soft rot rim
                matte_w = _up(_smoothstep(rot_rad * 1.40, rot_rad * 0.45, ang_pert) * hf)
                target_r = 248.0
            elif pathology == "soft_split":
                # Matte rot border, slightly damp glossy weeping fissure center
                halo = _up(_smoothstep(rot_rad * 1.45, rot_rad * 0.50, ang_pert) * hf)
                crk = _up(crack_m)
                matte_w = np.clip(halo - 0.7 * crk, 0.0, 1.0)
                target_r = 234.0
            elif pathology == "wormhole_scab":
                matte_w = _up(np.clip(_smoothstep(rot_rad * 1.10, 0.20, ang_pert) + _smoothstep(0.45, 0.14, ang_s1) + _smoothstep(0.40, 0.12, ang_s2), 0.0, 1.0) * hf)
                target_r = 242.0
            else:
                matte_w = _up(_smoothstep(rot_rad * 1.45, rot_rad * 0.50, ang_pert) * hf)
                target_r = 238.0

            if im.mode == "RGB":
                arr = np.asarray(im, dtype=np.float32)
                arr[:, :, 1] = arr[:, :, 1] * (1.0 - matte_w) + target_r * matte_w
                Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(img_p)
            else:
                arr = np.asarray(im.convert("L"), dtype=np.float32)
                arr = arr * (1.0 - matte_w) + target_r * matte_w
                Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(img_p)

        sa_dst = sa_dir / img_p.name
        if sa_dst.exists() or sa_dst.is_symlink():
            sa_dst.unlink()
        shutil.copy2(img_p, sa_dst)

    return [float(lz[0]), float(lz[1]), float(lz[2])]


def main():
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    specs = [
        (0, "food_produce_apple_b01", "bitter_rot",    (0.96,  0.14, 0.16), 0.66, 17),
        (1, "food_produce_apple_c01", "blue_mold",     (0.95, -0.16, 0.18), 0.68, 41),
        (2, "food_produce_apple_d01", "soft_split",    (0.94,  0.22, 0.15), 0.68, 73),
        (3, "food_produce_apple_e01", "shriveled",     (0.95,  0.10, 0.18), 0.72, 97),
        (4, "food_produce_apple_f01", "wormhole_scab", (0.94, -0.20, 0.14), 0.64, 131),
    ]
    ldirs = {}
    for idx, src_name, pathology, l_zup, r_rad, sd in specs:
        ldirs[f"rotten_apple_{idx}"] = bake_one_rotten_apple(idx, src_name, pathology, l_zup, r_rad, sd)
    (OUT_BASE / "lesion_dirs.json").write_text(json.dumps(ldirs, indent=2))
    print(f"[ROTTEN-3D] ALL 5 MULTI-PATHOLOGY ROTTEN APPLES BAKED -> {ldirs}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        os._exit(1)
