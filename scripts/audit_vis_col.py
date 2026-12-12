#!/usr/bin/env python3
"""Comprehensive Visual-vs-Collision Geometry Auditor for RoboRookie (ARX X5 + all 5 tasks).

Measures exact world-space AABBs, surface-to-surface discrepancies (vis->col and col->vis),
collision approximation modes (including real 3D ConvexHull concavity bridging),
contactOffset/restOffset, missing colliders (including instanceable traps), and phantom colliders.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _scipy_spatial():
    from scipy.spatial import ConvexHull, cKDTree
    return ConvexHull, cKDTree


def sample_triangles(verts: np.ndarray, tris: np.ndarray, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    if len(tris) == 0 or len(verts) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    total = float(areas.sum())
    if total <= 1e-12:
        idx = rng.integers(0, len(verts), size=min(n_samples, len(verts)))
        return verts[idx]
    probs = areas / total
    tri_idx = rng.choice(len(tris), size=n_samples, p=probs)
    r1 = np.sqrt(rng.random(n_samples))[:, None]
    r2 = rng.random(n_samples)[:, None]
    pts = (1.0 - r1) * v0[tri_idx] + r1 * (1.0 - r2) * v1[tri_idx] + r1 * r2 * v2[tri_idx]
    return pts


def transform_points(pts: np.ndarray, mat4: np.ndarray) -> np.ndarray:
    # OpenUSD Gf.Matrix4d uses row-vector convention: p_w = [p, 1] @ M
    if len(pts) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    hom = np.concatenate([pts, np.ones((len(pts), 1), dtype=np.float64)], axis=1)
    out = hom @ mat4
    return out[:, :3]


def cube_mesh(size: float) -> tuple[np.ndarray, np.ndarray]:
    h = 0.5 * float(size)
    verts = np.array([
        [-h, -h, -h], [h, -h, -h], [h, h, -h], [-h, h, -h],
        [-h, -h,  h], [h, -h,  h], [h, h,  h], [-h, h,  h],
    ], dtype=np.float64)
    tris = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
    ], dtype=np.int32)
    return verts, tris


def sphere_mesh(radius: float, n_lat: int = 14, n_lon: int = 24) -> tuple[np.ndarray, np.ndarray]:
    r = float(radius)
    verts = [[0.0, 0.0, r], [0.0, 0.0, -r]]
    for i in range(1, n_lat):
        phi = math.pi * i / n_lat
        sp, cp = math.sin(phi), math.cos(phi)
        for j in range(n_lon):
            th = 2.0 * math.pi * j / n_lon
            verts.append([r * sp * math.cos(th), r * sp * math.sin(th), r * cp])
    verts = np.asarray(verts, dtype=np.float64)
    tris = []
    # Top cap
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        tris.append([0, 2 + j, 2 + jn])
    # Middle bands
    for i in range(n_lat - 2):
        row0 = 2 + i * n_lon
        row1 = 2 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            tris.append([row0 + j, row1 + j, row1 + jn])
            tris.append([row0 + j, row1 + jn, row0 + jn])
    # Bottom cap
    last_row = 2 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        tris.append([1, last_row + jn, last_row + j])
    return verts, np.asarray(tris, dtype=np.int32)


def cylinder_mesh(radius: float, height: float, axis: str = "Z", n_seg: int = 24) -> tuple[np.ndarray, np.ndarray]:
    r, hh = float(radius), 0.5 * float(height)
    verts = [[0.0, 0.0, -hh], [0.0, 0.0, hh]]
    for j in range(n_seg):
        th = 2.0 * math.pi * j / n_seg
        verts.append([r * math.cos(th), r * math.sin(th), -hh])
    for j in range(n_seg):
        th = 2.0 * math.pi * j / n_seg
        verts.append([r * math.cos(th), r * math.sin(th), hh])
    verts = np.asarray(verts, dtype=np.float64)
    if axis == "X":
        verts = verts[:, [2, 1, 0]]
    elif axis == "Y":
        verts = verts[:, [0, 2, 1]]
    tris = []
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        b0, b1 = 2 + j, 2 + jn
        t0, t1 = 2 + n_seg + j, 2 + n_seg + jn
        tris.append([0, b1, b0])
        tris.append([1, t0, t1])
        tris.append([b0, b1, t1])
        tris.append([b0, t1, t0])
    return verts, np.asarray(tris, dtype=np.int32)


def extract_gprim_world(prim, xcache) -> tuple[np.ndarray, np.ndarray]:
    from pxr import UsdGeom
    mat = np.array(xcache.GetLocalToWorldTransform(prim), dtype=np.float64)
    if prim.IsA(UsdGeom.Mesh):
        m = UsdGeom.Mesh(prim)
        pts_attr = m.GetPointsAttr().Get()
        if not pts_attr or len(pts_attr) == 0:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32)
        pts = np.asarray(pts_attr, dtype=np.float64)
        counts = np.asarray(m.GetFaceVertexCountsAttr().Get() or [], dtype=np.int32)
        indices = np.asarray(m.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int32)
        tris = []
        off = 0
        for c in counts:
            if c == 3:
                tris.append([indices[off], indices[off + 1], indices[off + 2]])
            elif c > 3:
                v0 = indices[off]
                for k in range(1, c - 1):
                    tris.append([v0, indices[off + k], indices[off + k + 1]])
            off += c
        tris_arr = np.asarray(tris, dtype=np.int32) if tris else np.zeros((0, 3), dtype=np.int32)
        return transform_points(pts, mat), tris_arr
    elif prim.IsA(UsdGeom.Cube):
        sz = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0)
        v, t = cube_mesh(sz)
        return transform_points(v, mat), t
    elif prim.IsA(UsdGeom.Sphere):
        r = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get() or 1.0)
        v, t = sphere_mesh(r)
        return transform_points(v, mat), t
    elif prim.IsA(UsdGeom.Cylinder):
        cyl = UsdGeom.Cylinder(prim)
        r = float(cyl.GetRadiusAttr().Get() or 1.0)
        h = float(cyl.GetHeightAttr().Get() or 2.0)
        ax = str(cyl.GetAxisAttr().Get() or "Z")
        v, t = cylinder_mesh(r, h, ax)
        return transform_points(v, mat), t
    elif prim.IsA(UsdGeom.Capsule):
        cap = UsdGeom.Capsule(prim)
        r = float(cap.GetRadiusAttr().Get() or 0.5)
        h = float(cap.GetHeightAttr().Get() or 1.0) + 2.0 * r
        ax = str(cap.GetAxisAttr().Get() or "Z")
        v, t = cylinder_mesh(r, h, ax)
        return transform_points(v, mat), t
    return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32)


def collider_world_mesh(prim, xcache, approx_override: str | None = None) -> tuple[np.ndarray, np.ndarray, str]:
    from pxr import UsdGeom, UsdPhysics
    v, t = extract_gprim_world(prim, xcache)
    if len(v) == 0:
        return v, t, "empty"
    if prim.IsA(UsdGeom.Mesh):
        approx = approx_override or "none"
        if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            a = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
            if a:
                approx = str(a)
        if approx == "convexHull" and len(v) >= 4:
            try:
                ConvexHull, _ = _scipy_spatial()
                hull = ConvexHull(v)
                return v, hull.simplices.astype(np.int32), approx
            except Exception:
                return v, t, approx + "(hull_err)"
        elif approx == "boundingCube":
            # Compute local AABB then transform OBB
            m = UsdGeom.Mesh(prim)
            lpts = np.asarray(m.GetPointsAttr().Get(), dtype=np.float64)
            lo, hi = lpts.min(axis=0), lpts.max(axis=0)
            c = 0.5 * (lo + hi)
            s = hi - lo
            cv, ct = cube_mesh(1.0)
            cv = cv * s + c
            mat = np.array(xcache.GetLocalToWorldTransform(prim), dtype=np.float64)
            return transform_points(cv, mat), ct, approx
        elif approx == "boundingSphere":
            c = 0.5 * (v.min(axis=0) + v.max(axis=0))
            r = float(np.linalg.norm(v - c, axis=1).max())
            sv, st = sphere_mesh(r)
            return sv + c, st, approx
        return v, t, approx
    else:
        return v, t, prim.GetTypeName()


def _find_inherited_collision(prim, root_path):
    """USD CollisionAPI/MeshCollisionAPI can live on the Gprim itself OR an ancestor Xform (as in ARX.usd)."""
    from pxr import PhysxSchema, UsdPhysics
    cur = prim
    while cur and cur.IsValid():
        if cur.HasAPI(UsdPhysics.CollisionAPI):
            ce = UsdPhysics.CollisionAPI(cur).GetCollisionEnabledAttr().Get()
            if ce is False:
                return None, None, None, None
            approx = None
            if cur.HasAPI(UsdPhysics.MeshCollisionAPI):
                a = UsdPhysics.MeshCollisionAPI(cur).GetApproximationAttr().Get()
                if a:
                    approx = str(a)
            co = ro = None
            if cur.HasAPI(PhysxSchema.PhysxCollisionAPI):
                px = PhysxSchema.PhysxCollisionAPI(cur)
                cval = px.GetContactOffsetAttr().Get()
                rval = px.GetRestOffsetAttr().Get()
                if cval is not None and math.isfinite(cval):
                    co = round(float(cval) * 1000.0, 2)
                if rval is not None and math.isfinite(rval):
                    ro = round(float(rval) * 1000.0, 2)
            return cur, approx, co, ro
        if cur.GetPath() == root_path:
            break
        cur = cur.GetParent()
    return None, None, None, None


def collect_meshes(stage, prim_paths: list[str], xcache) -> dict[str, Any]:
    from pxr import Usd, UsdGeom

    vis_meshes = []
    col_meshes = []
    approx_set = set()
    contact_offsets = set()
    rest_offsets = set()
    vis_prim_names = []
    col_prim_names = []
    instanceable_hits = []

    for root_str in prim_paths:
        root = stage.GetPrimAtPath(root_str)
        if not root or not root.IsValid():
            continue
        root_path = root.GetPath()
        for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if p.IsInstance():
                instanceable_hits.append(str(p.GetPath()))
            if not p.IsA(UsdGeom.Gprim):
                continue
            img = UsdGeom.Imageable(p)
            purpose = img.ComputePurpose()
            vis = img.ComputeVisibility()
            col_owner, approx_ovr, co, ro = _find_inherited_collision(p, root_path)

            is_vis = (purpose != UsdGeom.Tokens.guide) and (vis != UsdGeom.Tokens.invisible)
            if is_vis:
                v, t = extract_gprim_world(p, xcache)
                if len(v) > 0:
                    vis_meshes.append((v, t))
                    vis_prim_names.append(str(p.GetPath()))
            if col_owner is not None:
                cv, ct, approx = collider_world_mesh(p, xcache, approx_override=approx_ovr)
                if len(cv) > 0:
                    col_meshes.append((cv, ct))
                    approx_set.add(approx)
                    col_prim_names.append(str(p.GetPath()))
                    if co is not None:
                        contact_offsets.add(co)
                    if ro is not None:
                        rest_offsets.add(ro)

    return {
        "vis_meshes": vis_meshes,
        "col_meshes": col_meshes,
        "approx": sorted(approx_set),
        "contact_offset_mm": sorted(contact_offsets),
        "rest_offset_mm": sorted(rest_offsets),
        "n_vis_prims": len(vis_meshes),
        "n_col_prims": len(col_meshes),
        "vis_prims": vis_prim_names[:5],
        "col_prims": col_prim_names[:5],
        "n_instanceable": len(instanceable_hits),
    }


def _point_to_triangles_dist_gpu(pts: np.ndarray, verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Exact minimum Euclidean distance from each point in pts (N,3) to triangle mesh (verts, tris) on CUDA."""
    import torch
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    P = torch.as_tensor(pts, dtype=torch.float32, device=device)  # (N, 3)
    V = torch.as_tensor(verts, dtype=torch.float32, device=device)
    T = torch.as_tensor(tris, dtype=torch.long, device=device)
    if len(T) == 0 or len(P) == 0:
        return np.zeros(len(pts), dtype=np.float64)
    A = V[T[:, 0]]  # (M, 3)
    B = V[T[:, 1]]
    C = V[T[:, 2]]
    AB = B - A
    AC = C - A
    BC = C - B

    N = P.shape[0]
    M = T.shape[0]
    min_d2 = torch.full((N,), float("inf"), dtype=torch.float32, device=device)
    # Chunk over triangles to stay well within GPU memory even for high-poly scans
    tri_chunk = max(1, min(M, 4000000 // max(N, 1)))
    for s in range(0, M, tri_chunk):
        e = min(M, s + tri_chunk)
        a = A[s:e][None, :, :]    # (1, m, 3)
        ab = AB[s:e][None, :, :]
        ac = AC[s:e][None, :, :]
        p = P[:, None, :]         # (N, 1, 3)
        ap = p - a

        # Real-Time Collision Detection (Ericson) exact closest point on triangle
        d1 = (ab * ap).sum(-1)
        d2 = (ac * ap).sum(-1)
        d3 = (ab * (p - B[s:e][None])).sum(-1)
        d4 = (ac * (p - B[s:e][None])).sum(-1)
        d5 = (ab * (p - C[s:e][None])).sum(-1)
        d6 = (ac * (p - C[s:e][None])).sum(-1)

        vc = d1 * d4 - d3 * d2
        vb = d5 * d2 - d1 * d6
        va = d3 * d6 - d5 * d4

        # Start with interior projection (barycentric)
        denom = (va + vb + vc).clamp(min=1e-12)
        v_in = vb / denom
        w_in = vc / denom
        q = a + v_in.unsqueeze(-1) * ab + w_in.unsqueeze(-1) * ac

        # Edge BC
        mask = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        w = ((d4 - d3) / ((d4 - d3) + (d5 - d6)).clamp(min=1e-12)).clamp(0.0, 1.0)
        q = torch.where(mask.unsqueeze(-1), B[s:e][None] + w.unsqueeze(-1) * BC[s:e][None], q)

        # Edge AC
        mask = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        w = (d2 / (d2 - d6).clamp(min=1e-12)).clamp(0.0, 1.0)
        q = torch.where(mask.unsqueeze(-1), a + w.unsqueeze(-1) * ac, q)

        # Edge AB
        mask = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        v = (d1 / (d1 - d3).clamp(min=1e-12)).clamp(0.0, 1.0)
        q = torch.where(mask.unsqueeze(-1), a + v.unsqueeze(-1) * ab, q)

        # Vertex C
        mask = (d6 >= 0) & (d5 <= d6)
        q = torch.where(mask.unsqueeze(-1), C[s:e][None], q)

        # Vertex B
        mask = (d3 >= 0) & (d4 <= d3)
        q = torch.where(mask.unsqueeze(-1), B[s:e][None], q)

        # Vertex A
        mask = (d1 <= 0) & (d2 <= 0)
        q = torch.where(mask.unsqueeze(-1), a, q)

        d2_chunk = ((p - q) ** 2).sum(-1).min(dim=1).values
        min_d2 = torch.minimum(min_d2, d2_chunk)

    return torch.sqrt(min_d2.clamp(min=0.0)).detach().cpu().numpy().astype(np.float64)


def merge_and_sample(meshes: list[tuple[np.ndarray, np.ndarray]], n_samples: int, rng: np.random.Generator):
    if not meshes:
        return None, None, np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32)
    all_v = np.concatenate([v for v, _ in meshes], axis=0)
    vmin = all_v.min(axis=0)
    vmax = all_v.max(axis=0)
    verts_cat = []
    tris_cat = []
    off = 0
    for v, t in meshes:
        verts_cat.append(v)
        if len(t) > 0:
            tris_cat.append(t + off)
        off += len(v)
    V = np.concatenate(verts_cat, axis=0)
    T = np.concatenate(tris_cat, axis=0) if tris_cat else np.zeros((0, 3), dtype=np.int32)
    pts = sample_triangles(V, T, n_samples, rng)
    return vmin, vmax, pts, V, T


def analyze_entity(name: str, stage, prim_paths: list[str], xcache, rng: np.random.Generator, n_samples: int = 1200) -> dict[str, Any]:
    info = collect_meshes(stage, prim_paths, xcache)
    vis_min, vis_max, vis_pts, vis_V, vis_T = merge_and_sample(info["vis_meshes"], n_samples, rng)
    col_min, col_max, col_pts, col_V, col_T = merge_and_sample(info["col_meshes"], n_samples, rng)

    rec: dict[str, Any] = {
        "name": name,
        "paths": prim_paths,
        "n_vis": info["n_vis_prims"],
        "n_col": info["n_col_prims"],
        "approx": info["approx"],
        "contact_offset_mm": info["contact_offset_mm"],
        "rest_offset_mm": info["rest_offset_mm"],
        "n_instanceable": info["n_instanceable"],
    }

    if vis_min is not None:
        vsz = (vis_max - vis_min) * 1000.0
        vc = 0.5 * (vis_min + vis_max) * 1000.0
        rec["vis_size_mm"] = [round(float(x), 1) for x in vsz]
        rec["vis_center_mm"] = [round(float(x), 1) for x in vc]
        rec["vis_z_mm"] = [round(float(vis_min[2] * 1000), 1), round(float(vis_max[2] * 1000), 1)]
    if col_min is not None:
        csz = (col_max - col_min) * 1000.0
        cc = 0.5 * (col_min + col_max) * 1000.0
        rec["col_size_mm"] = [round(float(x), 1) for x in csz]
        rec["col_center_mm"] = [round(float(x), 1) for x in cc]
        rec["col_z_mm"] = [round(float(col_min[2] * 1000), 1), round(float(col_max[2] * 1000), 1)]

    if vis_min is not None and col_min is not None:
        dsize = (col_max - col_min - (vis_max - vis_min)) * 1000.0
        dcen = (0.5 * (col_min + col_max) - 0.5 * (vis_min + vis_max)) * 1000.0
        face_err = np.maximum(np.abs(col_min - vis_min), np.abs(col_max - vis_max)) * 1000.0
        rec["dsize_mm"] = [round(float(x), 1) for x in dsize]
        rec["dcenter_mm"] = [round(float(x), 1) for x in dcen]
        rec["max_aabb_face_err_mm"] = round(float(face_err.max()), 1)

        if len(vis_pts) > 0 and len(col_pts) > 0 and len(vis_T) > 0 and len(col_T) > 0:
            d_v2c = _point_to_triangles_dist_gpu(vis_pts, col_V, col_T) * 1000.0
            d_c2v = _point_to_triangles_dist_gpu(col_pts, vis_V, vis_T) * 1000.0
            rec["vis_to_col_p95_mm"] = round(float(np.percentile(d_v2c, 95)), 1)
            rec["vis_to_col_max_mm"] = round(float(d_v2c.max()), 1)
            rec["col_to_vis_p95_mm"] = round(float(np.percentile(d_c2v, 95)), 1)
            rec["col_to_vis_max_mm"] = round(float(d_c2v.max()), 1)
            rec["status"] = "OK"
            if (
                rec["max_aabb_face_err_mm"] > 6.0
                or rec["vis_to_col_p95_mm"] > 6.0
                or rec["col_to_vis_p95_mm"] > 6.0
            ):
                rec["status"] = "MISMATCH"
            elif (
                rec["max_aabb_face_err_mm"] > 3.0
                or rec["vis_to_col_p95_mm"] > 3.0
                or rec["col_to_vis_p95_mm"] > 3.0
            ):
                rec["status"] = "MINOR"
    elif vis_min is not None and col_min is None:
        rec["status"] = "NO_COLLIDER"
    elif vis_min is None and col_min is not None:
        rec["status"] = "PHANTOM_COLLIDER"
    else:
        rec["status"] = "EMPTY"

    return rec


def run_task_audit(task_id: str, out_json: str):
    from isaaclab.app import AppLauncher
    app = AppLauncher({"headless": True, "enable_cameras": True}).app

    sys.path.insert(0, os.getcwd())
    from pxr import Usd, UsdGeom, UsdPhysics

    if task_id == "cabinet_gold":
        from roborookie.scenes.cabinet_gold import build_cabinet_gold_scene
        env, _ = build_cabinet_gold_scene(seed=0)
    elif task_id == "cat_litter":
        from roborookie.scenes.cat_litter import build_cat_litter_scene
        env, _ = build_cat_litter_scene(seed=0)
    elif task_id == "foam_parcel":
        from roborookie.scenes.foam_parcel import build_foam_parcel_scene
        env, _ = build_foam_parcel_scene(seed=0)
    elif task_id == "valet_tokens":
        from roborookie.scenes.valet_tokens import build_valet_tokens_scene
        env, _ = build_valet_tokens_scene(seed=0)
    elif task_id == "fruit_basket":
        from roborookie.scenes.fruit_basket import build_fruit_basket_scene
        env, _ = build_fruit_basket_scene(seed=0)
    else:
        raise ValueError(task_id)

    stage = env.stage
    xcache = UsdGeom.XformCache(Usd.TimeCode.Default())
    rng = np.random.default_rng(42)
    results = []

    # 1. Audit Robot (ARX X5) and TableTop on cabinet_gold
    if task_id == "cabinet_gold":
        arm = stage.GetPrimAtPath("/World/LeftArm")
        print("=== ARX X5 /World/LeftArm tree (with Gprim/CollisionAPI) ===")
        for p in Usd.PrimRange(arm, Usd.TraverseInstanceProxies()):
            rel = str(p.GetPath())[len("/World/LeftArm"):]
            if rel.count("/") <= 3 or p.HasAPI(UsdPhysics.CollisionAPI) or p.IsA(UsdGeom.Gprim):
                img = UsdGeom.Imageable(p) if p.IsA(UsdGeom.Imageable) else None
                purp = str(img.ComputePurpose()) if img else ""
                vis = str(img.ComputeVisibility()) if img else ""
                col = p.HasAPI(UsdPhysics.CollisionAPI)
                appx = str(UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get()) if p.HasAPI(UsdPhysics.MeshCollisionAPI) else ""
                if col or p.IsA(UsdGeom.Gprim) or rel.count("/") == 1:
                    print(f"  {rel:52s} type={p.GetTypeName():10s} vis={vis:9s} purp={purp:7s} col={col} approx={appx}")

        for ch in arm.GetChildren():
            if ch.GetTypeName() in ("Xform", "Scope") and ch.GetName() not in ("Joints", "Looks"):
                r = analyze_entity(f"ARX_X5/{ch.GetName()}", stage, [str(ch.GetPath())], xcache, rng)
                if r["n_vis"] > 0 or r["n_col"] > 0:
                    results.append(r)

        # Audit all static environment colliders outside Arms & Task (e.g. TableTop, Walls, Floor)
        for top_ch in stage.GetPrimAtPath("/World").GetChildren():
            nm = top_ch.GetName()
            if nm in ("LeftArm", "RightArm", "Task", "Looks", "Lights", "Backdrop") or nm.startswith("Cam"):
                continue
            r = analyze_entity(f"Env/{nm}", stage, [str(top_ch.GetPath())], xcache, rng)
            if r["n_vis"] > 0 or r["n_col"] > 0:
                results.append(r)

    # 2. Task-specific entities under /World/Task
    task_root = stage.GetPrimAtPath("/World/Task")
    if task_id == "cabinet_gold":
        results.append(analyze_entity("cabinet_gold/Cabinet_Carcass", stage, ["/World/Task/Cabinet/Carcass"], xcache, rng, n_samples=4000))
        # Audit one drawer of each variant (r0_c0=v0, r0_c1=v1, r0_c2=v2) + check handle specifically
        for dr in ("Drawer_r0_c0", "Drawer_r0_c1", "Drawer_r0_c2"):
            results.append(analyze_entity(f"cabinet_gold/{dr}", stage, [f"/World/Task/Cabinet/{dr}"], xcache, rng, n_samples=4000))
        for ch in task_root.GetChildren():
            nm = ch.GetName()
            if nm.startswith("GoldBar_"):
                results.append(analyze_entity(f"cabinet_gold/{nm}", stage, [str(ch.GetPath())], xcache, rng))
                break
        if stage.GetPrimAtPath("/World/Task/DeliveryTray").IsValid():
            results.append(analyze_entity("cabinet_gold/DeliveryTray", stage, ["/World/Task/DeliveryTray"], xcache, rng))

    elif task_id == "cat_litter":
        results.append(analyze_entity("cat_litter/LitterMat", stage, ["/World/Task/LitterMat"], xcache, rng))
        results.append(analyze_entity("cat_litter/TofuRefillPouch", stage, ["/World/Task/TofuRefillPouch"], xcache, rng))
        results.append(analyze_entity("cat_litter/SpareLinerRoll", stage, ["/World/Task/SpareLinerRoll"], xcache, rng))
        results.append(analyze_entity("cat_litter/LitterBox", stage, ["/World/Task/LitterBox"], xcache, rng, n_samples=4000))
        results.append(analyze_entity("cat_litter/LitterScoop", stage, ["/World/Task/LitterScoop"], xcache, rng, n_samples=4000))
        results.append(analyze_entity("cat_litter/WasteBin", stage, ["/World/Task/WasteBin", "/World/Task/WasteBinCollider"], xcache, rng, n_samples=4000))
        for i in range(3):
            p = f"/World/Task/LitterClump_{i}"
            if stage.GetPrimAtPath(p).IsValid():
                results.append(analyze_entity(f"cat_litter/LitterClump_v{i}", stage, [p], xcache, rng))
        for i in range(5):
            p = f"/World/Task/TofuPellet_{i:04d}"
            if stage.GetPrimAtPath(p).IsValid():
                results.append(analyze_entity(f"cat_litter/TofuPellet_v{i}", stage, [p], xcache, rng))

    elif task_id == "foam_parcel":
        results.append(analyze_entity("foam_parcel/ShippingBox", stage, ["/World/Task/ShippingBox"], xcache, rng, n_samples=4000))
        results.append(analyze_entity("foam_parcel/TargetCan_0", stage, ["/World/Task/TargetCan_0"], xcache, rng))
        results.append(analyze_entity("foam_parcel/DeliveryMat", stage, ["/World/Task/DeliveryMat"], xcache, rng))
        seen_prefix = set()
        for ch in task_root.GetChildren():
            nm = ch.GetName()
            if nm in ("ShippingBox", "DeliveryMat") or nm.startswith("TargetCan_"):
                continue
            pref = nm.split("_")[0]
            if pref not in seen_prefix:
                seen_prefix.add(pref)
                results.append(analyze_entity(f"foam_parcel/{pref} ({nm})", stage, [str(ch.GetPath())], xcache, rng))

    elif task_id == "valet_tokens":
        results.append(analyze_entity("valet_tokens/ValetTray", stage, ["/World/Task/ValetTray"], xcache, rng, n_samples=4000))
        results.append(analyze_entity("valet_tokens/BrassToken_0", stage, ["/World/Task/BrassToken_0"], xcache, rng))
        results.append(analyze_entity("valet_tokens/TokenBowl", stage, ["/World/Task/TokenBowl", "/World/Task/TokenBowlCol"], xcache, rng, n_samples=4000))
        for ch in sorted(task_root.GetChildren(), key=lambda c: c.GetName()):
            nm = ch.GetName()
            if nm.startswith("Clutter_"):
                results.append(analyze_entity(f"valet_tokens/{nm}", stage, [str(ch.GetPath())], xcache, rng, n_samples=1500))

    elif task_id == "fruit_basket":
        results.append(analyze_entity("fruit_basket/SourceFruitBasket", stage, ["/World/Task/SourceFruitBasket", "/World/Task/SourceBasketCol"], xcache, rng, n_samples=4000))
        results.append(analyze_entity("fruit_basket/TransferCrate", stage, ["/World/Task/TransferCrate", "/World/Task/TransferCrateCol"], xcache, rng, n_samples=4000))
        results.append(analyze_entity("fruit_basket/WasteFruitBasket", stage, ["/World/Task/WasteFruitBasket", "/World/Task/WasteBasketCol"], xcache, rng, n_samples=4000))
        # Audit ALL 7 distinct healthy apple models (idx % 7) and ALL distinct rotten apple pathologies
        seen_good = set()
        seen_rot = set()
        for ch in sorted(task_root.GetChildren(), key=lambda c: c.GetName()):
            nm = ch.GetName()
            if nm.startswith("GoodApple_"):
                idx = int(nm.split("_")[1])
                mod = idx % 7
                if mod not in seen_good:
                    seen_good.add(mod)
                    results.append(analyze_entity(f"fruit_basket/GoodApple_m{mod} ({nm})", stage, [str(ch.GetPath())], xcache, rng))
            elif nm.startswith("RottenApple_"):
                kind = nm.split("_")[-1]
                if kind not in seen_rot:
                    seen_rot.add(kind)
                    results.append(analyze_entity(f"fruit_basket/RottenApple_{kind} ({nm})", stage, [str(ch.GetPath())], xcache, rng))

    # 3. Also check if ANY Backdrop prop has unexpected colliders
    backdrop = stage.GetPrimAtPath("/World/Backdrop")
    if backdrop and backdrop.IsValid():
        bd_cols = []
        for p in Usd.PrimRange(backdrop, Usd.TraverseInstanceProxies()):
            if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False:
                bd_cols.append(str(p.GetPath()))
        results.append({"name": f"{task_id}/Backdrop_Colliders", "n_col": len(bd_cols), "sample": bd_cols[:5], "status": "OK" if len(bd_cols) == 0 else "MISMATCH"})

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(results, indent=2, ensure_ascii=False))
    for r in results:
        if "dsize_mm" in r:
            print(
                f"[{r['status']:8s}] {r['name']:42s} | vis={r['vis_size_mm']} col={r['col_size_mm']} "
                f"dSz={r['dsize_mm']} dC={r['dcenter_mm']} faceErr={r['max_aabb_face_err_mm']}mm "
                f"v2c={r.get('vis_to_col_p95_mm')}/{r.get('vis_to_col_max_mm')}mm "
                f"c2v={r.get('col_to_vis_p95_mm')}/{r.get('col_to_vis_max_mm')}mm "
                f"approx={r['approx']} co={r['contact_offset_mm']}mm inst={r['n_instanceable']}"
            )
        else:
            print(f"[{r['status']:8s}] {r['name']:42s} | n_vis={r.get('n_vis')} n_col={r.get('n_col')} vis={r.get('vis_size_mm')} col={r.get('col_size_mm')} approx={r.get('approx')} inst={r.get('n_instanceable')}")
    os._exit(0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run_task_audit(a.task, a.out)
