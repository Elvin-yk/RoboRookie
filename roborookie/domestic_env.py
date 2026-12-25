"""Photorealistic domestic interior environments, PBR builders, and USD asset normalization for RoboRookie.

Zero sterile lab whiteboxes: every task runs inside an enclosed lived-in domestic room
with real PolyHaven 2K HDRIs, metric-UV 2K PBR architecture (walls, baseboards, hardwood/tile floors,
beveled domestic table/countertop with legs/cabinets), and NVIDIA SimReady + PolyHaven background props.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.sensors import Camera, CameraCfg
from isaaclab.utils.math import quat_mul

from roborookie.assets_check import require_assets_ready
from roborookie.core import TABLE_Z, PHYSICS_DT, make_x5_cfg, REST_Q, ArmIK
from roborookie.depth_3d import DepthFrame

def resolve_assets_dir() -> Path:
    """Resolve RoboRookie v2 assets directory cleanly across machines."""
    env_dir = os.environ.get("ROBOROOKIE_ASSETS_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    repo_assets = Path(__file__).resolve().parent.parent / "assets"
    if (repo_assets / "custom_usd").exists():
        return repo_assets
    return repo_assets


ASSETS_V2 = resolve_assets_dir()
SIMREADY_DIR = ASSETS_V2 / "simready"
PH_HDRI_DIR = ASSETS_V2 / "polyhaven" / "hdris"
PH_TEX_DIR = ASSETS_V2 / "polyhaven" / "textures"
PH_MOD_DIR = ASSETS_V2 / "polyhaven" / "models"
CUSTOM_USD = ASSETS_V2 / "custom_usd"
ROTTEN_DIR = ASSETS_V2 / "rotten_apples"

_MDL_LINKS_VERIFIED = False


def find_isaac_mdl_base_dir() -> Path | None:
    """Locate Isaac Sim's core Base MDL shader directory dynamically."""
    env_mdl = os.environ.get("ISAAC_MDL_BASE_DIR")
    if env_mdl:
        p = Path(env_mdl).expanduser().resolve()
        if p.is_dir():
            return p
    try:
        import isaacsim  # type: ignore

        p = Path(isaacsim.__file__).resolve().parent / "kit" / "mdl" / "core" / "Base"
        if p.is_dir():
            return p
    except Exception:
        pass
    return None


def ensure_simready_mdl_links(assets_root: Path | None = None) -> int:
    """Verify canonical asset completeness and ensure local Isaac Sim core .mdl shaders & texture links exist."""
    global _MDL_LINKS_VERIFIED
    root = assets_root or ASSETS_V2
    require_assets_ready(root)
    if _MDL_LINKS_VERIFIED and assets_root is None:
        return 0

    mdl_base = find_isaac_mdl_base_dir()
    mdl_files = list(mdl_base.glob("*.mdl")) if mdl_base else []
    created = 0

    asset_roots: list[Path] = []
    sr_dir = root / "simready"
    if sr_dir.is_dir():
        for d in sr_dir.iterdir():
            usd_dir = d / "simready_usd"
            if usd_dir.is_dir():
                asset_roots.append(usd_dir)
    rt_dir = root / "rotten_apples"
    if rt_dir.is_dir():
        for d in rt_dir.iterdir():
            if d.is_dir() and d.name.startswith("rotten_apple_"):
                asset_roots.append(d)

    for usd_dir in asset_roots:
        sa = usd_dir / "source_assets"
        sa.mkdir(exist_ok=True)
        for m in mdl_files:
            dst = sa / m.name
            if dst.is_symlink() and not dst.exists():
                dst.unlink()
            if not dst.exists():
                try:
                    os.symlink(m, dst)
                    created += 1
                except OSError:
                    pass
        tex_dir = usd_dir / "Textures"
        if tex_dir.is_dir():
            for tf in tex_dir.iterdir():
                if not tf.is_file():
                    continue
                dst = sa / tf.name
                if dst.is_symlink() and not dst.exists():
                    dst.unlink()
                if not dst.exists():
                    try:
                        os.symlink(os.path.join("..", "Textures", tf.name), dst)
                        created += 1
                    except OSError:
                        pass

    if assets_root is None:
        _MDL_LINKS_VERIFIED = True
    return created


# Contact offset of every ARX X5 link / finger / camera collider (restOffset stays 0, so nothing is pushed early).
# A moving fingertip travels up to ~7 mm per 60 Hz step; with the former 1.5 mm offset it tunnelled into thin clutter
# and carried it away (valet_tokens oracle: a tin rode on the right gripper for ~2 min). 5 mm keeps contacts ahead of the finger.
ROBOT_CONTACT_OFFSET = float(os.environ.get("MB_ROBOT_CONTACT_OFFSET", "0.005"))

# ARX X5 wrist RGB camera (D435 on the camera_base L-bracket), rigidly mounted per robots/x5/robot_config.yml
# (`camera` link, pos [0, 0, 0.001], 10 deg extra down-tilt). In link6 coordinates the lens sits at the front face
# of the camera housing (URDF camera link origin (0.0845, 0, 0.050) + 1 mm) and looks 30 deg below the finger axis.
# The eye therefore lies on the housing's own collider: nothing can get between the lens and the near plane.
WRIST_CAM_EYE_L6 = (0.0848, 0.0, 0.0509)
WRIST_CAM_PITCH_DEG = 30.0
WRIST_CAM_CLIPPING = (0.001, 6.0)


def wrist_camera_pose_w(ik: ArmIK) -> tuple[torch.Tensor, torch.Tensor]:
    """World eye position (1, 3) and orientation (1, 4) wxyz in Isaac Lab "world" camera convention (+X fwd, +Z up)."""
    p6, q6, R6 = ik.link6_pose_w()
    eye = p6 + R6 @ torch.tensor(WRIST_CAM_EYE_L6, device=p6.device, dtype=p6.dtype)
    half = math.radians(WRIST_CAM_PITCH_DEG) * 0.5
    q_mount = torch.tensor([math.cos(half), 0.0, math.sin(half), 0.0], device=q6.device, dtype=q6.dtype)
    q_cam = quat_mul(q6.unsqueeze(0), q_mount.unsqueeze(0))
    return eye.unsqueeze(0), q_cam


def sync_wrist_cameras(env) -> None:
    """Attach both wrist cameras rigidly to their (current) link6 poses."""
    for ik, cam in ((env.ik_l, env.cam_left_wrist), (env.ik_r, env.cam_right_wrist)):
        eye, q_cam = wrist_camera_pose_w(ik)
        cam.set_world_poses(eye, q_cam, convention="world")


# ---------------------------------------------------------------------------
# Asset Path Discovery & Bounding-Box / Up-Axis Normalization
# ---------------------------------------------------------------------------
def find_simready_usd(asset_name: str) -> Path | None:
    """Locate primary OpenUSD file inside a downloaded NVIDIA SimReady asset directory."""
    base = SIMREADY_DIR / asset_name / "simready_usd"
    if not base.exists():
        return None
    # Prefer top-level .usd / .usda / .usdc inside simready_usd/ (exclude payloads/)
    cands = [
        p for p in sorted(base.iterdir())
        if p.is_file() and p.suffix.lower() in (".usd", ".usda", ".usdc")
    ]
    if cands:
        # Prefer file without '_base' or matching asset_name
        for c in cands:
            if asset_name.lower() in c.stem.lower():
                return c
        return cands[0]
    for p in sorted(base.rglob("*.usd*")):
        if "payloads" not in p.parts:
            return p
    return None


def find_polyhaven_usd(model_name: str) -> Path | None:
    """Locate primary .usd/.usdc/.usda/.usdz file inside a downloaded PolyHaven model dir."""
    base = PH_MOD_DIR / model_name
    if not base.exists():
        return None
    for ext in (".usdc", ".usd", ".usda", ".usdz"):
        cands = sorted(base.glob(f"*{ext}"))
        if cands:
            return cands[0]
    for ext in (".usdc", ".usd", ".usda", ".usdz"):
        cands = sorted(base.rglob(f"*{ext}"))
        if cands:
            return cands[0]
    return None


def require_simready_usd(asset_name: str) -> Path:
    """Locate a required NVIDIA SimReady OpenUSD asset or fail fast with repair instructions."""
    p = find_simready_usd(asset_name)
    if p is None:
        raise FileNotFoundError(
            f"Required SimReady asset {asset_name!r} not found under {SIMREADY_DIR}. "
            f"Run 'bash scripts/init_assets.sh --dir \"{ASSETS_V2}\"' "
            f"or 'python3 -m roborookie.assets_check --dir \"{ASSETS_V2}\" --repair'."
        )
    return p


def require_polyhaven_usd(model_name: str) -> Path:
    """Locate a required PolyHaven OpenUSD model or fail fast with repair instructions."""
    p = find_polyhaven_usd(model_name)
    if p is None:
        raise FileNotFoundError(
            f"Required PolyHaven asset {model_name!r} not found under {PH_MOD_DIR}. "
            f"Run 'bash scripts/init_assets.sh --dir \"{ASSETS_V2}\"' "
            f"or 'python3 -m roborookie.assets_check --dir \"{ASSETS_V2}\" --repair'."
        )
    return p


def find_hdri(name: str) -> Path | None:
    for p in sorted(PH_HDRI_DIR.glob(f"{name}_*")):
        if p.suffix.lower() in (".hdr", ".exr"):
            return p
    return None


def find_ph_tex(name: str) -> dict[str, Path]:
    d = PH_TEX_DIR / name
    res = {}
    if not d.exists():
        return res
    for ch, key in [("diffuse", "albedo"), ("rough", "rough"), ("nor_gl", "normal"), ("metal", "metal"), ("ao", "ao")]:
        for ext in ("jpg", "png"):
            p = d / f"{ch}.{ext}"
            if p.exists():
                res[key] = p
                break
    return res


_BOUNDS_CACHE: dict[str, dict] = {}


def inspect_usd_meta(usd_path: str | Path) -> dict:
    """Inspect upAxis, metersPerUnit, and exact Z-up-aligned local AABB (in meters)."""
    key = str(usd_path)
    if key in _BOUNDS_CACHE:
        return _BOUNDS_CACHE[key]
    st = Usd.Stage.Open(key)
    if st is None:
        raise FileNotFoundError(f"Cannot open USD stage: {usd_path}")
    up_axis = str(UsdGeom.GetStageUpAxis(st) or "Z").upper()
    mpu = float(UsdGeom.GetStageMetersPerUnit(st) or 1.0)
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    root = st.GetDefaultPrim()
    default_prim_path = None
    if not root or not root.IsValid():
        children = [c for c in st.GetPseudoRoot().GetChildren() if c.IsValid()]
        root = children[0] if children else st.GetPseudoRoot()
        if children:
            default_prim_path = str(children[0].GetPath())
    rng = bc.ComputeWorldBound(root).ComputeAlignedRange()
    mn = np.array([rng.GetMin()[0], rng.GetMin()[1], rng.GetMin()[2]], dtype=np.float64) * mpu
    mx = np.array([rng.GetMax()[0], rng.GetMax()[1], rng.GetMax()[2]], dtype=np.float64) * mpu
    # If stage is Y-up, rotating +90 deg about X maps (x, y, z) -> (x, -z, y)
    if up_axis == "Y":
        corners = np.array([[x, y, z] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for z in (mn[2], mx[2])])
        rot_c = np.stack([corners[:, 0], -corners[:, 2], corners[:, 1]], axis=-1)
        mn = rot_c.min(axis=0)
        mx = rot_c.max(axis=0)
    size = np.maximum(mx - mn, 1e-4)
    center = 0.5 * (mn + mx)
    meta = {
        "up_axis": up_axis,
        "mpu": mpu,
        "min": mn,
        "max": mx,
        "size": size,
        "center": center,
        "needs_rx90": (up_axis == "Y"),
        "fallback_prim_path": default_prim_path,
    }
    _BOUNDS_CACHE[key] = meta
    return meta


# ---------------------------------------------------------------------------
# Metric-UV PBR Material & Architectural Mesh Builders (UsdPreviewSurface)
# ---------------------------------------------------------------------------
def bind_pbr_material(
    stage: Usd.Stage,
    mat_path: str,
    albedo_path: Path | None = None,
    rough_path: Path | None = None,
    normal_path: Path | None = None,
    metal_path: Path | None = None,
    diffuse_tint: tuple[float, float, float] = (0.78, 0.76, 0.72),
    roughness: float = 0.55,
    metallic: float = 0.0,
) -> UsdShade.Material:
    """Create a proper OpenUSD UsdPreviewSurface with sRGB Albedo, raw Roughness, and unpacked [-1,1] Normal map."""
    mat = UsdShade.Material.Define(stage, mat_path)
    pbr = UsdShade.Shader.Define(stage, f"{mat_path}/PBRShader")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse_tint))
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    pbr.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.04, 0.04, 0.04))

    st_reader = UsdShade.Shader.Define(stage, f"{mat_path}/stReader")
    st_reader.CreateIdAttr("UsdPrimvarReader_float2")
    st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")

    if albedo_path and Path(albedo_path).exists():
        tex = UsdShade.Shader.Define(stage, f"{mat_path}/AlbedoTex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(albedo_path))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")

    if rough_path and Path(rough_path).exists():
        tex = UsdShade.Shader.Define(stage, f"{mat_path}/RoughTex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(rough_path))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
        tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
        pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(tex.ConnectableAPI(), "r")

    if metal_path and Path(metal_path).exists():
        tex = UsdShade.Shader.Define(stage, f"{mat_path}/MetalTex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(metal_path))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
        tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
        pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).ConnectToSource(tex.ConnectableAPI(), "r")

    if normal_path and Path(normal_path).exists():
        tex = UsdShade.Shader.Define(stage, f"{mat_path}/NormalTex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(normal_path))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.0, 2.0, 2.0, 1.0))
        tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1.0, -1.0, -1.0, 0.0))
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        pbr.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(tex.ConnectableAPI(), "rgb")

    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    return mat


def create_uv_box_mesh(
    stage: Usd.Stage,
    prim_path: str,
    size: tuple[float, float, float],
    center: tuple[float, float, float],
    mat: UsdShade.Material,
    uv_tile_m: float = 0.80,
    collider: bool = False,
    static_friction: float = 0.8,
    dynamic_friction: float = 0.7,
) -> UsdGeom.Mesh:
    """Create a box Mesh with exact world-metric UVs (`primvars:st`) so PBR wood/tile/plaster never stretches."""
    sx, sy, sz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    cx, cy, cz = center
    # 6 faces x 4 vertices = 24 vertices (crisp per-face normals & exact metric UVs)
    faces = [
        # +Z top
        ([(-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz)], (0, 0, 1), (size[0], size[1])),
        # -Z bottom
        ([(-sx, sy, -sz), (sx, sy, -sz), (sx, -sy, -sz), (-sx, -sy, -sz)], (0, 0, -1), (size[0], size[1])),
        # -Y front
        ([(-sx, -sy, -sz), (sx, -sy, -sz), (sx, -sy, sz), (-sx, -sy, sz)], (0, -1, 0), (size[0], size[2])),
        # +Y back
        ([(sx, sy, -sz), (-sx, sy, -sz), (-sx, sy, sz), (sx, sy, sz)], (0, 1, 0), (size[0], size[2])),
        # -X left
        ([(-sx, sy, -sz), (-sx, -sy, -sz), (-sx, -sy, sz), (-sx, sy, sz)], (-1, 0, 0), (size[1], size[2])),
        # +X right
        ([(sx, -sy, -sz), (sx, sy, -sz), (sx, sy, sz), (sx, -sy, sz)], (1, 0, 0), (size[1], size[2])),
    ]
    pts, norms, uvs, counts, indices = [], [], [], [], []
    for fi, (verts, n, (uw, vh)) in enumerate(faces):
        base = fi * 4
        for vx, vy, vz in verts:
            pts.append(Gf.Vec3f(vx, vy, vz))
            norms.append(Gf.Vec3f(*n))
        u1, v1 = uw / uv_tile_m, vh / uv_tile_m
        uvs.extend([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(u1, 0.0), Gf.Vec2f(u1, v1), Gf.Vec2f(0.0, v1)])
        counts.append(4)
        indices.extend([base, base + 1, base + 2, base + 3])

    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateNormalsAttr(norms)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    pv_api = UsdGeom.PrimvarsAPI(mesh)
    st = pv_api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(uvs)
    UsdGeom.XformCommonAPI(mesh.GetPrim()).SetTranslate(Gf.Vec3d(cx, cy, cz))
    UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(mat)

    if collider:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        # Solid convexHull on box meshes (never hollow paper-thin triangle shells that let small objects tunnel inside the table!)
        mc = UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
        mc.CreateApproximationAttr("convexHull")
        pxc = PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim())
        pxc.CreateContactOffsetAttr(0.002)
        pxc.CreateRestOffsetAttr(0.0)
        pmat_path = f"{prim_path}/PhysMat"
        pmat = UsdShade.Material.Define(stage, pmat_path)
        pm = UsdPhysics.MaterialAPI.Apply(pmat.GetPrim())
        pm.CreateStaticFrictionAttr(static_friction)
        pm.CreateDynamicFrictionAttr(dynamic_friction)
        pm.CreateRestitutionAttr(0.05)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(pmat, UsdShade.Tokens.strongerThanDescendants, "physics")
    return mesh


def add_invisible_box_collider(
    stage: Usd.Stage,
    prim_path: str,
    size: tuple[float, float, float],
    local_pos: tuple[float, float, float],
    local_rot_xyz_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    phys_mat: UsdShade.Material | None = None,
):
    """Add an invisible guide-purpose box collider for hand-authored open-cavity/open-slot geometry."""
    cube = UsdGeom.Cube.Define(stage, prim_path)
    cube.CreateSizeAttr(1.0)
    cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
    xf = UsdGeom.XformCommonAPI(cube.GetPrim())
    xf.SetTranslate(Gf.Vec3d(*local_pos))
    if any(abs(a) > 1e-4 for a in local_rot_xyz_deg):
        xf.SetRotate(Gf.Vec3f(*local_rot_xyz_deg))
    xf.SetScale(Gf.Vec3f(*size))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    pxc = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
    pxc.CreateContactOffsetAttr(0.0015)
    pxc.CreateRestOffsetAttr(0.0)
    if phys_mat is not None:
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(phys_mat, UsdShade.Tokens.strongerThanDescendants, "physics")
    return cube


def create_physics_material(
    stage: Usd.Stage,
    prim_path: str,
    static_friction: float = 0.65,
    dynamic_friction: float = 0.55,
    restitution: float = 0.05,
    friction_combine: str = "average",
) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, prim_path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(static_friction)
    api.CreateDynamicFrictionAttr(dynamic_friction)
    api.CreateRestitutionAttr(restitution)
    px = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
    px.CreateFrictionCombineModeAttr(friction_combine)
    px.CreateRestitutionCombineModeAttr("min")
    return mat


def strip_descendant_physics(prim: Usd.Prim, remove_rb: bool = True, remove_col: bool = False):
    """Strip conflicting RigidBody/Articulation/Collision APIs inside referenced SimReady/PolyHaven assets."""
    # Instance proxies cannot be edited. Make only instances containing
    # physics editable before removing inherited rigid bodies and colliders.
    instances = set()
    for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if not child.IsInstanceProxy():
            continue
        has_body = remove_rb and (child.HasAPI(UsdPhysics.RigidBodyAPI) or child.HasAPI(UsdPhysics.ArticulationRootAPI))
        if has_body or (remove_col and child.HasAPI(UsdPhysics.CollisionAPI)):
            ancestor = child.GetParent()
            while ancestor and ancestor.GetPath().HasPrefix(prim.GetPath()):
                if ancestor.IsInstance():
                    instances.add(ancestor.GetPath())
                ancestor = ancestor.GetParent()
    for path in sorted(instances, key=lambda p: p.pathElementCount):
        prim.GetStage().GetPrimAtPath(path).SetInstanceable(False)
    for p in Usd.PrimRange(prim):
        if remove_rb:
            if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                p.RemoveAPI(UsdPhysics.RigidBodyAPI)
        if remove_col and p.HasAPI(UsdPhysics.CollisionAPI):
            p.RemoveAPI(UsdPhysics.CollisionAPI)
            if p.HasAPI(UsdPhysics.MeshCollisionAPI):
                p.RemoveAPI(UsdPhysics.MeshCollisionAPI)


def fix_blender_usd_normal_maps(prim: Usd.Prim):
    """Ensure every UsdUVTexture normal map under a Blender-exported USD unpacks [0,1]->[-1,1] cleanly in Isaac Sim."""
    for p in Usd.PrimRange(prim):
        sh = UsdShade.Shader(p)
        if not sh:
            continue
        sid = sh.GetIdAttr().Get()
        if sid == "UsdUVTexture":
            file_in = sh.GetInput("file")
            if file_in and file_in.Get():
                fpath = str(file_in.Get().path).lower()
                if "normal" in fpath or "nor_" in fpath:
                    sh.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
                    sh.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.0, 2.0, 2.0, 1.0))
                    sh.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1.0, -1.0, -1.0, 0.0))
                elif "rough" in fpath or "metal" in fpath:
                    sh.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")


def _detect_uv_primvar(prim: Usd.Prim) -> str:
    """Detect actual UV primvar name on referenced meshes (usually 'st' or 'UVMap')."""
    for p in Usd.PrimRange(prim):
        if p.IsA(UsdGeom.Mesh):
            pv_api = UsdGeom.PrimvarsAPI(p)
            names = [pv.GetPrimvarName() for pv in pv_api.GetPrimvars()]
            if "st" in names:
                return "st"
            if "UVMap" in names:
                return "UVMap"
            for pv in pv_api.GetPrimvars():
                if "texcoord" in str(pv.GetTypeName()).lower() or "float2" in str(pv.GetTypeName()).lower():
                    return pv.GetPrimvarName()
    return "st"


_PH_MAT_COUNTER = 0


def fix_polyhaven_materials(stage: Usd.Stage, geo_prim: Usd.Prim, usd_path: Path):
    """Replace PolyHaven's incompatible MaterialX (_mtlx1) bindings with brand-new native UsdPreviewSurface materials bound strongerThanDescendants directly on every Mesh & GeomSubset."""
    global _PH_MAT_COUNTER
    tex_dir = usd_path.parent / "textures"
    if not tex_dir.exists():
        return
    # Strictly prefer .jpg / .png textures (skip .exr to avoid OIIO half-float / color-space issues in UsdUVTexture)
    all_tex = sorted([f for f in tex_dir.iterdir() if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png")])
    if not all_tex:
        return

    # 1. Un-instance any instanceable prims first so Usd.PrimRange traverses every Mesh & GeomSubset!
    stack = [geo_prim]
    while stack:
        cur = stack.pop()
        if cur.IsInstanceable():
            cur.SetInstanceable(False)
        stack.extend(cur.GetChildren())

    model_prefix_toks = set(usd_path.parent.name.lower().replace("-", "_").split("_"))

    def _pick(hint_name: str, tokens: tuple[str, ...]) -> Path | None:
        ml = hint_name.lower()
        raw_parts = [tok for tok in ml.replace("-", "_").split("_") if len(tok) >= 2 and tok not in ("mat", "material", "2k", "01", "02", "03", "04", "mesh", "geo", "geom")]
        # Prefer part-specific tokens (e.g. 'pot', 'leaves', 'soil', 'glass', 'metal') over shared model prefix words ('potted', 'plant')
        specific_parts = [p for p in raw_parts if p not in model_prefix_toks] or raw_parts
        cands = [f for f in all_tex if any(t in f.name.lower() for t in tokens)]
        if not cands:
            return None
        if len(cands) == 1:
            return cands[0]

        def _score(f: Path) -> tuple[int, int]:
            ftoks = set(f.stem.lower().replace("-", "_").split("_"))
            exact = sum(2 for pt in specific_parts if pt in ftoks)
            # Also handle plural/singular (leaf <-> leaves, pot <-> pottery)
            for pt in specific_parts:
                if pt in ("leaf", "leaves") and ("leaf" in ftoks or "leaves" in ftoks or "foliage" in ftoks):
                    exact += 2
                if pt in ("pot", "vase", "ceramic", "terracotta") and any(k in ftoks for k in ("pot", "vase", "ceramic", "terracotta", "planter")):
                    exact += 2
                if pt in ("soil", "dirt", "earth") and any(k in ftoks for k in ("soil", "dirt", "earth")):
                    exact += 2
            all_exact = sum(1 for pt in raw_parts if pt in ftoks)
            return (exact, all_exact)

        return max(cands, key=_score)

    mat_cache: dict[tuple[str, str], UsdShade.Material] = {}

    def _get_or_make_mat(hint_name: str, uv_var: str) -> UsdShade.Material:
        global _PH_MAT_COUNTER
        diff_p = _pick(hint_name, ("_diff_", "_albedo_", "_col_"))
        rough_p = _pick(hint_name, ("_rough_",))
        metal_p = _pick(hint_name, ("_metal_",))
        alpha_p = _pick(hint_name, ("_alpha_", "_opacity_"))

        cache_key = (str(diff_p or hint_name), uv_var)
        if cache_key in mat_cache:
            return mat_cache[cache_key]

        _PH_MAT_COUNTER += 1
        mpath = f"/World/Looks/PH_{_PH_MAT_COUNTER:04d}"
        mat = UsdShade.Material.Define(stage, mpath)
        pbr = UsdShade.Shader.Define(stage, f"{mpath}/PBR")
        pbr.CreateIdAttr("UsdPreviewSurface")
        pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.76, 0.72, 0.66))
        pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.52)
        pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        pbr.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.04, 0.04, 0.04))

        st = UsdShade.Shader.Define(stage, f"{mpath}/ST")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set(uv_var)

        if diff_p:
            tx = UsdShade.Shader.Define(stage, f"{mpath}/Diff")
            tx.CreateIdAttr("UsdUVTexture")
            tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(diff_p))
            tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            tx.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            tx.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
            tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")

        if rough_p:
            tx = UsdShade.Shader.Define(stage, f"{mpath}/Rough")
            tx.CreateIdAttr("UsdUVTexture")
            tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(rough_p))
            tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
            tx.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            tx.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
            tx.CreateOutput("r", Sdf.ValueTypeNames.Float)
            pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(tx.ConnectableAPI(), "r")

        if metal_p:
            tx = UsdShade.Shader.Define(stage, f"{mpath}/Metal")
            tx.CreateIdAttr("UsdUVTexture")
            tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(metal_p))
            tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
            tx.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            tx.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
            tx.CreateOutput("r", Sdf.ValueTypeNames.Float)
            pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).ConnectToSource(tx.ConnectableAPI(), "r")

        if alpha_p:
            tx = UsdShade.Shader.Define(stage, f"{mpath}/Alpha")
            tx.CreateIdAttr("UsdUVTexture")
            tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(alpha_p))
            tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
            tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
            tx.CreateOutput("r", Sdf.ValueTypeNames.Float)
            pbr.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(tx.ConnectableAPI(), "r")
            pbr.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.45)

        mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
        mat_cache[cache_key] = mat
        return mat

    # 2. First inspect every Mesh & GeomSubset's original bound material name BEFORE overriding any ancestor bindings!
    default_uv = _detect_uv_primvar(geo_prim)
    targets: list[tuple[Usd.Prim, str, str]] = []
    ancestors_to_clear: list[Usd.Prim] = []
    for p in Usd.PrimRange(geo_prim):
        if p.IsA(UsdGeom.Mesh) or p.IsA(UsdGeom.Subset):
            bound_mat, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
            hint = bound_mat.GetPrim().GetName() if (bound_mat and bound_mat.GetPrim().IsValid()) else p.GetName()
            uv_src = p if p.IsA(UsdGeom.Mesh) else p.GetParent()
            uv_var = _detect_uv_primvar(uv_src) if uv_src.IsValid() else default_uv
            targets.append((p, hint, uv_var))
        else:
            rel = p.GetRelationship("material:binding")
            if rel and rel.IsValid():
                ancestors_to_clear.append(p)

    # Clear/block any ancestor MaterialX bindings (prevents ancestor strongerThanDescendants from masking child bindings!)
    for anc in ancestors_to_clear:
        UsdShade.MaterialBindingAPI.Apply(anc).UnbindAllBindings()
        rel = anc.GetRelationship("material:binding")
        if rel and rel.IsValid():
            rel.BlockTargets()

    # Bind clean native UsdPreviewSurface directly on every Mesh & GeomSubset
    for p, hint, uv_var in targets:
        clean_mat = _get_or_make_mat(hint, uv_var)
        UsdShade.MaterialBindingAPI.Apply(p).Bind(clean_mat, UsdShade.Tokens.strongerThanDescendants)


def apply_mesh_colliders(
    root_prim: Usd.Prim,
    approx: str = "convexHull",
    phys_mat: UsdShade.Material | None = None,
    contact_offset: float | None = None,
    skip_mesh_names: tuple[str, ...] = (),
    vhacd_max_hulls: int = 64,
    vhacd_voxel_res: int = 500000,
):
    """Apply Physics colliders cleanly to every visible non-guide Mesh under root_prim (un-instancing proxies first)."""
    stage = root_prim.GetStage()
    root_path = root_prim.GetPath()
    # Repeatedly un-instance any (possibly nested) instanceable ancestors wrapping visible non-guide Meshes.
    while True:
        instances = set()
        for p in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies()):
            if not p.IsInstanceProxy() or not p.IsA(UsdGeom.Mesh):
                continue
            img = UsdGeom.Imageable(p)
            if img.ComputePurpose() == UsdGeom.Tokens.guide or img.ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            anc = p.GetParent()
            while anc and anc.GetPath().HasPrefix(root_path):
                if anc.IsInstance():
                    instances.add(anc.GetPath())
                anc = anc.GetParent()
        if not instances:
            break
        changed = False
        for path in sorted(instances, key=lambda x: x.pathElementCount):
            pr = stage.GetPrimAtPath(path)
            if pr and pr.IsValid() and pr.IsInstance():
                pr.SetInstanceable(False)
                changed = True
        if not changed:
            break

    skip_set = set(skip_mesh_names)
    for p in Usd.PrimRange(root_prim):
        if not p.IsA(UsdGeom.Mesh):
            continue
        if p.GetName() in skip_set or p.GetParent().GetName() in skip_set:
            continue
        img = UsdGeom.Imageable(p)
        if img.ComputePurpose() == UsdGeom.Tokens.guide or img.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        col_api = UsdPhysics.CollisionAPI.Apply(p)
        # Explicitly override any referenced physics:collisionEnabled=False authored in SimReady source layers!
        col_api.CreateCollisionEnabledAttr().Set(True)
        mc = UsdPhysics.MeshCollisionAPI.Apply(p)
        mc.CreateApproximationAttr(approx)
        if approx == "convexDecomposition":
            cd = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(p)
            cd.CreateMaxConvexHullsAttr(int(vhacd_max_hulls))
            cd.CreateHullVertexLimitAttr(64)
            cd.CreateVoxelResolutionAttr(int(vhacd_voxel_res))
            cd.CreateShrinkWrapAttr(True)
            cd.CreateMinThicknessAttr(0.001)
        if contact_offset is not None:
            pxc = PhysxSchema.PhysxCollisionAPI.Apply(p)
            pxc.CreateContactOffsetAttr(float(contact_offset))
            pxc.CreateRestOffsetAttr(0.0)
        if phys_mat is not None:
            UsdShade.MaterialBindingAPI.Apply(p).Bind(phys_mat, UsdShade.Tokens.strongerThanDescendants, "physics")


def spawn_normalized_usd(
    stage: Usd.Stage,
    prim_path: str,
    usd_path: Path | str,
    pos_xy: tuple[float, float],
    surface_z: float,
    yaw_deg: float = 0.0,
    target_max_dim: float | None = None,
    target_height: float | None = None,
    uniform_scale: float | None = None,
    scale_xyz_mult: tuple[float, float, float] = (1.0, 1.0, 1.0),
    dynamic: bool = False,
    mass: float = 0.15,
    approx: str = "convexHull",
    phys_mat: UsdShade.Material | None = None,
    no_collider: bool = False,
    extra_z: float = 0.002,
    extra_rot_xyz_deg: tuple[float, float, float] | None = None,
    max_depen_vel: float = 1.2,
    contact_offset: float | None = None,
    skip_mesh_names: tuple[str, ...] = (),
    linear_damping: float = 0.45,
    angular_damping: float = 0.90,
    max_linear_vel: float | None = 2.5,
    max_angular_vel_deg: float | None = 720.0,
    sleep_threshold: float = 0.005,
    stabilization_threshold: float = 0.002,
    solver_vel_iters: int | None = None,
) -> tuple[Usd.Prim, np.ndarray]:
    """Reference any SimReady / PolyHaven / Custom USD cleanly into Z-up meters, seated flush on surface_z!

    Structure:
      <prim_path> (Xform: world translate + yaw [+ RigidBodyAPI if dynamic])
        └── Geo (Xform: auto-Rx90 if Y-up, center XY to 0 & min Z to 0, scale to exact real size)
    """
    usd_str = str(usd_path)
    meta = inspect_usd_meta(usd_str)
    raw_size = meta["size"]
    if uniform_scale is not None:
        sc = float(uniform_scale)
    elif target_height is not None:
        sc = float(target_height / max(raw_size[2], 1e-4))
    elif target_max_dim is not None:
        sc = float(target_max_dim / max(float(raw_size.max()), 1e-4))
    else:
        sc = 1.0

    # Account for stage metersPerUnit when referencing into a metersPerUnit=1.0 Isaac Sim stage:
    # OpenUSD automatically scales across metersPerUnit? NO! Isaac Sim does NOT auto-scale sublayers/references!
    usd_scale = sc * meta["mpu"]
    mult = np.array(scale_xyz_mult, dtype=np.float64)
    final_size = raw_size * sc * mult

    root_xf = UsdGeom.Xform.Define(stage, prim_path)
    root_prim = root_xf.GetPrim()
    geo_path = f"{prim_path}/Geo"
    geo_xf = UsdGeom.Xform.Define(stage, geo_path)
    geo_prim = geo_xf.GetPrim()
    if meta.get("fallback_prim_path"):
        geo_prim.GetReferences().AddReference(usd_str, Sdf.Path(meta["fallback_prim_path"]))
    else:
        geo_prim.GetReferences().AddReference(usd_str)

    # Strip conflicting nested RB / colliders
    strip_descendant_physics(geo_prim, remove_rb=True, remove_col=True)
    fix_blender_usd_normal_maps(geo_prim)
    if "polyhaven/models" in usd_str:
        fix_polyhaven_materials(stage, geo_prim, Path(usd_str))

    # Local alignment on Geo so its bottom-center sits EXACTLY at (0, 0, 0) in root_prim's local frame!
    # Transform order: T_align * S_mult * R_up * S_usd (applied right-to-left: scale_usd -> rotate -> scale_mult -> translate)
    c_scaled = meta["center"] * sc * mult
    zmin_scaled = meta["min"][2] * sc * mult[2]
    geo_ops = UsdGeom.Xformable(geo_prim)
    geo_ops.ClearXformOpOrder()
    geo_ops.AddTranslateOp().Set(Gf.Vec3d(-c_scaled[0], -c_scaled[1], -zmin_scaled))
    if any(abs(m - 1.0) > 1e-4 for m in scale_xyz_mult):
        geo_ops.AddScaleOp(opSuffix="mult").Set(Gf.Vec3f(float(mult[0]), float(mult[1]), float(mult[2])))
    if meta["needs_rx90"]:
        geo_ops.AddRotateXOp().Set(90.0)
    geo_ops.AddScaleOp(opSuffix="usd").Set(Gf.Vec3f(usd_scale, usd_scale, usd_scale))

    # World placement on root_prim
    root_ops = UsdGeom.Xformable(root_prim)
    root_ops.ClearXformOpOrder()
    root_ops.AddTranslateOp().Set(Gf.Vec3d(pos_xy[0], pos_xy[1], surface_z + extra_z))
    if extra_rot_xyz_deg is not None:
        root_ops.AddRotateXYZOp().Set(Gf.Vec3f(*extra_rot_xyz_deg))
    elif abs(yaw_deg) > 1e-4:
        root_ops.AddRotateZOp().Set(float(yaw_deg))

    if not no_collider:
        apply_mesh_colliders(
            geo_prim,
            approx=approx,
            phys_mat=phys_mat,
            contact_offset=contact_offset,
            skip_mesh_names=skip_mesh_names,
        )

    if dynamic:
        rb = UsdPhysics.RigidBodyAPI.Apply(root_prim)
        rb.CreateRigidBodyEnabledAttr(True)
        ma = UsdPhysics.MassAPI.Apply(root_prim)
        ma.CreateMassAttr(float(mass))
        prb = PhysxSchema.PhysxRigidBodyAPI.Apply(root_prim)
        prb.CreateLinearDampingAttr(float(linear_damping))
        prb.CreateAngularDampingAttr(float(angular_damping))
        prb.CreateMaxDepenetrationVelocityAttr(float(max_depen_vel))
        if max_linear_vel is not None:
            prb.CreateMaxLinearVelocityAttr(float(max_linear_vel))
        if max_angular_vel_deg is not None:
            prb.CreateMaxAngularVelocityAttr(float(max_angular_vel_deg))
        prb.CreateSleepThresholdAttr(float(sleep_threshold))
        prb.CreateStabilizationThresholdAttr(float(stabilization_threshold))
        if solver_vel_iters is not None:
            prb.CreateSolverVelocityIterationCountAttr(int(solver_vel_iters))

    return root_prim, final_size


# ---------------------------------------------------------------------------
# Domestic Room Architecture + Realistic Lighting + Dual ARX X5 Rig
# ---------------------------------------------------------------------------
@dataclass
class RoomTheme:
    name: str
    hdri_name: str
    hdri_intensity: float
    hdri_yaw_deg: float
    sun_intensity: float
    sun_color: tuple[float, float, float]
    sun_rot_xyz: tuple[float, float, float]
    table_tex: str
    table_tint: tuple[float, float, float]
    table_uv_m: float
    floor_tex: str
    wall_tex: str
    wall_tint: tuple[float, float, float]
    backsplash_tex: str | None = None
    kitchen_cabinets_under_table: bool = False


ROOM_THEMES: dict[str, RoomTheme] = {
    "cabinet_gold": RoomTheme(
        name="warm_home_study",
        hdri_name="lythwood_lounge",
        hdri_intensity=1100.0,
        hdri_yaw_deg=35.0,
        sun_intensity=1400.0,
        sun_color=(1.0, 0.94, 0.85),
        sun_rot_xyz=(42.0, -28.0, 22.0),
        table_tex="wood_table_001",
        table_tint=(0.78, 0.68, 0.56),
        table_uv_m=0.85,
        floor_tex="herringbone_parquet",
        wall_tex="white_plaster_02",
        wall_tint=(0.91, 0.88, 0.82),
    ),
    "cat_litter": RoomTheme(
        name="bright_utility_bathroom",
        hdri_name="modern_bathroom",
        hdri_intensity=880.0,
        hdri_yaw_deg=120.0,
        sun_intensity=1050.0,
        sun_color=(0.98, 0.97, 0.94),
        sun_rot_xyz=(48.0, -22.0, 30.0),
        table_tex="terrazzo_tiles",
        table_tint=(0.88, 0.86, 0.83),
        table_uv_m=0.72,
        floor_tex="granite_tile_02",
        wall_tex="white_plaster_02",
        wall_tint=(0.87, 0.88, 0.86),
        backsplash_tex="marble_mosaic_tiles",
    ),
    "foam_parcel": RoomTheme(
        name="sunlit_apartment_dining",
        hdri_name="photo_studio_loft_hall",
        hdri_intensity=1150.0,
        hdri_yaw_deg=15.0,
        sun_intensity=1550.0,
        sun_color=(1.0, 0.96, 0.89),
        sun_rot_xyz=(40.0, -32.0, 18.0),
        table_tex="oak_wood_planks",
        table_tint=(0.86, 0.78, 0.67),
        table_uv_m=0.80,
        floor_tex="herringbone_parquet",
        wall_tex="white_plaster_02",
        wall_tint=(0.93, 0.91, 0.87),
    ),
    "valet_tokens": RoomTheme(
        name="cozy_living_console",
        hdri_name="anniversary_lounge",
        hdri_intensity=1150.0,
        hdri_yaw_deg=55.0,
        sun_intensity=1400.0,
        sun_color=(1.0, 0.95, 0.87),
        sun_rot_xyz=(44.0, -26.0, 26.0),
        table_tex="american_walnut_veneer",
        table_tint=(0.80, 0.72, 0.62),
        table_uv_m=0.80,
        floor_tex="oak_wood_planks",
        wall_tex="plaster_grey_04",
        wall_tint=(0.88, 0.86, 0.83),
    ),
    "fruit_basket": RoomTheme(
        name="sunlit_home_kitchen",
        hdri_name="blinds",
        hdri_intensity=1080.0,
        hdri_yaw_deg=165.0,
        sun_intensity=1420.0,
        sun_color=(1.0, 0.96, 0.88),
        sun_rot_xyz=(42.0, -25.0, 28.0),
        table_tex="oak_wood_planks",
        table_tint=(0.86, 0.78, 0.67),
        table_uv_m=1.18,
        floor_tex="terrazzo_tiles",
        wall_tex="white_plaster_02",
        wall_tint=(0.92, 0.91, 0.87),
        backsplash_tex="marble_mosaic_tiles",
        kitchen_cabinets_under_table=True,
    ),
    "luban_lock": RoomTheme(
        name="warm_craftsman_study",
        hdri_name="lythwood_lounge",
        hdri_intensity=1120.0,
        hdri_yaw_deg=40.0,
        sun_intensity=1420.0,
        sun_color=(1.0, 0.95, 0.86),
        sun_rot_xyz=(42.0, -28.0, 24.0),
        table_tex="wood_table_001",
        table_tint=(0.79, 0.70, 0.58),
        table_uv_m=0.85,
        floor_tex="herringbone_parquet",
        wall_tex="white_plaster_02",
        wall_tint=(0.91, 0.88, 0.82),
    ),
    "interlocked_claws": RoomTheme(
        name="modern_design_studio",
        hdri_name="anniversary_lounge",
        hdri_intensity=1160.0,
        hdri_yaw_deg=60.0,
        sun_intensity=1460.0,
        sun_color=(1.0, 0.96, 0.89),
        sun_rot_xyz=(44.0, -26.0, 26.0),
        table_tex="american_walnut_veneer",
        table_tint=(0.82, 0.74, 0.64),
        table_uv_m=0.80,
        floor_tex="oak_wood_planks",
        wall_tex="plaster_grey_04",
        wall_tint=(0.88, 0.87, 0.84),
    ),
}


class DomesticSceneBuilder:
    """Builds an enclosed lived-in domestic room + dual ARX X5 rig + multi-view RTX cameras."""

    def __init__(self, task_id: str, theme: RoomTheme | None = None, *, enable_depth: bool = False):
        ensure_simready_mdl_links()
        self.task_id = task_id
        self.theme = theme or ROOM_THEMES[task_id]
        self.enable_depth = bool(enable_depth)
        self.enable_review_cameras = os.environ.get("ROBOROOKIE_DISABLE_REVIEW_CAMERAS", "0") != "1"
        self.sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(
                dt=PHYSICS_DT,
                device="cuda:0",
                physx=sim_utils.PhysxCfg(
                    solver_type=1,
                    # Max GPU Gauss-Seidel constraint partitions (32 vs default 8) + dedicated final pass for
                    # articulation contacts: prevents multi-contact granular beds (1,792 cat litter pellets, 1,250
                    # foam pieces, clutter) from overflowing the per-body partition table and softening gripper-handle
                    # contacts into Jacobi relaxation when a held tool plunges into the bed.
                    gpu_max_num_partitions=32,
                    solve_articulation_contact_last=True,
                    min_position_iteration_count=16,
                    min_velocity_iteration_count=8,
                    enable_ccd=False,
                    enable_external_forces_every_iteration=True,
                    bounce_threshold_velocity=0.2,
                    # Activates the per-body stabilizationThreshold set on every loose pile (foam, litter, clutter):
                    # without it, 400+ piece piles never come to rest (foam_parcel foam idled at ~30 mm/s median, ~400 deg/s p95).
                    enable_stabilization=True,
                ),
            )
        )
        self.stage = self.sim.stage
        self.extra_articulations: list[Articulation] = []
        self.step_hooks = []

        self._build_lighting()
        self._build_room_architecture()
        self._build_domestic_table()
        self._build_background_story_props()
        self._build_robots_and_cameras()

    def _build_lighting(self):
        th = self.theme
        hdri_p = find_hdri(th.hdri_name) or find_hdri("wooden_lounge")
        dome = UsdLux.DomeLight.Define(self.stage, "/World/Lights/DomesticDome")
        dome.CreateIntensityAttr(th.hdri_intensity * 1.15)
        if hdri_p is not None:
            dome.CreateTextureFileAttr(str(hdri_p))
            dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
        UsdGeom.XformCommonAPI(dome.GetPrim()).SetRotate(Gf.Vec3f(0.0, 0.0, th.hdri_yaw_deg))

        sun = UsdLux.DistantLight.Define(self.stage, "/World/Lights/WindowSunKey")
        sun.CreateIntensityAttr(th.sun_intensity * 1.35)
        sun.CreateColorAttr(Gf.Vec3f(*th.sun_color))
        sun.CreateAngleAttr(4.5)  # Soft natural window shadow penumbra!
        UsdGeom.XformCommonAPI(sun.GetPrim()).SetRotate(Gf.Vec3f(*th.sun_rot_xyz))

        # Main Window Daylight Portal RectLight inside room (soft natural sunlit wrap across table & backdrop!)
        win = UsdLux.RectLight.Define(self.stage, "/World/Lights/WindowDaylightPortal")
        win.CreateIntensityAttr(4600.0 if self.task_id == "cat_litter" else 6000.0)
        win.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.91))
        win.CreateWidthAttr(1.8)
        win.CreateHeightAttr(1.4)
        wxf = UsdGeom.XformCommonAPI(win.GetPrim())
        wxf.SetTranslate(Gf.Vec3d(-1.55, 0.10, 1.85))
        wxf.SetRotate(Gf.Vec3f(48.0, -38.0, 0.0))

        # Soft warm overhead domestic ceiling fill (keeps crisp tonal gradations without crushing shadows or blowing out highlights!)
        fill = UsdLux.RectLight.Define(self.stage, "/World/Lights/CeilingWarmFill")
        fill.CreateIntensityAttr(2400.0 if self.task_id == "cat_litter" else 3000.0)
        fill.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.90))
        fill.CreateWidthAttr(2.2)
        fill.CreateHeightAttr(1.6)
        xf = UsdGeom.XformCommonAPI(fill.GetPrim())
        xf.SetTranslate(Gf.Vec3d(0.25, -0.35, 2.35))
        xf.SetRotate(Gf.Vec3f(12.0, 8.0, 0.0))

    def _build_room_architecture(self):
        th = self.theme
        floor_t = find_ph_tex(th.floor_tex)
        wall_t = find_ph_tex(th.wall_tex)

        m_floor = bind_pbr_material(
            self.stage, "/World/Looks/FloorMat",
            floor_t.get("albedo"), floor_t.get("rough"), floor_t.get("normal"),
            diffuse_tint=(0.68, 0.56, 0.44), roughness=0.45,
        )
        m_wall = bind_pbr_material(
            self.stage, "/World/Looks/WallMat",
            wall_t.get("albedo"), wall_t.get("rough"), wall_t.get("normal"),
            diffuse_tint=th.wall_tint, roughness=0.82,
        )
        m_trim = bind_pbr_material(
            self.stage, "/World/Looks/TrimWhiteMat",
            diffuse_tint=(0.94, 0.93, 0.90), roughness=0.38,
        )

        # Open-skylight / open-front architectural domestic room so PolyHaven HDRI & Sun pour naturally into the scene!
        # Floor + Back Wall + Left/Right Side Walls are fully visible in all robot & hero cameras.
        create_uv_box_mesh(self.stage, "/World/Room/Floor", (5.6, 4.6, 0.06), (0.0, -0.35, -0.03), m_floor, uv_tile_m=1.1, collider=True)
        create_uv_box_mesh(self.stage, "/World/Room/WallBack", (5.6, 0.08, 2.90), (0.0, 1.54, 1.45), m_wall, uv_tile_m=1.4)
        create_uv_box_mesh(self.stage, "/World/Room/WallLeft", (0.08, 4.4, 2.90), (-2.44, -0.35, 1.45), m_wall, uv_tile_m=1.4)
        create_uv_box_mesh(self.stage, "/World/Room/WallRight", (0.08, 4.4, 2.90), (2.44, -0.35, 1.45), m_wall, uv_tile_m=1.4)

        # Architectural white wooden baseboards & crown molding along back & side walls
        create_uv_box_mesh(self.stage, "/World/Room/BaseboardBack", (4.9, 0.022, 0.12), (0.0, 1.49, 0.06), m_trim, uv_tile_m=1.0)
        create_uv_box_mesh(self.stage, "/World/Room/BaseboardLeft", (0.022, 3.8, 0.12), (-2.39, -0.35, 0.06), m_trim, uv_tile_m=1.0)
        create_uv_box_mesh(self.stage, "/World/Room/BaseboardRight", (0.022, 3.8, 0.12), (2.39, -0.35, 0.06), m_trim, uv_tile_m=1.0)
        create_uv_box_mesh(self.stage, "/World/Room/ChairRailBack", (4.9, 0.026, 0.045), (0.0, 1.488, 0.96), m_trim, uv_tile_m=1.0)

        # Optional tiled kitchen/bathroom backsplash band on back wall (Z=0.76..1.55)
        if th.backsplash_tex:
            bs_t = find_ph_tex(th.backsplash_tex)
            m_bs = bind_pbr_material(
                self.stage, "/World/Looks/BacksplashMat",
                bs_t.get("albedo"), bs_t.get("rough"), bs_t.get("normal"),
                diffuse_tint=(0.94, 0.94, 0.92), roughness=0.25,
            )
            create_uv_box_mesh(self.stage, "/World/Room/Backsplash", (4.8, 0.015, 0.85), (0.0, 1.492, 1.18), m_bs, uv_tile_m=0.55)

        # Back credenza / sideboard counter along back wall (Y=+1.18, Z=0..0.78) to display domestic props!
        wood_t = find_ph_tex("american_walnut_veneer" if self.task_id in ("cabinet_gold", "valet_tokens", "luban_lock", "interlocked_claws") else "kitchen_wood")
        m_side = bind_pbr_material(
            self.stage, "/World/Looks/BackCounterMat",
            wood_t.get("albedo"), wood_t.get("rough"), wood_t.get("normal"),
            diffuse_tint=(0.62, 0.50, 0.38), roughness=0.40,
        )
        m_cab = bind_pbr_material(
            self.stage, "/World/Looks/BackCabinetBody",
            diffuse_tint=(0.79, 0.80, 0.78) if self.task_id == "cat_litter" else ((0.88, 0.87, 0.84) if self.task_id == "fruit_basket" else (0.30, 0.25, 0.21)),
            roughness=0.48,
        )
        create_uv_box_mesh(self.stage, "/World/Room/BackCabinetBase", (3.8, 0.52, 0.74), (0.0, 1.22, 0.37), m_cab, uv_tile_m=1.0)
        create_uv_box_mesh(self.stage, "/World/Room/BackCabinetTop", (3.86, 0.56, 0.04), (0.0, 1.21, 0.76), m_side, uv_tile_m=0.85)

        # Architectural wooden window casing + sill + subtle sky-lit recess behind blinds on back wall!
        wx, wy, wz = -0.68, 1.495, 1.62
        ww, wh = 1.24, 1.10
        m_win_bg = bind_pbr_material(self.stage, "/World/Looks/WindowDaylightGlass", diffuse_tint=(0.92, 0.95, 0.98), roughness=0.15)
        create_uv_box_mesh(self.stage, "/World/Room/WindowBacking", (ww, 0.012, wh), (wx, wy - 0.002, wz), m_win_bg, uv_tile_m=1.0)
        create_uv_box_mesh(self.stage, "/World/Room/WindowSill", (ww + 0.14, 0.085, 0.032), (wx, wy - 0.032, wz - wh * 0.5), m_trim, uv_tile_m=1.0)
        create_uv_box_mesh(self.stage, "/World/Room/WindowFrameTop", (ww + 0.10, 0.045, 0.050), (wx, wy - 0.014, wz + wh * 0.5), m_trim, uv_tile_m=1.0)
        create_uv_box_mesh(self.stage, "/World/Room/WindowFrameL", (0.050, 0.045, wh), (wx - ww * 0.5 - 0.02, wy - 0.014, wz), m_trim, uv_tile_m=1.0)
        create_uv_box_mesh(self.stage, "/World/Room/WindowFrameR", (0.050, 0.045, wh), (wx + ww * 0.5 + 0.02, wy - 0.014, wz), m_trim, uv_tile_m=1.0)
        create_uv_box_mesh(self.stage, "/World/Room/WindowMullionV", (0.026, 0.032, wh), (wx, wy - 0.010, wz), m_trim, uv_tile_m=1.0)

    def _build_domestic_table(self):
        th = self.theme
        tab_t = find_ph_tex(th.table_tex)
        m_top = bind_pbr_material(
            self.stage, "/World/Looks/TableTopMat",
            tab_t.get("albedo"), tab_t.get("rough"), tab_t.get("normal"),
            diffuse_tint=th.table_tint, roughness=0.38,
        )
        m_leg = bind_pbr_material(
            self.stage, "/World/Looks/TableFrameMat",
            tab_t.get("albedo") if not th.kitchen_cabinets_under_table else None,
            tab_t.get("rough") if not th.kitchen_cabinets_under_table else None,
            diffuse_tint=(0.91, 0.90, 0.87) if th.kitchen_cabinets_under_table else (0.36, 0.27, 0.20),
            roughness=0.44,
        )
        m_mount = bind_pbr_material(
            self.stage, "/World/Looks/ArmMountAnodized",
            diffuse_tint=(0.16, 0.17, 0.19), roughness=0.34, metallic=0.82,
        )

        # Primary work surface: top EXACTLY at TABLE_Z = 0.765, size 1.54 x 1.02 x 0.042
        create_uv_box_mesh(
            self.stage, "/World/Table/Top", (1.54, 1.02, 0.042), (0.0, -0.05, TABLE_Z - 0.021),
            m_top, uv_tile_m=th.table_uv_m, collider=True, static_friction=1.2, dynamic_friction=1.0,
        )
        if th.kitchen_cabinets_under_table:
            # Solid kitchen island base under butcher-block countertop
            create_uv_box_mesh(self.stage, "/World/Table/IslandBody", (1.42, 0.90, TABLE_Z - 0.042), (0.0, -0.05, (TABLE_Z - 0.042) * 0.5), m_leg, uv_tile_m=1.0, collider=True)
        else:
            # Realistic wooden table apron + 4 sturdy legs
            apron_z = TABLE_Z - 0.042 - 0.036
            create_uv_box_mesh(self.stage, "/World/Table/Apron", (1.38, 0.86, 0.072), (0.0, -0.05, apron_z), m_leg, uv_tile_m=0.8, collider=True)
            leg_h = TABLE_Z - 0.042
            for i, (lx, ly) in enumerate([(-0.66, -0.45), (0.66, -0.45), (-0.66, 0.35), (0.66, 0.35)]):
                create_uv_box_mesh(self.stage, f"/World/Table/Leg_{i}", (0.058, 0.058, leg_h), (lx, ly, leg_h * 0.5), m_leg, uv_tile_m=0.8, collider=True)

        # Clean anodized aluminum desk-clamp plates under the dual ARX X5 bases
        for side, bx in [("Left", -0.30), ("Right", 0.30)]:
            create_uv_box_mesh(
                self.stage, f"/World/Table/ArmClamp_{side}", (0.145, 0.145, 0.012),
                (bx, -0.45, TABLE_Z + 0.004), m_mount, uv_tile_m=0.2,
            )

    def _safe_prop(self, name: str, usd_path: Path | None, pos_xy: tuple[float, float], surf_z: float,
                   yaw_deg: float = 0.0, target_max_dim: float | None = None, target_height: float | None = None):
        if usd_path is None or not usd_path.exists():
            return
        try:
            spawn_normalized_usd(
                self.stage, f"/World/Backdrop/{name}", usd_path,
                pos_xy=pos_xy, surface_z=surf_z, yaw_deg=yaw_deg,
                target_max_dim=target_max_dim, target_height=target_height,
                dynamic=False, no_collider=True, extra_z=0.0,
            )
        except Exception as e:
            print(f"[BACKDROP WARN] {name}: {e}", flush=True)

    def _build_background_story_props(self):
        """Populate authentic domestic context props strictly OUTSIDE robot reach (back counter, walls, far table corners)."""
        back_z = 0.78  # Top of back credenza/counter
        tid = self.task_id

        # Window blinds inside architectural window frame on back wall (left-center)
        self._safe_prop("WindowBlinds", find_simready_usd("blinds_window_2m_open_a01"), (-0.68, 1.44), 1.12, yaw_deg=0.0, target_max_dim=1.20)

        def _add_practical_lamp(name: str, lx: float, ly: float, lz: float):
            self._safe_prop(name, CUSTOM_USD / "t04_table_lamp.usd", (lx, ly), lz, yaw_deg=12.0, target_height=0.44)
            bulb = UsdLux.SphereLight.Define(self.stage, f"/World/Lights/{name}Glow")
            bulb.CreateIntensityAttr(1600.0)
            bulb.CreateColorAttr(Gf.Vec3f(1.0, 0.84, 0.60))
            bulb.CreateRadiusAttr(0.05)
            UsdGeom.XformCommonAPI(bulb.GetPrim()).SetTranslate(Gf.Vec3d(lx, ly, lz + 0.34))

        if tid == "cabinet_gold":
            # Warm Lived-In Home Study (varied stacked books, warm reading lamp, framed art, ceramic mug & plant)
            self._safe_prop("WallPainting", find_simready_usd("decor_painting_a01"), (0.42, 1.46), 1.18, yaw_deg=0.0, target_max_dim=0.72)
            self._safe_prop("WallClock", find_simready_usd("decor_wallClock_a01") or find_polyhaven_usd("wall_clock"), (1.18, 1.46), 1.48, yaw_deg=0.0, target_max_dim=0.34)
            _add_practical_lamp("StudyLamp", -0.78, 1.16, back_z)
            self._safe_prop("BackEncyclopedia", find_polyhaven_usd("book_encyclopedia_set_01"), (-0.25, 1.18), back_z, yaw_deg=6.0, target_max_dim=0.34)
            self._safe_prop("BackPhotoFrame", find_simready_usd("decor_photoFrame_a01"), (0.22, 1.16), back_z, yaw_deg=-14.0, target_height=0.25)
            self._safe_prop("StudyPlant", find_polyhaven_usd("potted_plant_01"), (0.76, 1.15), back_z, yaw_deg=20.0, target_height=0.46)
            # Varied everyday desk cues on far table corners (breaking monotony — no uniform book wall!)
            self._safe_prop("DeskBookA", find_simready_usd("decor_book_b02"), (0.56, 0.25), TABLE_Z, yaw_deg=-16.0, target_max_dim=0.25)
            self._safe_prop("DeskBookB", find_simready_usd("decor_book_b05"), (0.59, 0.27), TABLE_Z + 0.032, yaw_deg=-4.0, target_max_dim=0.23)
            self._safe_prop("DeskSucculent", find_polyhaven_usd("potted_plant_04"), (0.60, 0.03), TABLE_Z, yaw_deg=35.0, target_height=0.17)
            self._safe_prop("StudyMug", find_simready_usd("dishware_mug_a01"), (-0.58, 0.14), TABLE_Z, yaw_deg=42.0, target_height=0.095)
            self._safe_prop("StudyVase", find_simready_usd("decor_vase_a01"), (-0.62, 0.32), TABLE_Z, yaw_deg=20.0, target_height=0.22)
            self._safe_prop("FloorPlant", find_simready_usd("decor_plant_big_potted_c01"), (-1.42, 0.82), 0.0, yaw_deg=15.0, target_height=1.25)

        elif tid == "cat_litter":
            # Bright Bathroom / Utility Corner (rich wet-area toiletries, towels & botanicals strictly clear of task props!)
            self._safe_prop("SprayBottle", find_simready_usd("cleaning_spray_a01"), (-0.63, 0.27), TABLE_Z, yaw_deg=28.0, target_height=0.23)
            self._safe_prop("BathSoapBottle", find_simready_usd("cleaning_bathproduct_a01"), (-0.50, 0.34), TABLE_Z, yaw_deg=-15.0, target_height=0.17)
            self._safe_prop("TowelStackA", find_simready_usd("cleaning_towel_folded_a01"), (0.58, 0.30), TABLE_Z, yaw_deg=-12.0, target_max_dim=0.23)
            self._safe_prop("TowelStackB", find_simready_usd("cleaning_towel_folded_b01"), (0.48, 1.15), back_z, yaw_deg=10.0, target_max_dim=0.28)
            self._safe_prop("DriedVase", find_simready_usd("decor_plant_dried_vase_a01"), (-0.48, 1.15), back_z, yaw_deg=0.0, target_height=0.42)
            self._safe_prop("Succulent", find_polyhaven_usd("potted_plant_04"), (0.04, 1.16), back_z, yaw_deg=35.0, target_height=0.26)
            self._safe_prop("CeramicVase", find_polyhaven_usd("ceramic_vase_01"), (0.94, 1.16), back_z, yaw_deg=0.0, target_height=0.34)
            self._safe_prop("BackSpray", find_simready_usd("cleaning_dishSoap_a01"), (-0.82, 1.16), back_z, yaw_deg=18.0, target_height=0.21)
            self._safe_prop("FloorPlant", find_simready_usd("decor_plant_big_potted_c01"), (1.42, 0.80), 0.0, yaw_deg=-25.0, target_height=1.18)

        elif tid == "foam_parcel":
            # Sunlit Apartment Dining Unboxing Table (rich dining sideboard inside FOV!)
            self._safe_prop("WallPainting", find_simready_usd("decor_painting_a01"), (0.46, 1.46), 1.22, yaw_deg=0.0, target_max_dim=0.74)
            self._safe_prop("PhotoFrame", find_simready_usd("decor_photoFrame_a01"), (-0.54, 1.16), back_z, yaw_deg=15.0, target_height=0.26)
            self._safe_prop("CeramicVase", find_polyhaven_usd("ceramic_vase_01"), (-0.06, 1.16), back_z, yaw_deg=0.0, target_height=0.36)
            self._safe_prop("BackBooks", find_polyhaven_usd("book_encyclopedia_set_01"), (0.46, 1.16), back_z, yaw_deg=-8.0, target_max_dim=0.34)
            self._safe_prop("BackPlant", find_polyhaven_usd("potted_plant_01"), (0.94, 1.15), back_z, yaw_deg=24.0, target_height=0.44)
            self._safe_prop("TablePlant", find_polyhaven_usd("potted_plant_02"), (-0.62, 0.28), TABLE_Z, yaw_deg=20.0, target_height=0.32)
            self._safe_prop("UnboxingScissors", find_simready_usd("utensils_scissors_a01"), (-0.59, -0.25), TABLE_Z, yaw_deg=38.0, target_max_dim=0.18)
            self._safe_prop("CoffeeMug", find_simready_usd("dishware_mug_coffee_a01"), (0.58, 0.28), TABLE_Z, yaw_deg=-30.0, target_height=0.098)
            self._safe_prop("TableBook", find_simready_usd("decor_book_b02"), (0.64, 0.06), TABLE_Z, yaw_deg=12.0, target_max_dim=0.22)
            self._safe_prop("FloorPlant", find_simready_usd("decor_plant_big_potted_c01"), (-1.40, 0.80), 0.0, yaw_deg=20.0, target_height=1.30)

        elif tid == "valet_tokens":
            # Cozy Living Room / Study Console (warm glowing corded table lamp + reading stack + framed art!)
            self._safe_prop("WallPainting", find_simready_usd("decor_painting_a01"), (0.38, 1.46), 1.20, yaw_deg=0.0, target_max_dim=0.74)
            _add_practical_lamp("ReadingLamp", -0.68, 1.16, back_z)
            self._safe_prop("BackBooks", find_polyhaven_usd("book_encyclopedia_set_01"), (-0.22, 1.17), back_z, yaw_deg=8.0, target_max_dim=0.32)
            self._safe_prop("BackFrame", find_simready_usd("decor_photoFrame_a01"), (0.24, 1.16), back_z, yaw_deg=-12.0, target_height=0.25)
            self._safe_prop("BackPlant", find_polyhaven_usd("potted_plant_01"), (0.72, 1.14), back_z, yaw_deg=35.0, target_height=0.45)
            self._safe_prop("VaseBack", find_simready_usd("decor_vase_a01"), (-1.05, 1.16), back_z, yaw_deg=0.0, target_height=0.34)
            # Table corner lived-in cues (outside robot grasp zone)
            self._safe_prop("SidePlant", find_polyhaven_usd("potted_plant_04"), (-0.60, 0.26), TABLE_Z, yaw_deg=28.0, target_height=0.23)
            self._safe_prop("DeskMug", find_simready_usd("dishware_mug_a01"), (-0.56, 0.02), TABLE_Z, yaw_deg=35.0, target_height=0.095)
            self._safe_prop("CornerBookA", find_simready_usd("decor_book_b05"), (0.57, 0.26), TABLE_Z, yaw_deg=-22.0, target_max_dim=0.26)
            self._safe_prop("CornerBookB", find_simready_usd("decor_book_b02"), (0.59, 0.28), TABLE_Z + 0.032, yaw_deg=-8.0, target_max_dim=0.24)
            self._safe_prop("FloorPlant", find_simready_usd("decor_plant_big_potted_c01"), (1.42, 0.78), 0.0, yaw_deg=-15.0, target_height=1.22)

        elif tid == "fruit_basket":
            # Sunlit Home Kitchen Countertop / Island (rich counter appliances, cookbooks & botanicals visibly in FOV!)
            self._safe_prop("UpperCabinet", find_simready_usd("fixture_cabinet_top_a01"), (0.58, 1.32), 1.56, yaw_deg=0.0, target_max_dim=0.95)
            self._safe_prop("Toaster", find_simready_usd("appliance_toaster_a01"), (-0.48, 1.16), back_z, yaw_deg=18.0, target_max_dim=0.30)
            self._safe_prop("DriedBotanical", find_simready_usd("decor_plant_dried_vase_b01"), (-0.08, 1.16), back_z, yaw_deg=15.0, target_height=0.44)
            self._safe_prop("BackCookbook", find_simready_usd("decor_book_cooking_a02"), (0.24, 1.16), back_z, yaw_deg=-10.0, target_max_dim=0.28)
            self._safe_prop("KitchenPlant", find_polyhaven_usd("potted_plant_02"), (0.64, 1.15), back_z, yaw_deg=-20.0, target_height=0.36)
            self._safe_prop("BackDishSoap", find_simready_usd("cleaning_dishSoap_a01"), (-0.82, 1.16), back_z, yaw_deg=12.0, target_height=0.22)
            self._safe_prop("CookbookA", find_simready_usd("decor_book_cooking_a01"), (0.58, 0.26), TABLE_Z, yaw_deg=-18.0, target_max_dim=0.25)
            self._safe_prop("CoffeeMug", find_simready_usd("dishware_mug_coffee_a01"), (-0.58, 0.24), TABLE_Z, yaw_deg=35.0, target_height=0.098)
            self._safe_prop("KitchenTowel", find_simready_usd("cleaning_towel_folded_a01"), (0.58, 0.04), TABLE_Z, yaw_deg=8.0, target_max_dim=0.22)
            self._safe_prop("KitchenClock", find_simready_usd("decor_wallClock_a01") or find_polyhaven_usd("wall_clock"), (1.28, 1.46), 1.55, yaw_deg=0.0, target_max_dim=0.32)

        elif tid == "luban_lock":
            # Warm Craftsman Study Desk
            self._safe_prop("WallPainting", find_simready_usd("decor_painting_a01"), (0.40, 1.46), 1.18, yaw_deg=0.0, target_max_dim=0.72)
            _add_practical_lamp("CraftLamp", -0.74, 1.16, back_z)
            self._safe_prop("BackEncyclopedia", find_polyhaven_usd("book_encyclopedia_set_01"), (-0.24, 1.18), back_z, yaw_deg=8.0, target_max_dim=0.34)
            self._safe_prop("BackVase", find_polyhaven_usd("ceramic_vase_01"), (0.24, 1.16), back_z, yaw_deg=0.0, target_height=0.34)
            self._safe_prop("StudyPlant", find_polyhaven_usd("potted_plant_01"), (0.78, 1.15), back_z, yaw_deg=25.0, target_height=0.46)
            self._safe_prop("DeskBookA", find_simready_usd("decor_book_b05"), (0.58, 0.26), TABLE_Z, yaw_deg=-18.0, target_max_dim=0.24)
            self._safe_prop("DeskSucculent", find_polyhaven_usd("potted_plant_04"), (0.60, 0.02), TABLE_Z, yaw_deg=30.0, target_height=0.17)
            self._safe_prop("DeskMug", find_simready_usd("dishware_mug_a01"), (-0.60, 0.22), TABLE_Z, yaw_deg=40.0, target_height=0.095)
            self._safe_prop("FloorPlant", find_simready_usd("decor_plant_big_potted_c01"), (1.42, 0.80), 0.0, yaw_deg=-20.0, target_height=1.22)

        elif tid == "interlocked_claws":
            # Modern Design Studio Console
            self._safe_prop("WallPainting", find_simready_usd("decor_painting_a01"), (0.38, 1.46), 1.20, yaw_deg=0.0, target_max_dim=0.74)
            _add_practical_lamp("StudioLamp", -0.68, 1.16, back_z)
            self._safe_prop("BackBooks", find_polyhaven_usd("book_encyclopedia_set_01"), (-0.20, 1.17), back_z, yaw_deg=6.0, target_max_dim=0.32)
            self._safe_prop("BackFrame", find_simready_usd("decor_photoFrame_a01"), (0.26, 1.16), back_z, yaw_deg=-12.0, target_height=0.25)
            self._safe_prop("BackPlant", find_polyhaven_usd("potted_plant_02"), (0.74, 1.15), back_z, yaw_deg=30.0, target_height=0.38)
            self._safe_prop("SidePlant", find_polyhaven_usd("potted_plant_04"), (-0.61, 0.26), TABLE_Z, yaw_deg=26.0, target_height=0.21)
            self._safe_prop("DeskMug", find_simready_usd("dishware_mug_a01"), (-0.58, 0.02), TABLE_Z, yaw_deg=32.0, target_height=0.095)
            self._safe_prop("CornerBook", find_simready_usd("decor_book_b02"), (0.59, 0.26), TABLE_Z, yaw_deg=-20.0, target_max_dim=0.24)
            self._safe_prop("FloorPlant", find_simready_usd("decor_plant_big_potted_c01"), (-1.40, 0.80), 0.0, yaw_deg=15.0, target_height=1.24)

    def _build_robots_and_cameras(self):
        self.left_arm = Articulation(make_x5_cfg("/World/LeftArm", (-0.30, -0.45, TABLE_Z)))
        self.right_arm = Articulation(make_x5_cfg("/World/RightArm", (0.30, -0.45, TABLE_Z)))

        # Official 3 robot cameras (head Gemini 345Lg + left/right D435, 640x480); depth & pose tracking enabled when enable_depth=True.
        robot_cam_types = ["rgb", "distance_to_image_plane"] if self.enable_depth else ["rgb"]
        self.cam_head = Camera(CameraCfg(
            prim_path="/World/CamHead", update_period=0.0, height=480, width=640,
            data_types=robot_cam_types,
            update_latest_camera_pose=self.enable_depth,
            spawn=sim_utils.PinholeCameraCfg(focal_length=12.5, horizontal_aperture=22.212, clipping_range=(0.02, 12.0)),
        ))
        self.cam_left_wrist = Camera(CameraCfg(
            prim_path="/World/CamLeftWrist", update_period=0.0, height=480, width=640,
            data_types=robot_cam_types,
            update_latest_camera_pose=self.enable_depth,
            spawn=sim_utils.PinholeCameraCfg(focal_length=13.0, horizontal_aperture=20.955, clipping_range=WRIST_CAM_CLIPPING),
        ))
        self.cam_right_wrist = Camera(CameraCfg(
            prim_path="/World/CamRightWrist", update_period=0.0, height=480, width=640,
            data_types=robot_cam_types,
            update_latest_camera_pose=self.enable_depth,
            spawn=sim_utils.PinholeCameraCfg(focal_length=13.0, horizontal_aperture=20.955, clipping_range=WRIST_CAM_CLIPPING),
        ))
        # High-res review & showcase cameras (1280x720) for visual realism audit; skipped in env_server to save VRAM.
        if self.enable_review_cameras:
            self.cam_hero = Camera(CameraCfg(
                prim_path="/World/CamHero", update_period=0.0, height=720, width=1280, data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=36.0, clipping_range=(0.02, 15.0)),
            ))
            self.cam_closeup = Camera(CameraCfg(
                prim_path="/World/CamCloseup", update_period=0.0, height=720, width=1280, data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=35.0, horizontal_aperture=36.0, clipping_range=(0.02, 10.0)),
            ))
        else:
            self.cam_hero = None
            self.cam_closeup = None

    def start_and_settle(
        self,
        settle_steps: int = 120,
        hero_eye=(0.72, -0.92, TABLE_Z + 0.56),
        hero_tgt=(0.0, 0.05, TABLE_Z + 0.12),
        closeup_eye=(-0.22, -0.44, TABLE_Z + 0.34),
        closeup_tgt=(0.0, 0.02, TABLE_Z + 0.07),
    ):
        # Realistic high-grip rubber finger pads (combineMode="average" prevents side-rubbing super-glue on clutter
        # while letting high-friction handle materials with combineMode="max" reach full static grip).
        fmat = create_physics_material(
            self.stage, "/World/Looks/RubberFingerPadPhysMat",
            static_friction=1.8, dynamic_friction=1.5, restitution=0.0, friction_combine="average",
        )
        for arm_path in ("/World/LeftArm", "/World/RightArm"):
            arm_prim = self.stage.GetPrimAtPath(arm_path)
            if arm_prim.IsValid():
                # Refine robot colliders: solid convexHull on wrist/fingers/camera (link6/7/8, camera, camera_base)
                # eliminates hollow pockets & stepped notches in multi-hull finger meshes that impaled clutter
                # (e.g. Rubik's cube / eyeglasses riding wide-open fingers), while upper links keep convexDecomposition.
                solid_ee_links = {"link6", "link7", "link8", "camera", "camera_base"}
                for pr in Usd.PrimRange(arm_prim):
                    if pr.HasAPI(UsdPhysics.CollisionAPI):
                        parts = str(pr.GetPath()).split("/")
                        link_name = parts[3] if len(parts) > 3 else ""
                        pxc = PhysxSchema.PhysxCollisionAPI.Apply(pr)
                        # Fingers (link7/link8) use a 0.8 mm restOffset + 2.8 mm contactOffset pad buffer so even
                        # under 45 N full squeeze or rigid wall contact, visual finger meshes stay flush (0.00 mm clip)
                        # while still sliding cleanly under low tabletop handles.
                        if link_name in ("link7", "link8"):
                            pxc.CreateContactOffsetAttr(0.0028)
                            pxc.CreateRestOffsetAttr(0.0008)
                        else:
                            pxc.CreateContactOffsetAttr(ROBOT_CONTACT_OFFSET)
                            pxc.CreateRestOffsetAttr(0.0)
                        has_mesh = pr.IsA(UsdGeom.Mesh) or any(c.IsA(UsdGeom.Mesh) for c in Usd.PrimRange(pr))
                        if pr.HasAPI(UsdPhysics.MeshCollisionAPI) or has_mesh:
                            mc = UsdPhysics.MeshCollisionAPI.Apply(pr)
                            if link_name in solid_ee_links:
                                mc.CreateApproximationAttr("convexHull")
                            else:
                                mc.CreateApproximationAttr("convexDecomposition")
                                cd = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(pr)
                                cd.CreateMaxConvexHullsAttr(32)
                                cd.CreateHullVertexLimitAttr(64)
                                cd.CreateVoxelResolutionAttr(500000)
                                cd.CreateShrinkWrapAttr(True)
                                cd.CreateMinThicknessAttr(0.001)
            for link_name in ("link7", "link8"):
                p = self.stage.GetPrimAtPath(f"{arm_path}/{link_name}")
                if p.IsValid():
                    UsdShade.MaterialBindingAPI.Apply(p).Bind(fmat, UsdShade.Tokens.strongerThanDescendants, "physics")
                    lprb = PhysxSchema.PhysxRigidBodyAPI.Apply(p)
                    lprb.CreateEnableCCDAttr(True)
                    # Real rubber finger pad torsional friction patch radius (prevents tool handles from spinning in pinch grasps)
                    for col_pr in Usd.PrimRange(p):
                        if col_pr.HasAPI(UsdPhysics.CollisionAPI):
                            UsdShade.MaterialBindingAPI.Apply(col_pr).Bind(fmat, UsdShade.Tokens.strongerThanDescendants, "physics")
                            pxc = PhysxSchema.PhysxCollisionAPI.Apply(col_pr)
                            pxc.CreateTorsionalPatchRadiusAttr(0.045)
                            pxc.CreateMinTorsionalPatchRadiusAttr(0.032)
            # Invisible filler in the wedge-shaped slot between the gripper housing top and the 20-deg tilted D435
            # underside (link6 frame x 5.0-8.6 cm, z 1.6-4.2 cm). Rigid foam/clutter pushed into that slot jammed
            # there for the rest of the episode and covered the wrist lens (foam_parcel oracle: one shard rode 60+ s).
            l6 = self.stage.GetPrimAtPath(f"{arm_path}/link6")
            if l6.IsValid():
                filler = add_invisible_box_collider(
                    self.stage, f"{arm_path}/link6/CamMountFiller", (0.036, 0.090, 0.026), (0.068, 0.0, 0.029),
                )
                PhysxSchema.PhysxCollisionAPI(filler.GetPrim()).GetContactOffsetAttr().Set(ROBOT_CONTACT_OFFSET)

        self.sim.reset()
        self.ik_l = ArmIK(self.left_arm)
        self.ik_r = ArmIK(self.right_arm)

        # Configure camera viewpoints
        self.cam_head.set_world_poses_from_view(
            torch.tensor([[0.0, -0.82, TABLE_Z + 0.64]], device="cuda:0"),
            torch.tensor([[0.0, -0.06, TABLE_Z + 0.05]], device="cuda:0"),
        )
        if self.cam_hero is not None:
            self.cam_hero.set_world_poses_from_view(
                torch.tensor([list(hero_eye)], device="cuda:0"),
                torch.tensor([list(hero_tgt)], device="cuda:0"),
            )
        if self.cam_closeup is not None:
            self.cam_closeup.set_world_poses_from_view(
                torch.tensor([list(closeup_eye)], device="cuda:0"),
                torch.tensor([list(closeup_tgt)], device="cuda:0"),
            )

        # Physics settling loop (60Hz)
        for _ in range(settle_steps):
            self.ik_l.hold_joint_target(self.ik_l.rest_q, 0.044)
            self.ik_r.hold_joint_target(self.ik_r.rest_q, 0.044)
            self.left_arm.write_data_to_sim()
            self.right_arm.write_data_to_sim()
            for a in self.extra_articulations:
                a.write_data_to_sim()
            self.sim.step(render=False)
            self.left_arm.update(PHYSICS_DT)
            self.right_arm.update(PHYSICS_DT)
            for a in self.extra_articulations:
                a.update(PHYSICS_DT)
            for hk in self.step_hooks:
                hk()

        # Sync wrist cameras to settled link6 poses
        sync_wrist_cameras(self)

        # Warm up RTX renderer (extra frames for crisp GI & reflections)
        for _ in range(18):
            self.sim.render()
        for cam in (self.cam_head, self.cam_left_wrist, self.cam_right_wrist, self.cam_hero, self.cam_closeup):
            if cam is not None:
                cam.update(dt=PHYSICS_DT)

    def read_rgb(self, cam: Camera) -> np.ndarray:
        rgb = cam.data.output["rgb"][0, :, :, :3].detach().cpu().numpy()
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        return rgb

    def read_depth_frame(self, cam: Camera) -> DepthFrame:
        if not self.enable_depth or "distance_to_image_plane" not in cam.data.output:
            raise RuntimeError("Camera depth output is disabled (requires enable_depth=True).")
        raw_depth = cam.data.output["distance_to_image_plane"][0].detach().cpu().numpy()
        depth_m = np.squeeze(raw_depth).astype(np.float32)
        intr = cam.data.intrinsic_matrices[0].detach().cpu().numpy().astype(np.float64)
        pos_w = cam.data.pos_w[0].detach().cpu().numpy().astype(np.float64)
        quat_w_ros = cam.data.quat_w_ros[0].detach().cpu().numpy().astype(np.float64)
        clip = getattr(cam.cfg.spawn, "clipping_range", (0.02, 10.0))
        return DepthFrame(
            depth_m=depth_m,
            intrinsics=intr,
            pos_w=pos_w,
            quat_w_ros=quat_w_ros,
            min_depth_m=float(clip[0]),
            max_depth_m=float(clip[1]),
        )
