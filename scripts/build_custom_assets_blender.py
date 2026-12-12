#!/usr/bin/env python3
"""Headless Blender 4.2 high-craft PBR asset builder for RoboRookie (all 5 tasks custom functional assets).

Round-6 Astra-remediated craft upgrades:
  - cabinet_gold: 3 UV-varied drawer variants (zero repeated wood knots), satin antique-bronze drawer pulls
         completely distinct from stamped recessed-panel 24K cast gold bullion bar, inset dark dividers.
  - cat_litter: True one-piece continuous rounded-rectangle injection-molded litter box + seamless rolled sage rim
         (zero corner tube joints!), washable ribbed silicone litter mat, 5 slender broken tofu pellet shapes,
         genuine agglomerated pellet-embedded cat litter clumps (38-46 fused pellets per clump!), and high-res
         razor-thin pleated crinkled trash bag rim over matte-slate bathroom bin.
  - foam_parcel: Open-flaps corrugated kraft carton with visible corrugated flute cut-edges, natural asymmetric flap angles,
         torn tan packing tape remnants, plus 4 distinct molded/broken EPS foam geometries (appliance corner bracket,
         notched cushion bar, irregular fractured foam chunk, S-curved packing peanuts).
  - valet_tokens: Mitered walnut & lush forest-green velvet-felt valet tray, 3D-stepped embossed antique brass tokens,
         and a warm ceramic + woven-linen residential table lamp for cozy living/study atmosphere.
  - fruit_basket: Open slatted natural oak orchard transfer crate & open matte-slate kitchen waste fruit bin with oak rim.
"""
from __future__ import annotations

import math
import os
import random
import shutil
from pathlib import Path

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector

_DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "assets"
ASSETS_ROOT = Path(os.environ.get("ROBOROOKIE_ASSETS_DIR", str(_DEFAULT_ROOT))).expanduser().resolve()
PH_TEX = ASSETS_ROOT / "polyhaven" / "textures"
OUT_ROOT = ASSETS_ROOT / "custom_usd"
TEX_OUT = OUT_ROOT / "textures"
OUT_ROOT.mkdir(parents=True, exist_ok=True)
TEX_OUT.mkdir(parents=True, exist_ok=True)


def copy_ph_tex(ph_name: str) -> dict[str, Path]:
    d = PH_TEX / ph_name
    res = {}
    for ch, key in [("diffuse", "albedo"), ("rough", "rough"), ("nor_gl", "normal"), ("metal", "metal")]:
        for ext in ("jpg", "png"):
            p = d / f"{ch}.{ext}"
            if p.exists():
                dst = TEX_OUT / f"ph_{ph_name}_{key}.{ext}"
                if not dst.exists():
                    shutil.copy2(p, dst)
                res[key] = dst
                break
    return res


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_pbr_mat(
    name: str,
    albedo_path: Path | None = None,
    rough_path: Path | None = None,
    base_color=(0.7, 0.7, 0.7, 1.0),
    roughness: float = 0.45,
    metallic: float = 0.0,
    uv_scale: tuple[float, float] = (1.0, 1.0),
    uv_offset: tuple[float, float] = (0.0, 0.0),
):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (uv_scale[0], uv_scale[1], 1.0)
    mapping.inputs["Location"].default_value = (uv_offset[0], uv_offset[1], 0.0)
    nt.links.new(tex_coord.outputs["UV"], mapping.inputs["Vector"])

    def _load_img(path: Path, colorspace: str):
        img = bpy.data.images.load(str(path), check_existing=True)
        img.colorspace_settings.name = colorspace
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = img
        nt.links.new(mapping.outputs["Vector"], node.inputs["Vector"])
        return node

    if albedo_path and albedo_path.exists():
        n = _load_img(albedo_path, "sRGB")
        nt.links.new(n.outputs["Color"], bsdf.inputs["Base Color"])
    if rough_path and rough_path.exists():
        n = _load_img(rough_path, "Non-Color")
        nt.links.new(n.outputs["Color"], bsdf.inputs["Roughness"])
    return mat


def add_beveled_box(
    name: str,
    size: tuple[float, float, float],
    center: tuple[float, float, float],
    bevel: float = 0.002,
    segments: int = 3,
    mat=None,
    uv_scale_m: float = 0.35,
    uv_offset: tuple[float, float] = (0.0, 0.0),
    uv_flip_x: bool = False,
):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts[:])
    if bevel > 0:
        bmesh.ops.bevel(
            bm,
            geom=bm.edges[:],
            offset=bevel,
            offset_type="OFFSET",
            segments=segments,
            profile=0.5,
            affect="EDGES",
            clamp_overlap=True,
        )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    uv_layer = bm.loops.layers.uv.verify()
    sx_uv = -1.0 if uv_flip_x else 1.0
    for f in bm.faces:
        n = f.normal
        ax = max(range(3), key=lambda i: abs(n[i]))
        for lp in f.loops:
            co = lp.vert.co
            if ax == 0:
                u, v = co.y / uv_scale_m, co.z / uv_scale_m
            elif ax == 1:
                u, v = (co.x * sx_uv) / uv_scale_m, co.z / uv_scale_m
            else:
                u, v = (co.x * sx_uv) / uv_scale_m, co.y / uv_scale_m
            lp[uv_layer].uv = (u + 0.5 + uv_offset[0], v + 0.5 + uv_offset[1])
        f.smooth = False

    mesh = bpy.data.meshes.new(name + "_mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(center)
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def _rounded_rect_ring(hx: float, hy: float, r: float, segs_per_corner: int = 10) -> list[tuple[float, float]]:
    """Generate clean counter-clockwise rounded-rectangle 2D perimeter points (4*segs_per_corner vertices)."""
    r = min(r, hx * 0.9, hy * 0.9)
    pts = []
    corners = [
        (hx - r, hy - r, 0.0, math.pi * 0.5),
        (-hx + r, hy - r, math.pi * 0.5, math.pi),
        (-hx + r, -hy + r, math.pi, math.pi * 1.5),
        (hx - r, -hy + r, math.pi * 1.5, math.pi * 2.0),
    ]
    for cx, cy, a0, a1 in corners:
        for k in range(segs_per_corner):
            ang = a0 + (a1 - a0) * (k / segs_per_corner)
            pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return pts


def add_lofted_rounded_shell(
    name: str,
    rings_spec: list[tuple[float, float, float, float]],  # (hx, hy, corner_r, z)
    mat,
    segs_per_corner: int = 10,
    cap_bottom_inner_idx: int | None = None,
    cap_bottom_outer_idx: int | None = None,
    uv_scale_m: float = 0.45,
):
    """Build a continuous watertight one-piece rounded-rectangle lofted shell (zero corner butt-seams!)."""
    bm = bmesh.new()
    n_pts = 4 * segs_per_corner
    ring_verts = []
    for hx, hy, cr, z in rings_spec:
        pts2 = _rounded_rect_ring(hx, hy, cr, segs_per_corner)
        ring_verts.append([bm.verts.new((px, py, z)) for px, py in pts2])

    for ri in range(len(ring_verts) - 1):
        r0, r1 = ring_verts[ri], ring_verts[ri + 1]
        for i in range(n_pts):
            j = (i + 1) % n_pts
            bm.faces.new([r0[i], r0[j], r1[j], r1[i]])

    if cap_bottom_outer_idx is not None:
        bm.faces.new(list(reversed(ring_verts[cap_bottom_outer_idx])))
    if cap_bottom_inner_idx is not None:
        bm.faces.new(list(ring_verts[cap_bottom_inner_idx]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        f.smooth = True
        for lp in f.loops:
            co = lp.vert.co
            lp[uv_layer].uv = ((co.x + co.y) / uv_scale_m + 0.5, co.z / uv_scale_m + 0.5)
    mesh = bpy.data.meshes.new(name + "_mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def export_usd(filepath: Path):
    filepath.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.usd_export(
        filepath=str(filepath),
        selected_objects_only=False,
        export_materials=True,
        generate_preview_surface=True,
        export_textures=True,
        overwrite_textures=True,
        relative_paths=True,
        export_uvmaps=True,
        export_normals=True,
        root_prim_path="/Asset",
    )
    print(f"[BLENDER-USD] Exported {filepath.name}", flush=True)


# ---------------------------------------------------------------------------
# cabinet_gold: 3x3 Walnut Study Cabinet + 3 UV-Unique Drawers + Stamped 24K Gold Bar
# ---------------------------------------------------------------------------
def build_cabinet_gold_assets():
    walnut = copy_ph_tex("wood_table_001")
    oak = copy_ph_tex("oak_wood_planks")

    # A. Cabinet Carcass (W=0.42, D=0.22, H=0.312) with satin antique-bronze corner trim & recessed dark dividers
    clear_scene()
    m_walnut = make_pbr_mat("WalnutCarcass", walnut.get("albedo"), walnut.get("rough"),
                            base_color=(0.28, 0.17, 0.09, 1.0), roughness=0.40, uv_scale=(1.1, 1.1))
    m_div = make_pbr_mat("WalnutDividers", walnut.get("albedo"), walnut.get("rough"),
                         base_color=(0.20, 0.12, 0.07, 1.0), roughness=0.52, uv_scale=(1.2, 1.2), uv_offset=(0.31, 0.44))
    m_interior = make_pbr_mat("OakInterior", oak.get("albedo"), oak.get("rough"),
                              base_color=(0.54, 0.40, 0.25, 1.0), roughness=0.50)
    m_bronze = make_pbr_mat("AgedBronzeTrim", TEX_OUT / "aged_brass_albedo.png", TEX_OUT / "aged_brass_rough.png",
                            base_color=(0.45, 0.36, 0.22, 1.0), roughness=0.44, metallic=0.84)

    W, D, H = 0.540, 0.270, 0.372
    wall_t, div_t, plinth_h, top_overhang = 0.015, 0.011, 0.014, 0.009

    add_beveled_box("PlinthBase", (W - 0.010, D - 0.010, plinth_h), (0, 0, plinth_h / 2), bevel=0.0018, mat=m_walnut)
    add_beveled_box("BottomShelf", (W, D, wall_t), (0, 0, plinth_h + wall_t / 2), bevel=0.0018, mat=m_walnut, uv_offset=(0.15, 0.20))
    add_beveled_box("TopCornice", (W + 2 * top_overhang, D + top_overhang, wall_t + 0.004),
                    (0, -top_overhang / 2, H - (wall_t + 0.004) / 2), bevel=0.0030, mat=m_walnut, uv_offset=(0.42, 0.18))
    inner_h = H - plinth_h - 2 * wall_t - 0.004
    mid_z = plinth_h + wall_t + inner_h / 2
    add_beveled_box("LeftWall", (wall_t, D, inner_h), (-W / 2 + wall_t / 2, 0, mid_z), bevel=0.0018, mat=m_walnut, uv_offset=(0.22, 0.61))
    add_beveled_box("RightWall", (wall_t, D, inner_h), (W / 2 - wall_t / 2, 0, mid_z), bevel=0.0018, mat=m_walnut, uv_offset=(0.74, 0.35))
    add_beveled_box("BackPanel", (W - 2 * wall_t + 0.004, 0.012, inner_h + 0.004),
                    (0, D / 2 - 0.006, mid_z), bevel=0.001, mat=m_interior)

    usable_w = W - 2 * wall_t
    bay_w = (usable_w - 2 * div_t) / 3.0
    bay_h = (inner_h - 2 * div_t) / 3.0
    # Recessed interior dividers (slightly darker walnut & inset 3mm from front face -> ZERO bright white seam lines!)
    for c in (1, 2):
        x = -usable_w / 2 + c * bay_w + (c - 0.5) * div_t
        add_beveled_box(f"VDiv_{c}", (div_t, D - 0.018, inner_h), (x, 0.001, mid_z), bevel=0.0008, mat=m_div, uv_offset=(c * 0.29, 0.11))
    for r in (1, 2):
        z = plinth_h + wall_t + r * bay_h + (r - 0.5) * div_t
        add_beveled_box(f"HDiv_{r}", (usable_w, D - 0.018, div_t), (0, 0.001, z), bevel=0.0008, mat=m_div, uv_offset=(0.17, r * 0.33))

    for sx in (-1, 1):
        add_beveled_box(f"CornerTrim_{sx}", (0.018, 0.018, 0.003),
                        (sx * (W / 2 - 0.009), -D / 2 + 0.007, H - 0.0005), bevel=0.0006, mat=m_bronze)
    export_usd(OUT_ROOT / "t01_cabinet_carcass.usd")

    # B. 3 UV-Unique High-Detail Spacious Drawers (inner clear width 14.0cm -> ARX X5 gripper fits with >2cm clearance per side!)
    dw, dh, dd, dt = bay_w - 0.006, bay_h - 0.006, D - 0.026, 0.008
    uv_variants = [
        ((0.05, 0.08), False),
        ((0.41, 0.37), True),
        ((0.73, 0.64), False),
    ]
    for vi, (uv_off, flip_x) in enumerate(uv_variants):
        clear_scene()
        m_walnut = make_pbr_mat(f"WalnutFront_{vi}", walnut.get("albedo"), walnut.get("rough"),
                                base_color=(0.30, 0.18, 0.10, 1.0), roughness=0.40, uv_scale=(1.25, 1.25))
        m_birch = make_pbr_mat(f"DrawerOak_{vi}", oak.get("albedo"), oak.get("rough"),
                               base_color=(0.60, 0.46, 0.30, 1.0), roughness=0.48)
        m_felt = make_pbr_mat(f"DrawerFelt_{vi}", TEX_OUT / "felt_green_albedo.png", TEX_OUT / "felt_green_rough.png",
                              base_color=(0.12, 0.25, 0.18, 1.0), roughness=0.94)
        # Satin aged antique bronze pull — completely distinct from bright 24K gold bullion!
        m_pull = make_pbr_mat(f"AntiqueBronzePull_{vi}", TEX_OUT / "aged_brass_albedo.png", TEX_OUT / "aged_brass_rough.png",
                              base_color=(0.46, 0.36, 0.22, 1.0), roughness=0.44, metallic=0.84)

        add_beveled_box("DrawerFront", (dw + 0.004, 0.015, dh + 0.002), (0, -dd / 2 + 0.0075, 0),
                        bevel=0.0020, mat=m_walnut, uv_scale_m=0.48, uv_offset=uv_off, uv_flip_x=flip_x)
        add_beveled_box("PullBackplate", (0.064, 0.0038, 0.022), (0, -dd / 2 - 0.0019, 0.002), bevel=0.0008, mat=m_pull)
        for sx in (-1, 1):
            add_beveled_box(f"PullPost_{sx}", (0.009, 0.028, 0.010), (sx * 0.025, -dd / 2 - 0.015, 0.002), bevel=0.0012, mat=m_pull)
        add_beveled_box("PullBar", (0.066, 0.011, 0.011), (0, -dd / 2 - 0.030, 0.002), bevel=0.0024, mat=m_pull)

        box_h = dh - 0.013
        box_z0 = -dh / 2 + 0.004
        add_beveled_box("DrawerFloor", (dw, dd - 0.015, 0.008), (0, 0.0075, box_z0 + 0.004), bevel=0.001, mat=m_birch)
        add_beveled_box("DrawerFeltPad", (dw - 2 * dt - 0.002, dd - 0.015 - 2 * dt, 0.002),
                        (0, 0.0075, box_z0 + 0.009), bevel=0.0004, mat=m_felt)
        add_beveled_box("DrawerLeft", (dt, dd - 0.015, box_h), (-dw / 2 + dt / 2, 0.0075, box_z0 + box_h / 2), bevel=0.0008, mat=m_birch)
        add_beveled_box("DrawerRight", (dt, dd - 0.015, box_h), (dw / 2 - dt / 2, 0.0075, box_z0 + box_h / 2), bevel=0.0008, mat=m_birch)
        add_beveled_box("DrawerBack", (dw - 2 * dt, dt, box_h), (0, dd / 2 - dt / 2, box_z0 + box_h / 2), bevel=0.0008, mat=m_birch)
        export_usd(OUT_ROOT / f"t01_drawer_{vi}.usd")

    # C. Stamped Cast 24K Gold Bullion Ingot (7.8 x 3.5 x 2.0 cm — cleanly graspable inside 14.0cm wide drawer!)
    clear_scene()
    m_gold = make_pbr_mat("Gold24KStamped", TEX_OUT / "gold_bullion_albedo.png", TEX_OUT / "gold_bullion_rough.png",
                          base_color=(0.96, 0.75, 0.22, 1.0), roughness=0.22, metallic=0.98)
    bm = bmesh.new()
    bx, by = 0.039, 0.0175
    tx, ty = 0.032, 0.0135
    h = 0.020
    v = [
        bm.verts.new((-bx, -by, 0.0)), bm.verts.new((bx, -by, 0.0)),
        bm.verts.new((bx, by, 0.0)), bm.verts.new((-bx, by, 0.0)),
        bm.verts.new((-tx, -ty, h)), bm.verts.new((tx, -ty, h)),
        bm.verts.new((tx, ty, h)), bm.verts.new((-tx, ty, h)),
    ]
    bm.faces.new([v[0], v[3], v[2], v[1]])
    top_f = bm.faces.new([v[4], v[5], v[6], v[7]])
    for i in range(4):
        j = (i + 1) % 4
        bm.faces.new([v[i], v[j], v[4 + j], v[4 + i]])
    # Bevel outer cast edges smoothly, then inset + slightly recess top hallmark stamp bed!
    bmesh.ops.bevel(bm, geom=bm.edges[:], offset=0.0032, offset_type="OFFSET", segments=4, profile=0.55, affect="EDGES", clamp_overlap=True)
    # Find the flat top face (+Z normal) and inset a shallow recessed cast-bullion stamp panel!
    top_faces = [f for f in bm.faces if f.normal.z > 0.98 and f.calc_area() > 0.0005]
    if top_faces:
        res_in = bmesh.ops.inset_individual(bm, faces=top_faces, thickness=0.0045, depth=-0.0014)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        f.smooth = False
        for lp in f.loops:
            # Map top face cleanly 1:1 onto our stamped "FINE GOLD 999.9" texture!
            u = lp.vert.co.x / (2.0 * bx) + 0.5
            v_coord = lp.vert.co.y / (2.0 * by) + 0.5
            lp[uv_layer].uv = (u, v_coord)
    mesh = bpy.data.meshes.new("GoldBar_mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("GoldBar", mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(m_gold)
    export_usd(OUT_ROOT / "t01_gold_bar.usd")


# ---------------------------------------------------------------------------
# cat_litter: Seamless Molded Cat Litter Box + Washable Litter Mat + Broken Tofu Pellets + Agglomerated Clumps + Thin-Cuff Bin
# ---------------------------------------------------------------------------
def build_cat_litter_assets():
    # A. FULL-SIZE DEEP Seamless Injection-Molded Home Cat Litter Box (42.0 x 32.0 x 16.5 cm + rolled rim = 18.0 cm!)
    clear_scene()
    m_cream = make_pbr_mat("LitterBoxOatmeal", TEX_OUT / "plastic_cream_albedo.png", TEX_OUT / "plastic_cream_rough.png",
                           base_color=(0.84, 0.82, 0.77, 1.0), roughness=0.44)
    m_sage = make_pbr_mat("LitterBoxSageRim", TEX_OUT / "plastic_sage_albedo.png", TEX_OUT / "plastic_sage_rough.png",
                          base_color=(0.46, 0.54, 0.50, 1.0), roughness=0.40)

    hx0, hy0 = 0.192, 0.144  # base outer half-size (38.4 x 28.8 cm)
    hx1, hy1 = 0.210, 0.160  # top outer half-size (42.0 x 32.0 cm deep home cat litter box!)
    H = 0.165
    wt = 0.010
    cr = 0.036  # generous smooth 36mm corner radius all the way around!

    tub_rings = [
        (hx0 - 0.006, hy0 - 0.006, cr - 0.004, 0.000),
        (hx0,         hy0,         cr,         0.006),
        (hx1,         hy1,         cr + 0.005, H),
        (hx1 - wt,    hy1 - wt,    cr - 0.002, H),
        (hx0 - wt,    hy0 - wt,    cr - 0.007, 0.012),
    ]
    add_lofted_rounded_shell("MoldedTub", tub_rings, m_cream, segs_per_corner=12,
                             cap_bottom_outer_idx=0, cap_bottom_inner_idx=4, uv_scale_m=0.55)

    rim_rings = [
        (hx1 + 0.005, hy1 + 0.005, cr + 0.007, H - 0.012),
        (hx1 + 0.007, hy1 + 0.007, cr + 0.008, H + 0.005),
        (hx1 + 0.001, hy1 + 0.001, cr + 0.005, H + 0.014),
        (hx1 - 0.014, hy1 - 0.014, cr - 0.002, H + 0.015),
        (hx1 - 0.020, hy1 - 0.020, cr - 0.006, H + 0.006),
        (hx1 - 0.014, hy1 - 0.014, cr - 0.002, H - 0.005),
        (hx1 + 0.005, hy1 + 0.005, cr + 0.007, H - 0.012),
    ]
    add_lofted_rounded_shell("SeamlessSageRim", rim_rings, m_sage, segs_per_corner=12, uv_scale_m=0.50)
    export_usd(OUT_ROOT / "t02_litter_box.usd")

    # A2. Large Washable Ribbed Charcoal-Gray Silicone Cat Litter Trapping Mat (52 x 41 x 0.65 cm)
    clear_scene()
    m_mat = make_pbr_mat("LitterTrapMat", TEX_OUT / "litter_mat_albedo.png", TEX_OUT / "litter_mat_rough.png",
                         base_color=(0.35, 0.37, 0.39, 1.0), roughness=0.76, uv_scale=(4.0, 3.2))
    mat_rings = [
        (0.258, 0.203, 0.026, 0.000),
        (0.260, 0.205, 0.027, 0.003),
        (0.258, 0.203, 0.026, 0.0065),
        (0.249, 0.194, 0.022, 0.0065),
        (0.247, 0.192, 0.021, 0.0042),
    ]
    add_lofted_rounded_shell("SiliconeLitterMat", mat_rings, m_mat, segs_per_corner=10,
                             cap_bottom_outer_idx=0, cap_bottom_inner_idx=4, uv_scale_m=0.40)
    export_usd(OUT_ROOT / "t02_litter_mat.usd")

    # B. REAL-WORLD MODKAT / PIDAN-STYLE CURVED ERGONOMIC SLOTTED CAT LITTER SCOOP (29 cm long x 12.6 cm wide!)
    # Sculpted curved teardrop/U shovel bowl + beveled front scraping edge + curved dished sifting ribs + contoured curved handle w/ hanging eyelet!
    clear_scene()
    m_scoop = make_pbr_mat("ScoopMatteSlate", TEX_OUT / "plastic_slate_albedo.png", TEX_OUT / "plastic_slate_rough.png",
                           base_color=(0.26, 0.32, 0.35, 1.0), roughness=0.36)
    m_grip = make_pbr_mat("ScoopOatmealGrip", TEX_OUT / "plastic_cream_albedo.png", TEX_OUT / "plastic_cream_rough.png",
                          base_color=(0.86, 0.83, 0.77, 1.0), roughness=0.46)

    # Helper: deep curved-bowl shovel half-width w(y) and double-curved bowl surface z_surf(x, y) along y in [0.0, 0.140]
    def _scoop_w(y: float) -> float:
        # Smooth rounded semicircular back heel (y=0..0.042) widening into tapered curved shovel front (y=0.140)
        if y < 0.042:
            t = max(0.0, y / 0.042)
            return 0.024 + 0.040 * (math.sin(t * math.pi * 0.5) ** 0.72)
        elif y < 0.114:
            return 0.064 - 0.004 * ((y - 0.042) / 0.072)
        else:
            t = min(1.0, (y - 0.114) / 0.026)
            return 0.060 * math.cos(t * math.pi * 0.42)

    def _scoop_rho(x: float, y: float) -> float:
        # Smooth normalized radial coordinate rho in [0, 1]: 0 along bowl centerline, 1 along entire U-rim perimeter
        if y < 0.042:
            return min(1.0, math.hypot(x / 0.064, (0.042 - y) / 0.042))
        return min(1.0, abs(x) / max(_scoop_w(y), 0.022))

    def _scoop_zsurf(x: float, y: float) -> float:
        # True 3D spoon/bowl curvature: deepest belly at (0, 0.072), rising smoothly +9mm to curved front lip
        # (cradles clumps cleanly without curling like a ski) and +8.5mm laterally into sculpted curved walls!
        if y <= 0.072:
            t = min(1.0, (0.072 - y) / 0.072)
            z_long = 0.0020 + 0.0065 * (t ** 2.0)
        else:
            t = min(1.0, (y - 0.072) / 0.068)
            z_long = 0.0020 + 0.0090 * (t ** 1.85)
        rho = _scoop_rho(x, y)
        z_trans = 0.0085 * (rho ** 2.0)
        return z_long + z_trans

    def _scoop_wall_h(y: float) -> float:
        # Deep sculpted curved bowl walls: 34mm above heel floor (~51mm rim), tapering smoothly flush into the 2.4mm front lip
        u = max(0.0, min(1.0, y / 0.134))
        return 0.0024 + 0.0320 * ((1.0 - u) ** 1.25)

    # 1. Continuous curved U-shaped deep bowl rim, sidewalls & lower curved cheek (6-vertex sculpted shell!)
    bm = bmesh.new()
    # Parametric curve around the U perimeter: s in [-1, +1] (s=-1 left front tip -> s=0 back heel center -> s=+1 right front tip)
    n_u = 48
    wall_t = 0.0044
    perim_outer = []
    for i in range(n_u + 1):
        s = -1.0 + 2.0 * i / n_u  # -1..+1
        a = abs(s)
        if a <= 0.36:
            # Smooth rounded back heel arc (angle from -pi/2 to +pi/2 around (0, 0.042))
            ang = (s / 0.36) * (math.pi * 0.5)
            y = 0.042 - 0.042 * math.cos(ang)
            x = 0.064 * math.sin(ang)
        else:
            # Sweeping curved side walls toward rounded front corners (y=0.042..0.132)
            t = (a - 0.36) / 0.64
            y = 0.042 + t * 0.090
            x = (1.0 if s > 0 else -1.0) * _scoop_w(y)
        zf = _scoop_zsurf(x, y)
        wh = _scoop_wall_h(y)
        # Outward normal approximation
        r_h = math.hypot(x, y - 0.055)
        nx = x / max(r_h, 1e-5)
        ny = (y - 0.055) / max(r_h, 1e-5) if y < 0.044 else 0.0
        nlen = math.hypot(nx, ny)
        nx, ny = nx / max(nlen, 1e-5), ny / max(nlen, 1e-5)
        # 6-vertex sculpted curved bowl cross-section: wraps cleanly down & inward to hug the outer ribs (zero side gap!)
        flare = 0.0045 * (wh / 0.034)
        cheek_in = 0.0115 * (0.45 + 0.55 * (1.0 - min(1.0, y / 0.134)))
        xc_in, yc_in = x - nx * cheek_in, y - ny * cheek_in
        zc_in = _scoop_zsurf(xc_in, yc_in)
        xm_in, ym_in = x - nx * wall_t, y - ny * wall_t
        zm_in = _scoop_zsurf(xm_in, ym_in) + 0.0038
        p_cb = bm.verts.new((xc_in, yc_in, zc_in))                                  # 0: inner-cheek underside
        p_ob = bm.verts.new((x, y, zf))                                             # 1: outer curved wall base
        p_ot = bm.verts.new((x + nx * flare, y + ny * flare, zf + wh))              # 2: outer flared rim top
        p_it = bm.verts.new((x + nx * (flare - wall_t), y + ny * (flare - wall_t), zf + wh))  # 3: inner rim top
        p_im = bm.verts.new((xm_in, ym_in, zm_in))                                  # 4: inner lower wall curve
        p_ct = bm.verts.new((xc_in, yc_in, zc_in + 0.0040))                         # 5: inner-cheek top edge
        perim_outer.append((p_cb, p_ob, p_ot, p_it, p_im, p_ct))
    for i in range(n_u):
        a = perim_outer[i]
        b = perim_outer[i + 1]
        for k in range(6):
            kn = (k + 1) % 6
            bm.faces.new([a[k], b[k], b[kn], a[kn]])
    # Cap both front ends cleanly
    bm.faces.new(list(perim_outer[0]))
    bm.faces.new(list(reversed(perim_outer[-1])))

    # 2. Curved double-dished beveled front scraping lip (y = 0.114..0.140, curves gently upward to cradle clumps!)
    n_bx = 20
    b_rows = []
    for y_b, th_b in [(0.114, 0.0042), (0.128, 0.0032), (0.140, 0.0018)]:
        wb = _scoop_w(y_b)
        top_r, bot_r = [], []
        for k in range(n_bx + 1):
            u = -1.0 + 2.0 * k / n_bx
            x = u * wb
            # Graceful front lip arch (+4mm forward at center!)
            y_c = y_b + (0.0040 if y_b > 0.132 else 0.0018) * (1.0 - u * u)
            zf = _scoop_zsurf(x, y_c)
            bot_r.append(bm.verts.new((x, y_c, zf)))
            top_r.append(bm.verts.new((x, y_c, zf + th_b)))
        b_rows.append((bot_r, top_r))
    for ri in range(len(b_rows) - 1):
        for k in range(n_bx):
            bm.faces.new([b_rows[ri][1][k], b_rows[ri][1][k + 1], b_rows[ri + 1][1][k + 1], b_rows[ri + 1][1][k]])
            bm.faces.new([b_rows[ri][0][k + 1], b_rows[ri][0][k], b_rows[ri + 1][0][k], b_rows[ri + 1][0][k + 1]])
    for k in range(n_bx):
        bm.faces.new([b_rows[-1][0][k], b_rows[-1][0][k + 1], b_rows[-1][1][k + 1], b_rows[-1][1][k]])
        bm.faces.new([b_rows[0][1][k], b_rows[0][1][k + 1], b_rows[0][0][k + 1], b_rows[0][0][k]])

    # 3. Solid double-curved rear heel floor (y = 0.003..0.032) tightly sealed into the rounded back bowl!
    h_rows = []
    for y_h in [0.003, 0.011, 0.021, 0.032]:
        wh_x = _scoop_w(y_h) - 0.0015
        top_r, bot_r = [], []
        for k in range(17):
            u = -1.0 + 2.0 * k / 16.0
            x = u * wh_x
            zf = _scoop_zsurf(x, y_h)
            bot_r.append(bm.verts.new((x, y_h, zf)))
            top_r.append(bm.verts.new((x, y_h, zf + 0.0044)))
        h_rows.append((bot_r, top_r))
    for ri in range(len(h_rows) - 1):
        for k in range(16):
            bm.faces.new([h_rows[ri][1][k], h_rows[ri][1][k + 1], h_rows[ri + 1][1][k + 1], h_rows[ri + 1][1][k]])
            bm.faces.new([h_rows[ri][0][k + 1], h_rows[ri][0][k], h_rows[ri + 1][0][k], h_rows[ri + 1][0][k + 1]])

    # 4. 5 Smooth Double-Curved Bowl Sifting Ribs (rounded oval profile, ~16.6mm clean sifting slots for Ø 10mm tofu pellets!)
    for rx in [-0.042, -0.021, 0.0, 0.021, 0.042]:
        y_start = 0.027 if abs(rx) > 0.035 else 0.024
        y_end = 0.120
        n_steps = 14
        rib_rings = []
        for s_y in range(n_steps + 1):
            y_r = y_start + s_y * ((y_end - y_start) / n_steps)
            zc = _scoop_zsurf(rx, y_r) + 0.0024
            rw, rh = 0.0022, 0.0024
            rv = []
            for seg in range(8):
                ang = math.tau * seg / 8.0
                rv.append(bm.verts.new((rx + rw * math.cos(ang), y_r, zc + rh * math.sin(ang))))
            rib_rings.append(rv)
        for ri in range(len(rib_rings) - 1):
            for seg in range(8):
                sn = (seg + 1) % 8
                bm.faces.new([rib_rings[ri][seg], rib_rings[ri][sn], rib_rings[ri + 1][sn], rib_rings[ri + 1][seg]])

    # Curved transverse reinforcement rib at heel transition (follows exact transverse bowl dish!)
    for y_bar in [0.030]:
        wb_b = _scoop_w(y_bar) - 0.003
        bar_rings = []
        for k in range(15):
            u = -1.0 + 2.0 * k / 14.0
            xb = u * wb_b
            zb = _scoop_zsurf(xb, y_bar) + 0.0024
            rv = []
            for seg in range(8):
                ang = math.tau * seg / 8.0
                rv.append(bm.verts.new((xb, y_bar + 0.0025 * math.cos(ang), zb + 0.0024 * math.sin(ang))))
            bar_rings.append(rv)
        for ri in range(len(bar_rings) - 1):
            for seg in range(8):
                sn = (seg + 1) % 8
                bm.faces.new([bar_rings[ri][seg], bar_rings[ri][sn], bar_rings[ri + 1][sn], bar_rings[ri + 1][seg]])

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    uv_l = bm.loops.layers.uv.verify()
    for f in bm.faces:
        f.smooth = True
        for lp in f.loops:
            lp[uv_l].uv = (lp.vert.co.x * 6.0 + 0.5, lp.vert.co.y * 6.0 + 0.5)
    bowl_mesh = bpy.data.meshes.new("CurvedScoopBowl_mesh")
    bm.to_mesh(bowl_mesh)
    bm.free()
    bowl_obj = bpy.data.objects.new("CurvedScoopBowl", bowl_mesh)
    bpy.context.collection.objects.link(bowl_obj)
    bowl_obj.data.materials.append(m_scoop)

    # 5. Sculpted Curved Neck + Straight Rectangular Bar Grip tilted +40 deg upward (interior bowl-handle angle ~140 deg!)
    # Matches a single exact-AABB Cuboid collider 1:1 with flat parallel clamping faces on ALL 4 sides
    # (28 mm side-pinch X and 25 mm top-bottom Z, zero arch kink, zero thin hanging loop trap).
    def _loft_curved_neck(name: str, stations: list[tuple[float, float, float, float, float]], mat, segs: int = 20):
        # stations: (y_center, z_center, pitch_deg_rx, half_width_x, half_height_z)
        bm_h = bmesh.new()
        rings_h = []
        for yc, zc, pitch_deg, hx, hz in stations:
            pr = math.radians(pitch_deg)
            cp, sp = math.cos(pr), math.sin(pr)
            rv = []
            for k in range(segs):
                ang = math.tau * k / segs
                ca, sa = math.cos(ang), math.sin(ang)
                den = (abs(ca) ** 4.0 + abs(sa) ** 4.0) ** (1.0 / 4.0)
                lx = hx * ca / den
                lz = hz * sa / den
                # Rotate local (0, lz) by Rx(pitch_deg): dy = -lz * sin(pr), dz = lz * cos(pr)
                rv.append(bm_h.verts.new((lx, yc - lz * sp, zc + lz * cp)))
            rings_h.append(rv)
        for ri in range(len(rings_h) - 1):
            for k in range(segs):
                kn = (k + 1) % segs
                bm_h.faces.new([rings_h[ri][k], rings_h[ri][kn], rings_h[ri + 1][kn], rings_h[ri + 1][k]])
        bm_h.faces.new(list(reversed(rings_h[0])))
        bm_h.faces.new(rings_h[-1])
        bmesh.ops.recalc_face_normals(bm_h, faces=bm_h.faces[:])
        uv_h = bm_h.loops.layers.uv.verify()
        for f in bm_h.faces:
            f.smooth = True
            for lp in f.loops:
                lp[uv_h].uv = (lp.vert.co.x * 8.0 + 0.5, lp.vert.co.y * 8.0 + 0.5)
        me_h = bpy.data.meshes.new(name + "_mesh")
        bm_h.to_mesh(me_h)
        bm_h.free()
        ob_h = bpy.data.objects.new(name, me_h)
        bpy.context.collection.objects.link(ob_h)
        ob_h.data.materials.append(mat)
        return ob_h

    # Smooth curved slate neck anchored cleanly onto OUTER rear bowl wall (y=-0.001, never poking into bowl interior!)
    _loft_curved_neck("ScoopErgonomicNeck", [
        (-0.0005, 0.0365, -14.0, 0.0195, 0.0090),
        (-0.0070, 0.0398, -23.0, 0.0168, 0.0102),
        (-0.0150, 0.0446, -32.0, 0.0148, 0.0112),
        (-0.0243, 0.0519, -40.0, 0.0134, 0.0119),
    ], m_scoop)
    # Straight rectangular bar grip tilted +40 deg upward toward rear (-Y) -> interior angle ~140 deg (~22 deg tighter than 162.3 deg!)
    grip_obj = add_beveled_box(
        "ScoopErgonomicGrip",
        (0.028, 0.128, 0.025),
        (0.0, -0.07103, 0.09114),
        bevel=0.0012,
        segments=2,
        mat=m_grip,
    )
    grip_obj.rotation_euler = (math.radians(-40.0), 0.0, 0.0)
    export_usd(OUT_ROOT / "t02_litter_scoop.usd")

    # C. 5 Varied Broken Coarse Natural Tofu Cat Litter Pellets (Ø 9.4-10.6 mm, lengths 15-27 mm, snapped oblique ends!)
    pellet_specs = [
        ("tofu_litter_a", 0.0047, 0.015, 0.0005, 101),
        ("tofu_litter_b", 0.0050, 0.020, 0.0009, 102),
        ("tofu_litter_c", 0.0048, 0.024, 0.0012, 103),
        ("tofu_litter_a", 0.0053, 0.027, 0.0015, 104),
        ("tofu_litter_b", 0.0049, 0.017, 0.0007, 105),
    ]
    for idx, (tag, rad, length, bend, seed) in enumerate(pellet_specs):
        clear_scene()
        rng = random.Random(seed)
        m_pel = make_pbr_mat(f"Mat_{tag}_{idx}", TEX_OUT / f"{tag}_albedo.png", TEX_OUT / f"{tag}_rough.png", roughness=0.92)
        bm = bmesh.new()
        segs = 9
        # 4 axial rings so pellet has slight extruded organic bow + chipped angled broken end faces!
        rings = []
        for ri, t_frac in enumerate([0.0, 0.33, 0.67, 1.0]):
            y_pos = (t_frac - 0.5) * length
            arc = bend * math.sin(math.pi * t_frac)
            rv = []
            for s in range(segs):
                ang = 2 * math.pi * s / segs
                r_j = rad * rng.uniform(0.92, 1.06)
                # Angled snapped break on both end faces!
                snap_dy = 0.0
                if ri == 0:
                    snap_dy = 0.0014 * math.cos(ang + 0.5) + rng.uniform(-0.0004, 0.0004)
                elif ri == 3:
                    snap_dy = -0.0016 * math.sin(ang - 0.3) + rng.uniform(-0.0004, 0.0004)
                rv.append(bm.verts.new((r_j * math.cos(ang) + arc, y_pos + snap_dy, r_j * math.sin(ang))))
            rings.append(rv)
        for ri in range(3):
            for s in range(segs):
                sn = (s + 1) % segs
                bm.faces.new([rings[ri][s], rings[ri][sn], rings[ri + 1][sn], rings[ri + 1][s]])
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[3])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        uv_layer = bm.loops.layers.uv.verify()
        for f in bm.faces:
            f.smooth = False
            for lp in f.loops:
                lp[uv_layer].uv = (lp.vert.co.x * 55 + 0.5, lp.vert.co.y * 55 + 0.5)
        mesh = bpy.data.meshes.new(f"Pellet_{idx}")
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(f"Pellet_{idx}", mesh)
        bpy.context.collection.objects.link(obj)
        obj.data.materials.append(m_pel)
        export_usd(OUT_ROOT / f"t02_tofu_pellet_{idx}.usd")

    # D. 3 TRUE WET-PASTED GRANULAR TOFU CAT LITTER CLUMPS (coarse curdled damp soy paste + 140 packed half-dissolved crumbs + sparse tangential rim pellets!)
    for idx, seed in enumerate([11, 23, 37]):
        clear_scene()
        rng = random.Random(seed)
        m_core = make_pbr_mat(f"MatClumpWetPaste_{idx}", TEX_OUT / "litter_clump_albedo.png", TEX_OUT / "litter_clump_rough.png", roughness=0.70)
        m_fused = make_pbr_mat(f"MatClumpFusedCrumbs_{idx}", TEX_OUT / "clump_pellet_albedo.png", TEX_OUT / "clump_pellet_rough.png", roughness=0.74)
        m_dry = make_pbr_mat(f"MatClumpOuterDry_{idx}", TEX_OUT / "tofu_litter_b_albedo.png", TEX_OUT / "tofu_litter_b_rough.png", roughness=0.92)

        sx, sy, sz = rng.uniform(1.14, 1.28), rng.uniform(0.94, 1.08), rng.uniform(0.62, 0.72)
        base_r = 0.0156

        # 1. Dominant wet-pasted coarse granular soy core (2,562 verts / 5,120 tris — coarse curdled grain, ZERO smooth-potato look!)
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=4, radius=base_r)
        macro_modes = [(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(2.6, 4.5), rng.uniform(0.08, 0.14)) for _ in range(6)]
        curd_modes = [(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(11.0, 19.0), rng.uniform(0.042, 0.068)) for _ in range(8)]
        crumb_modes = [(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(28.0, 48.0), rng.uniform(0.026, 0.042)) for _ in range(8)]

        def _core_point(u_dir: Vector, jitter: float = 0.0) -> Vector:
            p = u_dir * base_r
            disp = 1.0 + jitter
            for ax, ay, az, freq, amp in macro_modes + curd_modes + crumb_modes:
                disp += amp * math.sin((p.x * ax + p.y * ay + p.z * az) * freq * 38.0 + seed * 0.7)
            x = p.x * sx * disp
            y = p.y * sy * disp
            z = p.z * sz * disp
            if z < -0.0072:
                z = -0.0072 + (z + 0.0072) * 0.35
            return Vector((x, y, z))

        for v in bm.verts:
            u_dir = v.co.normalized()
            v.co = _core_point(u_dir, jitter=rng.uniform(-0.028, 0.028))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        uv_layer = bm.loops.layers.uv.verify()
        for f in bm.faces:
            f.smooth = True
            for lp in f.loops:
                p = lp.vert.co
                lp[uv_layer].uv = (p.x * 24.0 + p.z * 9.0 + 0.5, p.y * 24.0 - p.z * 8.0 + 0.5)
        core_mesh = bpy.data.meshes.new(f"ClumpWetCore_{idx}")
        bm.to_mesh(core_mesh)
        bm.free()
        core_obj = bpy.data.objects.new(f"ClumpWetCore_{idx}", core_mesh)
        bpy.context.collection.objects.link(core_obj)
        core_obj.data.materials.append(m_core)

        def _tangent_frame(u_dir: Vector, twist: float) -> Matrix:
            n = Vector((u_dir.x / sx, u_dir.y / sy, u_dir.z / sz)).normalized()
            ref = Vector((0.0, 0.0, 1.0)) if abs(n.z) < 0.9 else Vector((1.0, 0.0, 0.0))
            t1 = n.cross(ref).normalized()
            t2 = n.cross(t1).normalized()
            ct, st = math.cos(twist), math.sin(twist)
            a1 = t1 * ct + t2 * st
            a2 = -t1 * st + t2 * ct
            return Matrix((
                (a2.x, n.x, a1.x, 0.0),
                (a2.y, n.y, a1.y, 0.0),
                (a2.z, n.z, a1.z, 0.0),
                (0.0,  0.0, 0.0,  1.0),
            ))

        # 2. 145 packed half-dissolved wet soy crumbs & squashed softened pellet fragments deeply fused into the wet core!
        # Completely eliminates smooth-clay appearance while preserving rich dark wet-paste vs dry-pellet contrast!
        bm_d = bmesh.new()
        for pi in range(145):
            u = (pi + 0.5) / 145.0
            theta = math.acos(1.0 - 2.0 * u) + rng.uniform(-0.15, 0.15)
            phi = math.pi * (1.0 + 5.0 ** 0.5) * pi + rng.uniform(-0.22, 0.22)
            u_dir = Vector((math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta))).normalized()
            surf_pt = _core_point(u_dir)
            n_out = Vector((u_dir.x / sx, u_dir.y / sy, u_dir.z / sz)).normalized()
            pos = surf_pt - n_out * rng.uniform(0.0006, 0.0018)
            rot = _tangent_frame(u_dir, rng.uniform(0, math.tau))
            if pi % 3 != 0:
                # Irregular crushed/swollen wet tofu paste crumb (small 1.8-3.4mm granular cluster!)
                r_c = rng.uniform(0.0018, 0.0033)
                sc_m = Matrix.Diagonal((rng.uniform(0.75, 1.35), rng.uniform(0.45, 0.78), rng.uniform(0.95, 1.75), 1.0))
                bmesh.ops.create_icosphere(bm_d, subdivisions=1, radius=r_c, matrix=Matrix.Translation(pos) @ rot @ sc_m)
            else:
                # Half-dissolved flattened broken tofu pellet stub fused flush along the wet surface
                plen = rng.uniform(0.0045, 0.0088)
                prad = rng.uniform(0.0020, 0.0027)
                sc_m = Matrix.Diagonal((1.05, 0.56, 1.0, 1.0))
                bmesh.ops.create_cone(bm_d, cap_ends=True, cap_tris=False, segments=7, radius1=prad, radius2=prad * 0.80, depth=plen, matrix=Matrix.Translation(pos) @ rot @ sc_m)
        bmesh.ops.recalc_face_normals(bm_d, faces=bm_d.faces[:])
        uv_d = bm_d.loops.layers.uv.verify()
        for f in bm_d.faces:
            f.smooth = True
            for lp in f.loops:
                lp[uv_d].uv = (lp.vert.co.x * 42 + 0.5, lp.vert.co.y * 42 + 0.5)
        damp_mesh = bpy.data.meshes.new(f"ClumpFusedCrumbs_{idx}")
        bm_d.to_mesh(damp_mesh)
        bm_d.free()
        damp_obj = bpy.data.objects.new(f"ClumpFusedCrumbs_{idx}", damp_mesh)
        bpy.context.collection.objects.link(damp_obj)
        damp_obj.data.materials.append(m_fused)

        # 3. Sparse outer dry clinging broken pellets (ONLY 12 stubs tucked tangentially along outer flanks!)
        bm_o = bmesh.new()
        for pi in range(12):
            theta = rng.uniform(0.72, 2.25)
            phi = (math.tau * pi / 12.0) + rng.uniform(-0.22, 0.22)
            u_dir = Vector((math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta))).normalized()
            surf_pt = _core_point(u_dir)
            n_out = Vector((u_dir.x / sx, u_dir.y / sy, u_dir.z / sz)).normalized()
            pos = surf_pt + n_out * rng.uniform(0.0001, 0.0008)
            rot = _tangent_frame(u_dir, rng.uniform(0, math.tau))
            plen = rng.uniform(0.006, 0.0105)
            prad = rng.uniform(0.0023, 0.0028)
            bmesh.ops.create_cone(bm_o, cap_ends=True, cap_tris=False, segments=8, radius1=prad, radius2=prad * 0.88, depth=plen, matrix=Matrix.Translation(pos) @ rot)
        bmesh.ops.recalc_face_normals(bm_o, faces=bm_o.faces[:])
        uv_o = bm_o.loops.layers.uv.verify()
        for f in bm_o.faces:
            f.smooth = False
            for lp in f.loops:
                lp[uv_o].uv = (lp.vert.co.x * 52 + 0.5, lp.vert.co.y * 52 + 0.5)
        out_mesh = bpy.data.meshes.new(f"ClumpDryRim_{idx}")
        bm_o.to_mesh(out_mesh)
        bm_o.free()
        out_obj = bpy.data.objects.new(f"ClumpDryRim_{idx}", out_mesh)
        bpy.context.collection.objects.link(out_obj)
        out_obj.data.materials.append(m_dry)

        zmin = min(
            min(v.co.z for v in core_obj.data.vertices),
            min(v.co.z for v in damp_obj.data.vertices),
            min(v.co.z for v in out_obj.data.vertices),
        )
        core_obj.location.z = -zmin
        damp_obj.location.z = -zmin
        out_obj.location.z = -zmin
        export_usd(OUT_ROOT / f"t02_litter_clump_{idx}.usd")

    # E. Modern Matte Slate Bathroom Bin WITH Exact-Contour Ultra-Thin Gravity-Draped Matte-Satin LDPE Trash Bag Liner!
    clear_scene()
    m_bin = make_pbr_mat("WasteBinMatteSlate", TEX_OUT / "plastic_slate_albedo.png", TEX_OUT / "plastic_slate_rough.png",
                         base_color=(0.28, 0.32, 0.35, 1.0), roughness=0.44)
    m_bag = make_pbr_mat("TrashBagLiner", TEX_OUT / "trash_bag_albedo.png", TEX_OUT / "trash_bag_rough.png",
                         base_color=(0.11, 0.12, 0.13, 1.0), roughness=0.56, uv_scale=(2.6, 2.6))
    bh = 0.172
    bin_rings = [
        (0.076, 0.062, 0.014, 0.000),
        (0.085, 0.070, 0.016, bh),
        (0.079, 0.064, 0.014, bh),
        (0.070, 0.056, 0.012, 0.010),
    ]
    add_lofted_rounded_shell("SlateBinBody", bin_rings, m_bin, segs_per_corner=10,
                             cap_bottom_outer_idx=0, cap_bottom_inner_idx=3, uv_scale_m=0.45)

    # Generate exact-contour rounded-rectangle perimeter matching SlateBinBody (ZERO rim/wall clipping!)
    # High-res 160-point smooth perimeter with asymmetric diagonal corner gathers, taut wall-hugging flat spans, & curled thin hem!
    def _bag_rounded_rect_pts(hx: float, hy: float, cr: float, n_per_corner: int = 10, n_per_edge: int = 30) -> list[tuple[float, float]]:
        cr = min(cr, hx * 0.9, hy * 0.9)
        corners = [
            ( hx - cr,  hy - cr, 0.0,            math.pi * 0.5),
            (-hx + cr,  hy - cr, math.pi * 0.5,  math.pi),
            (-hx + cr, -hy + cr, math.pi,        math.pi * 1.5),
            ( hx - cr, -hy + cr, math.pi * 1.5,  math.tau),
        ]
        pts = []
        for ci, (cx, cy, a0, a1) in enumerate(corners):
            for k in range(n_per_corner):
                a = a0 + (a1 - a0) * (k / n_per_corner)
                pts.append((cx + cr * math.cos(a), cy + cr * math.sin(a)))
            # Straight edge to next corner start
            ncx, ncy, na0, _ = corners[(ci + 1) % 4]
            sx0, sy0 = cx + cr * math.cos(a1), cy + cr * math.sin(a1)
            sx1, sy1 = ncx + cr * math.cos(na0), ncy + cr * math.sin(na0)
            for e in range(n_per_edge):
                t = e / n_per_edge
                pts.append((sx0 + (sx1 - sx0) * t, sy0 + (sy1 - sy0) * t))
        return pts

    fold_clusters = [
        (-2.22, 0.24, 0.0068,  0.26, 0.022),  # front-left corner diagonal tugged ear
        (-1.18, 0.11, 0.0036, -0.18, 0.006),  # single narrow off-center tuck on front face
        (-0.34, 0.20, 0.0062,  0.22, 0.018),  # front-right corner slack drape
        ( 0.88, 0.14, 0.0044, -0.24, 0.010),  # right-back pinched fold
        ( 2.18, 0.26, 0.0066,  0.16, 0.020),  # back-left loose gathered ear
    ]

    def _ang_diff(a: float, b: float) -> float:
        return (a - b + math.pi) % math.tau - math.pi

    # Exact rounded-rect rings wrapping COMPLETELY OVER SlateBinBody's (0.085, 0.070, cr=0.016, z=0.172) rim!
    # (hx, hy, cr, z, drop_f)
    bag_rings_cfg = [
        (0.065,  0.051,  0.011,  0.014,  0.00),
        (0.071,  0.057,  0.013,  0.095,  0.00),
        (0.0772, 0.0622, 0.014,  0.1695, 0.00),  # inner liner rising flush up to inner rim
        (0.0825, 0.0675, 0.0155, 0.1736, 0.00),  # clean 1.6mm crest completely covering top rim!
        (0.0872, 0.0722, 0.0172, 0.1718, 0.06),  # razor-tight wrap over outer rim (2.2mm clear of slate wall!)
        (0.0875, 0.0725, 0.0175, 0.162,  0.26),  # taut wall-hugging upper band with diagonal creases starting
        (0.0878, 0.0728, 0.0178, 0.151,  0.54),  # asymmetric diagonal folds & taut flat wall zones
        (0.0882, 0.0732, 0.0180, 0.139,  0.80),  # natural gravity drape flaring only in gathered ears
        (0.0886, 0.0736, 0.0182, 0.131,  1.00),  # razor-thin wavy curled uneven lower hem!
    ]
    bm = bmesh.new()
    ring_verts = []
    for ri, (hx, hy, cr, z, drop_f) in enumerate(bag_rings_cfg):
        xy_pts = _bag_rounded_rect_pts(hx, hy, cr, n_per_corner=10, n_per_edge=30)
        rv = []
        for px, py in xy_pts:
            ang = math.atan2(py, px)
            r_len = math.hypot(px, py)
            nx, ny = px / max(r_len, 1e-6), py / max(r_len, 1e-6)
            puff = 0.0
            dz = 0.0
            if ri >= 4:
                for c_ang, wid, amp, skew, drop_e in fold_clusters:
                    da = _ang_diff(ang, c_ang + skew * drop_f)
                    env = math.exp(-0.5 * (da / wid) ** 2)
                    sub_wave = 0.65 + 0.35 * math.cos(da / wid * 3.0)
                    puff += env * amp * sub_wave * (drop_f ** 0.85)
                    dz -= env * drop_e * drop_f
                hem_curl = 0.0024 * (drop_f ** 2.2) * (0.5 + 0.5 * math.sin(3.0 * ang + 1.1) * math.cos(7.0 * ang - 0.4))
                puff = max(0.0, puff + hem_curl)
                dz -= 0.008 * drop_f * (0.5 + 0.5 * math.sin(2.0 * ang - 0.6))
            elif ri == 1 or ri == 2:
                puff = -0.0018 * math.sin(3.0 * ang + ri * 0.8) * math.cos(5.0 * ang - 0.3)
            rv.append(bm.verts.new((px + nx * puff, py + ny * puff, z + dz)))
        ring_verts.append(rv)
    n_ring = len(ring_verts[0])
    for ri in range(len(bag_rings_cfg) - 1):
        for s in range(n_ring):
            sn = (s + 1) % n_ring
            bm.faces.new([ring_verts[ri][s], ring_verts[ri][sn], ring_verts[ri + 1][sn], ring_verts[ri + 1][s]])
    bm.faces.new(list(reversed(ring_verts[0])))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        f.smooth = True
        for lp in f.loops:
            lp[uv_layer].uv = (math.atan2(lp.vert.co.y, lp.vert.co.x) / math.tau + 0.5, lp.vert.co.z * 6.0)
    mesh = bpy.data.meshes.new("TrashBag_mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("TrashBagLiner", mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(m_bag)
    export_usd(OUT_ROOT / "t02_trash_bin_with_liner.usd")

    # F1. Standing Resealable Natural Tofu Cat Litter Refill Pouch (14.5 x 7.2 x 22.5 cm, authentic pet-care prop!)
    clear_scene()
    m_pouch = make_pbr_mat("TofuLitterPouch", TEX_OUT / "tofu_bag_albedo.png", TEX_OUT / "tofu_bag_rough.png",
                           base_color=(0.82, 0.78, 0.68, 1.0), roughness=0.74)
    bm = bmesh.new()
    # Lofted stand-up gusseted pouch: plump rounded oval-rect base -> tapered flat heat-sealed zip top!
    p_segs = 48
    p_rings = [
        # (hx, hy, exp_p, z, crinkle)
        (0.062, 0.028, 3.2, 0.000, 0.000),
        (0.072, 0.038, 3.0, 0.024, 0.0012),
        (0.074, 0.036, 2.8, 0.075, 0.0020),
        (0.073, 0.029, 3.2, 0.135, 0.0022),
        (0.072, 0.015, 4.2, 0.185, 0.0014),
        (0.072, 0.0038, 8.0, 0.210, 0.0004),
        (0.072, 0.0028, 8.0, 0.226, 0.0002),
    ]
    pr_verts = []
    for ri, (hx, hy, ep, z, crk) in enumerate(p_rings):
        rv = []
        for s in range(p_segs):
            ang = math.tau * s / p_segs
            ca, sa = math.cos(ang), math.sin(ang)
            den = (abs(ca) ** ep + abs(sa) ** ep) ** (1.0 / ep)
            px, py = hx * ca / den, hy * sa / den
            # Gentle realistic pouch crinkle on mid-body
            py += crk * math.sin(4.0 * ang + ri * 1.1) * (1.0 if abs(sa) > 0.3 else 0.2)
            rv.append(bm.verts.new((px, py, z)))
        pr_verts.append(rv)
    for ri in range(len(p_rings) - 1):
        for s in range(p_segs):
            sn = (s + 1) % p_segs
            bm.faces.new([pr_verts[ri][s], pr_verts[ri][sn], pr_verts[ri + 1][sn], pr_verts[ri + 1][s]])
    bm.faces.new(list(reversed(pr_verts[0])))
    bm.faces.new(pr_verts[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        f.smooth = True
        for lp in f.loops:
            # Map front (-Y) and back (+Y) cleanly onto full 0..1 label!
            u = np.clip((lp.vert.co.x / 0.148) + 0.5, 0.01, 0.99) if "np" in globals() else max(0.01, min(0.99, lp.vert.co.x / 0.148 + 0.5))
            v = max(0.01, min(0.99, lp.vert.co.z / 0.226))
            lp[uv_layer].uv = (u, v)
    mesh = bpy.data.meshes.new("TofuPouch_mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("TofuLitterPouch", mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(m_pouch)
    export_usd(OUT_ROOT / "t02_litter_refill_bag.usd")

    # F2. Spare Rolled Waste-Bag Liner Cylinder (Ø 3.6 cm x L 11.2 cm, dark matte LDPE roll + kraft paper tube)
    clear_scene()
    m_roll = make_pbr_mat("SpareLinerRoll", TEX_OUT / "trash_bag_albedo.png", TEX_OUT / "trash_bag_rough.png",
                          base_color=(0.14, 0.16, 0.18, 1.0), roughness=0.58)
    m_core_tube = make_pbr_mat("CardboardTube", TEX_OUT / "cardboard_kraft_albedo.png", TEX_OUT / "cardboard_kraft_rough.png",
                               base_color=(0.56, 0.43, 0.29, 1.0), roughness=0.88)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=28, radius1=0.018, radius2=0.018, depth=0.112,
                          matrix=Matrix.Translation((0, 0, 0.018)) @ Matrix.Rotation(math.pi / 2, 4, "X"))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    uv_l = bm.loops.layers.uv.verify()
    for f in bm.faces:
        f.smooth = True
        for lp in f.loops:
            lp[uv_l].uv = (lp.vert.co.y * 8.0 + 0.5, math.atan2(lp.vert.co.z - 0.018, lp.vert.co.x) / math.tau + 0.5)
    rmesh = bpy.data.meshes.new("LinerRoll_mesh")
    bm.to_mesh(rmesh)
    bm.free()
    robj = bpy.data.objects.new("LinerRoll", rmesh)
    bpy.context.collection.objects.link(robj)
    robj.data.materials.append(m_roll)
    # Inner kraft tube poking 1.5mm at each end
    bm2 = bmesh.new()
    bmesh.ops.create_cone(bm2, cap_ends=True, cap_tris=False, segments=20, radius1=0.0085, radius2=0.0085, depth=0.115,
                          matrix=Matrix.Translation((0, 0, 0.018)) @ Matrix.Rotation(math.pi / 2, 4, "X"))
    tmesh = bpy.data.meshes.new("Tube_mesh")
    bm2.to_mesh(tmesh)
    bm2.free()
    tobj = bpy.data.objects.new("CardboardCore", tmesh)
    bpy.context.collection.objects.link(tobj)
    tobj.data.materials.append(m_core_tube)
    export_usd(OUT_ROOT / "t02_liner_roll.usd")


# ---------------------------------------------------------------------------
# foam_parcel: Authentic Corrugated Shipping Carton + 4 Distinct Molded/Broken EPS Foam Shapes
# ---------------------------------------------------------------------------
def build_foam_parcel_assets():
    # A. Open-Flaps Corrugated Shipping Carton (visible corrugated flute cut-edges + asymmetric flaps + torn tape!)
    clear_scene()
    m_kraft = make_pbr_mat("KraftCardboard", TEX_OUT / "cardboard_kraft_albedo.png", TEX_OUT / "cardboard_kraft_rough.png",
                           base_color=(0.66, 0.50, 0.34, 1.0), roughness=0.82)
    m_flute = make_pbr_mat("CorrugatedFluteEdge", TEX_OUT / "cardboard_flute_albedo.png", None,
                           base_color=(0.54, 0.40, 0.26, 1.0), roughness=0.90)
    m_tape = make_pbr_mat("PackingTape", base_color=(0.74, 0.58, 0.36, 1.0), roughness=0.22, metallic=0.0)
    m_label = make_pbr_mat("ShippingLabel", TEX_OUT / "shipping_label_albedo.png", base_color=(0.95, 0.94, 0.92, 1.0), roughness=0.64)

    L, W, H = 0.420, 0.320, 0.196
    t = 0.0068  # Realistic double-wall corrugated cardboard thickness (6.8mm!)
    add_beveled_box("BoxBottom", (L, W, t), (0, 0, t / 2), bevel=0.0008, mat=m_kraft)
    add_beveled_box("BoxFront", (L, t, H), (0, -W / 2 + t / 2, H / 2), bevel=0.001, mat=m_kraft)
    add_beveled_box("BoxBack", (L, t, H), (0, W / 2 - t / 2, H / 2), bevel=0.001, mat=m_kraft)
    add_beveled_box("BoxLeft", (t, W - 2 * t, H), (-L / 2 + t / 2, 0, H / 2), bevel=0.001, mat=m_kraft)
    add_beveled_box("BoxRight", (t, W - 2 * t, H), (L / 2 - t / 2, 0, H / 2), bevel=0.001, mat=m_kraft)

    # 4 splayed folded-open flaps with NATURAL ASYMMETRIC angles & visible corrugated flute-core cut edges!
    flap_w_fb = 0.126
    flap_w_lr = 0.110
    for name, size, hinge, rot, off in [
        ("FlapBack",  (L - 0.008, flap_w_fb, t), (0, W / 2, H),  Euler((math.radians(129), 0, 0), "XYZ"), Vector((0, -flap_w_fb / 2, 0))),
        ("FlapFront", (L - 0.008, flap_w_fb, t), (0, -W / 2, H), Euler((math.radians(-111), 0, 0), "XYZ"), Vector((0, flap_w_fb / 2, 0))),
        ("FlapLeft",  (flap_w_lr, W - 0.014, t), (-L / 2, 0, H), Euler((0, math.radians(-120), 0), "XYZ"), Vector((flap_w_lr / 2, 0, 0))),
        ("FlapRight", (flap_w_lr, W - 0.014, t), (L / 2, 0, H),  Euler((0, math.radians(133), 0), "XYZ"), Vector((-flap_w_lr / 2, 0, 0))),
    ]:
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts[:])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        uv_layer = bm.loops.layers.uv.verify()
        for f in bm.faces:
            f.smooth = False
            n = f.normal
            if abs(n.z) > 0.8:
                f.material_index = 0
                for lp in f.loops:
                    lp[uv_layer].uv = (lp.vert.co.x / 0.42 + 0.5, lp.vert.co.y / 0.42 + 0.5)
            else:
                f.material_index = 1
                for lp in f.loops:
                    span = lp.vert.co.x if abs(n.y) > 0.5 else lp.vert.co.y
                    lp[uv_layer].uv = (span / 0.16 + 0.5, (lp.vert.co.z / t) + 0.5)
        mesh = bpy.data.meshes.new(name + "_mesh")
        bm.to_mesh(mesh)
        bm.free()
        fl = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(fl)
        fl.data.materials.append(m_kraft)
        fl.data.materials.append(m_flute)
        fl.location = Vector(hinge) + rot.to_matrix() @ off
        fl.rotation_euler = rot

    add_beveled_box("TapeLeft", (0.0014, 0.052, 0.068), (-L / 2 - 0.0006, 0, H - 0.036), bevel=0.0002, mat=m_tape)
    add_beveled_box("TapeRight", (0.0014, 0.052, 0.068), (L / 2 + 0.0006, 0, H - 0.036), bevel=0.0002, mat=m_tape)
    t_rem = add_beveled_box("TapeTear", (0.185, 0.0014, 0.024), (-0.05, -W / 2 - 0.0008, H - 0.016), bevel=0.0002, mat=m_tape)
    t_rem.rotation_euler = Euler((0, math.radians(-3), 0), "XYZ")

    bm = bmesh.new()
    lw, lh = 0.138, 0.092
    y_lbl = -W / 2 - 0.0012
    zc, xc = H * 0.54, 0.068
    v0 = bm.verts.new((xc - lw / 2, y_lbl, zc - lh / 2))
    v1 = bm.verts.new((xc + lw / 2, y_lbl, zc - lh / 2))
    v2 = bm.verts.new((xc + lw / 2, y_lbl, zc + lh / 2))
    v3 = bm.verts.new((xc - lw / 2, y_lbl, zc + lh / 2))
    f = bm.faces.new([v0, v1, v2, v3])
    uv_layer = bm.loops.layers.uv.verify()
    for lp, uv in zip(f.loops, [(0, 0), (1, 0), (1, 1), (0, 1)]):
        lp[uv_layer].uv = uv
    mesh = bpy.data.meshes.new("Label_mesh")
    bm.to_mesh(mesh)
    bm.free()
    lbl = bpy.data.objects.new("ShippingLabel", mesh)
    bpy.context.collection.objects.link(lbl)
    lbl.data.materials.append(m_label)
    export_usd(OUT_ROOT / "t03_shipping_box.usd")

    # B. FINE, FRAGMENTED MULTI-SCALE E-COMMERCE PROTECTIVE FOAM & PACKING MATERIALS!
    def _eps_mat(name, tint=(0.95, 0.95, 0.93, 1.0)):
        return make_pbr_mat(name, TEX_OUT / "eps_foam_albedo.png", TEX_OUT / "eps_foam_rough.png",
                            base_color=tint, roughness=0.78, uv_scale=(3.2, 3.2))

    # 1. Compact Molded EPS Corner Bit Protector (7.2 x 6.2 x 3.6 cm — secondary structural accent)
    clear_scene()
    m_eps = _eps_mat("EPS_MoldedCorner")
    add_beveled_box("OuterLegA", (0.072, 0.018, 0.036), (0.0, -0.022, 0.018), bevel=0.0018, segments=2, mat=m_eps, uv_scale_m=0.10)
    add_beveled_box("OuterLegB", (0.018, 0.062, 0.036), (-0.027, 0.0, 0.018), bevel=0.0018, segments=2, mat=m_eps, uv_scale_m=0.10)
    add_beveled_box("CradleFloor", (0.058, 0.046, 0.012), (-0.003, -0.005, 0.006), bevel=0.0014, segments=2, mat=m_eps, uv_scale_m=0.10)
    add_beveled_box("SideRib", (0.014, 0.020, 0.024), (0.024, -0.003, 0.012), bevel=0.0014, segments=2, mat=m_eps, uv_scale_m=0.10)
    export_usd(OUT_ROOT / "t03_eps_corner.usd")

    # 2. Compact Ribbed U-Channel EPS End-Cap Bit (8.2 x 4.2 x 3.2 cm)
    clear_scene()
    m_eps = _eps_mat("EPS_UCradle")
    add_beveled_box("UBase", (0.082, 0.042, 0.012), (0, 0, 0.006), bevel=0.0016, segments=2, mat=m_eps, uv_scale_m=0.09)
    add_beveled_box("UWallL", (0.018, 0.042, 0.024), (-0.032, 0, 0.020), bevel=0.0016, segments=2, mat=m_eps, uv_scale_m=0.09)
    add_beveled_box("UWallR", (0.018, 0.042, 0.024), (0.032, 0, 0.020), bevel=0.0016, segments=2, mat=m_eps, uv_scale_m=0.09)
    add_beveled_box("UMidRidge", (0.012, 0.032, 0.009), (0, 0, 0.014), bevel=0.0012, segments=2, mat=m_eps, uv_scale_m=0.09)
    export_usd(OUT_ROOT / "t03_eps_u_cradle.usd")

    # 3A. 2 Medium-Small Jagged Snapped/Fractured Irregular EPS Foam Chunks (~5.2 x 3.8 x 2.2 cm)
    for ci, (poly, h_c) in enumerate([
        ([(-0.026, -0.017), (0.022, -0.020), (0.029, -0.003), (0.016, 0.019), (-0.006, 0.015), (-0.025, 0.019), (-0.027, 0.002)], 0.022),
        ([(-0.023, -0.013), (0.014, -0.019), (0.026, 0.004), (0.006, 0.020), (-0.020, 0.014)], 0.020),
    ]):
        clear_scene()
        m_eps = _eps_mat(f"EPS_Chunk_{ci}")
        bm = bmesh.new()
        bot = [bm.verts.new((x, y, 0.0)) for x, y in poly]
        top = [bm.verts.new((x * 0.90 + (0.004 if i == 2 else 0.0), y * 0.90, h_c + (0.0035 if i % 2 else -0.0025))) for i, (x, y) in enumerate(poly)]
        bm.faces.new(list(reversed(bot)))
        bm.faces.new(top)
        for i in range(len(poly)):
            j = (i + 1) % len(poly)
            bm.faces.new([bot[i], bot[j], top[j], top[i]])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        uv_layer = bm.loops.layers.uv.verify()
        for f in bm.faces:
            f.smooth = False
            for lp in f.loops:
                lp[uv_layer].uv = (lp.vert.co.x / 0.065 + 0.5, lp.vert.co.y / 0.065 + lp.vert.co.z / 0.065 + 0.5)
        mesh = bpy.data.meshes.new(f"EpsChunk_{ci}_mesh")
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(f"EpsChunk_{ci}", mesh)
        bpy.context.collection.objects.link(obj)
        obj.data.materials.append(m_eps)
        export_usd(OUT_ROOT / f"t03_eps_chunk_{ci}.usd")

    # 3B. 4 FINE FRAGMENTED EPS FOAM SHARDS / FLAKES / CRUMBS (1.8-3.8 cm fine crumbled styrofoam bits!)
    fine_shards = [
        # (filename, poly_xy, height, tint)
        ("t03_eps_shard_0.usd", [(-0.017, -0.010), (0.015, -0.012), (0.019, 0.004), (0.005, 0.012), (-0.014, 0.009)], 0.014, (0.96, 0.96, 0.94, 1.0)),
        ("t03_eps_shard_1.usd", [(-0.014, -0.010), (0.011, -0.013), (0.015, 0.005), (-0.003, 0.013), (-0.014, 0.003)], 0.016, (0.94, 0.95, 0.93, 1.0)),
        ("t03_eps_shard_2.usd", [(-0.019, -0.011), (0.018, -0.009), (0.020, 0.008), (0.002, 0.013), (-0.018, 0.010)], 0.0095, (0.97, 0.97, 0.95, 1.0)),
        ("t03_eps_crumb.usd",   [(-0.010, -0.008), (0.009, -0.009), (0.011, 0.003), (0.003, 0.009), (-0.009, 0.007)], 0.012, (0.95, 0.96, 0.94, 1.0)),
    ]
    for si, (fname, poly, h_s, tint) in enumerate(fine_shards):
        clear_scene()
        rng_s = random.Random(310 + si)
        m_eps = _eps_mat(f"EPS_Shard_{si}", tint=tint)
        bm = bmesh.new()
        bot = [bm.verts.new((x, y, 0.0)) for x, y in poly]
        top = [bm.verts.new((x * rng_s.uniform(0.76, 0.96), y * rng_s.uniform(0.76, 0.96), h_s * rng_s.uniform(0.78, 1.18))) for x, y in poly]
        bm.faces.new(list(reversed(bot)))
        bm.faces.new(top)
        for i in range(len(poly)):
            j = (i + 1) % len(poly)
            bm.faces.new([bot[i], bot[j], top[j], top[i]])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        uv_layer = bm.loops.layers.uv.verify()
        for f in bm.faces:
            f.smooth = False
            for lp in f.loops:
                lp[uv_layer].uv = (lp.vert.co.x / 0.05 + 0.5, lp.vert.co.y / 0.05 + lp.vert.co.z / 0.05 + 0.5)
        mesh = bpy.data.meshes.new(f"EpsShard_{si}_mesh")
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(f"EpsShard_{si}", mesh)
        bpy.context.collection.objects.link(obj)
        obj.data.materials.append(m_eps)
        export_usd(OUT_ROOT / fname)

    # 4A. Small Torn/Cut Arched White EPE Pearl-Cotton Scrap (细碎珍珠棉薄片 4.8 x 3.2 x 0.7 cm)
    clear_scene()
    m_epe_w = make_pbr_mat("EPE_PearlWhite", TEX_OUT / "epe_pearl_albedo.png", TEX_OUT / "epe_pearl_rough.png",
                           base_color=(0.97, 0.97, 0.99, 1.0), roughness=0.46, uv_scale=(2.4, 2.4))
    bm = bmesh.new()
    nx_s, ny_s = 10, 6
    sl_x, sl_y, sth = 0.048, 0.032, 0.0070
    top_g, bot_g = [], []
    for ix in range(nx_s + 1):
        u = ix / nx_s
        x = (u - 0.5) * sl_x
        arch_z = 0.011 * math.sin(u * math.pi)
        tr, br = [], []
        for iy in range(ny_s + 1):
            v = iy / ny_s
            y = (v - 0.5) * sl_y
            wave = 0.0022 * math.sin(v * math.pi * 2.0 + u * 2.0)
            br.append(bm.verts.new((x, y, arch_z + wave)))
            tr.append(bm.verts.new((x, y, arch_z + wave + sth)))
        bot_g.append(br)
        top_g.append(tr)
    for ix in range(nx_s):
        for iy in range(ny_s):
            bm.faces.new([top_g[ix][iy], top_g[ix + 1][iy], top_g[ix + 1][iy + 1], top_g[ix][iy + 1]])
            bm.faces.new([bot_g[ix][iy + 1], bot_g[ix + 1][iy + 1], bot_g[ix + 1][iy], bot_g[ix][iy]])
    for ix in range(nx_s):
        bm.faces.new([bot_g[ix][0], bot_g[ix + 1][0], top_g[ix + 1][0], top_g[ix][0]])
        bm.faces.new([bot_g[ix + 1][-1], bot_g[ix][-1], top_g[ix][-1], top_g[ix + 1][-1]])
    for iy in range(ny_s):
        bm.faces.new([bot_g[0][iy + 1], bot_g[0][iy], top_g[0][iy], top_g[0][iy + 1]])
        bm.faces.new([bot_g[-1][iy], bot_g[-1][iy + 1], top_g[-1][iy + 1], top_g[-1][iy]])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    uv_l = bm.loops.layers.uv.verify()
    for f in bm.faces:
        f.smooth = True
        for lp in f.loops:
            lp[uv_l].uv = (lp.vert.co.x / sl_x + 0.5, lp.vert.co.y / sl_y + 0.5)
    me = bpy.data.meshes.new("EPESheet_mesh")
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("EPESheet", me)
    bpy.context.collection.objects.link(ob)
    ob.data.materials.append(m_epe_w)
    export_usd(OUT_ROOT / "t03_epe_sheet.usd")

    # 4B. Compact Charcoal-Gray Slotted EPE Foam Guard Scrap (细碎深灰珍珠棉小条 4.6 x 2.0 x 1.5 cm!)
    clear_scene()
    m_epe_g = make_pbr_mat("EPE_CharcoalGray", TEX_OUT / "epe_pearl_albedo.png", TEX_OUT / "epe_pearl_rough.png",
                           base_color=(0.30, 0.32, 0.35, 1.0), roughness=0.58, uv_scale=(2.6, 2.6))
    add_beveled_box("EpeRailBase", (0.046, 0.020, 0.008), (0, 0, 0.004), bevel=0.0012, segments=2, mat=m_epe_g)
    add_beveled_box("EpeRailLipF", (0.046, 0.006, 0.009), (0, -0.007, 0.010), bevel=0.0012, segments=2, mat=m_epe_g)
    add_beveled_box("EpeRailLipB", (0.046, 0.006, 0.009), (0, 0.007, 0.010), bevel=0.0012, segments=2, mat=m_epe_g)
    export_usd(OUT_ROOT / "t03_epe_strip.usd")

    # 5. Compact Mini Inflated Frosted LDPE Air-Pillow Cushion (小气袋 7.8 x 5.2 x 2.4 cm w/ heat-sealed seams!)
    clear_scene()
    m_air = make_pbr_mat("AirPillowFilm", TEX_OUT / "air_pillow_albedo.png", TEX_OUT / "air_pillow_rough.png",
                         base_color=(0.88, 0.92, 0.96, 1.0), roughness=0.22, uv_scale=(1.6, 1.6))
    bm = bmesh.new()
    nx_a, ny_a = 16, 10
    al_x, al_y, a_h = 0.078, 0.052, 0.024
    top_a, bot_a = [], []
    for ix in range(nx_a + 1):
        u = ix / nx_a  # 0..1
        x = (u - 0.5) * al_x
        ux = max(0.0, min(1.0, (u - 0.07) / 0.86))
        puff_x = math.sin(ux * math.pi) ** 0.72
        tr, br = [], []
        for iy in range(ny_a + 1):
            v = iy / ny_a
            y = (v - 0.5) * al_y
            puff_y = math.sin(v * math.pi) ** 0.65
            hz = 0.0010 + (a_h * 0.5 - 0.0010) * puff_x * puff_y
            crk = 0.0010 * puff_x * math.sin(u * 19.0 + v * 11.0)
            br.append(bm.verts.new((x, y, a_h * 0.5 - hz + crk)))
            tr.append(bm.verts.new((x, y, a_h * 0.5 + hz + crk)))
        bot_a.append(br)
        top_a.append(tr)
    for ix in range(nx_a):
        for iy in range(ny_a):
            bm.faces.new([top_a[ix][iy], top_a[ix + 1][iy], top_a[ix + 1][iy + 1], top_a[ix][iy + 1]])
            bm.faces.new([bot_a[ix][iy + 1], bot_a[ix + 1][iy + 1], bot_a[ix + 1][iy], bot_a[ix][iy]])
    for ix in range(nx_a):
        bm.faces.new([bot_a[ix][0], bot_a[ix + 1][0], top_a[ix + 1][0], top_a[ix][0]])
        bm.faces.new([bot_a[ix + 1][-1], bot_a[ix][-1], top_a[ix][-1], top_a[ix + 1][-1]])
    for iy in range(ny_a):
        bm.faces.new([bot_a[0][iy + 1], bot_a[0][iy], top_a[0][iy], top_a[0][iy + 1]])
        bm.faces.new([bot_a[-1][iy], bot_a[-1][iy + 1], top_a[-1][iy + 1], top_a[-1][iy]])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    uv_l = bm.loops.layers.uv.verify()
    for f in bm.faces:
        f.smooth = True
        for lp in f.loops:
            lp[uv_l].uv = (lp.vert.co.x / al_x + 0.5, lp.vert.co.y / al_y + 0.5)
    me = bpy.data.meshes.new("AirPillow_mesh")
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("AirPillow", me)
    bpy.context.collection.objects.link(ob)
    ob.data.materials.append(m_air)
    export_usd(OUT_ROOT / "t03_air_pillow.usd")

    # 6. Small Crumpled Brown Kraft Void-Fill Paper Twists (小揉皱牛皮纸团 ~5.6 x 4.2 x 3.0 cm!)
    for wi, wseed in enumerate([801, 809]):
        clear_scene()
        rng = random.Random(wseed)
        m_kp = make_pbr_mat(f"KraftPaperWad_{wi}", TEX_OUT / "kraft_paper_albedo.png", TEX_OUT / "kraft_paper_rough.png",
                            base_color=(0.68, 0.54, 0.38, 1.0), roughness=0.86, uv_scale=(2.2, 2.2))
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.025)
        modes = [(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(3.5, 7.5), rng.uniform(0.14, 0.28)) for _ in range(7)]
        for v in bm.verts:
            p = v.co.copy()
            d = 1.0 + rng.uniform(-0.14, 0.14)
            for ax, ay, az, fr, am in modes:
                d += am * (abs(math.sin((p.x * ax + p.y * ay + p.z * az) * fr * 26.0)) - 0.5)
            v.co = Vector((p.x * 1.25 * d, p.y * 0.96 * d, p.z * 0.72 * d))
        zmin = min(v.co.z for v in bm.verts)
        for v in bm.verts:
            v.co.z -= zmin
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        uv_l = bm.loops.layers.uv.verify()
        for f in bm.faces:
            f.smooth = False
            for lp in f.loops:
                lp[uv_l].uv = (lp.vert.co.x * 16 + 0.5, lp.vert.co.y * 16 + lp.vert.co.z * 10 + 0.5)
        me = bpy.data.meshes.new(f"KraftWad_{wi}_mesh")
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new(f"KraftWad_{wi}", me)
        bpy.context.collection.objects.link(ob)
        ob.data.materials.append(m_kp)
        export_usd(OUT_ROOT / f"t03_kraft_wad_{wi}.usd")

    # 7. Fine Compact Swept Curved S-Shaped Packing Peanuts (~2.7 x 1.2 x 1.1 cm, 2 tints: white EPS + pale mint bio-starch!)
    for idx, tint in enumerate([(0.96, 0.96, 0.94, 1.0), (0.90, 0.96, 0.90, 1.0)]):
        clear_scene()
        m_p = _eps_mat(f"EPS_Peanut_{idx}", tint=tint)
        bm = bmesh.new()
        n_spine, n_ring = 11, 10
        rings_p = []
        for si in range(n_spine):
            t = si / (n_spine - 1)  # 0..1
            x = (t - 0.5) * 0.027
            y = 0.0054 * math.sin((t - 0.5) * math.pi * 1.7)
            dx_t = 0.027
            dy_t = 0.0054 * math.pi * 1.7 * math.cos((t - 0.5) * math.pi * 1.7)
            tlen = math.hypot(dx_t, dy_t)
            nx, ny = -dy_t / tlen, dx_t / tlen
            cap_s = math.sin(max(0.08, min(0.92, t)) * math.pi) ** 0.35
            rv = []
            for k in range(n_ring):
                ang = math.tau * k / n_ring
                pinch = 1.0 - 0.24 * (math.sin(ang) ** 2)
                ry_l = 0.0055 * cap_s * pinch * math.cos(ang)
                rz_l = 0.0050 * cap_s * math.sin(ang)
                rv.append(bm.verts.new((x + nx * ry_l, y + ny * ry_l, 0.0054 + rz_l)))
            rings_p.append(rv)
        for si in range(n_spine - 1):
            for k in range(n_ring):
                kn = (k + 1) % n_ring
                bm.faces.new([rings_p[si][k], rings_p[si][kn], rings_p[si + 1][kn], rings_p[si + 1][k]])
        bm.faces.new(list(reversed(rings_p[0])))
        bm.faces.new(rings_p[-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        uv_layer = bm.loops.layers.uv.verify()
        for f in bm.faces:
            f.smooth = True
            for lp in f.loops:
                lp[uv_layer].uv = (lp.vert.co.x * 34 + 0.5, lp.vert.co.y * 34 + 0.5)
        mesh = bpy.data.meshes.new(f"Peanut_{idx}")
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(f"Peanut_{idx}", mesh)
        bpy.context.collection.objects.link(obj)
        obj.data.materials.append(m_p)
        export_usd(OUT_ROOT / f"t03_eps_peanut_{idx}.usd")


# ---------------------------------------------------------------------------
# valet_tokens: Walnut Valet Tray + 3D-Stepped Brass Tokens + Warm Domestic Reading Lamp
# ---------------------------------------------------------------------------
def build_valet_tokens_assets():
    walnut = copy_ph_tex("wood_table_001")

    # A. Spacious Mitered Walnut & Short-Nap Forest-Green Felt Valet Tray (44 x 32 x 6.2 cm!)
    clear_scene()
    m_walnut = make_pbr_mat("WalnutTray", walnut.get("albedo"), walnut.get("rough"),
                            base_color=(0.30, 0.19, 0.11, 1.0), roughness=0.38, uv_scale=(1.4, 1.4))
    m_felt = make_pbr_mat("FeltLiner", TEX_OUT / "felt_green_albedo.png", TEX_OUT / "felt_green_rough.png",
                          base_color=(0.12, 0.25, 0.18, 1.0), roughness=0.94, uv_scale=(3.2, 2.4))
    m_bronze = make_pbr_mat("CornerSpline", TEX_OUT / "aged_brass_albedo.png", TEX_OUT / "aged_brass_rough.png",
                            base_color=(0.50, 0.39, 0.22, 1.0), roughness=0.40, metallic=0.86)
    L, W, H, wt = 0.440, 0.320, 0.062, 0.015
    add_beveled_box("TrayBase", (L, W, 0.010), (0, 0, 0.005), bevel=0.0025, mat=m_walnut)
    add_beveled_box("TrayFelt", (L - 2 * wt - 0.002, W - 2 * wt - 0.002, 0.003), (0, 0, 0.0115), bevel=0.0005, mat=m_felt)
    add_beveled_box("WallFront", (L, wt, H), (0, -W / 2 + wt / 2, H / 2), bevel=0.0035, segments=4, mat=m_walnut, uv_offset=(0.1, 0.2))
    add_beveled_box("WallBack", (L, wt, H), (0, W / 2 - wt / 2, H / 2), bevel=0.0035, segments=4, mat=m_walnut, uv_offset=(0.4, 0.5))
    add_beveled_box("WallLeft", (wt, W - 2 * wt + 0.004, H), (-L / 2 + wt / 2, 0, H / 2), bevel=0.0035, segments=4, mat=m_walnut, uv_offset=(0.7, 0.1))
    add_beveled_box("WallRight", (wt, W - 2 * wt + 0.004, H), (L / 2 - wt / 2, 0, H / 2), bevel=0.0035, segments=4, mat=m_walnut, uv_offset=(0.2, 0.8))
    for sx in (-1, 1):
        for sy in (-1, 1):
            add_beveled_box(f"Pin_{sx}_{sy}", (0.010, 0.010, 0.003),
                            (sx * (L / 2 - wt / 2), sy * (W / 2 - wt / 2), H - 0.0005), bevel=0.001, mat=m_bronze)
    export_usd(OUT_ROOT / "t04_valet_tray.usd")

    # B. Thick 3D-Stepped Embossed Antique Brass Collector Token (Ø 4.4 cm x 9.5 mm)
    clear_scene()
    m_tok = make_pbr_mat("AntiqueBrassToken", TEX_OUT / "brass_token_albedo.png", TEX_OUT / "brass_token_rough.png",
                         base_color=(0.90, 0.66, 0.24, 1.0), roughness=0.24, metallic=0.95)
    bm = bmesh.new()
    rad, thk = 0.022, 0.0095
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=40, radius1=rad, radius2=rad, depth=thk * 0.84,
                          matrix=Matrix.Translation((0, 0, thk * 0.42)))
    segs = 40
    r_in, r_out, z0, z1 = rad * 0.80, rad * 0.99, thk * 0.80, thk
    v_in0 = [bm.verts.new((r_in * math.cos(2 * math.pi * i / segs), r_in * math.sin(2 * math.pi * i / segs), z0)) for i in range(segs)]
    v_in1 = [bm.verts.new((r_in * math.cos(2 * math.pi * i / segs), r_in * math.sin(2 * math.pi * i / segs), z1)) for i in range(segs)]
    v_out0 = [bm.verts.new((r_out * math.cos(2 * math.pi * i / segs), r_out * math.sin(2 * math.pi * i / segs), z0)) for i in range(segs)]
    v_out1 = [bm.verts.new((r_out * math.cos(2 * math.pi * i / segs), r_out * math.sin(2 * math.pi * i / segs), z1)) for i in range(segs)]
    for i in range(segs):
        j = (i + 1) % segs
        bm.faces.new([v_in1[i], v_out1[i], v_out1[j], v_in1[j]])
        bm.faces.new([v_out0[i], v_out0[j], v_out1[j], v_out1[i]])
        bm.faces.new([v_in0[j], v_in0[i], v_in1[i], v_in1[j]])
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=16, radius1=rad * 0.46, radius2=rad * 0.42, depth=0.0016,
                          matrix=Matrix.Translation((0, 0, z0 + 0.0008)))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        f.smooth = False
        for lp in f.loops:
            lp[uv_layer].uv = (lp.vert.co.x / (2.06 * rad) + 0.5, lp.vert.co.y / (2.06 * rad) + 0.5)
    mesh = bpy.data.meshes.new("BrassToken_mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("BrassToken", mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(m_tok)
    export_usd(OUT_ROOT / "t04_brass_token.usd")

    # C. Warm Domestic Ceramic & Linen-Shade Console Table Lamp (with fabric power cord! Height ~0.44 m)
    clear_scene()
    m_ceramic = make_pbr_mat("LampCeramicBase", TEX_OUT / "plastic_sage_albedo.png", TEX_OUT / "plastic_sage_rough.png",
                             base_color=(0.38, 0.43, 0.40, 1.0), roughness=0.22)
    m_brass = make_pbr_mat("LampBrassNeck", TEX_OUT / "aged_brass_albedo.png", TEX_OUT / "aged_brass_rough.png",
                           base_color=(0.56, 0.45, 0.26, 1.0), roughness=0.35, metallic=0.88)
    m_shade = make_pbr_mat("LampLinenShade", TEX_OUT / "linen_shade_albedo.png", TEX_OUT / "linen_shade_rough.png",
                           base_color=(0.94, 0.90, 0.82, 1.0), roughness=0.88, uv_scale=(3.0, 2.0))
    m_cord = make_pbr_mat("LampCord", base_color=(0.14, 0.14, 0.15, 1.0), roughness=0.65)

    # Lathe turned ceramic bottle body
    def _lathe(name, prof, mat, segs=36, cap_top=True, cap_bot=True):
        bm = bmesh.new()
        rv = []
        for rad, z in prof:
            rv.append([bm.verts.new((rad * math.cos(2 * math.pi * i / segs), rad * math.sin(2 * math.pi * i / segs), z)) for i in range(segs)])
        for ri in range(len(rv) - 1):
            for i in range(segs):
                j = (i + 1) % segs
                bm.faces.new([rv[ri][i], rv[ri][j], rv[ri + 1][j], rv[ri + 1][i]])
        if cap_bot:
            bm.faces.new(list(reversed(rv[0])))
        if cap_top:
            bm.faces.new(rv[-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        uv_l = bm.loops.layers.uv.verify()
        for f in bm.faces:
            f.smooth = True
            for lp in f.loops:
                lp[uv_l].uv = (math.atan2(lp.vert.co.y, lp.vert.co.x) / (2 * math.pi) + 0.5, lp.vert.co.z * 3.0)
        me = bpy.data.meshes.new(name + "_mesh")
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new(name, me)
        bpy.context.collection.objects.link(ob)
        ob.data.materials.append(mat)
        return ob

    _lathe("LampBase", [(0.058, 0.0), (0.068, 0.015), (0.076, 0.085), (0.066, 0.165), (0.036, 0.215), (0.026, 0.232)], m_ceramic)
    _lathe("LampNeck", [(0.022, 0.232), (0.014, 0.242), (0.012, 0.290)], m_brass)
    # Tapered open-ended woven linen drum shade (thick-walled so visible from inside & outside!)
    _lathe("LampShade", [(0.125, 0.255), (0.108, 0.435), (0.104, 0.435), (0.121, 0.255), (0.125, 0.255)], m_shade, cap_top=False, cap_bot=False)
    # Subtle black fabric power cord trailing backward toward wall outlet
    add_beveled_box("PowerCord", (0.006, 0.16, 0.005), (0.01, 0.12, 0.003), bevel=0.0018, mat=m_cord)
    export_usd(OUT_ROOT / "t04_table_lamp.usd")


# ---------------------------------------------------------------------------
# fruit_basket: Open Slatted Oak Orchard Transfer Crate + Open Matte Kitchen Waste Fruit Bin
# ---------------------------------------------------------------------------
def build_fruit_basket_assets():
    oak = copy_ph_tex("oak_wood_planks")

    # A. Open-Top Slatted Natural Oak Orchard Transfer Crate (24.4 x 20.4 x 11.4 cm)
    clear_scene()
    m_oak = make_pbr_mat("OrchardOakCrate", oak.get("albedo"), oak.get("rough"),
                         base_color=(0.70, 0.56, 0.39, 1.0), roughness=0.52, uv_scale=(1.2, 1.2))
    L, W, H, st, post = 0.244, 0.204, 0.114, 0.009, 0.018
    for sx in (-1, 1):
        for sy in (-1, 1):
            add_beveled_box(
                f"Post_{sx}_{sy}", (post, post, H - 0.004),
                (sx * (L / 2 - st - post / 2 + 0.002), sy * (W / 2 - st - post / 2 + 0.002), H / 2),
                bevel=0.0015, mat=m_oak,
            )
    for i in range(4):
        by = -W / 2 + 0.028 + i * ((W - 0.056) / 3.0)
        add_beveled_box(f"FloorBoard_{i}", (L - 0.008, 0.042, 0.009), (0, by, 0.005), bevel=0.0015, mat=m_oak, uv_offset=(i * 0.2, 0.1))
    slat_h = 0.028
    for si, sz in enumerate([0.022, 0.058, 0.095]):
        add_beveled_box(f"SlatFront_{si}", (L, st, slat_h), (0, -W / 2 + st / 2, sz), bevel=0.0015, mat=m_oak, uv_offset=(si * 0.27, 0.1))
        add_beveled_box(f"SlatBack_{si}", (L, st, slat_h), (0, W / 2 - st / 2, sz), bevel=0.0015, mat=m_oak, uv_offset=(si * 0.31, 0.4))
        add_beveled_box(f"SlatLeft_{si}", (st, W - 2 * st + 0.004, slat_h), (-L / 2 + st / 2, 0, sz), bevel=0.0015, mat=m_oak, uv_offset=(si * 0.19, 0.7))
        add_beveled_box(f"SlatRight_{si}", (st, W - 2 * st + 0.004, slat_h), (L / 2 - st / 2, 0, sz), bevel=0.0015, mat=m_oak, uv_offset=(si * 0.23, 0.5))
    export_usd(OUT_ROOT / "t05_wood_transfer_crate.usd")

    # B. Open-Top Matte Slate Kitchen Waste Fruit Bin with Oak Trim Rim (19.6 x 19.6 x 11.4 cm)
    clear_scene()
    m_slate = make_pbr_mat("CompostSlateBin", TEX_OUT / "plastic_slate_albedo.png", TEX_OUT / "plastic_slate_rough.png",
                           base_color=(0.24, 0.28, 0.31, 1.0), roughness=0.40)
    m_rim = make_pbr_mat("CompostOakRim", oak.get("albedo"), oak.get("rough"),
                         base_color=(0.66, 0.52, 0.36, 1.0), roughness=0.44)
    L, W, H, wt = 0.196, 0.196, 0.114, 0.011
    add_beveled_box("BinFloor", (L, W, 0.011), (0, 0, 0.0055), bevel=0.003, mat=m_slate)
    add_beveled_box("BinFront", (L, wt, H), (0, -W / 2 + wt / 2, H / 2), bevel=0.004, segments=4, mat=m_slate)
    add_beveled_box("BinBack", (L, wt, H), (0, W / 2 - wt / 2, H / 2), bevel=0.004, segments=4, mat=m_slate)
    add_beveled_box("BinLeft", (wt, W, H), (-L / 2 + wt / 2, 0, H / 2), bevel=0.004, segments=4, mat=m_slate)
    add_beveled_box("BinRight", (wt, W, H), (L / 2 - wt / 2, 0, H / 2), bevel=0.004, segments=4, mat=m_slate)
    add_beveled_box("RimF", (L + 0.010, 0.016, 0.012), (0, -W / 2 + wt / 2, H + 0.003), bevel=0.003, mat=m_rim)
    add_beveled_box("RimB", (L + 0.010, 0.016, 0.012), (0, W / 2 - wt / 2, H + 0.003), bevel=0.003, mat=m_rim)
    add_beveled_box("RimL", (0.016, W + 0.010, 0.012), (-L / 2 + wt / 2, 0, H + 0.003), bevel=0.003, mat=m_rim)
    add_beveled_box("RimR", (0.016, W + 0.010, 0.012), (L / 2 - wt / 2, 0, H + 0.003), bevel=0.003, mat=m_rim)
    export_usd(OUT_ROOT / "t05_waste_fruit_bin.usd")


def main():
    print("=== Building cabinet_gold walnut cabinet + 3 UV-unique drawers + stamped 24K gold bar ===", flush=True)
    build_cabinet_gold_assets()
    print("=== Building cat_litter seamless molded litter box + mat + 5 broken pellets + agglomerated clumps + thin-cuff bin ===", flush=True)
    build_cat_litter_assets()
    print("=== Building foam_parcel corrugated-edge shipping box + 4 distinct EPS foam shapes ===", flush=True)
    build_foam_parcel_assets()
    print("=== Building valet_tokens valet tray + 3D-stepped brass token + warm residential table lamp ===", flush=True)
    build_valet_tokens_assets()
    print("=== Building fruit_basket open slatted oak transfer crate + open matte waste fruit bin ===", flush=True)
    build_fruit_basket_assets()
    print("=== ALL ROUND-6 CUSTOM BLENDER PBR ASSETS BUILT ===", flush=True)


if __name__ == "__main__":
    main()
