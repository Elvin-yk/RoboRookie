#!/usr/bin/env python3
"""Developer diagnostics harness (in-process, no HTTP) for RoboRookie physics debugging.

Modes:
  idle   : build scene, run N seconds idle, log per-window jitter stats of loose bodies, optional closeup video.
  oracle : run the task's oracle demo in-process, record high-rate closeup/hero/wrist video + per-step stats.
  robot  : dump X5 collider / camera prims and wrist-camera eye placement.

Overrides (experiments) via env MB_DEV_OVERRIDES='{"/World/Task/Eps": {"contact_offset": 0.006}, ...}'
are applied by prim-path prefix to spawn_normalized_usd kwargs before the scene modules are imported.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["idle", "oracle", "robot", "probe", "probe2", "xformtest"], default="idle")
ap.add_argument("--task", default="foam_parcel")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--seconds", type=float, default=12.0)
ap.add_argument("--out", type=str, default="dev_out")
ap.add_argument("--video", action="store_true")
ap.add_argument("--video_every", type=int, default=4, help="physics steps per recorded frame")
ap.add_argument("--cams", type=str, default="closeup", help="comma list from closeup,hero,head,left_wrist,right_wrist")
ap.add_argument("--tag", type=str, default="base")
ap.add_argument("--piggyback", action="store_true", help="reuse the env's own render every 8 steps (no extra render)")
ap.add_argument("--max_sim", type=float, default=0.0, help="oracle mode: stop after this much sim time (0 = full run)")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np
import torch
import imageio.v2 as imageio

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import roborookie.domestic_env as denv

_OVR = json.loads(os.environ.get("MB_DEV_OVERRIDES", "{}") or "{}")
import isaaclab.sim as _su
print("[DEV] PhysxCfg fields:", sorted(getattr(_su.PhysxCfg, "__dataclass_fields__", {}).keys()), flush=True)
if _OVR.get("spawn"):
    _orig_spawn = denv.spawn_normalized_usd

    def _spawn(stage, prim_path, usd_path, *a, **kw):
        for pref, o in _OVR["spawn"].items():
            if prim_path.startswith(pref):
                kw.update(o)
        return _orig_spawn(stage, prim_path, usd_path, *a, **kw)

    denv.spawn_normalized_usd = _spawn
if _OVR.get("physx"):
    _OrigPhysxCfg = _su.PhysxCfg

    def _physx_cfg(**kw):
        kw.update(_OVR["physx"])
        return _OrigPhysxCfg(**kw)

    denv.sim_utils = type("SU", (), {k: getattr(_su, k) for k in dir(_su) if not k.startswith("__")})
    denv.sim_utils.PhysxCfg = staticmethod(_physx_cfg)
if _OVR.get("simcfg") or args.mode in ("probe", "probe2"):
    _OrigSimCfg = _su.SimulationCfg
    _sim_ovr = dict(_OVR.get("simcfg") or {})
    if args.mode in ("probe", "probe2"):
        _sim_ovr["enable_scene_query_support"] = True

    def _sim_cfg(**kw):
        kw.update(_sim_ovr)
        return _OrigSimCfg(**kw)

    if not isinstance(denv.sim_utils, type):
        denv.sim_utils = type("SU", (), {k: getattr(_su, k) for k in dir(_su) if not k.startswith("__")})
    denv.sim_utils.SimulationCfg = staticmethod(_sim_cfg)
if _OVR.get("robot_co") is not None:
    denv.ROBOT_CONTACT_OFFSET = float(_OVR["robot_co"])
if _OVR.get("settle_steps"):
    _orig_settle0 = denv.DomesticSceneBuilder.start_and_settle

    def _settle0(self, *a, **kw):
        kw["settle_steps"] = int(_OVR["settle_steps"])
        return _orig_settle0(self, *a, **kw)

    denv.DomesticSceneBuilder.start_and_settle = _settle0
if _OVR.get("rb") or _OVR.get("col"):
    from pxr import PhysxSchema as _PS, UsdPhysics as _UP, Usd as _Usd
    _orig_settle = denv.DomesticSceneBuilder.start_and_settle

    def _settle(self, *a, **kw):
        n_rb = n_col = 0
        for p in _Usd.PrimRange(self.stage.GetPrimAtPath("/World")):
            path = str(p.GetPath())
            for pref, o in (_OVR.get("rb") or {}).items():
                if path.startswith(pref) and p.HasAPI(_UP.RigidBodyAPI):
                    api = _PS.PhysxRigidBodyAPI.Apply(p)
                    for k, v in o.items():
                        getattr(api, f"Create{k}Attr")(v)
                    n_rb += 1
            for pref, o in (_OVR.get("col") or {}).items():
                if path.startswith(pref) and p.HasAPI(_UP.CollisionAPI):
                    api = _PS.PhysxCollisionAPI.Apply(p)
                    for k, v in o.items():
                        getattr(api, f"Create{k}Attr")(v)
                    n_col += 1
        print(f"[DEV] pre-settle overrides applied: rb={n_rb} col={n_col}", flush=True)
        return _orig_settle(self, *a, **kw)

    denv.DomesticSceneBuilder.start_and_settle = _settle
print(f"[DEV] overrides: {_OVR}", flush=True)

from roborookie.core import PHYSICS_DT, TABLE_Z  # noqa: E402
from roborookie.agent_env import RoboRookieAgentEnv  # noqa: E402

OUT = Path(args.out) / f"{args.task}_{args.mode}_{args.tag}"
OUT.mkdir(parents=True, exist_ok=True)

LOOSE_GROUPS = {
    "cabinet_gold": ["gold"],
    "cat_litter": ["pellets", "clumps"],
    "foam_parcel": ["foam_eps", "foam_epe", "cans"],
    "valet_tokens": ["clutter", "tokens"],
    "fruit_basket": ["good", "rotten"],
}


def _quat_angle_deg(q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    d = np.abs(np.sum(q0 * q1, axis=1)).clip(0.0, 1.0)
    return np.degrees(2.0 * np.arccos(d))


class Stats:
    def __init__(self, env: RoboRookieAgentEnv):
        self.env = env
        self.groups = [g for g in LOOSE_GROUPS[env.task_id] if env.verifier._groups.get(g) is not None and env.verifier._groups[g].rp is not None]
        self.prev = None
        self.rows = []

    def read(self):
        out = {}
        for g in self.groups:
            rp = self.env.verifier._groups[g].rp
            p, q = rp.get_world_poses()
            v = rp.get_velocities()
            out[g] = (p.cpu().numpy().astype(np.float64), q.cpu().numpy().astype(np.float64), v.cpu().numpy().astype(np.float64))
        return out

    def window(self, label: str):
        cur = self.read()
        row = {"t": round(self.env.sim_time_s, 2), "label": label}
        for g, (p, q, v) in cur.items():
            lin = np.linalg.norm(v[:, :3], axis=1) * 1000.0
            ang = np.degrees(np.linalg.norm(v[:, 3:], axis=1))
            r = {
                "n": int(len(p)),
                "lin_p50": round(float(np.percentile(lin, 50)), 2),
                "lin_p95": round(float(np.percentile(lin, 95)), 2),
                "lin_max": round(float(lin.max()), 2),
                "ang_p95": round(float(np.percentile(ang, 95)), 2),
                "zero_vel_frac": round(float(np.mean(lin < 1e-6)), 3),
            }
            if self.prev is not None and g in self.prev:
                p0, q0, _ = self.prev[g]
                d = np.linalg.norm(p - p0, axis=1) * 1000.0
                r["disp_p95_mm"] = round(float(np.percentile(d, 95)), 3)
                r["disp_max_mm"] = round(float(d.max()), 3)
                rot = _quat_angle_deg(q0, q)
                r["rot_p95_deg"] = round(float(np.percentile(rot, 95)), 3)
                r["rot_max_deg"] = round(float(rot.max()), 3)
                r["n_moving_1mm"] = int(np.sum(d > 1.0))
                names = self.env.verifier._groups[g].rp.prim_paths
                top = np.argsort(-d)[:4]
                r["top"] = [f"{names[i].split('/')[-1]}:{d[i]:.1f}mm@({p[i,0]:.3f},{p[i,1]:.3f},{p[i,2]:.3f})" for i in top if d[i] > 1.0]
            # Loose items riding on a gripper: within 8 cm of a fingertip midpoint and lifted >= 6 cm above the table.
            gs = self.env._gripper_state()
            names = self.env.verifier._groups[g].rp.prim_paths
            ride = []
            for side, ik, w in (("L", self.env.env.ik_l, gs.left_width_m), ("R", self.env.env.ik_r, gs.right_width_m)):
                p6, _, R6 = ik.link6_pose_w()
                hand = (p6 + R6 @ torch.tensor([0.085, 0.0, 0.015], device=p6.device)).cpu().numpy()  # fingers + camera block
                dd = np.linalg.norm(p - hand[None, :], axis=1)
                R6n = R6.cpu().numpy()
                p6n = p6.cpu().numpy()
                for i in np.where((dd < 0.10) & (p[:, 2] > TABLE_Z + 0.08))[0]:
                    loc = R6n.T @ (p[i] - p6n)
                    ride.append(f"{side}(w={w*100:.1f}cm):{names[i].split('/')[-1]}:{dd[i]*100:.1f}cm:l6=({loc[0]*100:.1f},{loc[1]*100:.1f},{loc[2]*100:.1f})cm")
            if ride:
                r["near_tip_lifted"] = ride[:6]
            row[g] = r
        self.prev = cur
        self.rows.append(row)
        print("[STATS] " + json.dumps(row), flush=True)
        return row


class Recorder:
    def __init__(self, env: RoboRookieAgentEnv, path: Path, cams: list[str], every: int):
        self.env = env
        self.every = every
        self.cams = cams
        self.w = imageio.get_writer(str(path), fps=30, codec="libx264", quality=7, macro_block_size=16)
        self.n = 0

    def grab(self):
        e = self.env.env
        if not args.piggyback:
            self.env._sync_wrist_cameras()
            e.sim.render()
        tiles = []
        for c in self.cams:
            cam = getattr(e, f"cam_{c}")
            cam.update(dt=PHYSICS_DT * self.every)
            img = e.read_rgb(cam)
            h = 540 if c in ("closeup", "hero") else 270
            w = int(img.shape[1] * h / img.shape[0])
            import cv2
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            tiles.append(img)
        # layout: big cams in a row; wrist cams stacked to the right
        big = [t for t, c in zip(tiles, self.cams) if c in ("closeup", "hero")]
        small = [t for t, c in zip(tiles, self.cams) if c not in ("closeup", "hero")]
        row = np.concatenate(big, axis=1) if big else None
        if small:
            col = np.concatenate(small[:2], axis=0) if len(small) >= 2 else np.concatenate([small[0], np.zeros_like(small[0])], axis=0)
            if row is None:
                row = col
            else:
                if col.shape[0] != row.shape[0]:
                    import cv2
                    col = cv2.resize(col, (int(col.shape[1] * row.shape[0] / col.shape[0]), row.shape[0]))
                row = np.concatenate([row, col], axis=1)
            if len(small) > 2:
                import cv2
                extra = cv2.resize(small[2], (int(small[2].shape[1] * row.shape[0] / small[2].shape[0]), row.shape[0]))
                row = np.concatenate([row, extra], axis=1)
        H, W = row.shape[:2]
        row = row[: H - H % 16, : W - W % 16]
        import cv2
        cv2.putText(row, f"{self.env.task_id} {args.tag} t={self.env.sim_time_s:6.2f}s {self.env.last_action_label[:40]}", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
        self.w.append_data(np.ascontiguousarray(row))
        self.n += 1

    def close(self):
        self.w.close()


class SimBudgetReached(Exception):
    pass


def install_step_hook(env: RoboRookieAgentEnv, rec: Recorder | None, stats: Stats | None, stat_every: int):
    orig = env._step_physics

    def _sp(n_steps: int = 1):
        for _ in range(n_steps):
            if args.mode == "oracle" and args.max_sim > 0 and env.sim_time_s >= args.max_sim:
                raise SimBudgetReached()
            orig(1)
            k = (env.sim_steps - 1) if args.piggyback else env.sim_steps
            if rec is not None and k % rec.every == 0:
                rec.grab()
            if stats is not None and env.sim_steps % stat_every == 0:
                stats.window(env.last_action_label)

    env._step_physics = _sp


def mode_idle():
    env = RoboRookieAgentEnv(args.task, seed=args.seed, out_dir=OUT / "env", record_video=False)
    pr = env._proprio()
    print(f"[DEV] rest tips L={pr['left_tip_xyz']} R={pr['right_tip_xyz']}", flush=True)
    print(f"[DEV] scene_info {json.dumps({k: v for k, v in env.scene_info.items() if not isinstance(v, (dict, list))}, default=str)}", flush=True)
    stats = Stats(env)
    stats.window("t0")
    if args.task == "valet_tokens":
        tx, ty = env.scene_info.get("valet_tray_center_xy", (-0.07, -0.03))
        _, cp = env.verifier._groups["clutter"].positions()
        names = env.verifier._groups["clutter"].rp.prim_paths
        out = [f"{names[i].split('/')[-1]}@z={(cp[i, 2] - TABLE_Z) * 100:.1f}cm" for i in range(len(cp)) if abs(cp[i, 0] - tx) > 0.205 or abs(cp[i, 1] - ty) > 0.145 or cp[i, 2] < TABLE_Z + 0.008]
        print(f"[DEV] valet_tokens clutter outside tray at t0: {len(out)} {out} top_z_cm={(cp[:, 2].max() - TABLE_Z) * 100:.1f}", flush=True)
    rec = Recorder(env, OUT / "idle.mp4", args.cams.split(","), args.video_every) if args.video else None
    install_step_hook(env, rec, stats, stat_every=30)
    n = round(args.seconds / PHYSICS_DT)
    t0 = time.time()
    for _ in range(n):
        env.env.ik_l.hold_current()
        env.env.ik_r.hold_current()
        env._step_physics(1)
    print(f"[DEV] idle {args.seconds}s done in {time.time() - t0:.1f}s wall", flush=True)
    if rec:
        rec.close()
    (OUT / "stats.json").write_text(json.dumps(stats.rows, indent=1))


def mode_oracle():
    from oracle_demos import ORACLE_RUNNERS
    from oracle_demos.common import OracleClient

    env = RoboRookieAgentEnv(args.task, seed=args.seed, out_dir=OUT / "env", record_video=True, track="privileged")
    stats = Stats(env)
    rec = Recorder(env, OUT / "oracle_hd.mp4", args.cams.split(","), args.video_every) if args.video else None
    install_step_hook(env, rec, stats, stat_every=60)

    class LocalClient(OracleClient):
        def post(self, path, payload):
            if path == "/reset":
                return {"status": "ok", "instruction": env.instruction}
            if path == "/tool":
                res, _ = env.execute_tool(payload["name"], payload.get("arguments") or {})
                return {"result": res, "sim_time_s": round(env.sim_time_s, 2)}
            if path == "/finalize":
                score = env.finalize_and_save(agent_meta=payload.get("agent_meta"))
                (OUT / "summary.json").write_text(json.dumps(score, indent=2))
                (OUT / "episode_log.json").write_text(json.dumps({"summary": score, "trace": payload.get("trace")}, indent=1))
                return {"status": "ok", "summary": score}
            raise ValueError(path)

    client = LocalClient()
    t0 = time.time()
    try:
        summary = ORACLE_RUNNERS[args.task](client, seed=args.seed)
        print(f"[DEV] oracle wall={time.time() - t0:.1f}s summary={json.dumps(summary)}", flush=True)
    except SimBudgetReached:
        print(f"[DEV] oracle truncated at sim {env.sim_time_s:.1f}s wall={time.time() - t0:.1f}s", flush=True)
        # Park both arms high & open, settle 2 s, then report what still rides on the grippers.
        args.max_sim = 0.0
        for side, x in (("left", -0.32), ("right", 0.30)):
            env.execute_tool("move_arm", {side: {"x": x, "y": -0.28, "z": 0.99, "roll": 0.0, "pitch": 55.0, "yaw": 90.0, "gripper": 0.044}})
        for _ in range(120):
            env.env.ik_l.hold_current()
            env.env.ik_r.hold_current()
            env._step_physics(1)
        stats.window("final_parked")
    if rec:
        rec.close()
    (OUT / "stats.json").write_text(json.dumps(stats.rows, indent=1))


def mode_robot():
    from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema
    env = RoboRookieAgentEnv(args.task, seed=args.seed, out_dir=OUT / "env", record_video=False)
    st = env.env.stage
    root = st.GetPrimAtPath("/World/LeftArm")
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy])
    xc = UsdGeom.XformCache()
    l6 = st.GetPrimAtPath("/World/LeftArm/link6")
    M6 = xc.GetLocalToWorldTransform(l6)
    M6i = M6.GetInverse()
    for p in Usd.PrimRange(root):
        tags = []
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            tags.append("RB")
        if p.HasAPI(UsdPhysics.CollisionAPI):
            ce = UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
            ap_ = UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get() if p.HasAPI(UsdPhysics.MeshCollisionAPI) else None
            co = PhysxSchema.PhysxCollisionAPI(p).GetContactOffsetAttr().Get() if p.HasAPI(PhysxSchema.PhysxCollisionAPI) else None
            tags.append(f"COL(en={ce},approx={ap_},co={co})")
        if p.IsA(UsdPhysics.Joint):
            tags.append("JOINT")
        if not tags and p.GetName() not in ("camera", "camera_base"):
            continue
        r = bc.ComputeWorldBound(p).ComputeAlignedRange()
        s = ""
        if not r.IsEmpty():
            # bbox corners in link6 frame
            pts = []
            for i in range(8):
                c = r.GetCorner(i)
                pts.append(M6i.Transform(c))
            pts = np.array([[v[0], v[1], v[2]] for v in pts])
            s = f"l6box_min={np.round(pts.min(0), 4).tolist()} max={np.round(pts.max(0), 4).tolist()}"
        print(f"[ROBOT] {p.GetPath()} {p.GetTypeName()} {' '.join(tags)} {s}", flush=True)
    # wrist eye placement in link6 frame & images
    from PIL import Image
    env._refresh_cameras(render_steps=3)
    for c in ("head", "left_wrist", "right_wrist", "closeup"):
        Image.fromarray(env.env.read_rgb(getattr(env.env, f"cam_{c}"))).save(OUT / f"{c}.jpg", quality=92)


def mode_probe():
    """Occupancy of each loose body's own collider on a 5x5x5 grid inside the central 60% of its visual AABB."""
    import carb
    from pxr import Usd, UsdGeom
    from omni.physx import get_physx_scene_query_interface
    env = RoboRookieAgentEnv(args.task, seed=args.seed, out_dir=OUT / "env", record_video=False)
    st = env.env.stage
    sq = get_physx_scene_query_interface()
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    rows = []
    for g in LOOSE_GROUPS[args.task]:
        grp = env.verifier._groups.get(g)
        if grp is None or grp.rp is None:
            continue
        pos_t, quat_t = grp.rp.get_world_poses()
        for path, p, q in zip(grp.rp.prim_paths, pos_t.cpu().numpy(), quat_t.cpu().numpy()):
            prim = st.GetPrimAtPath(path)
            geo = prim.GetChild("Geo")
            # Local (body-frame) visual AABB, then transform sample points with the LIVE PhysX pose.
            rng_l = bc.ComputeRelativeBound(geo, prim).ComputeAlignedRange()
            mn, mx = np.array(rng_l.GetMin()), np.array(rng_l.GetMax())
            ctr, half = (mn + mx) / 2, (mx - mn) / 2
            w, x, y, z = [float(v) for v in q]
            R_live = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
            M = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
            p_usd = np.array(M.ExtractTranslation())
            R_usd = np.array(M.ExtractRotationMatrix()).T  # Gf row-vector -> column-vector convention
            occ = []
            for p0, R in ((np.asarray(p, dtype=np.float64), R_live), (p_usd, R_usd)):
                hits = tot = 0
                for a in np.linspace(-0.6, 0.6, 5):
                    for b in np.linspace(-0.6, 0.6, 5):
                        for c in np.linspace(-0.6, 0.6, 5):
                            lp = ctr + half * np.array([a, b, c])
                            wp = p0 + R @ lp
                            found = []

                            def _cb(hit, found=found, path=path):
                                if str(hit.rigid_body) == path:
                                    found.append(1)
                                    return False
                                return True

                            sq.overlap_sphere(0.0008, carb.Float3(*[float(v) for v in wp]), _cb, False)
                            hits += 1 if found else 0
                            tot += 1
                occ.append(round(hits / tot, 3))
            rows.append((path.split("/")[-1], max(occ), occ, [round(float(v) * 2000, 1) for v in half]))
    rows.sort(key=lambda r: r[1])
    for r in rows:
        print(f"[PROBE] {r[0]:<55} occupancy={r[1]:.3f} live/usd={r[2]} size_mm={r[3]}", flush=True)


def _world_tris(prim):
    """All visible render-mesh triangles under prim in USD world space (spawn pose)."""
    from pxr import Usd, UsdGeom
    xc = UsdGeom.XformCache()
    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        tris = []
        if not p.IsA(UsdGeom.Mesh):
            continue
        img = UsdGeom.Imageable(p)
        if img.ComputePurpose() == UsdGeom.Tokens.guide or img.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        m = UsdGeom.Mesh(p)
        pts = m.GetPointsAttr().Get()
        cnt = m.GetFaceVertexCountsAttr().Get()
        idx = m.GetFaceVertexIndicesAttr().Get()
        if not pts or not cnt or not idx:
            continue
        M = np.array(xc.GetLocalToWorldTransform(p), dtype=np.float64)
        P = np.asarray(pts, dtype=np.float64)
        P = np.concatenate([P, np.ones((len(P), 1))], axis=1) @ M
        P = P[:, :3]
        idx = np.asarray(idx)
        o = 0
        for c in cnt:
            for k in range(1, c - 1):
                tris.append((idx[o], idx[o + k], idx[o + k + 1]))
            o += c
        if tris:
            yield P[np.asarray(tris, dtype=np.int64)]


def _inside_mesh(points, T):
    """Ray-parity (+z and +x rays must agree) point-in-mesh test; T: (n,3,3) triangles."""
    res = []
    for d in (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]) + 1e-3):
        d = d / np.linalg.norm(d)
        v0, v1, v2 = T[:, 0], T[:, 1], T[:, 2]
        e1, e2 = v1 - v0, v2 - v0
        h = np.cross(d, e2)
        a = np.einsum("ij,ij->i", e1, h)
        ok = np.abs(a) > 1e-12
        f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
        cnts = []
        for q in points:
            s_ = q - v0
            u = f * np.einsum("ij,ij->i", s_, h)
            qv = np.cross(s_, e1)
            v = f * (qv @ d)
            t = f * np.einsum("ij,ij->i", e2, qv)
            hit = ok & (u >= 0) & (u <= 1) & (v >= 0) & (u + v <= 1) & (t > 1e-9)
            cnts.append(int(hit.sum()) % 2 == 1)
        res.append(np.array(cnts))
    return res[0] & res[1]


def mode_probe2():
    """Fraction of points INSIDE the visual mesh that the body's own collider covers (low = hollow / missing collider)."""
    import carb
    from omni.physx import get_physx_scene_query_interface
    env = RoboRookieAgentEnv(args.task, seed=args.seed, out_dir=OUT / "env", record_video=False)
    st = env.env.stage
    sq = get_physx_scene_query_interface()
    rng = np.random.default_rng(0)
    for g in LOOSE_GROUPS[args.task]:
        grp = env.verifier._groups.get(g)
        if grp is None or grp.rp is None:
            continue
        paths = list(grp.rp.prim_paths)
        if len(paths) > 60:
            paths = paths[:: max(1, len(paths) // 40)]
        for path in paths:
            T = [t for t in _world_tris(st.GetPrimAtPath(path))]
            if not T:
                print(f"[PROBE2] {path.split('/')[-1]:<55} no visual mesh", flush=True)
                continue
            T = np.concatenate(T, axis=0)
            V = T.reshape(-1, 3)
            mn, mx = V.min(0), V.max(0)
            pts = mn + (mx - mn) * rng.random((400, 3))
            inside = _inside_mesh(pts, T)
            pin = pts[inside]
            cov = 0
            others = {}
            for q in pin:
                found = []

                def _cb(hit, found=found, path=path, others=others):
                    rb = str(hit.rigid_body)
                    if rb == path:
                        found.append(1)
                    elif rb.startswith("/World/Task/"):
                        others[rb.split("/")[-1]] = others.get(rb.split("/")[-1], 0) + 1
                    return True

                sq.overlap_sphere(0.0005, carb.Float3(*[float(v) for v in q]), _cb, False)
                cov += 1 if found else 0
            # Collider points OUTSIDE the visual mesh (bloat)
            pout = pts[~inside]
            bloat = 0
            for q in pout[:200]:
                found = []

                def _cb2(hit, found=found, path=path):
                    if str(hit.rigid_body) == path:
                        found.append(1)
                        return False
                    return True

                sq.overlap_sphere(0.0005, carb.Float3(*[float(v) for v in q]), _cb2, False)
                bloat += 1 if found else 0
            frac = cov / max(1, len(pin))
            ov = sorted(others.items(), key=lambda kv: -kv[1])[:3]
            ov_s = ",".join(f"{k}:{v / max(1, len(pin)):.2f}" for k, v in ov)
            print(f"[PROBE2] {path.split('/')[-1]:<55} inside_vis={len(pin):3d} covered={frac:.2f} "
                  f"bloat={bloat / max(1, min(200, len(pout))):.2f} aabb_mm={np.round((mx - mn) * 1000, 1).tolist()} spawn_overlap=[{ov_s}]", flush=True)


def mode_xformtest():
    """Does creating an isaacsim RigidPrim view (reset_xform_properties default) teleport settled bodies back to spawn?"""
    from isaacsim.core.prims import RigidPrim
    from roborookie.scenes import SCENE_BUILDERS
    from roborookie.verifier import BlackBoxVerifier
    kw = {"demo_open_drawer": None} if args.task == "cabinet_gold" else {"demo_reveal": False}
    env, info = SCENE_BUILDERS[args.task](seed=args.seed, **kw)
    pref = {"cat_litter": "/World/Task/TofuPellet_*", "foam_parcel": "/World/Task/Eps*", "valet_tokens": "/World/Task/Clutter_*", "fruit_basket": "/World/Task/GoodApple_*", "cabinet_gold": "/World/Task/GoldBar_*"}[args.task]
    rp_safe = RigidPrim(pref, reset_xform_properties=False)
    rp_safe.initialize()
    p_settled = rp_safe.get_world_poses()[0].cpu().numpy()
    rp_default = RigidPrim(pref)  # what BlackBoxVerifier does
    rp_default.initialize()
    env.sim.step(render=False)
    p_after = rp_safe.get_world_poses()[0].cpu().numpy()
    d = np.linalg.norm(p_after - p_settled, axis=1) * 1000
    print(f"[XFORM] {args.task}: n={len(d)} jump_after_default_RigidPrim mm: p50={np.percentile(d,50):.2f} p95={np.percentile(d,95):.2f} max={d.max():.2f}", flush=True)


try:
    {"xformtest": mode_xformtest, "idle": mode_idle, "oracle": mode_oracle, "robot": mode_robot, "probe": mode_probe, "probe2": mode_probe2}[args.mode]()
except Exception:
    traceback.print_exc()
    os._exit(1)
os._exit(0)
