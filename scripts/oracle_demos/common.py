"""Shared HTTP client, atomic trajectory tracer, and geometry helpers for Oracle Demos."""
from __future__ import annotations

import json
import math
import time
import urllib.request
from typing import Any


def wrap180(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


def fold90(deg: float) -> float:
    a = wrap180(deg)
    if a > 90.0:
        a -= 180.0
    if a < -90.0:
        a += 180.0
    return a


def nat_yaw(arm: str, x: float, y: float) -> float:
    bx, by = (-0.30, -0.45) if arm == "left" else (0.30, -0.45)
    return math.degrees(math.atan2(y - by, x - bx))


def cmd_tip(x: float, y: float, z: float, pitch: float, yaw: float, z_min: float | None = None) -> list[float]:
    """Convert desired fingertip midpoint into link6/tip command compensating 26 mm fingertip offset."""
    p = math.radians(pitch)
    yw = math.radians(yaw)
    cz = z + 0.026 * math.sin(p)
    if z_min is not None:
        cz = max(z_min, cz)
    return [
        round(x - 0.026 * math.cos(p) * math.cos(yw), 4),
        round(y - 0.026 * math.cos(p) * math.sin(yw), 4),
        round(cz, 4),
    ]


def vec_sub(a: list[float], b: list[float]) -> list[float]:
    return [a[i] - b[i] for i in range(3)]


def vec_add(a: list[float], b: list[float]) -> list[float]:
    return [a[i] + b[i] for i in range(3)]


def rot_rpy(roll_deg: float, pitch_deg: float, yaw_deg: float) -> list[list[float]]:
    """Extrinsic XYZ rotation matrix R = Rz(yaw) @ Ry(pitch) @ Rx(roll) matching agent_env.py."""
    r, p, y = math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ]


def rotmat_to_rpy_deg(R: list[list[float]]) -> list[float]:
    """Exact inverse of rot_rpy -> [roll_deg, pitch_deg, yaw_deg]."""
    sp = max(-1.0, min(1.0, -float(R[2][0])))
    pitch = math.asin(sp)
    if abs(abs(sp) - 1.0) < 1e-6:
        roll = 0.0
        yaw = math.atan2(-float(R[0][1]), float(R[1][1]))
    else:
        roll = math.atan2(float(R[2][1]), float(R[2][2]))
        yaw = math.atan2(float(R[1][0]), float(R[0][0]))
    return [round(math.degrees(roll), 2), round(math.degrees(pitch), 2), round(math.degrees(yaw), 2)]


def mat_vec(M: list[list[float]], v: list[float]) -> list[float]:
    return [M[i][0] * v[0] + M[i][1] * v[1] + M[i][2] * v[2] for i in range(3)]


def matT_vec(M: list[list[float]], v: list[float]) -> list[float]:
    return [M[0][i] * v[0] + M[1][i] * v[1] + M[2][i] * v[2] for i in range(3)]


def mat_mul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    return [
        [sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def mat_T(M: list[list[float]]) -> list[list[float]]:
    return [[M[j][i] for j in range(3)] for i in range(3)]


class OracleClient:
    """Proxy-free HTTP client for `roborookie/env_server.py` with automatic atomic trace logging."""

    def __init__(self, base_url: str = "http://127.0.0.1:18900", timeout_s: float = 180.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.trace: list[dict[str, Any]] = []
        self._step_idx = 0
        self.terminated: bool = False
        self.termination_reason: str = "running"

    def health(self) -> dict[str, Any]:
        with self._opener.open(f"{self.base_url}/health", timeout=5.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def wait_ready(self, task_id: str, timeout_s: float = 240.0, require_fresh: bool = True) -> dict[str, Any]:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            try:
                h = self.health()
                if h.get("ok") and h.get("task_id") == task_id:
                    if (not require_fresh) or float(h.get("sim_time_s", 999.0)) < 1.0:
                        print(f"[ORACLE {task_id}] SERVER READY: {h}", flush=True)
                        return h
            except Exception:
                pass
            time.sleep(1.5)
        raise RuntimeError(f"env_server for {task_id} at {self.base_url} did not become ready within {timeout_s}s")

    def post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener.open(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def reset(self) -> dict[str, Any]:
        return self.post("/reset", {})

    def tool(self, name: str, args: dict[str, Any] | None = None, record: bool | None = None) -> dict[str, Any]:
        arguments = args or {}
        resp = self.post("/tool", {"name": name, "arguments": arguments})
        self.terminated = bool(resp.get("terminated", self.terminated))
        if "termination_reason" in resp:
            self.termination_reason = str(resp["termination_reason"])
        res = resp["result"]
        should_record = (name != "get_privileged_state") if record is None else record
        if should_record:
            self._step_idx += 1
            # Keep trace compact (omit redundant proprioception payload)
            res_summary = {k: v for k, v in res.items() if k != "proprioception"}
            self.trace.append({
                "turn": self._step_idx,
                "sim_time_s": resp.get("sim_time_s"),
                "tools": [{"name": name, "args": arguments, "result": res_summary}],
            })
        return res

    def priv(self) -> dict[str, Any]:
        return self.tool("get_privileged_state", {}, record=False)

    def observe(self, cameras: list[str] | None = None) -> dict[str, Any]:
        args = {"cameras": cameras} if cameras else {}
        return self.tool("observe", args)

    def done(self, report: str = "") -> dict[str, Any]:
        return self.tool("done", {"report": report})

    def finalize(self, agent_meta: dict[str, Any] | None = None) -> dict[str, Any]:
        meta = dict(agent_meta or {})
        meta.setdefault("mode", "oracle_demo")
        return self.post("/finalize", {"agent_meta": meta, "trace": self.trace})

    def mv_arm(
        self,
        arm: str,
        x: float,
        y: float,
        z: float,
        roll: float,
        pitch: float,
        yaw: float,
        g: float,
        label: str = "",
        is_tip: bool = True,
        z_min: float | None = None,
        duration_s: float | None = None,
    ) -> dict[str, Any]:
        xyz = cmd_tip(x, y, z, pitch, yaw, z_min=z_min) if is_tip else [round(x, 4), round(y, 4), round(z, 4)]
        payload: dict[str, Any] = {
            arm: {
                "x": xyz[0],
                "y": xyz[1],
                "z": xyz[2],
                "roll": round(roll, 2),
                "pitch": round(pitch, 2),
                "yaw": round(yaw, 2),
                "gripper": round(g, 4),
            }
        }
        if duration_s is not None:
            payload["duration_s"] = duration_s
        res = self.tool("move_arm", payload)
        st = res.get("status")
        err = (res.get("ik_error_cm") or {}).get(arm)
        unr = res.get("unreachable")
        print(
            f"  [{label}] {arm} ({x:.3f},{y:.3f},{z:.3f}) rpy=({roll:.0f},{pitch:.0f},{yaw:.0f}) "
            f"g={g:.3f} -> {st} err={err} unr={unr}",
            flush=True,
        )
        return res

    def mv_dual(
        self,
        left: tuple[float, float, float, float, float, float, float] | None = None,
        right: tuple[float, float, float, float, float, float, float] | None = None,
        label: str = "",
        is_tip: bool = False,
        z_min: float | None = None,
        duration_s: float | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        for side, spec in (("left", left), ("right", right)):
            if spec is None:
                continue
            x, y, z, roll, pitch, yaw, g = spec
            xyz = cmd_tip(x, y, z, pitch, yaw, z_min=z_min) if is_tip else [round(x, 4), round(y, 4), round(z, 4)]
            payload[side] = {
                "x": xyz[0],
                "y": xyz[1],
                "z": xyz[2],
                "roll": round(roll, 2),
                "pitch": round(pitch, 2),
                "yaw": round(yaw, 2),
                "gripper": round(g, 4),
            }
        if duration_s is not None:
            payload["duration_s"] = duration_s
        res = self.tool("move_arm", payload)
        st = res.get("status")
        err = res.get("ik_error_cm")
        unr = res.get("unreachable")
        print(f"  [{label}] dual -> {st} err={err} unr={unr}", flush=True)
        return res
