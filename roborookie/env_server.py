#!/usr/bin/env python3
"""Decoupled HTTP Environment Server for RoboRookie (Isaac Sim 5.1).

Physically isolates the simulation stage & offline BlackBoxVerifier inside its own process.
Any external Agent (VLM, Codex/Claude Code, EvoAB, VLA, RL policy) interacts solely over HTTP:
  - GET  /health    -> server readiness & task metadata (no GT)
  - POST /reset     -> returns ONLY natural-language task instruction (NO images, NO proprioception)
  - POST /tool      -> executes observe | move_arm | set_joints | pixel_to_3d | get_privileged_state | done
                       (track-scoped; returns pure-RGB base64 JPEGs ONLY when name == "observe")
  - POST /end_turn  -> optional harness per-turn counter hook
  - POST /finalize  -> runs offline BlackBoxVerifier, saves MP4/summary, returns score
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
# env_server only serves the 3 robot cameras (head + left/right wrist); skip unused 1280x720 review cameras to save VRAM.
os.environ.setdefault("ROBOROOKIE_DISABLE_REVIEW_CAMERAS", "1")

from roborookie.assets_check import require_assets_ready
from roborookie.protocol import (
    PILOT_MAX_CALLS,
    PILOT_MAX_CONSECUTIVE_NON_PHYSICAL,
    PILOT_MAX_SIM_TIME_S,
    VALID_TRACKS,
    resolve_env_budget,
)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="RoboRookie Decoupled HTTP Environment Server")
parser.add_argument(
    "--task",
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
parser.add_argument("--action_mode", type=str, default="ee_pose", choices=["ee_pose", "joint_pos", "both"])
parser.add_argument("--out_dir", type=str, default="./agent_runs")
parser.add_argument("--host", type=str, default="127.0.0.1")
parser.add_argument("--port", type=int, default=18900)
parser.add_argument(
    "--pilot",
    action="store_true",
    help=(
        f"Apply the hidden pilot guardrails ({int(PILOT_MAX_SIM_TIME_S)} s sim time, "
        f"{PILOT_MAX_CALLS} API turns, {PILOT_MAX_CONSECUTIVE_NON_PHYSICAL} consecutive non-physical turns)."
    ),
)
parser.add_argument("--max_calls", type=int, default=None, help="Override the hidden API-turn cap (0 disables).")
parser.add_argument("--max_sim_s", type=float, default=None, help="Override the hidden simulation-time cap in seconds (0 disables).")
parser.add_argument(
    "--max_no_phys",
    type=int,
    default=None,
    help="Override the hidden consecutive non-physical turns cap (0 disables).",
)
parser.add_argument("--no_video", action="store_true")
parser.add_argument("--exit_on_finalize", action="store_true")
parser.add_argument("--loopback_finalize", action="store_true", help="Restrict POST /finalize to loopback clients (127.0.0.1 / ::1) for container isolation.")
parser.add_argument("--track", type=str, default="standard", choices=list(VALID_TRACKS), help="Evaluation track (default: standard).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
args_cli.enable_cameras = True

# Fail fast BEFORE launching Isaac Sim (~30s startup) if any canonical asset is missing (Issue #8).
require_assets_ready()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import carb.settings
import numpy as np
from PIL import Image

settings = carb.settings.get_settings()
settings.set("/rtx/rendermode", "RayTracedLighting")
settings.set("/rtx/ambientOcclusion/enabled", True)
settings.set("/rtx/reflections/enabled", True)
settings.set("/rtx/directLighting/sampledLighting/enabled", True)

from roborookie.agent_env import RoboRookieAgentEnv


def _encode_jpeg_b64(img: np.ndarray, size: tuple[int, int] | None = None, quality: int = 82) -> str:
    im = Image.fromarray(img)
    if size is not None:
        im = im.resize(size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    run_dir = Path(args_cli.out_dir) / f"{args_cli.task}_seed{args_cli.seed}"
    budget = resolve_env_budget(
        pilot=args_cli.pilot,
        max_sim_s=args_cli.max_sim_s,
        max_calls=args_cli.max_calls,
        max_no_phys=args_cli.max_no_phys,
    )
    env = RoboRookieAgentEnv(
        task_id=args_cli.task,
        seed=args_cli.seed,
        out_dir=run_dir,
        action_mode=args_cli.action_mode,
        budget=budget,
        record_video=not args_cli.no_video,
        track=args_cli.track,
    )
    sim_lock = threading.Lock()
    finalized = {"done": False, "score": None}
    # Issue #7: Server-side request_id idempotency caches (bounded LRU inside sim_lock)
    # so transport retries never duplicate physical robot motions or double-count turns.
    tool_idempotency: OrderedDict[str, dict[str, Any]] = OrderedDict()
    turn_idempotency: OrderedDict[str, dict[str, Any]] = OrderedDict()
    MAX_TOOL_CACHE = 64
    MAX_TURN_CACHE = 512

    def _cache_put(cache: OrderedDict[str, dict[str, Any]], key: str, value: dict[str, Any], max_size: int) -> None:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > max_size:
            cache.popitem(last=False)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *a):
            pass

        def _send_json(self, code: int, obj: dict[str, Any]):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {
                    "ok": True,
                    "task_id": env.task_id,
                    "seed": env.seed,
                    "action_mode": env.action_mode,
                    "track": env.track,
                    "sim_time_s": round(env.sim_time_s, 2),
                    "terminated": env.is_terminated,
                    "termination_reason": env.termination_reason,
                })
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self):
            try:
                body = self._read_json()
            except Exception as e:
                self._send_json(400, {"error": f"bad_json: {e}"})
                return

            if self.path == "/reset":
                # Strictly NO images and NO proprioception pushed on reset!
                self._send_json(200, {
                    "status": "ok",
                    "task_id": env.task_id,
                    "seed": env.seed,
                    "action_mode": env.action_mode,
                    "track": env.track,
                    "instruction": env.instruction,
                })
                return

            if self.path == "/tool":
                name = str(body.get("name", ""))
                arguments = body.get("arguments")
                if arguments is None:
                    arguments = {}
                raw_rid = body.get("request_id")
                request_id = raw_rid if isinstance(raw_rid, str) and raw_rid.strip() else None
                replayed = False
                with sim_lock:
                    if request_id is not None and request_id in tool_idempotency:
                        tool_idempotency.move_to_end(request_id)
                        payload = dict(tool_idempotency[request_id])
                        payload["idempotent_replay"] = True
                        replayed = True
                    else:
                        res, imgs = env.execute_tool(name, arguments)
                        images_b64: dict[str, str] = {}
                        for cam_name, arr in imgs.items():
                            sz = (640, 480) if cam_name == "head" else (384, 288)
                            q = 82 if cam_name == "head" else 80
                            images_b64[cam_name] = _encode_jpeg_b64(arr, size=sz, quality=q)
                        payload = {
                            "result": res,
                            "images_b64": images_b64,
                            "terminated": env.is_terminated,
                            "termination_reason": env.termination_reason,
                            "sim_time_s": round(env.sim_time_s, 2),
                        }
                        if request_id is not None:
                            _cache_put(tool_idempotency, request_id, payload, MAX_TOOL_CACHE)
                if replayed:
                    print(
                        f"[ENV {env.task_id}] tool={name} REPLAY(request_id={request_id}) "
                        f"| t_sim={payload.get('sim_time_s')}s",
                        flush=True,
                    )
                else:
                    print(
                        f"[ENV {env.task_id}] tool={name} -> {payload['result'].get('status')} "
                        f"| imgs={list(payload['images_b64'].keys())} | t_sim={env.sim_time_s:.1f}s",
                        flush=True,
                    )
                self._send_json(200, payload)
                return

            if self.path == "/end_turn":
                had_phys = bool(body.get("had_physical_action", False))
                raw_rid = body.get("request_id")
                request_id = raw_rid if isinstance(raw_rid, str) and raw_rid.strip() else None
                with sim_lock:
                    if request_id is not None and request_id in turn_idempotency:
                        turn_idempotency.move_to_end(request_id)
                        payload = dict(turn_idempotency[request_id])
                        payload["idempotent_replay"] = True
                    else:
                        env.end_api_turn(had_physical_action=had_phys)
                        payload = {
                            "terminated": env.is_terminated,
                            "termination_reason": env.termination_reason,
                            "calls_used": env.calls_used,
                            "sim_time_s": round(env.sim_time_s, 2),
                        }
                        if request_id is not None:
                            _cache_put(turn_idempotency, request_id, payload, MAX_TURN_CACHE)
                self._send_json(200, payload)
                return

            if self.path == "/finalize":
                if args_cli.loopback_finalize and self.client_address[0] not in ("127.0.0.1", "::1"):
                    self._send_json(403, {"error": "finalize_loopback_only"})
                    return
                agent_meta = body.get("agent_meta") or {}
                with sim_lock:
                    if not finalized["done"]:
                        if env.termination_reason == "running" and agent_meta.get("client_termination_reason"):
                            env.termination_reason = str(agent_meta["client_termination_reason"])
                        score = env.finalize_and_save(agent_meta=agent_meta)
                        (run_dir / "summary.json").write_text(json.dumps(score, indent=2, ensure_ascii=False))
                        if "trace" in body:
                            (run_dir / "episode_log.json").write_text(
                                json.dumps({"summary": score, "trace": body["trace"]}, indent=2, ensure_ascii=False)
                            )
                        finalized["done"] = True
                        finalized["score"] = score
                    else:
                        score = finalized["score"]
                percent = f"{score['completion_rate']:.0%}" if score["K_total"] else "empty"
                print(
                    f"[ENV DONE] {env.task_id} seed={env.seed} | Outcome={score['outcome']} "
                    f"B={score['B_success']} W={score['W_world_complete']} "
                    f"Targets={score['recovered']}/{score['K_total']} ({percent}) "
                    f"Spill={score['spill_ratio']:.1%} | T_sim={score['sim_time_s']}s Calls={score['calls_used']} "
                    f"Obs={score['observe_calls']} Act={score['action_calls']} Reason={score['termination_reason']}",
                    flush=True,
                )
                self._send_json(200, {"status": "ok", "summary": score})
                if args_cli.exit_on_finalize:
                    threading.Thread(target=lambda: (time.sleep(0.5), os._exit(0)), daemon=True).start()
                return

            self._send_json(404, {"error": "not_found"})

    HTTPServer.allow_reuse_address = True
    # IMPORTANT: Must use single-threaded HTTPServer so Isaac Sim / PhysX / RTX run strictly on the main thread!
    server = HTTPServer((args_cli.host, args_cli.port), Handler)
    print(
        f"[ENV READY] RoboRookie HTTP Env Server listening on http://{args_cli.host}:{args_cli.port} "
        f"| task={env.task_id} seed={env.seed} mode={env.action_mode} track={env.track} "
        f"| limits=(sim={budget.max_sim_time_s}, calls={budget.max_calls}, no_phys={budget.max_consecutive_non_physical})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        os._exit(1)
