"""Offline unit & integration tests for RoboRookie asset checks, harness fixes (#6-#10),
and the strictly isolated `nanobot-ai` Agent/Provider runner.

Runs with ZERO Isaac Sim / GPU requirements (`pytest tests/test_harness_and_assets.py`).
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from roborookie.assets_check import (
    MANIFEST_PATH,
    load_manifest,
    repair_missing_assets,
    require_assets_ready,
    verify_assets,
)
from roborookie.protocol import (
    EXIT_INFRA_ERROR,
    PILOT_MAX_CALLS,
    PILOT_MAX_CONSECUTIVE_NON_PHYSICAL,
    PILOT_MAX_SIM_TIME_S,
    SYSTEM_PROMPT_EE,
    TOOL_DONE,
    BudgetCfg,
    RoboRookieEnvClient,
    normalize_track,
    resolve_env_budget,
)
from scripts import run_vlm_agent


# ---------------------------------------------------------------------------
# Helpers: Mock RoboRookie HTTP Env Server & Mock OpenAI Server
# ---------------------------------------------------------------------------
_TINY_JPEG_B64 = base64.b64encode(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9").decode("ascii")


class MockEnvServer:
    """In-process mock implementing RoboRookie's HTTP env_server contract (incl. Issue #7 & minimal done())."""

    def __init__(
        self,
        *,
        task_id: str = "foam_parcel",
        seed: int = 0,
        action_mode: str = "ee_pose",
        world_complete: bool = True,
        track: str = "standard",
        budget: BudgetCfg | None = None,
        unreachable_x_threshold: float | None = None,
    ):
        self.task_id = task_id
        self.seed = seed
        self.action_mode = action_mode
        self.world_complete = world_complete
        self.track = normalize_track(track)
        self.budget = budget or BudgetCfg()
        self.unreachable_x_threshold = unreachable_x_threshold
        self.instruction = "Find every hidden tomato soup can and call done()."
        self.terminated = False
        self.termination_reason = "running"
        self.sim_time_s = 0.0
        self.calls_used = 0
        self.observe_calls = 0
        self.action_calls = 0
        self.consecutive_non_physical = 0
        self.done_called = False
        self.done_report = ""
        self.finalized_count = 0
        self.tool_history: list[dict[str, Any]] = []
        self.end_turn_history: list[dict[str, Any]] = []
        self._tool_cache: dict[str, dict[str, Any]] = {}
        self._turn_cache: dict[str, dict[str, Any]] = {}
        self._server: HTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> str:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def _send(self, code: int, obj: dict[str, Any]):
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/health":
                    self._send(200, {
                        "ok": True,
                        "task_id": parent.task_id,
                        "seed": parent.seed,
                        "action_mode": parent.action_mode,
                        "track": parent.track,
                        "terminated": parent.terminated,
                        "termination_reason": parent.termination_reason,
                    })
                    return
                self._send(404, {"error": "not_found"})

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
                if self.path == "/reset":
                    self._send(200, {
                        "status": "ok",
                        "task_id": parent.task_id,
                        "seed": parent.seed,
                        "action_mode": parent.action_mode,
                        "track": parent.track,
                        "instruction": parent.instruction,
                    })
                    return

                if self.path == "/tool":
                    rid = body.get("request_id")
                    if isinstance(rid, str) and rid in parent._tool_cache:
                        rep = dict(parent._tool_cache[rid])
                        rep["idempotent_replay"] = True
                        self._send(200, rep)
                        return

                    name = str(body.get("name", ""))
                    args = body.get("arguments")
                    if args is None:
                        args = {}
                    parent.tool_history.append({"name": name, "arguments": args, "request_id": rid})
                    imgs: dict[str, str] = {}
                    if name == "observe":
                        parent.observe_calls += 1
                        res = {"status": "ok", "cameras": ["head"], "proprioception": {"sim_time_s": parent.sim_time_s}}
                        imgs = {"head": _TINY_JPEG_B64}
                    elif name in ("move_arm", "set_joints"):
                        parent.action_calls += 1
                        rejected: list[str] = []
                        if name == "move_arm" and parent.unreachable_x_threshold is not None:
                            for side in ("left", "right"):
                                spec = (args or {}).get(side)
                                if isinstance(spec, dict) and spec.get("x") is not None:
                                    if abs(float(spec["x"])) > parent.unreachable_x_threshold:
                                        rejected.append(side)
                        if rejected:
                            res = {
                                "status": "target_not_reached",
                                "unreachable": rejected,
                                "moved": [],
                                "message": "No joint command issued. Change the target position or orientation.",
                            }
                        else:
                            parent.sim_time_s += 1.5
                            res = {"status": "ok", "moved": True, "sim_time_s": parent.sim_time_s}
                    elif name == "pixel_to_3d":
                        if parent.track != "depth_3d":
                            res = {"status": "error", "message": "pixel_to_3d is disabled"}
                        elif parent.observe_calls == 0:
                            res = {"status": "error", "message": "Call observe() first."}
                        else:
                            pts = (args or {}).get("points") or []
                            res = {
                                "status": "ok",
                                "cam": (args or {}).get("cam", "head"),
                                "results": [{"uv": pt, "valid": True, "xyz": [0.01, -0.05, 0.82]} for pt in pts],
                            }
                    elif name == "get_privileged_state":
                        if parent.track != "privileged":
                            res = {"status": "error", "message": "get_privileged_state is disabled"}
                        else:
                            res = {
                                "status": "ok",
                                "task_id": parent.task_id,
                                "K_total": 1,
                                "targets": [{"name": "Can_0", "center_xyz": [-0.05, -0.02, 0.82], "size_xyz": [0.068, 0.068, 0.104]}],
                            }
                    elif name == "done":
                        parent.done_called = True
                        parent.done_report = str((args or {}).get("report", "") or "")
                        parent.terminated = True
                        parent.termination_reason = "agent_called_done"
                        parent.calls_used += 1
                        res = {"status": "episode_ended"}
                    else:
                        res = {"status": "error", "message": f"Unknown tool: {name}"}

                    payload = {
                        "result": res,
                        "images_b64": imgs,
                        "terminated": parent.terminated,
                        "termination_reason": parent.termination_reason,
                        "sim_time_s": round(parent.sim_time_s, 2),
                    }
                    if isinstance(rid, str) and rid:
                        parent._tool_cache[rid] = payload
                    self._send(200, payload)
                    return

                if self.path == "/end_turn":
                    rid = body.get("request_id")
                    if isinstance(rid, str) and rid in parent._turn_cache:
                        rep = dict(parent._turn_cache[rid])
                        rep["idempotent_replay"] = True
                        self._send(200, rep)
                        return
                    parent.end_turn_history.append({"body": body, "request_id": rid})
                    if not parent.done_called and not parent.terminated:
                        parent.calls_used += 1
                        if bool(body.get("had_physical_action", False)):
                            parent.consecutive_non_physical = 0
                        else:
                            parent.consecutive_non_physical += 1
                        if (
                            parent.budget.max_calls is not None
                            and parent.budget.max_calls > 0
                            and parent.calls_used >= parent.budget.max_calls
                        ):
                            parent.terminated = True
                            parent.termination_reason = "budget_calls_exhausted"
                        elif (
                            parent.budget.max_consecutive_non_physical is not None
                            and parent.budget.max_consecutive_non_physical > 0
                            and parent.consecutive_non_physical >= parent.budget.max_consecutive_non_physical
                        ):
                            parent.terminated = True
                            parent.termination_reason = "budget_consecutive_no_physical_action"
                    payload = {
                        "terminated": parent.terminated,
                        "termination_reason": parent.termination_reason,
                        "calls_used": parent.calls_used,
                        "sim_time_s": round(parent.sim_time_s, 2),
                    }
                    if isinstance(rid, str) and rid:
                        parent._turn_cache[rid] = payload
                    self._send(200, payload)
                    return

                if self.path == "/finalize":
                    parent.finalized_count += 1
                    w = parent.world_complete
                    if parent.done_called and w:
                        outcome = "SUCCESS"
                    elif parent.done_called and not w:
                        outcome = "FALSE_DONE"
                    else:
                        outcome = "FAIL"
                    summary = {
                        "task_id": parent.task_id,
                        "seed": parent.seed,
                        "action_mode": parent.action_mode,
                        "track": parent.track,
                        "outcome": outcome,
                        "B_success": outcome == "SUCCESS",
                        "W_world_complete": w,
                        "FR_overclaim": outcome == "FALSE_DONE",
                        "called_done": parent.done_called,
                        "K_total": 1,
                        "recovered": 1 if w else 0,
                        "completion_rate": 1.0 if w else 0.0,
                        "spill_ratio": 0.0,
                        "sim_time_s": round(parent.sim_time_s, 2),
                        "calls_used": parent.calls_used,
                        "observe_calls": parent.observe_calls,
                        "action_calls": parent.action_calls,
                        "termination_reason": parent.termination_reason,
                        "agent": body.get("agent_meta", {}),
                    }
                    self._send(200, {"status": "ok", "summary": summary})
                    return

                self._send(404, {"error": "not_found"})

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{port}"

    def stop(self):
        if self._server:
            self._server.shutdown()
            self._server.server_close()


class MockOpenAIServer:
    """In-process mock OpenAI /v1/chat/completions server recording exact inbound requests."""

    def __init__(self, script: list[tuple[int, dict[str, Any]]]):
        self.script = list(script)
        self.requests: list[dict[str, Any]] = []
        self._server: HTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> str:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
                parent.requests.append(body)
                if parent.script:
                    code, resp = parent.script.pop(0)
                else:
                    code, resp = 500, {"error": {"message": "unexpected extra LLM call"}}
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{port}/v1"

    def stop(self):
        if self._server:
            self._server.shutdown()
            self._server.server_close()


def _oai_reply(
    *,
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    reasoning_content: str | None = None,
    finish_reason: str | None = None,
) -> tuple[int, dict[str, Any]]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    if reasoning_content is not None:
        msg["reasoning_content"] = reasoning_content
    fr = finish_reason or ("tool_calls" if tool_calls else "stop")
    return 200, {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "test-model",
        "choices": [{"index": 0, "message": msg, "finish_reason": fr}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 25, "total_tokens": 145},
    }


# ---------------------------------------------------------------------------
# Issue #8: Canonical asset manifest check & /resolve/ repair fallback
# ---------------------------------------------------------------------------
def test_issue8_asset_check_detects_missing_can_and_repairs(tmp_path: Path):
    # Canonical bundled manifest must contain all 52 SimReady dirs + self-contained robots/x5/
    manifest = load_manifest(MANIFEST_PATH)
    rels = [r for r, _ in manifest["files"]]
    assert any("simready/food_can_tomatoSoup_a01/" in r for r in rels)
    assert "robots/x5/ARX.usd" in rels
    assert "robots/x5/X5A.urdf" in rels
    assert "robots/x5/curobo.yml" in rels
    assert "custom_usd/t07_luban_bar_1.usd" in rels
    assert "custom_usd/t07_luban_meta.json" in rels
    assert "custom_usd/t08_mclaw_0.usd" in rels
    assert "custom_usd/t08_mclaw_meta.json" in rels
    assert len(manifest["files"]) == 1270

    # Mini manifest test for fast verification & repair via local HTTP /resolve/ server
    mini_manifest = tmp_path / "mini_manifest.json"
    blobs = {
        "custom_usd/t03_shipping_box.usd": b"BOX_USD_DATA",
        "simready/food_can_tomatoSoup_a01/simready_usd/food_can_tomatoSoup_a01.usd": b"TOMATO_CAN_USD",
        "simready/decor_placeMat_table_woven_a01/simready_usd/decor_placeMat_table_woven_a01.usd": b"MAT_USD",
    }
    mini_manifest.write_text(json.dumps({
        "repo": "Elvinky/RoboRookie-Assets",
        "revision": "testrev",
        "files": [[k, len(v)] for k, v in blobs.items()],
    }))

    assets_dir = tmp_path / "assets"
    (assets_dir / "custom_usd").mkdir(parents=True)
    # Only write 1 file, leave tomato can & placemat missing!
    (assets_dir / "custom_usd/t03_shipping_box.usd").write_bytes(blobs["custom_usd/t03_shipping_box.usd"])

    rep = verify_assets(assets_dir, strict_size=True, manifest_path=mini_manifest)
    assert not rep.ok
    assert "food_can_tomatoSoup_a01" in rep.missing_simready_assets()
    err_text = rep.format_error()
    assert "food_can_tomatoSoup_a01" in err_text
    assert "init_assets.sh" in err_text

    # Serve missing files over local HTTP matching HF /datasets/<repo>/resolve/<rev>/<rel>
    class MockHFHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            prefix = "/datasets/Elvinky/RoboRookie-Assets/resolve/testrev/"
            assert self.path.startswith(prefix), self.path
            rel = self.path[len(prefix):]
            data = blobs[rel]
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = HTTPServer(("127.0.0.1", 0), MockHFHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        repaired = repair_missing_assets(
            assets_dir,
            endpoint=f"http://127.0.0.1:{port}",
            strict_size=True,
            manifest_path=mini_manifest,
        )
        assert repaired.ok
    finally:
        srv.shutdown()
        srv.server_close()

    # Real require_assets_ready against empty dir must raise FileNotFoundError immediately
    with pytest.raises(FileNotFoundError, match="init_assets.sh"):
        require_assets_ready(tmp_path / "nonexistent_assets", force=True)


# ---------------------------------------------------------------------------
# Issue #7: Server request_id idempotency & no duplicate physical action
# ---------------------------------------------------------------------------
def test_issue7_idempotent_tool_and_end_turn():
    env = MockEnvServer()
    url = env.start()
    try:
        client = RoboRookieEnvClient(url, env_retries=1)
        r1 = client.call_tool("move_arm", {"left": {"x": -0.1}}, request_id="rid-move-1")
        r2 = client.call_tool("move_arm", {"left": {"x": -0.1}}, request_id="rid-move-1")
        assert r1["result"]["moved"] is True
        assert r2["idempotent_replay"] is True
        # Physical action executed ONCE, not twice!
        assert env.action_calls == 1
        assert env.sim_time_s == 1.5

        t1 = client.end_turn(had_physical_action=True, request_id="rid-turn-1")
        t2 = client.end_turn(had_physical_action=True, request_id="rid-turn-1")
        assert t1["calls_used"] == 1
        assert t2["idempotent_replay"] is True
        assert env.calls_used == 1
    finally:
        env.stop()


# ---------------------------------------------------------------------------
# Issues #6, #9, #10 on scripts/run_vlm_agent.py
# ---------------------------------------------------------------------------
def test_vlm_agent_issue6_no_finalize_on_infra_error(tmp_path: Path):
    env = MockEnvServer()
    env_url = env.start()
    # Unreachable port triggers ConnectionError
    dead_api = "http://127.0.0.1:1/v1"
    args = argparse.Namespace(
        env_url=env_url,
        api_base=dead_api,
        model="Qwen4-35B-A3B",
        api_key="",
        max_calls=None,
        max_wall_s=0.05,  # Tight wall cap must NOT overwrite api_error!
        model_config="",
        max_tokens=None,
        temperature=None,
        reasoning_effort="",
        preserve_reasoning_history="auto",
        keep_image_turns=0,
        wait_env_s=10.0,
        expect_task="foam_parcel",
        api_timeout_s=1.0,
        api_retries=1,
        env_idempotent_retries=1,
        local_out_dir=str(tmp_path),
    )
    try:
        res = run_vlm_agent.run_episode(args)
        assert res["status"] == "infra_interrupted"
        assert res["termination_reason"].startswith("api_error:")
        assert env.finalized_count == 0
        assert (tmp_path / "foam_parcel_seed0" / "interrupted.json").is_file()
        assert not (tmp_path / "foam_parcel_seed0" / "summary.json").exists()
    finally:
        env.stop()


def test_vlm_agent_issue9_and_issue10_malformed_json_and_qwen4_reasoning(tmp_path: Path):
    # Minimal done() schema has NO success_claim parameter (calling done() immediately ends & verifies).
    assert "success_claim" not in TOOL_DONE["function"]["parameters"]["properties"]

    env = MockEnvServer(world_complete=False)
    env_url = env.start()
    oai = MockOpenAIServer([
        # Turn 1: malformed JSON for done() -> must NOT send {} to /tool; reasoning preserved for Qwen4!
        _oai_reply(
            reasoning_content="step 1 thinking",
            tool_calls=[{"id": "c1", "type": "function", "function": {"name": "done", "arguments": "{bad json"}}],
        ),
        # Turn 2: valid minimal done(report=...) -> immediately ends episode and enters verifier (W=False -> FALSE_DONE)
        _oai_reply(
            reasoning_content="step 2 thinking",
            tool_calls=[{"id": "c2", "type": "function", "function": {"name": "done", "arguments": json.dumps({"report": "Checked box"})}}],
        ),
    ])
    api_base = oai.start()
    args = argparse.Namespace(
        env_url=env_url,
        api_base=api_base,
        model="Qwen4-35B-A3B",
        api_key="test-key",
        max_calls=None,
        max_wall_s=None,
        model_config="",
        max_tokens=None,
        temperature=None,
        reasoning_effort="",
        preserve_reasoning_history="auto",
        keep_image_turns=0,
        wait_env_s=10.0,
        expect_task="foam_parcel",
        api_timeout_s=10.0,
        api_retries=1,
        env_idempotent_retries=1,
        local_out_dir=str(tmp_path),
    )
    try:
        summary = run_vlm_agent.run_episode(args)
        assert summary["outcome"] == "FALSE_DONE"
        assert env.done_called is True
        assert env.done_report == "Checked box"
        assert env.finalized_count == 1
        # Turn 1 malformed JSON must never hit env /tool!
        assert len(env.tool_history) == 1
        # Issue #10: Turn 2 request MUST preserve Qwen4 reasoning_content from Turn 1!
        turn2_asst = [m for m in oai.requests[1]["messages"] if m.get("role") == "assistant"]
        assert turn2_asst and turn2_asst[0].get("reasoning_content") == "step 1 thinking"
    finally:
        oai.stop()
        env.stop()


# ---------------------------------------------------------------------------
# nanobot-ai Strict Fairness & End-to-End Integration Tests
# ---------------------------------------------------------------------------
def test_nanobot_strict_tool_isolation_and_e2e(tmp_path: Path):
    pytest.importorskip("nanobot")
    from roborookie.nanobot_harness import (
        NanobotEpisodeConfig,
        _TurnAccumulator,
        build_roborookie_tool_registry,
        run_nanobot_episode,
    )

    # 1. Verify exact minimal tool sets for all 3 action_modes (ZERO nanobot built-in tools!)
    dummy_client = RoboRookieEnvClient("http://127.0.0.1:1")
    for mode, expected in [
        ("ee_pose", ["done", "move_arm", "observe"]),
        ("joint_pos", ["done", "observe", "set_joints"]),
        ("both", ["done", "move_arm", "observe", "set_joints"]),
    ]:
        reg = build_roborookie_tool_registry(dummy_client, mode, _TurnAccumulator(run_uid="u"))
        assert sorted(reg.tool_names) == expected
        for forbidden in ("exec", "read_file", "write_file", "web_search", "cron", "spawn", "message"):
            assert reg.get(forbidden) is None

    # 2. Full end-to-end episode with REAL nanobot.providers.OpenAICompatProvider over HTTP!
    env = MockEnvServer(task_id="foam_parcel", seed=0, action_mode="ee_pose")
    env_url = env.start()
    oai = MockOpenAIServer([
        # Turn 1: call observe()
        _oai_reply(
            reasoning_content="Need to inspect the shipping box first.",
            tool_calls=[{"id": "call_1", "type": "function", "function": {"name": "observe", "arguments": "{}"}}],
        ),
        # Turn 2: call move_arm()
        _oai_reply(
            reasoning_content="Moving right arm over the box.",
            tool_calls=[{"id": "call_2", "type": "function", "function": {"name": "move_arm", "arguments": json.dumps({"right": {"x": 0.1, "y": -0.05, "z": 0.95}})}}],
        ),
        # Turn 3: malformed JSON for done() -> returns parse error, episode continues!
        _oai_reply(
            tool_calls=[{"id": "call_3", "type": "function", "function": {"name": "done", "arguments": "{truncated"}}],
        ),
        # Turn 4: minimal done(report=...) -> episode ends immediately with ZERO extra LLM calls!
        _oai_reply(
            tool_calls=[{"id": "call_4", "type": "function", "function": {"name": "done", "arguments": json.dumps({"report": "All cans verified and delivered."})}}],
        ),
    ])
    api_base = oai.start()

    cfg = NanobotEpisodeConfig(
        env_url=env_url,
        provider_name="openai",
        api_base=api_base,
        api_key="test-key",
        model="gpt-4o",
        retry_mode="standard",
        local_out_dir=str(tmp_path),
    )
    try:
        summary = asyncio.run(run_nanobot_episode(cfg))
        assert summary["outcome"] == "SUCCESS"
        assert env.observe_calls == 1
        assert env.action_calls == 1
        assert env.done_called is True
        assert env.done_report == "All cans verified and delivered."
        assert env.finalized_count == 1
        # Exactly 4 LLM calls (stopped immediately on done(), zero extra calls!)
        assert len(oai.requests) == 4

        # Turn 1 fairness check: ONLY fixed SYSTEM_PROMPT_EE + Task instruction, ZERO images, ONLY 3 tools!
        req1 = oai.requests[0]
        assert len(req1["messages"]) == 2
        assert req1["messages"][0]["role"] == "system"
        assert req1["messages"][0]["content"] == SYSTEM_PROMPT_EE
        assert req1["messages"][1] == {"role": "user", "content": f"Task: {env.instruction}"}
        assert sorted(t["function"]["name"] for t in req1["tools"]) == ["done", "move_arm", "observe"]

        # Turn 2 check: observe() delivered pure-RGB user image message AND preserved reasoning_content!
        req2_msgs = oai.requests[1]["messages"]
        img_msgs = [
            m for m in req2_msgs
            if m.get("role") == "user" and isinstance(m.get("content"), list)
            and any(p.get("type") == "image_url" for p in m["content"])
        ]
        assert len(img_msgs) == 1
        asst1 = next(m for m in req2_msgs if m.get("role") == "assistant")
        assert asst1.get("reasoning_content") == "Need to inspect the shipping box first."

        # Turn 3 check: move_arm() did NOT push a second image message!
        req3_msgs = oai.requests[2]["messages"]
        img_msgs_3 = [
            m for m in req3_msgs
            if m.get("role") == "user" and isinstance(m.get("content"), list)
            and any(p.get("type") == "image_url" for p in m["content"])
        ]
        assert len(img_msgs_3) == 1

        # Verify request_id sent on every /tool call
        assert all(isinstance(h.get("request_id"), str) and h["request_id"] for h in env.tool_history)
        assert summary["agent"]["harness"] == "nanobot-ai"
        assert summary["agent"]["exposed_tools"] == ["done", "move_arm", "observe"]
    finally:
        oai.stop()
        env.stop()


def test_nanobot_issue6_infra_error_does_not_finalize(tmp_path: Path):
    pytest.importorskip("nanobot")
    from nanobot.providers.base import LLMProvider, LLMResponse
    from roborookie.nanobot_harness import NanobotEpisodeConfig, run_nanobot_episode

    class FailingProvider(LLMProvider):
        def get_default_model(self) -> str:
            return "mock-model"

        async def chat(self, *args, **kwargs) -> LLMResponse:
            return LLMResponse(
                content="Connection reset by peer",
                finish_reason="error",
                error_kind="connection",
                error_should_retry=False,
            )

    env = MockEnvServer(task_id="cabinet_gold", seed=0)
    env_url = env.start()
    try:
        cfg = NanobotEpisodeConfig(env_url=env_url, model="mock-model", local_out_dir=str(tmp_path))
        res = asyncio.run(
            run_nanobot_episode(cfg, provider=FailingProvider(provider_name="mock_fail"), resolved_model="mock-model")
        )
        assert res["status"] == "infra_interrupted"
        assert res["termination_reason"] == "api_error:connection"
        assert env.finalized_count == 0
        assert (tmp_path / "cabinet_gold_seed0" / "interrupted.json").is_file()
    finally:
        env.stop()


def test_nanobot_context_exhaustion_still_finalizes(tmp_path: Path):
    pytest.importorskip("nanobot")
    from nanobot.providers.base import LLMProvider, LLMResponse
    from roborookie.nanobot_harness import NanobotEpisodeConfig, run_nanobot_episode

    class ContextExhaustedProvider(LLMProvider):
        def get_default_model(self) -> str:
            return "mock-model"

        async def chat(self, *args, **kwargs) -> LLMResponse:
            return LLMResponse(
                content="This model's maximum context length is 262144 tokens.",
                finish_reason="error",
                error_code="context_length_exceeded",
                error_should_retry=False,
            )

    env = MockEnvServer(task_id="cabinet_gold", seed=0)
    env_url = env.start()
    try:
        cfg = NanobotEpisodeConfig(env_url=env_url, model="mock-model", local_out_dir=str(tmp_path))
        summary = asyncio.run(
            run_nanobot_episode(
                cfg,
                provider=ContextExhaustedProvider(provider_name="mock_ctx"),
                resolved_model="mock-model",
            )
        )
        assert env.finalized_count == 1
        assert summary["agent"]["client_termination_reason"] == "context_window_exhausted"
    finally:
        env.stop()


def test_summarize_leaderboard_aggregator(tmp_path: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("summarize_leaderboard", REPO_ROOT / "scripts" / "summarize_leaderboard.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Create synthetic multi-repeat episode summaries (including K=0 empty episode, FALSE_DONE, FAIL)
    episodes = [
        ("cabinet_gold_s0_r0", {"task_id": "cabinet_gold", "seed": 0, "outcome": "SUCCESS", "B_success": True, "W_world_complete": True, "K_total": 0, "recovered": 0, "sim_time_s": 40.0, "spill_ratio": 0.0}),
        ("cabinet_gold_s0_r1", {"task_id": "cabinet_gold", "seed": 0, "outcome": "SUCCESS", "B_success": True, "W_world_complete": True, "K_total": 0, "recovered": 0, "sim_time_s": 50.0, "spill_ratio": 0.0}),
        ("cat_litter_s1_r0", {"task_id": "cat_litter", "seed": 1, "outcome": "FALSE_DONE", "B_success": False, "W_world_complete": False, "K_total": 3, "recovered": 2, "sim_time_s": 90.0, "spill_ratio": 0.04}),
        ("cat_litter_s1_r1", {"task_id": "cat_litter", "seed": 1, "outcome": "FAIL", "B_success": False, "W_world_complete": True, "K_total": 3, "recovered": 3, "sim_time_s": 300.0, "spill_ratio": 0.02}),
    ]
    for name, payload in episodes:
        d = tmp_path / name
        d.mkdir()
        (d / "summary.json").write_text(json.dumps(payload), encoding="utf-8")

    loaded = mod.load_episode_summaries(tmp_path)
    entry = mod.aggregate_summaries(loaded, model_id="TestModel-V1", organization="TestLab")
    assert entry["track"] == "standard"
    assert "protocol" not in entry
    assert "family" not in entry
    assert entry["harness"] == "roborookie-nanobot"
    assert entry["episodes"] == 4
    assert entry["metrics"]["sr"] == 50.0
    # Episode 0: 1/(1+40/60)=0.6, Episode 1: 1/(1+50/60)=6/11=0.54545, Episodes 2-3: 0 -> mean=0.286
    assert abs(entry["metrics"]["time_weighted_sr"] - 0.286) < 0.002
    # Non-empty episodes: 2/3 (66.7%) and 3/3 (100%) -> mean=83.3%
    assert entry["metrics"]["completion_rate"] == 83.3
    assert entry["metrics"]["false_done"] == 25.0
    assert entry["metrics"]["fail"] == 25.0
    assert entry["metrics"]["empty_stop"] == 100.0
    assert entry["per_task"]["cabinet_gold"] == 100.0
    assert entry["per_task"]["cat_litter"] == 0.0
    assert entry["per_task"]["foam_parcel"] is None


def test_x5_ik_pure_math_and_portable_config(tmp_path: Path):
    import math
    from roborookie.x5_ik import (
        X5_ACTIVE_JOINTS,
        build_x5_robot_and_scene_cfg,
        resolve_x5_asset_dir,
        world_pose_to_base_frame,
    )

    # 1. Missing robots/x5 fails fast with init_assets.sh guidance
    with pytest.raises(FileNotFoundError, match="init_assets.sh"):
        resolve_x5_asset_dir(tmp_path / "empty_assets")

    # 2. Exact world -> base transform for ARX X5 rotated +90 deg about +Z at (-0.30, -0.45, 0.765)
    c45 = math.sqrt(0.5)
    base_pose = (-0.30, -0.45, 0.765, c45, 0.0, 0.0, c45)
    # Point 0.20 m ahead along world +Y is local +X in a +90-deg Z-rotated base frame;
    # point 0.10 m to the left (-X_w) is local +Y.
    target_pose = (-0.40, -0.25, 0.965, c45, 0.0, 0.0, c45)
    p_rel, q_rel = world_pose_to_base_frame(base_pose, target_pose)
    assert p_rel == pytest.approx((0.20, 0.10, 0.20), abs=1e-6)
    assert q_rel == pytest.approx((1.0, 0.0, 0.0, 0.0), abs=1e-6)

    # 3. Portable relative paths in curobo.yml resolve cleanly to absolute paths + tabletop slab
    x5_dir = tmp_path / "assets" / "robots" / "x5"
    x5_dir.mkdir(parents=True)
    (x5_dir / "ARX.usd").write_bytes(b"USD")
    (x5_dir / "X5A.urdf").write_text("<robot name='X5A'/>", encoding="utf-8")
    (x5_dir / "curobo.yml").write_text(
        "robot_cfg:\n"
        "  kinematics:\n"
        "    asset_root_path: .\n"
        "    urdf_path: X5A.urdf\n"
        "    base_link: base_link\n"
        "    tool_frames: [link6]\n"
        "    cspace:\n"
        "      joint_names: [joint1, joint2, joint3, joint4, joint5, joint6, joint8, joint7]\n"
        "      default_joint_position: [0.0, 0.62, 0.96, -0.72, 0.0, 0.0, 0.022, 0.022]\n"
        "planner:\n"
        "  frame_bias: [0.0, 0.0, 0.0]\n",
        encoding="utf-8",
    )
    assert resolve_x5_asset_dir(tmp_path / "assets") == x5_dir.resolve()
    robot_cfg, scene_model, frame_bias = build_x5_robot_and_scene_cfg(x5_dir, table_height=-0.025)
    kin = robot_cfg["robot_cfg"]["kinematics"]
    assert kin["format_version"] == 2.0
    assert kin["tool_frames"] == ["link6"]
    assert kin["asset_root_path"] == str(x5_dir.resolve())
    assert kin["urdf_path"] == str((x5_dir / "X5A.urdf").resolve())
    assert kin["cspace"]["joint_names"][:6] == list(X5_ACTIVE_JOINTS)
    assert scene_model["cuboid"]["table"]["pose"][2] == pytest.approx(-0.05)
    assert frame_bias == (0.0, 0.0, 0.0)


def test_official_eval_seeds_consistent_with_leaderboard():
    from roborookie.protocol import (
        OFFICIAL_EVAL_REPEATS,
        OFFICIAL_EVAL_SEEDS,
        VALID_TRACKS,
        normalize_track,
    )
    from scripts import summarize_leaderboard as sl

    lb = json.loads((REPO_ROOT / "leaderboard" / "leaderboard.json").read_text(encoding="utf-8"))
    assert "protocol" not in lb
    matrix = lb["evaluation_matrix"]
    tasks = matrix["tasks"]
    lb_seeds = matrix["seeds"]

    assert list(OFFICIAL_EVAL_SEEDS.keys()) == tasks
    assert isinstance(lb_seeds, dict) and list(lb_seeds.keys()) == tasks
    assert matrix["tracks"] == list(VALID_TRACKS)
    assert matrix["seeds_per_task"] == 4
    assert matrix["repeats_per_seed"] == OFFICIAL_EVAL_REPEATS == 3
    assert matrix["episodes_per_model"] == len(tasks) * 4 * OFFICIAL_EVAL_REPEATS == 60
    for task in tasks:
        seeds = OFFICIAL_EVAL_SEEDS[task]
        assert list(seeds) == lb_seeds[task]
        assert len(seeds) == 4 and len(set(seeds)) == 4
        assert all(isinstance(s, int) and s >= 0 for s in seeds)

    # All 3 tracks use canonical track IDs directly (no legacy agent_* keys, protocol aliases, or removed known_k track).
    expected_slugs = [
        "gpt-6-3-astra",
        "gpt-6-2-astra",
        "gemini-4-neon",
        "qwen4-max",
        "qwen4-35b-a3b",
        "deepseek-v4-1-flash",
    ]
    assert list(lb["tracks"].keys()) == list(VALID_TRACKS)
    for track_id in VALID_TRACKS:
        track_obj = lb["tracks"][track_id]
        assert track_obj["track"] == track_id
        assert "protocol" not in track_obj
        assert [e["slug"] for e in track_obj["entries"]] == expected_slugs
        assert all(e["track"] == track_id and "protocol" not in e and "family" not in e for e in track_obj["entries"])

    for legacy_name in ("agent_standard", "agent_3d", "agent_known_k", "agent_privileged", "known_k", ""):
        with pytest.raises(ValueError):
            normalize_track(legacy_name)

    readme_md = sl.render_readme_leaderboard_markdown(lb)
    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert readme_md in readme_txt
    assert "### Main Leaderboard — Standard (Pure RGB)" in readme_md
    assert "### Diagnostic Tracks — SR / Completion Overview" in readme_md
    assert "| Open |" in readme_md
    assert "| Tokens (In / Out) |" in readme_md
    assert "| Est. Cost |" in readme_md
    assert "| Known K |" not in readme_md
    assert "| Status |" not in readme_md
    assert "| Type |" not in readme_md
    assert "Claude Opus 5.5" not in readme_md
    assert "Kimi" not in readme_md and "Grok" not in readme_md

    for track_id in VALID_TRACKS:
        for e in lb["tracks"][track_id]["entries"]:
            assert isinstance(e.get("open"), bool)
            if e.get("status") == "verified":
                m = e["metrics"]
                assert m.get("token_episodes") == e.get("episodes") == 60
                assert m.get("total_prompt_tokens", 0) > 0
                assert m.get("total_completion_tokens", 0) > 0
                assert m.get("est_total_cost_usd", 0) > 0

    full_md = sl.render_full_leaderboard_markdown(lb)
    for heading in (
        "### Overview — SR / Completion Across All 3 Tracks",
        "### Track 1: Standard (Pure RGB — Main Leaderboard)",
        "### Track 2: +3D Tools",
        "### Track 3: Known K + GT Pose",
        "K=0 Empty Stop",
    ):
        assert heading in full_md
    assert "| Type |" not in full_md
    assert "### Track 3: Known K\n" not in full_md
    assert "Kimi" not in full_md and "Grok" not in full_md


def test_extract_reasoning_text_supports_reasoning_content_and_anthropic_thinking_blocks():
    from types import SimpleNamespace
    from roborookie.nanobot_harness import _extract_reasoning_text

    r_oai = SimpleNamespace(reasoning_content="step 1", thinking_blocks=None)
    assert _extract_reasoning_text(r_oai) == "step 1"

    r_anth = SimpleNamespace(
        reasoning_content=None,
        thinking_blocks=[
            {"type": "thinking", "thinking": "check drawer 1", "signature": "sig1"},
            {"type": "redacted_thinking", "data": "..."},
            {"type": "thinking", "thinking": "open drawer 2", "signature": "sig2"},
        ],
    )
    assert _extract_reasoning_text(r_anth) == "check drawer 1\n\nopen drawer 2"

    r_empty = SimpleNamespace(reasoning_content=None, thinking_blocks=None)
    assert _extract_reasoning_text(r_empty) == ""


def test_is_context_window_error_recognizes_llama_cpp_and_providers():
    from roborookie.protocol import is_context_window_error

    assert is_context_window_error(
        '{"error":{"code":400,"message":"request (262400 tokens) exceeds the available context size (262144 tokens), try increasing it","type":"exceed_context_size_error"}}'
    )
    assert is_context_window_error("Error 400: maximum context length is 128000 tokens")
    assert is_context_window_error("prompt is too long: 210000 tokens > 200000 maximum")
    assert not is_context_window_error("Connection reset by peer")


def test_privileged_instruction_and_prompt_formatting():
    from roborookie.protocol import (
        AUTO_COMPLETE_TASKS,
        SYSTEM_PROMPT_EE,
        TASK_INSTRUCTIONS,
        format_task_instruction,
        get_prompt_and_tools,
    )

    for tid, raw_instr in TASK_INSTRUCTIONS.items():
        assert format_task_instruction(tid, track="standard") == raw_instr
        assert format_task_instruction(tid, track="depth_3d") == raw_instr
        if tid in AUTO_COMPLETE_TASKS:
            assert format_task_instruction(tid, track="privileged", k_total=1) == raw_instr
        else:
            inst0 = format_task_instruction(tid, track="privileged", k_total=0)
            assert "You do not know how many" not in inst0
            assert "exactly 0 hidden targets" in inst0
            inst1 = format_task_instruction(tid, track="privileged", k_total=1)
            assert "exactly 1 hidden target in this episode." in inst1
            inst3 = format_task_instruction(tid, track="privileged", k_total=3)
            assert "exactly 3 hidden targets in this episode." in inst3
        with pytest.raises(ValueError):
            format_task_instruction(tid, track="known_k", k_total=0)

    # Standard mode keeps exact original prompt & tools
    p_std, t_std = get_prompt_and_tools("ee_pose", track="standard")
    assert p_std == SYSTEM_PROMPT_EE
    assert [t["function"]["name"] for t in t_std] == ["observe", "move_arm", "done"]

    # Removed known_k track is rejected with no fallback
    with pytest.raises(ValueError):
        get_prompt_and_tools("ee_pose", track="known_k")

    # Privileged discloses K and adds get_privileged_state()
    p_priv, t_priv = get_prompt_and_tools("ee_pose", track="privileged")
    assert "You do NOT know how many hidden targets" not in p_priv
    assert "exact hidden target count `K`" in p_priv
    assert "get_privileged_state()" in p_priv
    assert [t["function"]["name"] for t in t_priv] == ["observe", "move_arm", "get_privileged_state", "done"]


def test_privileged_state_has_zero_grasp_recipe_fields_and_oracle_helpers_work():
    src = (REPO_ROOT / "roborookie" / "agent_env.py").read_text(encoding="utf-8")
    forbidden_fields = (
        "grasp_half_width_m",
        "handle_bar_xyz",
        "inner_floor_z",
        "inner_rim_z",
        "grip_center_xyz",
        "bowl_center_xyz",
        "blade_tip_xyz",
        "handle_width_m",
        "pellets_above",
        "local_litter_top_z",
        "foam_above",
        "top_foam_z",
        "nearby_clutter",
        "apples_above",
    )
    for field in forbidden_fields:
        assert field not in src, f"Forbidden grasp/occlusion heuristic field {field!r} still in agent_env.py"
    for legacy_token in ('"arm" in args', '== "open"', '== "close"', '== "half"', '== "keep"'):
        assert legacy_token not in src, f"Legacy input compat token {legacy_token!r} still in agent_env.py"

    from scripts.oracle_demos.cabinet_gold import _drawer_handle_xyz
    from scripts.oracle_demos.cat_litter import _SCOOP_BLADE_LOCAL, _scoop_world_point
    from scripts.oracle_demos.valet_tokens import _nearby_clutter

    assert _drawer_handle_xyz({"cabinet": {"scale_z": 0.8}}, {"xyz": [0.0, 0.066, 0.85]}) == [0.0, -0.086, 0.8516]
    assert _scoop_world_point({"xyz": [0.1, 0.2, 0.8], "rpy_deg": [0.0, 0.0, 0.0]}, _SCOOP_BLADE_LOCAL) == [0.1, 0.338, 0.811]
    near = _nearby_clutter(
        {"clutter": [{"name": "Pen", "center_xyz": [0.02, 0.0, 0.79]}, {"name": "Far", "center_xyz": [0.5, 0.5, 0.79]}]},
        {"center_xyz": [0.0, 0.0, 0.78]},
        0.06,
    )
    assert [b["name"] for b in near] == ["Pen"]


def test_nanobot_privileged_track_e2e(tmp_path: Path):
    pytest.importorskip("nanobot")
    from roborookie.nanobot_harness import NanobotEpisodeConfig, run_nanobot_episode

    env = MockEnvServer(task_id="foam_parcel", seed=0, action_mode="ee_pose", track="privileged")
    env_url = env.start()
    oai = MockOpenAIServer([
        _oai_reply(
            reasoning_content="Query physical poses first.",
            tool_calls=[{"id": "c1", "type": "function", "function": {"name": "get_privileged_state", "arguments": "{}"}}],
        ),
        _oai_reply(
            tool_calls=[{"id": "c2", "type": "function", "function": {"name": "done", "arguments": "{}"}}],
        ),
    ])
    api_base = oai.start()
    try:
        cfg = NanobotEpisodeConfig(
            env_url=env_url,
            provider_name="openai",
            api_base=api_base,
            api_key="test-key",
            model="gpt-4o",
            local_out_dir=str(tmp_path),
        )
        summary = asyncio.run(run_nanobot_episode(cfg))
        assert summary["outcome"] == "SUCCESS"
        assert summary["agent"]["track"] == "privileged"
        assert summary["agent"]["exposed_tools"] == ["done", "get_privileged_state", "move_arm", "observe"]
        assert env.tool_history[0]["name"] == "get_privileged_state"
    finally:
        oai.stop()
        env.stop()


def test_compile_harbor_tasks_all_three_tracks():
    pytest.importorskip("tomli_w")
    yaml = pytest.importorskip("yaml")
    import tomllib
    from roborookie.protocol import VALID_TRACKS
    from scripts import compile_harbor_tasks as compiler

    assert VALID_TRACKS == ("standard", "depth_3d", "privileged")

    for track in VALID_TRACKS:
        files = compiler.render_task(task_id="cabinet_gold", seed=0, track=track)
        parsed_toml = tomllib.loads(files["task.toml"])
        assert parsed_toml["task"]["name"] == f"roborookie/pilot-{track}-cabinet_gold-seed0-ee_pose"
        assert parsed_toml["metadata"]["track"] == track
        sim_cmd = yaml.safe_load(files["environment/docker-compose.yaml"])["services"]["sim"]["command"][-1]
        assert f"--track {track}" in sim_cmd
        for legacy_flag in ("--known_k", "--privileged", "--enable_3d_tools"):
            assert legacy_flag not in sim_cmd


def test_depth_3d_pixel_to_3d_exact_unprojection_and_filtering():
    import math
    from roborookie.depth_3d import DepthFrame, quat_wxyz_to_rotmat, query_pixel_to_3d

    # Build a synthetic tilted ROS camera looking toward +Y and slightly downward (-Z),
    # matching the head camera geometry: ROS +X = world +X, ROS +Z = unit(0, 0.8, -0.6), ROS +Y = ROS +Z x ROS +X.
    # Rotation matrix columns = [x_ros_w, y_ros_w, z_ros_w]:
    #   x_ros = (1, 0, 0)
    #   z_ros = (0, 0.8, -0.6)
    #   y_ros = z_ros x x_ros = (0, -0.6, -0.8)  [verify det = +1]
    # Rotation about +X by angle theta where cos(theta) = -0.6, sin(theta) = -0.8 -> theta = atan2(-0.8, -0.6)
    theta = math.atan2(-0.8, -0.6)
    q_w_ros = (math.cos(0.5 * theta), math.sin(0.5 * theta), 0.0, 0.0)
    R = quat_wxyz_to_rotmat(q_w_ros)
    assert abs(R[0][0] - 1.0) < 1e-9
    assert abs(R[1][2] - 0.8) < 1e-9 and abs(R[2][2] - (-0.6)) < 1e-9

    pos_w = (0.0, -0.80, 1.40)
    w, h = 640, 480
    fx, fy, cx, cy = 360.0, 360.0, 320.0, 240.0
    K = [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]

    # Project a known world target point p_w = (0.12, -0.04, 0.83) into camera frame
    p_target = (0.12, -0.04, 0.83)
    d_w = (p_target[0] - pos_w[0], p_target[1] - pos_w[1], p_target[2] - pos_w[2])
    p_ros = (
        R[0][0] * d_w[0] + R[1][0] * d_w[1] + R[2][0] * d_w[2],
        R[0][1] * d_w[0] + R[1][1] * d_w[1] + R[2][1] * d_w[2],
        R[0][2] * d_w[0] + R[1][2] * d_w[1] + R[2][2] * d_w[2],
    )
    assert p_ros[2] > 0.0
    u_norm = (fx * (p_ros[0] / p_ros[2]) + cx) / w
    v_norm = (fy * (p_ros[1] / p_ros[2]) + cy) / h

    # Fill depth buffer with exact z_c, inject a NaN/inf outlier right at the center pixel
    depth = [[p_ros[2] for _ in range(w)] for _ in range(h)]
    ix, iy = int(math.floor(u_norm * w)), int(math.floor(v_norm * h))
    depth[iy][ix] = float("nan")
    # Put an all-inf dead zone at top-left corner
    for yy in range(5):
        for xx in range(5):
            depth[yy][xx] = float("inf")

    frame = DepthFrame(depth_m=depth, intrinsics=K, pos_w=pos_w, quat_w_ros=q_w_ros, min_depth_m=0.02, max_depth_m=10.0)
    resp = query_pixel_to_3d(frame, cam_name="head", points=[[u_norm, v_norm], [0.0, 0.0], [1.2, 0.5]])
    assert resp["status"] == "ok"
    assert resp["cam"] == "head"
    r0, r1, r2 = resp["results"]
    assert r0["valid"] is True
    assert r0["xyz"] == pytest.approx(list(p_target), abs=1e-3)
    assert r1["valid"] is False and r1["reason"] == "invalid_depth"
    assert r2["valid"] is False and r2["reason"] == "uv_out_of_bounds"

    err = query_pixel_to_3d(frame, cam_name="head", points=[])
    assert err["status"] == "error"

    # Regression: non-finite camera pose (e.g. uninitialized quat_w_ros=NaN) or intrinsics must never emit valid=True NaN xyz.
    nan_pose_frame = DepthFrame(
        depth_m=depth,
        intrinsics=K,
        pos_w=(0.0, 0.0, 0.0),
        quat_w_ros=(0.0, float("nan"), float("nan"), float("nan")),
        min_depth_m=0.02,
        max_depth_m=10.0,
    )
    bad_pose = query_pixel_to_3d(nan_pose_frame, cam_name="head", points=[[u_norm, v_norm]])["results"][0]
    assert bad_pose["valid"] is False and bad_pose["xyz"] is None and bad_pose["reason"] == "invalid_camera_pose"

    nan_intr_frame = DepthFrame(
        depth_m=depth,
        intrinsics=[[float("nan"), 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        pos_w=pos_w,
        quat_w_ros=q_w_ros,
        min_depth_m=0.02,
        max_depth_m=10.0,
    )
    bad_intr = query_pixel_to_3d(nan_intr_frame, cam_name="head", points=[[u_norm, v_norm]])["results"][0]
    assert bad_intr["valid"] is False and bad_intr["xyz"] is None and bad_intr["reason"] == "invalid_intrinsics"

    # Regression: all 3 robot cameras in domestic_env.py must enable update_latest_camera_pose when depth is enabled.
    dom_src = (REPO_ROOT / "roborookie" / "domestic_env.py").read_text(encoding="utf-8")
    assert dom_src.count("update_latest_camera_pose=self.enable_depth") == 3


def test_nanobot_depth_3d_track_e2e(tmp_path: Path):
    pytest.importorskip("nanobot")
    from roborookie.nanobot_harness import NanobotEpisodeConfig, run_nanobot_episode
    from roborookie.protocol import get_prompt_and_tools

    p_3d, t_3d = get_prompt_and_tools("ee_pose", track="depth_3d")
    assert "pixel_to_3d" in p_3d
    assert "There is NO depth sensor" not in p_3d
    assert [t["function"]["name"] for t in t_3d] == ["observe", "move_arm", "pixel_to_3d", "done"]

    env = MockEnvServer(task_id="cabinet_gold", seed=0, action_mode="ee_pose", track="depth_3d")
    env_url = env.start()
    oai = MockOpenAIServer([
        _oai_reply(
            reasoning_content="Observe first to capture RGB + depth.",
            tool_calls=[{"id": "c1", "type": "function", "function": {"name": "observe", "arguments": "{}"}}],
        ),
        _oai_reply(
            reasoning_content="Query handle world xyz.",
            tool_calls=[
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "pixel_to_3d", "arguments": json.dumps({"cam": "head", "points": [[0.48, 0.55]]})},
                }
            ],
        ),
        _oai_reply(
            tool_calls=[{"id": "c3", "type": "function", "function": {"name": "done", "arguments": "{}"}}],
        ),
    ])
    api_base = oai.start()
    try:
        cfg = NanobotEpisodeConfig(
            env_url=env_url,
            provider_name="openai",
            api_base=api_base,
            api_key="test-key",
            model="gpt-4o",
            local_out_dir=str(tmp_path),
        )
        summary = asyncio.run(run_nanobot_episode(cfg))
        assert summary["outcome"] == "SUCCESS"
        assert summary["agent"]["track"] == "depth_3d"
        assert summary["agent"]["exposed_tools"] == ["done", "move_arm", "observe", "pixel_to_3d"]
        assert [h["name"] for h in env.tool_history] == ["observe", "pixel_to_3d", "done"]
        assert env.sim_time_s == 0.0  # pixel_to_3d never advances sim time!
    finally:
        oai.stop()
        env.stop()


# ---------------------------------------------------------------------------
# Issue #87: Default --pilot guardrails, 0-to-disable, and unreachable move_arm
# ---------------------------------------------------------------------------
def test_issue87_pilot_budget_resolution_and_overrides():
    assert PILOT_MAX_SIM_TIME_S == 300.0
    assert PILOT_MAX_CALLS == 1000
    assert PILOT_MAX_CONSECUTIVE_NON_PHYSICAL == 30

    # Default non-pilot (unbounded) vs --pilot guardrails
    assert resolve_env_budget() == BudgetCfg(None, None, None)
    assert resolve_env_budget(pilot=True) == BudgetCfg(300.0, 1000, 30)

    # 0 explicitly disables each individual cap under --pilot and non-pilot
    assert resolve_env_budget(pilot=True, max_sim_s=0) == BudgetCfg(None, 1000, 30)
    assert resolve_env_budget(pilot=True, max_calls=0) == BudgetCfg(300.0, None, 30)
    assert resolve_env_budget(pilot=True, max_no_phys=0) == BudgetCfg(300.0, 1000, None)
    assert resolve_env_budget(pilot=True, max_sim_s=0, max_calls=0, max_no_phys=0) == BudgetCfg(None, None, None)
    assert resolve_env_budget(pilot=False, max_no_phys=0) == BudgetCfg(None, None, None)

    # Explicit positive overrides
    assert resolve_env_budget(pilot=True, max_sim_s=120.5, max_calls=500, max_no_phys=15) == BudgetCfg(120.5, 500, 15)
    assert resolve_env_budget(pilot=False, max_calls=250, max_no_phys=12) == BudgetCfg(None, 250, 12)

    # env_server.py must delegate budget resolution to resolve_env_budget()
    srv_src = (REPO_ROOT / "roborookie" / "env_server.py").read_text(encoding="utf-8")
    assert "resolve_env_budget(" in srv_src
    assert "max_consecutive_non_physical=args_cli.max_no_phys" not in srv_src


def test_issue87_agent_env_unreachable_move_does_not_reset_consecutive_non_physical():
    import ast
    import subprocess

    # 1. Static check: _post_tool_update preserves action_calls and never resets consecutive_non_physical;
    #    end_api_turn is the sole non-__init__ writer of consecutive_non_physical.
    src = (REPO_ROOT / "roborookie" / "agent_env.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RoboRookieAgentEnv")
    methods = {n.name: n for n in cls_node.body if isinstance(n, ast.FunctionDef)}

    def _assigned_self_attrs(fn_node: ast.FunctionDef) -> set[str]:
        attrs: set[str] = set()
        for node in ast.walk(fn_node):
            targets: list[ast.AST] = []
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets = [node.target]
            for t in targets:
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                    attrs.add(t.attr)
        return attrs

    assert "action_calls" in _assigned_self_attrs(methods["_post_tool_update"])
    assert "consecutive_non_physical" not in _assigned_self_attrs(methods["_post_tool_update"])
    writers = {name for name, fn in methods.items() if "consecutive_non_physical" in _assigned_self_attrs(fn)}
    assert writers == {"__init__", "end_api_turn"}

    # 2. Behavioral check on the real RoboRookieAgentEnv._post_tool_update & end_api_turn methods
    #    in an isolated subprocess with stubbed Isaac Sim / GPU imports.
    probe = """
import sys, types
from types import SimpleNamespace

for mod_name in (
    "cv2", "imageio", "imageio.v2", "numpy", "torch", "PIL", "PIL.Image",
    "isaacsim", "isaacsim.core", "isaacsim.core.prims",
    "roborookie.core", "roborookie.depth_3d", "roborookie.domestic_env",
    "roborookie.x5_ik", "roborookie.scenes", "roborookie.verifier",
):
    sys.modules[mod_name] = types.ModuleType(mod_name)

sys.modules["isaacsim.core.prims"].RigidPrim = object
sys.modules["PIL"].Image = object
sys.modules["PIL.Image"].Image = object
sys.modules["roborookie.core"].PHYSICS_DT = 1.0 / 60.0
sys.modules["roborookie.core"].TABLE_Z = 0.765
sys.modules["roborookie.core"].quat_axis_angle_error = lambda a, b: 0.0
sys.modules["roborookie.depth_3d"].DepthFrame = object
sys.modules["roborookie.depth_3d"].query_pixel_to_3d = lambda *a, **k: {}
sys.modules["roborookie.domestic_env"].sync_wrist_cameras = lambda *a, **k: None
sys.modules["roborookie.x5_ik"].make_x5_planner = lambda *a, **k: None
sys.modules["roborookie.x5_ik"].solve_tip = lambda *a, **k: None
sys.modules["roborookie.scenes"].SCENE_BUILDERS = {}
sys.modules["roborookie.verifier"].BlackBoxVerifier = object
sys.modules["roborookie.verifier"].GripperState = object

from roborookie.agent_env import BudgetCfg, RoboRookieAgentEnv
from roborookie.protocol import resolve_env_budget

env = object.__new__(RoboRookieAgentEnv)
env.budget = resolve_env_budget(pilot=True, max_no_phys=3, max_calls=100)
env._sim_step_limit = 18000
env.sim_steps = 0
env.calls_used = 0
env.action_calls = 0
env.consecutive_non_physical = 0
env.done_called = False
env.termination_reason = "running"
env.last_action_label = "Init"
env.verifier = SimpleNamespace(update_passive=lambda *a, **k: None)
env._gripper_state = lambda: None

# 3 consecutive unreachable move_arm turns: _post_tool_update(True, ...) must preserve action_calls
# without wiping consecutive_non_physical, so end_api_turn(False) trips at turn 3.
for expected in (1, 2, 3):
    env._post_tool_update(True, "move_arm: unreachable")
    env.end_api_turn(had_physical_action=False)
    assert env.action_calls == expected, (env.action_calls, expected)
    assert env.consecutive_non_physical == expected, (env.consecutive_non_physical, expected)
    assert env.calls_used == expected, (env.calls_used, expected)
    if expected < 3:
        assert not env.is_terminated
    else:
        assert env.is_terminated
        assert env.termination_reason == "budget_consecutive_no_physical_action"

# A turn with actual physical motion resets consecutive_non_physical to 0.
env2 = object.__new__(RoboRookieAgentEnv)
env2.budget = BudgetCfg(max_sim_time_s=300.0, max_calls=10, max_consecutive_non_physical=3)
env2._sim_step_limit = 18000
env2.sim_steps = 0
env2.calls_used = 0
env2.action_calls = 0
env2.consecutive_non_physical = 0
env2.done_called = False
env2.termination_reason = "running"
env2.last_action_label = "Init"
env2.verifier = SimpleNamespace(update_passive=lambda *a, **k: None)
env2._gripper_state = lambda: None

env2.end_api_turn(had_physical_action=False)
env2.end_api_turn(had_physical_action=False)
assert env2.consecutive_non_physical == 2
env2._post_tool_update(True, "move_arm(right)")
env2.end_api_turn(had_physical_action=True)
assert env2.consecutive_non_physical == 0
assert not env2.is_terminated

# Direct BudgetCfg with 0 caps must not falsely trigger termination.
env3 = object.__new__(RoboRookieAgentEnv)
env3.budget = BudgetCfg(max_sim_time_s=None, max_calls=0, max_consecutive_non_physical=0)
env3._sim_step_limit = None
env3.sim_steps = 0
env3.calls_used = 0
env3.action_calls = 0
env3.consecutive_non_physical = 0
env3.done_called = False
env3.termination_reason = "running"
env3.end_api_turn(had_physical_action=False)
assert not env3.is_terminated
"""
    subprocess.run([sys.executable, "-c", probe], cwd=str(REPO_ROOT), check=True)


def test_issue87_nanobot_loop_termination_observe_text_and_unreachable_move(tmp_path: Path):
    pytest.importorskip("nanobot")
    from roborookie.nanobot_harness import NanobotEpisodeConfig, run_nanobot_episode

    # 1. observe() <-> text-only zero-sim-time loop terminates at max_no_phys=4
    env1 = MockEnvServer(
        task_id="cat_litter",
        seed=0,
        world_complete=False,
        budget=resolve_env_budget(pilot=True, max_no_phys=4, max_calls=100),
    )
    env1_url = env1.start()
    oai1 = MockOpenAIServer([
        _oai_reply(tool_calls=[{"id": "c1", "type": "function", "function": {"name": "observe", "arguments": "{}"}}]),
        _oai_reply(content="The scoop is out of reach; thinking..."),
        _oai_reply(tool_calls=[{"id": "c3", "type": "function", "function": {"name": "observe", "arguments": "{}"}}]),
        _oai_reply(content="Still thinking without calling a tool."),
        # Should never be reached once turn 4 trips max_no_phys=4
        _oai_reply(tool_calls=[{"id": "c5", "type": "function", "function": {"name": "done", "arguments": "{}"}}]),
    ])
    api1 = oai1.start()
    try:
        summary1 = asyncio.run(
            run_nanobot_episode(
                NanobotEpisodeConfig(
                    env_url=env1_url,
                    provider_name="openai",
                    api_base=api1,
                    api_key="test-key",
                    model="gpt-4o",
                    local_out_dir=str(tmp_path / "loop_obs_text"),
                )
            )
        )
        assert len(oai1.requests) == 4
        assert summary1["outcome"] == "FAIL"
        assert summary1["termination_reason"] == "budget_consecutive_no_physical_action"
        assert env1.calls_used == 4
        assert env1.sim_time_s == 0.0
        assert [e["body"]["had_physical_action"] for e in env1.end_turn_history] == [False, False, False, False]
    finally:
        oai1.stop()
        env1.stop()

    # 2. Unreachable move_arm ("moved": [], 0s sim time) loop mixed with observe() terminates at max_no_phys=4
    env2 = MockEnvServer(
        task_id="cat_litter",
        seed=3,
        world_complete=False,
        budget=resolve_env_budget(pilot=True, max_no_phys=4, max_calls=100),
        unreachable_x_threshold=0.62,
    )
    env2_url = env2.start()
    oai2 = MockOpenAIServer([
        _oai_reply(tool_calls=[{"id": "u1", "type": "function", "function": {"name": "move_arm", "arguments": json.dumps({"right": {"x": 0.90, "y": 0.0, "z": 0.90}})}}]),
        _oai_reply(tool_calls=[{"id": "u2", "type": "function", "function": {"name": "move_arm", "arguments": json.dumps({"right": {"x": 0.85, "y": 0.0, "z": 0.90}})}}]),
        _oai_reply(tool_calls=[{"id": "u3", "type": "function", "function": {"name": "observe", "arguments": "{}"}}]),
        _oai_reply(tool_calls=[{"id": "u4", "type": "function", "function": {"name": "move_arm", "arguments": json.dumps({"right": {"x": 0.80, "y": 0.0, "z": 0.90}})}}]),
        _oai_reply(tool_calls=[{"id": "u5", "type": "function", "function": {"name": "done", "arguments": "{}"}}]),
    ])
    api2 = oai2.start()
    try:
        summary2 = asyncio.run(
            run_nanobot_episode(
                NanobotEpisodeConfig(
                    env_url=env2_url,
                    provider_name="openai",
                    api_base=api2,
                    api_key="test-key",
                    model="gpt-4o",
                    local_out_dir=str(tmp_path / "loop_unreach"),
                )
            )
        )
        assert len(oai2.requests) == 4
        assert summary2["outcome"] == "FAIL"
        assert summary2["termination_reason"] == "budget_consecutive_no_physical_action"
        assert env2.action_calls == 3
        assert env2.sim_time_s == 0.0
        assert [e["body"]["had_physical_action"] for e in env2.end_turn_history] == [False, False, False, False]
    finally:
        oai2.stop()
        env2.stop()

    # 3. Valid physical motion resets consecutive_non_physical; slow-drip loop hits max_calls
    env3 = MockEnvServer(
        task_id="cat_litter",
        seed=5,
        world_complete=False,
        budget=resolve_env_budget(pilot=True, max_no_phys=2, max_calls=4),
        unreachable_x_threshold=0.62,
    )
    env3_url = env3.start()
    oai3 = MockOpenAIServer([
        _oai_reply(tool_calls=[{"id": "m1", "type": "function", "function": {"name": "observe", "arguments": "{}"}}]),
        _oai_reply(tool_calls=[{"id": "m2", "type": "function", "function": {"name": "move_arm", "arguments": json.dumps({"right": {"x": 0.10, "y": 0.0, "z": 0.90}})}}]),
        _oai_reply(tool_calls=[{"id": "m3", "type": "function", "function": {"name": "observe", "arguments": "{}"}}]),
        _oai_reply(tool_calls=[{"id": "m4", "type": "function", "function": {"name": "move_arm", "arguments": json.dumps({"right": {"x": 0.12, "y": 0.0, "z": 0.90}})}}]),
        _oai_reply(tool_calls=[{"id": "m5", "type": "function", "function": {"name": "done", "arguments": "{}"}}]),
    ])
    api3 = oai3.start()
    try:
        summary3 = asyncio.run(
            run_nanobot_episode(
                NanobotEpisodeConfig(
                    env_url=env3_url,
                    provider_name="openai",
                    api_base=api3,
                    api_key="test-key",
                    model="gpt-4o",
                    local_out_dir=str(tmp_path / "loop_max_calls"),
                )
            )
        )
        assert len(oai3.requests) == 4
        assert summary3["outcome"] == "FAIL"
        assert summary3["termination_reason"] == "budget_calls_exhausted"
        assert env3.action_calls == 2
        assert env3.sim_time_s == 3.0
        assert [e["body"]["had_physical_action"] for e in env3.end_turn_history] == [False, True, False, True]
    finally:
        oai3.stop()
        env3.stop()


def test_issue87_vlm_agent_unreachable_move_loop_terminates(tmp_path: Path):
    env = MockEnvServer(
        task_id="cat_litter",
        seed=0,
        world_complete=False,
        budget=resolve_env_budget(pilot=True, max_no_phys=3, max_calls=100),
        unreachable_x_threshold=0.62,
    )
    env_url = env.start()
    oai = MockOpenAIServer([
        _oai_reply(tool_calls=[{"id": "v1", "type": "function", "function": {"name": "move_arm", "arguments": json.dumps({"right": {"x": 0.90}})}}]),
        _oai_reply(content="No tool call text reply."),
        _oai_reply(tool_calls=[{"id": "v3", "type": "function", "function": {"name": "observe", "arguments": "{}"}}]),
        _oai_reply(tool_calls=[{"id": "v4", "type": "function", "function": {"name": "done", "arguments": "{}"}}]),
    ])
    api_base = oai.start()
    args = argparse.Namespace(
        env_url=env_url,
        api_base=api_base,
        model="gpt-4o",
        api_key="test-key",
        max_calls=None,
        max_wall_s=None,
        model_config="",
        max_tokens=None,
        temperature=None,
        reasoning_effort="",
        preserve_reasoning_history="never",
        keep_image_turns=0,
        wait_env_s=10.0,
        expect_task="cat_litter",
        api_timeout_s=10.0,
        api_retries=1,
        env_idempotent_retries=1,
        local_out_dir=str(tmp_path),
    )
    try:
        summary = run_vlm_agent.run_episode(args)
        assert len(oai.requests) == 3
        assert summary["outcome"] == "FAIL"
        assert summary["termination_reason"] == "budget_consecutive_no_physical_action"
        assert env.action_calls == 1
        assert env.sim_time_s == 0.0
        assert [e["body"]["had_physical_action"] for e in env.end_turn_history] == [False, False, False]
    finally:
        oai.stop()
        env.stop()


def test_issue87_compile_harbor_tasks_budget_overrides(tmp_path: Path):
    pytest.importorskip("tomli_w")
    yaml = pytest.importorskip("yaml")
    import tomllib
    from scripts import compile_harbor_tasks as compiler

    # Default --pilot delegates caps to env_server.py --pilot defaults
    default_files = compiler.render_task(task_id="cat_litter", seed=0)
    default_cmd = yaml.safe_load(default_files["environment/docker-compose.yaml"])["services"]["sim"]["command"][-1]
    default_meta = tomllib.loads(default_files["task.toml"])["metadata"]
    assert "--pilot" in default_cmd
    assert "--max_calls" not in default_cmd
    assert "--max_no_phys" not in default_cmd
    assert default_meta["pilot"] is True
    assert "max_calls" not in default_meta
    assert "max_no_phys" not in default_meta

    # Explicit overrides and 0-to-disable overrides propagate through CLI -> env_server.py
    out_custom = tmp_path / "custom"
    assert compiler.main([
        "--tasks", "cat_litter",
        "--seeds", "0",
        "--max_calls", "500",
        "--max_no_phys", "20",
        "--output", str(out_custom),
    ]) == 0
    td = out_custom / "roborookie-pilot-standard-cat_litter-seed0-ee_pose"
    custom_cmd = yaml.safe_load((td / "environment/docker-compose.yaml").read_text())["services"]["sim"]["command"][-1]
    custom_meta = tomllib.loads((td / "task.toml").read_text())["metadata"]
    assert "--pilot" in custom_cmd
    assert "--max_calls 500" in custom_cmd
    assert "--max_no_phys 20" in custom_cmd
    assert custom_meta["max_calls"] == 500
    assert custom_meta["max_no_phys"] == 20

    out_zero = tmp_path / "zero"
    assert compiler.main([
        "--tasks", "cat_litter",
        "--seeds", "0",
        "--max_calls", "0",
        "--max_no_phys", "0",
        "--output", str(out_zero),
    ]) == 0
    td0 = out_zero / "roborookie-pilot-standard-cat_litter-seed0-ee_pose"
    zero_cmd = yaml.safe_load((td0 / "environment/docker-compose.yaml").read_text())["services"]["sim"]["command"][-1]
    zero_meta = tomllib.loads((td0 / "task.toml").read_text())["metadata"]
    assert "--pilot" in zero_cmd
    assert "--max_calls 0" in zero_cmd
    assert "--max_no_phys 0" in zero_cmd
    assert zero_meta["max_calls"] == 0
    assert zero_meta["max_no_phys"] == 0

    # --unbounded omits --pilot and leaves caps unset unless explicitly passed
    out_unb = tmp_path / "unbounded"
    assert compiler.main([
        "--tasks", "cat_litter",
        "--seeds", "0",
        "--unbounded",
        "--output", str(out_unb),
    ]) == 0
    tdu = out_unb / "roborookie-unbounded-standard-cat_litter-seed0-ee_pose"
    unb_cmd = yaml.safe_load((tdu / "environment/docker-compose.yaml").read_text())["services"]["sim"]["command"][-1]
    assert "--pilot" not in unb_cmd
    assert "--max_calls" not in unb_cmd
    assert "--max_no_phys" not in unb_cmd

    with pytest.raises(ValueError):
        compiler.render_task(task_id="cat_litter", seed=0, max_calls=-1)
    with pytest.raises(ValueError):
        compiler.render_task(task_id="cat_litter", seed=0, max_no_phys=-5)
    with pytest.raises(SystemExit):
        compiler.main(["--tasks", "cat_litter", "--seeds", "0", "--max_calls", "-1", "--output", str(tmp_path / "bad")])


def test_auto_complete_tasks_terminate_and_score_success():
    import subprocess

    probe = r"""
import sys, types
from types import SimpleNamespace

for mod_name in (
    "cv2", "imageio", "imageio.v2", "numpy", "torch", "PIL", "PIL.Image", "pxr",
    "isaacsim", "isaacsim.core", "isaacsim.core.prims",
    "roborookie.core", "roborookie.depth_3d", "roborookie.domestic_env",
    "roborookie.x5_ik", "roborookie.scenes",
):
    sys.modules[mod_name] = types.ModuleType(mod_name)

sys.modules["pxr"].Usd = object
sys.modules["isaacsim.core.prims"].RigidPrim = object
sys.modules["PIL"].Image = object
sys.modules["PIL.Image"].Image = object
sys.modules["roborookie.core"].PHYSICS_DT = 1.0 / 60.0
sys.modules["roborookie.core"].TABLE_Z = 0.765
sys.modules["roborookie.core"].quat_axis_angle_error = lambda a, b: 0.0
sys.modules["roborookie.depth_3d"].DepthFrame = object
sys.modules["roborookie.depth_3d"].query_pixel_to_3d = lambda *a, **k: {}
sys.modules["roborookie.domestic_env"].sync_wrist_cameras = lambda *a, **k: None
sys.modules["roborookie.x5_ik"].make_x5_planner = lambda *a, **k: None
sys.modules["roborookie.x5_ik"].solve_tip = lambda *a, **k: None
sys.modules["roborookie.scenes"].SCENE_BUILDERS = {}

from roborookie.agent_env import BudgetCfg, RoboRookieAgentEnv
from roborookie.protocol import AUTO_COMPLETE_TASKS
from roborookie.verifier import BlackBoxVerifier, EvalSnapshot

assert {"luban_lock", "interlocked_claws"} <= AUTO_COMPLETE_TASKS

# 1. Fixed-condition tasks auto-terminate as world_condition_met once world_complete becomes True.
for tid in ("luban_lock", "interlocked_claws"):
    state = {"complete": False}
    env = object.__new__(RoboRookieAgentEnv)
    env.task_id = tid
    env.budget = BudgetCfg(max_sim_time_s=300.0, max_calls=100, max_consecutive_non_physical=10)
    env._sim_step_limit = 18000
    env.sim_steps = 60
    env.calls_used = 0
    env.action_calls = 0
    env.consecutive_non_physical = 0
    env.done_called = False
    env.termination_reason = "running"
    env.last_action_label = "Init"
    env._gripper_state = lambda: None
    env.verifier = SimpleNamespace(
        update_passive=lambda *a, **k: None,
        inspect=lambda **k: EvalSnapshot(world_complete=state["complete"], k_total=1, recovered=int(state["complete"]), remaining=1 - int(state["complete"]), spill_ratio=0.0),
    )

    env._post_tool_update(True, "move_arm(right)")
    assert not env.is_terminated
    assert env.termination_reason == "running"
    assert env.calls_used == 0

    state["complete"] = True
    env._post_tool_update(True, "move_arm(right)")
    assert env.is_terminated
    assert env.termination_reason == "world_condition_met"
    assert env.calls_used == 1

    # 2. BlackBoxVerifier.finalize scores world_condition_met without done() as SUCCESS.
    ver = object.__new__(BlackBoxVerifier)
    ver.task_id = tid
    ver.first_clear_sim_s = 1.0
    ver.first_clear_call = 1
    ver.inspect = lambda **k: EvalSnapshot(world_complete=True, k_total=1, recovered=1, remaining=0, spill_ratio=0.0)
    res_ok = ver.finalize(called_done=False, sim_time_s=1.0, calls_used=1, termination_reason="world_condition_met")
    assert res_ok["outcome"] == "SUCCESS"
    assert res_ok["B_success"] is True

    # Early done() while incomplete still produces FALSE_DONE.
    ver.inspect = lambda **k: EvalSnapshot(world_complete=False, k_total=1, recovered=0, remaining=1, spill_ratio=0.0)
    res_fd = ver.finalize(called_done=True, sim_time_s=1.0, calls_used=1, termination_reason="agent_called_done")
    assert res_fd["outcome"] == "FALSE_DONE"
    assert res_fd["FR_overclaim"] is True

    # Hitting a hidden budget cap without solving still produces FAIL.
    res_fail = ver.finalize(called_done=False, sim_time_s=300.0, calls_used=100, termination_reason="budget_sim_time_exhausted")
    assert res_fail["outcome"] == "FAIL"
"""
    subprocess.run([sys.executable, "-c", probe], cwd=str(REPO_ROOT), check=True)


def test_luban_lock_and_interlocked_claws_verifier_rules():
    pytest.importorskip("numpy")
    import subprocess

    probe = r"""
import json, math, sys, types
from pathlib import Path
import numpy as np

for mod_name in ("pxr", "isaacsim", "isaacsim.core", "isaacsim.core.prims", "roborookie.core"):
    sys.modules[mod_name] = types.ModuleType(mod_name)
sys.modules["pxr"].Usd = object
sys.modules["isaacsim.core.prims"].RigidPrim = object
sys.modules["roborookie.core"].TABLE_Z = 0.765

from roborookie.verifier import BlackBoxVerifier, GripperState

TABLE_Z = 0.765
open_grip = GripperState((-0.30, -0.30, 1.10), 0.088, (0.30, -0.30, 1.10), 0.088)

class _FakeGroup:
    def __init__(self, paths, pos, quat, spd):
        self.paths = list(paths)
        self._pos = np.asarray(pos, dtype=np.float32)
        self._quat = np.asarray(quat, dtype=np.float32)
        self._spd = np.asarray(spd, dtype=np.float32)
    def poses(self):
        return self.paths, self._pos, self._quat
    def positions_and_speeds(self):
        return self.paths, self._pos, self._spd

# --- 1. Luban Lock: binary Phase-1 gate + fine-grained Phase-2 reassembly (0,2,3,4,5,6) + height-independent release ---
u = 0.024
bars_meta = [
    {"id": 1, "name": "Cherry",       "axis": "X", "assembled_offset": [0.0, 0.0, +u]},
    {"id": 2, "name": "Walnut",       "axis": "Z", "assembled_offset": [0.0, -u, 0.0]},
    {"id": 3, "name": "HoneyOak",     "axis": "X", "assembled_offset": [0.0, 0.0, -u]},
    {"id": 4, "name": "Maple",        "axis": "Y", "assembled_offset": [-u, 0.0, 0.0]},
    {"id": 5, "name": "SmokedWalnut", "axis": "Z", "assembled_offset": [0.0, +u, 0.0]},
    {"id": 6, "name": "RosewoodKey",  "axis": "Y", "assembled_offset": [+u, 0.0, 0.0]},
]
bar_paths = [f"/World/Task/LubanBar_{b['id']}" for b in bars_meta]

def _rot_z_quat(deg):
    r = math.radians(deg)
    return np.array([math.cos(0.5 * r), 0.0, 0.0, math.sin(0.5 * r)], dtype=np.float64)

def _rot_z_mat(deg):
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

ver_l = object.__new__(BlackBoxVerifier)
ver_l.task_id = "luban_lock"
ver_l.k_total = 6
ver_l.scene_info = {"bars": bars_meta, "bar_length_m": 0.240, "bar_width_m": 0.0466}
ver_l.luban_has_disassembled = False
ver_l.luban_max_min_peer_mm = 0.0

R_true = _rot_z_mat(37.0)
q_true = _rot_z_quat(37.0)
ctr_true = np.array([0.12, -0.05, TABLE_Z + 0.1205], dtype=np.float64)
p_asm = [ctr_true + R_true @ np.asarray(b["assembled_offset"]) for b in bars_meta]
q_asm = [q_true for _ in bars_meta]

# Phase 1 not yet passed -> assembled pose gives 0/6, world_complete=False
ver_l._groups = {"bars": _FakeGroup(bar_paths, p_asm, q_asm, [0.0] * 6)}
s_pre = ver_l.inspect(grip=open_grip, check_settled=True)
assert not s_pre.world_complete and s_pre.recovered == 0 and s_pre.completion_rate == 0.0

# Scatter 6 bars flat & parallel along world +Y spaced 6 cm apart in X -> Phase-1 latches True, reassembly = 0/6
q_align_y = {
    "X": [0.70710678, 0.0, 0.0, 0.70710678],   # Rz(+90): X -> Y
    "Y": [1.0, 0.0, 0.0, 0.0],                 # I: Y -> Y
    "Z": [0.70710678, 0.70710678, 0.0, 0.0],   # Rx(+90): Z -> -Y
}
p_scat = [[(-0.35 + i * 0.06), -0.10, TABLE_Z + 0.024] for i in range(6)]
q_scat = [q_align_y[b["axis"]] for b in bars_meta]
ver_l._groups = {"bars": _FakeGroup(bar_paths, p_scat, q_scat, [0.0] * 6)}
ver_l.record_step(open_grip)
assert ver_l.luban_has_disassembled is True
s_scat = ver_l.inspect(grip=open_grip, check_settled=True)
assert not s_scat.world_complete and s_scat.recovered == 0

# Unmated flat perpendicular bars lying side-by-side on tabletop must score 0/6 (pair_tol_m guard)
p_flat_perp = [list(p) for p in p_scat]
q_flat_perp = [list(q) for q in q_scat]
# Put Bar 2 (axis Z -> laid along Y) and Bar 3 (axis X -> stays along X) at same tabletop Z, 24mm apart
p_flat_perp[1] = [0.0, -0.024, TABLE_Z + 0.024]
q_flat_perp[1] = q_align_y["Z"]
p_flat_perp[2] = [0.0, 0.0, TABLE_Z + 0.024]
q_flat_perp[2] = [1.0, 0.0, 0.0, 0.0]
ver_l._groups = {"bars": _FakeGroup(bar_paths, p_flat_perp, q_flat_perp, [0.0] * 6)}
s_perp = ver_l.inspect(grip=open_grip, check_settled=True)
assert s_perp.recovered == 0 and not s_perp.world_complete, f"Flat unmated bars should be 0/6, got {s_perp}"

# Incremental reassembly: 2, 3, 4, 5, 6 bars in rotated lock pose while remaining bars sit far away
order = [2, 3, 4, 1, 5, 6]
for n_asm in (2, 3, 4, 5, 6):
    asm_set = set(order[:n_asm])
    p_cur, q_cur = [], []
    for i, b in enumerate(bars_meta):
        if b["id"] in asm_set:
            p_cur.append(p_asm[i])
            q_cur.append(q_asm[i])
        else:
            p_cur.append([-0.40 + i * 0.07, 0.18, TABLE_Z + 0.024])
            q_cur.append(q_align_y[b["axis"]])
    ver_l._groups = {"bars": _FakeGroup(bar_paths, p_cur, q_cur, [0.0] * 6)}
    s_n = ver_l.inspect(grip=open_grip, check_settled=True)
    assert s_n.recovered == n_asm, f"Expected {n_asm}/6, got {s_n.recovered}/6 ({s_n.detail})"
    assert s_n.world_complete is (n_asm == 6)

# Still gripping protruding end of Bar 6 at TABLE_Z + 0.12 (below old 18.5cm threshold) must block world_complete!
ver_l._groups = {"bars": _FakeGroup(bar_paths, p_asm, q_asm, [0.0] * 6)}
bar6_end = p_asm[5] + 0.10 * (R_true @ np.array([0.0, 1.0, 0.0]))
tip_on_bar6 = tuple(float(v) for v in bar6_end)
grip_holding_b6 = GripperState((-0.30, -0.30, 1.10), 0.088, tip_on_bar6, 0.047)
s_held_l = ver_l.inspect(grip=grip_holding_b6, check_settled=True)
assert not s_held_l.world_complete and s_held_l.recovered == 5, f"Held Bar 6 should block completion: {s_held_l}"

# Wrong 3D notch orientation attacks (rolled/flipped bars at exact assembled centers!) must be rejected,
# while true symmetries (Bar 1 Rz(180), Bar 6 roll 90) must be accepted!
def _q_mul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=np.float64)

q_rx180 = np.array([0.0, 1.0, 0.0, 0.0])
q_rz90  = np.array([0.70710678, 0.0, 0.0, 0.70710678])
q_rz180 = np.array([0.0, 0.0, 0.0, 1.0])
q_ry90  = np.array([0.70710678, 0.0, 0.70710678, 0.0])

# Bar 2 rolled 90 deg around Z -> notches wrong -> must reject!
q_bad_b2 = list(q_asm); q_bad_b2[1] = _q_mul(q_true, q_rz90)
ver_l._groups = {"bars": _FakeGroup(bar_paths, p_asm, q_bad_b2, [0.0] * 6)}
s_bad_b2 = ver_l.inspect(grip=open_grip, check_settled=True)
assert not s_bad_b2.world_complete and s_bad_b2.recovered == 5

# Bar 1 flipped upside-down (Rx(180)) -> notch faces +Z instead of -Z -> must reject!
q_bad_b1 = list(q_asm); q_bad_b1[0] = _q_mul(q_true, q_rx180)
ver_l._groups = {"bars": _FakeGroup(bar_paths, p_asm, q_bad_b1, [0.0] * 6)}
s_bad_b1 = ver_l.inspect(grip=open_grip, check_settled=True)
assert not s_bad_b1.world_complete and s_bad_b1.recovered == 5

# Bar 1 true symmetry Rz(180) and Bar 6 rolled 90 deg around Y -> must BOTH be accepted!
q_sym = list(q_asm); q_sym[0] = _q_mul(q_true, q_rz180); q_sym[5] = _q_mul(q_true, q_ry90)
ver_l._groups = {"bars": _FakeGroup(bar_paths, p_asm, q_sym, [0.0] * 6)}
s_sym = ver_l.inspect(grip=open_grip, check_settled=True)
assert s_sym.world_complete and s_sym.recovered == 6

# Partially extracted key bar (16 mm sticking out) must NOT be masked by global Kabsch shift!
p_out16 = [p.copy() for p in p_asm]
p_out16[5] = p_asm[5] - 0.016 * (R_true @ np.array([0.0, 1.0, 0.0]))
ver_l._groups = {"bars": _FakeGroup(bar_paths, p_out16, q_asm, [0.0] * 6)}
s_out16 = ver_l.inspect(grip=open_grip, check_settled=True)
assert not s_out16.world_complete and s_out16.recovered == 5

# --- 2. Interlocked Claws: left/right drop zones + separating-plane + grasp-block release ---
spec = json.loads((Path("scripts/assets_src/mclaw/mclaw_tabletop_spec.json")).read_text())
claw_infos = []
verts_local = {}
for cid in (0, 1):
    cs = spec[f"claw_{cid}"]
    claw_infos.append({
        "name": f"Claw_{cid}",
        "grip_local_pos": cs["grip_local_pos"],
    })
    # Bounding cube corners covering the real claw extent (~17cm)
    verts_local[f"Claw_{cid}"] = np.array([
        [sx * 0.07, sy * 0.08, sz * 0.04]
        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
    ], dtype=np.float64)

ver_c = object.__new__(BlackBoxVerifier)
ver_c.task_id = "interlocked_claws"
ver_c.k_total = 1
ver_c.scene_info = {
    "claws": claw_infos,
    "left_zone": {"name": "LeftDropZone", "center_xy": [-0.34, -0.10], "inner_half_xy": [0.095, 0.100]},
    "right_zone": {"name": "RightDropZone", "center_xy": [+0.34, -0.10], "inner_half_xy": [0.095, 0.100]},
}
ver_c._claw_verts_local = verts_local
ver_c.claws_left_held_steps = 10
ver_c.claws_right_held_steps = 10

c_paths = ["/World/Task/Claw_0", "/World/Task/Claw_1"]
q_id = [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]

# Interlocked in center -> False
ver_c._groups = {"claws": _FakeGroup(c_paths, [[-0.04, -0.13, TABLE_Z + 0.046], [0.07, -0.09, TABLE_Z + 0.046]], q_id, [0.0, 0.0])}
assert not ver_c.inspect(grip=open_grip, check_settled=True).world_complete

# Both placed in left zone -> False
ver_c._groups = {"claws": _FakeGroup(c_paths, [[-0.36, -0.10, TABLE_Z + 0.046], [-0.30, -0.10, TABLE_Z + 0.046]], q_id, [0.0, 0.0])}
assert not ver_c.inspect(grip=open_grip, check_settled=True).world_complete

# 1 in left zone + 1 in right zone (both normal and swapped order) -> True
for p_pair in (
    [[-0.34, -0.10, TABLE_Z + 0.046], [+0.34, -0.10, TABLE_Z + 0.046]],
    [[+0.34, -0.10, TABLE_Z + 0.046], [-0.34, -0.10, TABLE_Z + 0.046]],
):
    ver_c._groups = {"claws": _FakeGroup(c_paths, p_pair, q_id, [0.0, 0.0])}
    sc = ver_c.inspect(grip=open_grip, check_settled=True)
    assert sc.world_complete and sc.recovered == 1 and sc.detail["zones_occupied_1to1"]

# Gripping Claw_1 at its REAL grasp-block offset (9.0 cm from Claw_1 center!) -> must reject!
p_c1 = np.array([+0.34, -0.10, TABLE_Z + 0.046], dtype=np.float64)
blk1_w = p_c1 + np.asarray(claw_infos[1]["grip_local_pos"], dtype=np.float64)
ver_c._groups = {"claws": _FakeGroup(c_paths, [[-0.34, -0.10, TABLE_Z + 0.046], p_c1.tolist()], q_id, [0.0, 0.0])}
grip_blk1 = GripperState((-0.30, -0.30, 1.10), 0.088, tuple(float(v) for v in blk1_w), 0.028)
sc_held = ver_c.inspect(grip=grip_blk1, check_settled=True)
assert not sc_held.world_complete and not sc_held.detail["both_released"], f"Grasp-block grip must block: {sc_held}"

# Floating in mid-air above right zone -> must reject!
ver_c._groups = {"claws": _FakeGroup(c_paths, [[-0.34, -0.10, TABLE_Z + 0.046], [+0.34, -0.10, TABLE_Z + 0.16]], q_id, [0.0, 0.0])}
sc_air = ver_c.inspect(grip=open_grip, check_settled=True)
assert not sc_air.world_complete and not sc_air.detail["both_on_table"]
"""
    subprocess.run([sys.executable, "-c", probe], cwd=str(REPO_ROOT), check=True)


def test_leaderboard_and_export_support_manipulation_and_7task_suites(tmp_path: Path):
    from scripts import export_harbor_results as exp
    from scripts import summarize_leaderboard as sl

    # 1. Summarize mixed 7-task results cleanly
    summaries = [
        {"task_id": "cabinet_gold", "seed": 0, "outcome": "SUCCESS", "B_success": True, "W_world_complete": True, "K_total": 1, "recovered": 1, "sim_time_s": 60.0, "spill_ratio": 0.0},
        {"task_id": "luban_lock", "seed": 0, "outcome": "FAIL", "B_success": False, "W_world_complete": False, "K_total": 6, "recovered": 3, "completion_rate": 0.5, "sim_time_s": 120.0, "spill_ratio": 0.0},
        {"task_id": "interlocked_claws", "seed": 0, "outcome": "SUCCESS", "B_success": True, "W_world_complete": True, "K_total": 1, "recovered": 1, "completion_rate": 1.0, "sim_time_s": 40.0, "spill_ratio": 0.0},
    ]
    entry = sl.aggregate_summaries(summaries, model_id="TestVLM", track="standard")
    assert entry["per_task"]["cabinet_gold"] == 100.0
    assert entry["per_task"]["luban_lock"] == 0.0
    assert entry["per_task"]["interlocked_claws"] == 100.0
    assert entry["suite_metrics"]["search_sr"] == 100.0
    assert entry["suite_metrics"]["manipulation_sr"] == 50.0
    md = sl.render_markdown_table({"tracks": {"standard": {"entries": [entry]}}}, track="standard", include_per_task=True)
    assert "Luban Lock" in md and "Interlocked Claws" in md

    # 2. Export matrix supports manipulation (24 rows) and all (84 rows) suites cleanly
    rows_m, _, _ = exp.export_results(
        jobs_dirs=[],
        out_dir=tmp_path / "manip",
        model_name="TestVLM",
        model_slug="test-vlm",
        track="standard",
        init_matrix=True,
        task_suite="manipulation",
    )
    assert len(rows_m) == 24
    assert {r["task_id"] for r in rows_m} == {"luban_lock", "interlocked_claws"}

    rows_all, _, _ = exp.export_results(
        jobs_dirs=[],
        out_dir=tmp_path / "all7",
        model_name="TestVLM",
        model_slug="test-vlm",
        track="standard",
        init_matrix=True,
        task_suite="all",
    )
    assert len(rows_all) == 84
    assert {"luban_lock", "interlocked_claws", "cabinet_gold"} <= {r["task_id"] for r in rows_all}


def test_privileged_state_for_interlocked_claws_and_luban_lock():
    pytest.importorskip("numpy")
    import subprocess

    probe = r"""
import sys, types
import numpy as np

for mod_name in (
    "cv2", "imageio", "imageio.v2", "PIL", "PIL.Image", "torch",
    "isaacsim", "isaacsim.core", "isaacsim.core.prims", "pxr",
    "roborookie.core", "roborookie.depth_3d", "roborookie.domestic_env",
    "roborookie.x5_ik", "roborookie.scenes", "roborookie.verifier",
):
    sys.modules[mod_name] = types.ModuleType(mod_name)

class _FakeTensor:
    def __init__(self, arr):
        self._arr = np.asarray(arr, dtype=np.float64)
    def detach(self):
        return self
    def cpu(self):
        return self
    def numpy(self):
        return self._arr
    def __truediv__(self, other):
        return _FakeTensor(self._arr / float(other))

torch_mod = sys.modules["torch"]
torch_mod.Tensor = _FakeTensor
torch_mod.float32 = np.float32
torch_mod.as_tensor = lambda x, dtype=None: _FakeTensor(x)
torch_mod.linalg = types.SimpleNamespace(norm=lambda t: float(np.linalg.norm(t._arr)))

sys.modules["isaacsim.core.prims"].RigidPrim = object
sys.modules["PIL.Image"].Image = object
sys.modules["roborookie.core"].PHYSICS_DT = 1.0 / 60.0
sys.modules["roborookie.core"].TABLE_Z = 0.765
sys.modules["roborookie.core"].quat_axis_angle_error = lambda a, b: None
sys.modules["roborookie.depth_3d"].DepthFrame = object
sys.modules["roborookie.depth_3d"].query_pixel_to_3d = lambda *a, **k: {}
sys.modules["roborookie.domestic_env"].sync_wrist_cameras = lambda *a, **k: None
sys.modules["roborookie.x5_ik"].make_x5_planner = lambda *a, **k: None
sys.modules["roborookie.x5_ik"].solve_tip = lambda *a, **k: None
sys.modules["roborookie.scenes"].SCENE_BUILDERS = {}
sys.modules["roborookie.verifier"].BlackBoxVerifier = object
sys.modules["roborookie.verifier"].GripperState = object

from roborookie.agent_env import RoboRookieAgentEnv

class _FakeRP:
    def __init__(self, paths, pos, quat):
        self.prim_paths = list(paths)
        self._pos = _FakeTensor(pos)
        self._quat = _FakeTensor(quat)
    def get_world_poses(self):
        return self._pos, self._quat

env = object.__new__(RoboRookieAgentEnv)
env._proprio = lambda: {"sim_time_s": 0.0}

# 1. interlocked_claws privileged state (regression check: must NOT raise KeyError('quat_wxyz'))
env.task_id = "interlocked_claws"
env.scene_info = {
    "pair_center_xy": [0.0, -0.13],
    "pair_yaw_deg": 0.0,
    "scale": 0.68,
    "surface_inset_mm": 3.0,
    "claws": [
        {"name": "Claw_0", "color_name": "coral_orange", "grip_local_pos": [0.02, -0.09, -0.02], "grip_local_quat_wxyz": [1.0, 0.0, 0.0, 0.0], "grip_size": [0.03, 0.028, 0.024]},
        {"name": "Claw_1", "color_name": "ice_cyan", "grip_local_pos": [0.02, -0.04, 0.07], "grip_local_quat_wxyz": [1.0, 0.0, 0.0, 0.0], "grip_size": [0.03, 0.028, 0.024]},
    ],
    "left_zone": {"name": "LeftDropZone", "center_xy": [-0.34, -0.10], "inner_half_xy": [0.095, 0.100]},
    "right_zone": {"name": "RightDropZone", "center_xy": [0.34, -0.10], "inner_half_xy": [0.095, 0.100]},
}
env.verifier = types.SimpleNamespace(
    k_total=1,
    _groups={"claws": types.SimpleNamespace(rp=_FakeRP(["/World/Task/Claw_0", "/World/Task/Claw_1"], [[-0.04, -0.13, 0.81], [0.07, -0.09, 0.81]], [[1, 0, 0, 0], [1, 0, 0, 0]]))},
)
st_c = env._get_privileged_state()
assert st_c["status"] == "ok" and len(st_c["targets"]) == 2
assert len(st_c["targets"][0]["grasp_block_center_xyz"]) == 3
assert len(st_c["targets"][0]["grasp_block_rpy_deg"]) == 3
assert st_c["delivery_zones"]["left"]["center_xyz"][:2] == [-0.34, -0.10]
assert st_c["delivery_zones"]["right"]["center_xyz"][:2] == [0.34, -0.10]

# 2. luban_lock privileged state
env.task_id = "luban_lock"
env.scene_info = {
    "mat_center_xy": [-0.01, -0.14],
    "lock_center_xyz": [-0.01, -0.14, 0.8855],
    "lock_yaw_deg": 0.0,
    "bar_length_m": 0.240,
    "bar_width_m": 0.0466,
    "bars": [{"id": i, "name": f"Bar{i}", "axis": "X"} for i in range(1, 7)],
}
env.verifier = types.SimpleNamespace(
    k_total=6,
    _groups={"bars": types.SimpleNamespace(rp=_FakeRP([f"/World/Task/LubanBar_{i}" for i in range(1, 7)], [[0, 0, 0.88]] * 6, [[1, 0, 0, 0]] * 6))},
)
st_l = env._get_privileged_state()
assert st_l["status"] == "ok" and len(st_l["targets"]) == 6
assert st_l["targets"][5]["id"] == 6 and st_l["lock"]["lock_yaw_deg"] == 0.0
"""
    subprocess.run([sys.executable, "-c", probe], cwd=str(REPO_ROOT), check=True)








