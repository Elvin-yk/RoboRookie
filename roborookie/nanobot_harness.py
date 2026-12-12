"""Strictly isolated `nanobot-ai` (`pip install nanobot-ai`) Agent/Provider harness for RoboRookie.

Design & Fairness Contract:
  - `nanobot-ai` acts STRICTLY as the LLM Provider & Tool-Calling Agent caller (handling
    OpenAI-compatible, Anthropic, Gemini, Qwen/DashScope, DeepSeek, OpenRouter,
    vLLM, Azure, Bedrock, OAuth, reasoning_content / thinking_blocks, and transient retries).
  - RoboRookie exposes ONLY its fixed track-scoped benchmark interface:
      1. Fixed task-agnostic System Prompt (`SYSTEM_PROMPT_EE` or `SYSTEM_PROMPT_JOINTS`, per `track`)
      2. Minimal atomic tools matching `(action_mode, track)`:
           - `ee_pose`:   `observe`, `move_arm`, `done` (+ `pixel_to_3d` on `depth_3d`, or `get_privileged_state` on `privileged`)
           - `joint_pos`: `observe`, `set_joints`, `done` (+ track tool if applicable)
           - `both`:      `observe`, `move_arm`, `set_joints`, `done` (+ track tool if applicable)
  - ZERO `nanobot` personal-assistant extensions are ever loaded or enabled:
      * NO built-in tools (`exec`, `read_file`, `write_file`, `web_search`, `cron`, `spawn`, `mcp_*`)
      * NO workspace bootstrap files (`SOUL.md`, `AGENTS.md`, `MEMORY.md`, `USER.md`)
      * NO cross-episode memory, skills, or hidden prompt compaction / finalization retries.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from roborookie.protocol import (
    EXIT_INFRA_ERROR,
    RoboRookieEnvClient,
    get_prompt_and_tools,
    is_context_window_error,
    make_obs_image_message,
    normalize_track,
    prune_old_images,
)


def _require_nanobot():
    """Lazily import required nanobot-ai symbols with a clear install hint."""
    try:
        import nanobot
        from nanobot.agent.tools.base import Tool, ToolResult
        from nanobot.agent.tools.registry import ToolRegistry
        from nanobot.providers.base import GenerationSettings, LLMProvider, LLMResponse
        from nanobot.utils.helpers import build_assistant_message
    except ImportError as exc:
        raise ImportError(
            "nanobot-ai is required for the RoboRookie nanobot harness. "
            "Install it in a Python >=3.11 environment via:\n"
            "  pip install nanobot-ai"
        ) from exc
    return {
        "nanobot": nanobot,
        "Tool": Tool,
        "ToolResult": ToolResult,
        "ToolRegistry": ToolRegistry,
        "GenerationSettings": GenerationSettings,
        "LLMProvider": LLMProvider,
        "LLMResponse": LLMResponse,
        "build_assistant_message": build_assistant_message,
    }


@dataclass
class _TurnAccumulator:
    """Per-turn state captured during strict sequential RoboRookie tool execution."""

    run_uid: str
    turn_index: int = 0
    call_index: int = 0
    had_physical: bool = False
    terminated: bool = False
    termination_reason: str = "running"
    last_sim_time_s: float = 0.0
    latest_obs_imgs: dict[str, str] = field(default_factory=dict)
    turn_tools_log: list[dict[str, Any]] = field(default_factory=list)
    env_error: Exception | None = None

    def begin_turn(self, turn_index: int) -> None:
        self.turn_index = turn_index
        self.call_index = 0
        self.had_physical = False
        self.latest_obs_imgs = {}
        self.turn_tools_log = []
        self.env_error = None


def build_roborookie_tool_registry(
    env_client: RoboRookieEnvClient,
    action_mode: str,
    acc: _TurnAccumulator,
    *,
    track: str = "standard",
) -> Any:
    """Create a fresh `nanobot` ToolRegistry containing ONLY RoboRookie's exact track tools.

    Strictly guarantees ZERO nanobot built-in tools (shell/fs/web/cron/memory/mcp) exist.
    """
    nb = _require_nanobot()
    Tool = nb["Tool"]
    ToolRegistry = nb["ToolRegistry"]

    class _RoboRookieHTTPBridgeTool(Tool):
        def __init__(self, schema: dict[str, Any]):
            fn = schema["function"]
            self._name = fn["name"]
            self._description = fn["description"]
            self._parameters = fn["parameters"]

        @property
        def name(self) -> str:
            return self._name

        @property
        def description(self) -> str:
            return self._description

        @property
        def parameters(self) -> dict[str, Any]:
            return self._parameters

        @property
        def read_only(self) -> bool:
            # Never parallelize robot tools; physical order & observe timing matter.
            return False

        async def execute(self, **kwargs: Any) -> str:
            if acc.terminated:
                return json.dumps(
                    {"status": "terminated", "reason": acc.termination_reason},
                    ensure_ascii=False,
                )

            req_id = f"{acc.run_uid}-t{acc.turn_index}-c{acc.call_index}-{self._name}"
            acc.call_index += 1
            try:
                tool_resp = await asyncio.to_thread(
                    env_client.call_tool,
                    self._name,
                    kwargs,
                    request_id=req_id,
                )
            except Exception as exc:
                acc.env_error = exc
                raise

            res = tool_resp.get("result") or {}
            imgs_b64 = tool_resp.get("images_b64") or {}
            acc.terminated = bool(tool_resp.get("terminated", False))
            acc.termination_reason = str(tool_resp.get("termination_reason", acc.termination_reason))
            acc.last_sim_time_s = float(tool_resp.get("sim_time_s", acc.last_sim_time_s))

            if self._name in ("move_arm", "set_joints") and res.get("moved"):
                acc.had_physical = True
            if imgs_b64:
                acc.latest_obs_imgs.update(imgs_b64)

            acc.turn_tools_log.append(
                {
                    "name": self._name,
                    "args": kwargs,
                    "result": res,
                    "returned_cameras": list(imgs_b64.keys()),
                }
            )
            return json.dumps(res, ensure_ascii=False)

    registry = ToolRegistry()
    _, schemas = get_prompt_and_tools(action_mode, track=track)
    for sc in schemas:
        registry.register(_RoboRookieHTTPBridgeTool(sc))
    return registry


def build_nanobot_provider(
    *,
    model: str | None = None,
    provider_name: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    nanobot_config: str | Path | None = None,
    preset_name: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    proxy: str | None = None,
) -> tuple[Any, str]:
    """Instantiate a `nanobot-ai` LLMProvider from either CLI flags or `~/.nanobot/config.json`.

    Returns `(provider, resolved_model_name)`.
    """
    nb = _require_nanobot()
    GenerationSettings = nb["GenerationSettings"]
    from nanobot.providers import registry as provider_registry

    use_config = bool(nanobot_config or preset_name) or (not api_base and not provider_name)
    if use_config:
        from nanobot.config.loader import load_config
        from nanobot.providers.factory import make_provider

        cfg_path = Path(nanobot_config).expanduser() if nanobot_config else None
        cfg = load_config(cfg_path)
        provider = make_provider(cfg, preset_name=preset_name, model=model)
        resolved_model = model or provider.get_default_model()
    else:
        pname = (provider_name or "openai").strip().lower()
        spec = provider_registry.find_by_name(pname)
        resolved_model = model or (spec.default_model if spec and getattr(spec, "default_model", None) else "gpt-4o")
        resolved_key = api_key or os.environ.get("VLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        resolved_base = api_base or (getattr(spec, "default_api_base", None) if spec else None)

        backend = getattr(spec, "backend", "openai_compat") if spec else (
            "anthropic" if pname == "anthropic" else "openai_compat"
        )
        if backend == "anthropic":
            from nanobot.providers.anthropic_provider import AnthropicProvider

            resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("VLM_API_KEY") or ""
            provider = AnthropicProvider(
                api_key=resolved_key or None,
                api_base=resolved_base,
                default_model=resolved_model,
                proxy=proxy,
                spec=spec if (spec and spec.backend == "openai_compat") else None,
                provider_name=pname,
            )
        else:
            from nanobot.providers.openai_compat_provider import OpenAICompatProvider

            provider = OpenAICompatProvider(
                api_key=resolved_key or "EMPTY",
                api_base=resolved_base,
                default_model=resolved_model,
                spec=spec,
                proxy=proxy,
                provider_name=pname,
            )

    # Pure-RGB benchmark always requires multimodal image delivery.
    provider.supports_images = True
    cur_gen = getattr(provider, "generation", GenerationSettings())
    provider.generation = GenerationSettings(
        temperature=cur_gen.temperature if temperature is None else temperature,
        max_tokens=cur_gen.max_tokens if max_tokens is None else max_tokens,
        reasoning_effort=cur_gen.reasoning_effort if not reasoning_effort else reasoning_effort,
    )
    return provider, resolved_model


def _strip_reasoning_from_messages(messages: list[dict[str, Any]]) -> None:
    for m in messages:
        if m.get("role") == "assistant":
            m.pop("reasoning_content", None)


def _extract_reasoning_text(response: Any) -> str:
    """Extract plaintext CoT from either `reasoning_content` (OpenAI-compat) or `thinking_blocks` (Anthropic)."""
    rc = getattr(response, "reasoning_content", None)
    if isinstance(rc, str) and rc:
        return rc
    blocks = getattr(response, "thinking_blocks", None)
    if isinstance(blocks, list):
        parts = [
            str(b.get("thinking") or "")
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "thinking" and b.get("thinking")
        ]
        if parts:
            return "\n\n".join(parts)
    return ""


@dataclass
class NanobotEpisodeConfig:
    env_url: str
    model: str | None = None
    provider_name: str | None = None
    api_base: str | None = None
    api_key: str | None = None
    nanobot_config: str | None = None
    preset_name: str | None = None
    max_calls: int | None = None
    max_wall_s: float | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    reasoning_effort: str = ""
    preserve_reasoning_history: str = "provider_default"  # provider_default | never | turn | always
    keep_image_turns: int = 0
    retry_mode: str = "standard"
    wait_env_s: float = 180.0
    expect_task: str = ""
    env_idempotent_retries: int = 1
    local_out_dir: str = ""
    proxy: str | None = None
    no_finalize: bool = False
    trace_out: str = ""


async def run_nanobot_episode(
    cfg: NanobotEpisodeConfig,
    *,
    provider: Any | None = None,
    resolved_model: str | None = None,
) -> dict[str, Any]:
    """Run one RoboRookie episode using `nanobot-ai` strictly as Agent/Provider caller."""
    nb = _require_nanobot()
    build_assistant_message = nb["build_assistant_message"]

    if provider is None:
        provider, resolved_model = build_nanobot_provider(
            model=cfg.model,
            provider_name=cfg.provider_name,
            api_base=cfg.api_base,
            api_key=cfg.api_key,
            nanobot_config=cfg.nanobot_config,
            preset_name=cfg.preset_name,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            reasoning_effort=cfg.reasoning_effort or None,
            proxy=cfg.proxy,
        )
    else:
        resolved_model = resolved_model or cfg.model or provider.get_default_model()
        provider.supports_images = True

    env_client = RoboRookieEnvClient(cfg.env_url, env_retries=cfg.env_idempotent_retries)
    await asyncio.to_thread(env_client.wait_ready, cfg.wait_env_s, cfg.expect_task)
    reset_res = await asyncio.to_thread(env_client.reset)

    task_id = reset_res["task_id"]
    seed = reset_res["seed"]
    action_mode = reset_res.get("action_mode", "ee_pose")
    track = normalize_track(reset_res["track"])
    instruction = reset_res["instruction"]

    sys_prompt, expected_tools = get_prompt_and_tools(action_mode, track=track)
    expected_tool_names = [t["function"]["name"] for t in expected_tools]

    run_uid = uuid4().hex[:8]
    acc = _TurnAccumulator(run_uid=run_uid)
    registry = build_roborookie_tool_registry(
        env_client,
        action_mode,
        acc,
        track=track,
    )

    # Hard fairness assertion: registry MUST contain ONLY RoboRookie's exact minimal tools.
    if sorted(registry.tool_names) != sorted(expected_tool_names):
        raise RuntimeError(
            f"Fairness violation: ToolRegistry={sorted(registry.tool_names)} != expected={sorted(expected_tool_names)}"
        )
    tool_defs = registry.get_definitions()

    # Strictly NO nanobot persona / workspace / memory / skills, and NO automatic images on reset!
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": f"Task: {instruction}"},
    ]

    t_wall_start = time.time()
    total_retry_wait_s = 0.0
    api_turns = 0
    total_infer_s = 0.0
    total_prompt_toks = 0
    total_cached_toks = 0
    total_comp_toks = 0
    peak_context_toks = 0
    infra_error = False
    infra_error_detail = ""
    trace: list[dict[str, Any]] = []

    print(
        f"\n========== [ROBOROOKIE NANOBOT] {task_id} seed={seed} mode={action_mode} track={track} "
        f"provider={getattr(provider, 'provider_name', 'custom')} model={resolved_model} "
        f"tools={sorted(registry.tool_names)} ==========",
        flush=True,
    )

    try:
        while not acc.terminated:
            if cfg.max_calls is not None and api_turns >= cfg.max_calls:
                acc.termination_reason = "budget_calls_exhausted"
                break
            effective_wall_s = (time.time() - t_wall_start) - total_retry_wait_s
            if cfg.max_wall_s is not None and effective_wall_s >= cfg.max_wall_s:
                acc.termination_reason = "budget_wall_time_exhausted"
                print(
                    f"[WALL CAP] {task_id} reached max_wall_s={cfg.max_wall_s}s after {api_turns} turns; finalizing.",
                    flush=True,
                )
                break

            api_turns += 1
            acc.begin_turn(api_turns)
            req_msgs = prune_old_images(messages, cfg.keep_image_turns)

            turn_retry_wait_s = 0.0
            wait_started_at: float | None = None

            async def _on_retry_status(ev: Any) -> None:
                nonlocal wait_started_at, turn_retry_wait_s, total_retry_wait_s
                now = time.time()
                if getattr(ev, "state", None) == "waiting":
                    wait_started_at = now
                elif wait_started_at is not None:
                    delta = max(0.0, now - wait_started_at)
                    turn_retry_wait_s += delta
                    total_retry_wait_s += delta
                    wait_started_at = None

            t0 = time.time()
            try:
                chat_kwargs: dict[str, Any] = {
                    "messages": req_msgs,
                    "tools": tool_defs,
                    "model": resolved_model,
                    "tool_choice": "auto",
                    "retry_mode": cfg.retry_mode,
                    "on_retry_status": _on_retry_status,
                }
                if cfg.max_tokens is not None:
                    chat_kwargs["max_tokens"] = cfg.max_tokens
                if cfg.temperature is not None:
                    chat_kwargs["temperature"] = cfg.temperature
                if cfg.reasoning_effort:
                    chat_kwargs["reasoning_effort"] = cfg.reasoning_effort

                response = await provider.chat_with_retry(**chat_kwargs)
            except Exception as exc:
                if wait_started_at is not None:
                    delta = max(0.0, time.time() - wait_started_at)
                    turn_retry_wait_s += delta
                    total_retry_wait_s += delta
                    wait_started_at = None
                total_infer_s += max(0.0, (time.time() - t0) - turn_retry_wait_s)
                print(f"[NANOBOT API ERROR] {task_id} turn {api_turns}: {exc}", flush=True)
                if is_context_window_error(str(exc)):
                    acc.termination_reason = "context_window_exhausted"
                else:
                    acc.termination_reason = f"api_error:{type(exc).__name__}"
                    infra_error = True
                    infra_error_detail = str(exc)
                break

            if wait_started_at is not None:
                delta = max(0.0, time.time() - wait_started_at)
                turn_retry_wait_s += delta
                total_retry_wait_s += delta
                wait_started_at = None

            dt_infer = max(0.0, (time.time() - t0) - turn_retry_wait_s)
            total_infer_s += dt_infer

            # Handle structured provider error returned inside LLMResponse(finish_reason="error")
            if response.finish_reason == "error":
                err_text = response.content or f"{response.error_kind or 'provider_error'} ({response.error_code or ''})"
                print(f"[NANOBOT PROVIDER ERROR] {task_id} turn {api_turns}: {err_text}", flush=True)
                if is_context_window_error(err_text) or response.error_code in ("context_length_exceeded",):
                    acc.termination_reason = "context_window_exhausted"
                else:
                    acc.termination_reason = f"api_error:{response.error_kind or 'provider_error'}"
                    infra_error = True
                    infra_error_detail = err_text
                break

            usage = response.usage
            pt = int(usage.input_tokens) if usage else 0
            ct = int(usage.output_tokens) if usage else 0
            cached = int(usage.cache_read_tokens or 0) if usage else 0
            total_prompt_toks += pt
            total_cached_toks += cached
            total_comp_toks += ct
            peak_context_toks = max(peak_context_toks, pt + ct)

            valid_calls = [tc for tc in response.tool_calls if tc.has_valid_name()] if response.should_execute_tools else []
            openai_tcs = [tc.to_openai_tool_call() for tc in valid_calls] if valid_calls else None

            keep_rc = response.reasoning_content
            keep_tb = response.thinking_blocks
            if cfg.preserve_reasoning_history == "never":
                keep_rc = None
                keep_tb = None

            asst_rec = build_assistant_message(
                response.content,
                tool_calls=openai_tcs,
                reasoning_content=keep_rc,
                thinking_blocks=keep_tb,
            )
            messages.append(asst_rec)

            if not valid_calls:
                try:
                    et = await asyncio.to_thread(
                        env_client.end_turn,
                        had_physical_action=False,
                        request_id=f"{run_uid}-t{api_turns}-end",
                    )
                except Exception as exc:
                    print(f"[ENV ERROR] {task_id} turn {api_turns} /end_turn: {exc}", flush=True)
                    acc.termination_reason = f"env_error:{type(exc).__name__}"
                    infra_error = True
                    infra_error_detail = str(exc)
                    break

                acc.terminated = bool(et.get("terminated", False))
                acc.termination_reason = str(et.get("termination_reason", acc.termination_reason))
                acc.last_sim_time_s = float(et.get("sim_time_s", acc.last_sim_time_s))
                snippet = (response.content or "")[:120]
                print(f"  [T{api_turns:02d}] text-only ({dt_infer:.1f}s, {ct} tok): {snippet}", flush=True)
                trace.append({
                    "turn": api_turns,
                    "finish_reason": response.finish_reason,
                    "infer_s": round(dt_infer, 2),
                    "prompt_tokens": pt,
                    "cached_tokens": cached,
                    "completion_tokens": ct,
                    "reasoning": _extract_reasoning_text(response),
                    "content": response.content or "",
                    "tools": [],
                })
                if not acc.terminated:
                    if cfg.preserve_reasoning_history == "turn":
                        _strip_reasoning_from_messages(messages)
                    messages.append({"role": "user", "content": "No tool was called. Use one of the available tools."})
                continue

            # Execute tool calls strictly sequentially through nanobot's ToolRegistry
            for tc in valid_calls:
                raw_args = tc.arguments
                parse_err: str | None = None
                parsed_args: dict[str, Any] = {}
                if raw_args is None or raw_args == "":
                    parsed_args = {}
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                elif isinstance(raw_args, str):
                    try:
                        decoded = json.loads(raw_args)
                        if not isinstance(decoded, dict):
                            parse_err = f"Tool arguments for '{tc.name}' must be a JSON object, got {type(decoded).__name__}."
                        else:
                            parsed_args = decoded
                    except json.JSONDecodeError as je:
                        parse_err = f"Invalid JSON arguments for '{tc.name}': {je}. Please fix the JSON and retry."
                else:
                    parse_err = f"Tool arguments for '{tc.name}' must be a JSON object."

                if parse_err is not None:
                    err_json = json.dumps({"status": "error", "message": parse_err}, ensure_ascii=False)
                    acc.turn_tools_log.append(
                        {"name": tc.name, "raw_args": str(raw_args)[:200], "result": {"status": "error", "message": parse_err}, "returned_cameras": []}
                    )
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": err_json,
                    })
                    continue

                tool_obj = registry.get(tc.name)
                if tool_obj is None:
                    err_obj = {
                        "status": "error",
                        "message": f"Unknown tool '{tc.name}'. Available tools: {sorted(registry.tool_names)}.",
                    }
                    acc.turn_tools_log.append(
                        {"name": tc.name, "args": parsed_args, "result": err_obj, "returned_cameras": []}
                    )
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": json.dumps(err_obj, ensure_ascii=False),
                    })
                    continue

                # Use nanobot's schema validator before invoking the environment tool
                val_errors = tool_obj.validate_params(parsed_args)
                if val_errors:
                    err_obj = {
                        "status": "error",
                        "message": f"Invalid parameters for '{tc.name}': " + "; ".join(val_errors),
                    }
                    acc.turn_tools_log.append(
                        {"name": tc.name, "args": parsed_args, "result": err_obj, "returned_cameras": []}
                    )
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": json.dumps(err_obj, ensure_ascii=False),
                    })
                    continue

                try:
                    tool_out = await tool_obj.execute(**parsed_args)
                except Exception as exc:
                    print(f"[ENV ERROR] {task_id} turn {api_turns} /tool {tc.name}: {exc}", flush=True)
                    acc.termination_reason = f"env_error:{type(exc).__name__}"
                    infra_error = True
                    infra_error_detail = str(exc)
                    break

                last_entry = acc.turn_tools_log[-1] if acc.turn_tools_log else {}
                print(
                    f"  [T{api_turns:02d}] {tc.name}({json.dumps(parsed_args, ensure_ascii=False)[:100]}) "
                    f"-> {(last_entry.get('result') or {}).get('status')} "
                    f"| imgs={last_entry.get('returned_cameras', [])} "
                    f"| t_sim={acc.last_sim_time_s:.1f}s ({dt_infer:.1f}s infer, pt={pt}, cache={cached})",
                    flush=True,
                )
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": str(tool_out),
                })
                if acc.terminated:
                    break

            if infra_error:
                trace.append({
                    "turn": api_turns,
                    "finish_reason": response.finish_reason,
                    "infer_s": round(dt_infer, 2),
                    "prompt_tokens": pt,
                    "cached_tokens": cached,
                    "completion_tokens": ct,
                    "reasoning": _extract_reasoning_text(response),
                    "content": response.content or "",
                    "tools": acc.turn_tools_log,
                })
                break

            if not acc.terminated:
                try:
                    et = await asyncio.to_thread(
                        env_client.end_turn,
                        had_physical_action=acc.had_physical,
                        request_id=f"{run_uid}-t{api_turns}-end",
                    )
                except Exception as exc:
                    print(f"[ENV ERROR] {task_id} turn {api_turns} /end_turn: {exc}", flush=True)
                    acc.termination_reason = f"env_error:{type(exc).__name__}"
                    infra_error = True
                    infra_error_detail = str(exc)
                    break
                acc.terminated = bool(et.get("terminated", False))
                acc.termination_reason = str(et.get("termination_reason", acc.termination_reason))
                acc.last_sim_time_s = float(et.get("sim_time_s", acc.last_sim_time_s))

            trace.append({
                "turn": api_turns,
                "finish_reason": response.finish_reason,
                "infer_s": round(dt_infer, 2),
                "prompt_tokens": pt,
                "cached_tokens": cached,
                "completion_tokens": ct,
                "reasoning": _extract_reasoning_text(response),
                "content": response.content or "",
                "tools": acc.turn_tools_log,
            })

            # ONLY attach camera images when the Agent explicitly called observe()!
            if acc.latest_obs_imgs and not acc.terminated:
                if cfg.preserve_reasoning_history == "turn":
                    _strip_reasoning_from_messages(messages)
                messages.append(make_obs_image_message(acc.latest_obs_imgs))
    finally:
        close_fn = getattr(provider, "close", None)
        if callable(close_fn):
            try:
                maybe_coro = close_fn()
                if asyncio.iscoroutine(maybe_coro):
                    await maybe_coro
            except Exception:
                pass

    t_wall_s = max(0.0, (time.time() - t_wall_start) - total_retry_wait_s)
    cache_rate = (total_cached_toks / total_prompt_toks) if total_prompt_toks > 0 else 0.0
    agent_meta = {
        "harness": "nanobot-ai",
        "track": track,
        "nanobot_version": getattr(nb["nanobot"], "__version__", "unknown"),
        "provider": getattr(provider, "provider_name", cfg.provider_name or "custom"),
        "model": resolved_model,
        "exposed_tools": sorted(registry.tool_names),
        "max_output_override": cfg.max_tokens,
        "keep_image_turns": cfg.keep_image_turns,
        "preserve_reasoning_history": cfg.preserve_reasoning_history,
        "reasoning_effort": cfg.reasoning_effort,
        "api_turns": api_turns,
        "T_infer_s": round(total_infer_s, 2),
        "T_retry_wait_s": round(total_retry_wait_s, 2),
        "T_wall_s": round(t_wall_s, 2),
        "prompt_tokens": total_prompt_toks,
        "cached_tokens": total_cached_toks,
        "cache_hit_rate": round(cache_rate, 4),
        "uncached_prompt_tokens": max(0, total_prompt_toks - total_cached_toks),
        "completion_tokens": total_comp_toks,
        "peak_context_tokens": peak_context_toks,
        "client_termination_reason": acc.termination_reason,
    }

    def _write_trace_out(record: dict[str, Any]) -> None:
        if not cfg.trace_out:
            return
        dst = Path(cfg.trace_out)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(dst)

    if infra_error:
        interrupted = {
            "status": "infra_interrupted",
            "task_id": task_id,
            "seed": seed,
            "termination_reason": acc.termination_reason,
            "error": infra_error_detail,
            "finalized": False,
            "agent": agent_meta,
            "trace": trace,
        }
        _write_trace_out(interrupted)
        if cfg.local_out_dir:
            out_dir = Path(cfg.local_out_dir) / f"{task_id}_seed{seed}"
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "interrupted.json").write_text(json.dumps(interrupted, indent=2, ensure_ascii=False))
        print(
            f"[NANOBOT INTERRUPTED] {task_id} seed={seed} | Reason={acc.termination_reason} "
            f"| /finalize NOT called (live env server preserved); exit={EXIT_INFRA_ERROR}",
            flush=True,
        )
        return interrupted

    if cfg.no_finalize:
        unfinalized = {
            "status": "completed_unfinalized",
            "task_id": task_id,
            "seed": seed,
            "action_mode": action_mode,
            "termination_reason": acc.termination_reason,
            "finalized": False,
            "agent": agent_meta,
            "trace": trace,
        }
        _write_trace_out(unfinalized)
        if cfg.local_out_dir:
            out_dir = Path(cfg.local_out_dir) / f"{task_id}_seed{seed}"
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "agent_trace.json").write_text(json.dumps(unfinalized, indent=2, ensure_ascii=False))
        print(
            f"[NANOBOT FINISHED] {task_id} seed={seed} | Turns={api_turns} T_infer={total_infer_s:.1f}s "
            f"T_wall={t_wall_s:.1f}s Tok={total_prompt_toks}/{total_comp_toks} Reason={acc.termination_reason} "
            f"(deferred /finalize to external verifier)",
            flush=True,
        )
        return unfinalized

    fin = await asyncio.to_thread(env_client.finalize, agent_meta=agent_meta, trace=trace)
    summary = fin["summary"]
    _write_trace_out({"status": "finalized", "summary": summary, "agent": agent_meta, "trace": trace})

    if cfg.local_out_dir:
        out_dir = Path(cfg.local_out_dir) / f"{task_id}_seed{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        (out_dir / "episode_log.json").write_text(
            json.dumps({"summary": summary, "trace": trace}, indent=2, ensure_ascii=False)
        )

    percent = f"{summary['recovered'] / summary['K_total']:.0%}" if summary["K_total"] else "empty"
    print(
        f"[NANOBOT DONE] {task_id} seed={seed} | Outcome={summary['outcome']} "
        f"B={summary['B_success']} W={summary['W_world_complete']} "
        f"Targets={summary['recovered']}/{summary['K_total']} ({percent}) "
        f"Spill={summary['spill_ratio']:.1%} | T_sim={summary['sim_time_s']}s T_infer={total_infer_s:.1f}s "
        f"T_wall={t_wall_s:.1f}s Turns={api_turns} Obs={summary['observe_calls']} Act={summary['action_calls']} "
        f"Tok={total_prompt_toks}/{total_comp_toks} (cache={cache_rate:.0%}) Reason={summary['termination_reason']}",
        flush=True,
    )
    return summary


def build_cli_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run RoboRookie Agent via `nanobot-ai` (strict benchmark interface only)"
    )
    p.add_argument("--env_url", required=True, help="Base URL of RoboRookie HTTP env_server (e.g. http://127.0.0.1:18900)")
    p.add_argument("--nanobot_config", default="", help="Optional path to nanobot config.json (defaults to ~/.nanobot/config.json when --api_base/--provider omitted).")
    p.add_argument("--preset", default="", help="Named model preset from nanobot config.json.")
    p.add_argument("--provider", default="", help="Direct nanobot provider spec name (e.g. openai, anthropic, gemini, dashscope, deepseek, moonshot, openrouter, vllm).")
    p.add_argument("--api_base", default="", help="Optional API base URL for direct provider mode.")
    p.add_argument("--api_key", default=os.environ.get("VLM_API_KEY", ""), help="API key (falls back to provider env vars or nanobot config).")
    p.add_argument("--model", default="", help="Model name override.")
    p.add_argument("--proxy", default=None, help="Optional HTTP/SOCKS proxy URL.")
    p.add_argument("--max_calls", type=int, default=None, help="Optional client-side safety turn cap (None = unbounded).")
    p.add_argument("--max_wall_s", type=float, default=None, help="Optional client-side wall-clock cap in seconds (invisible to Agent).")
    p.add_argument("--max_tokens", type=int, default=None, help="Optional per-reply max_tokens override.")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--reasoning_effort", default="", help="Optional reasoning effort (e.g. low, medium, high).")
    p.add_argument(
        "--preserve_reasoning_history",
        choices=["provider_default", "never", "turn", "always"],
        default="provider_default",
        help="Control multi-turn reasoning history retention (default: let nanobot provider handle natively).",
    )
    p.add_argument("--keep_image_turns", type=int, default=0, help="0 = keep all images for prefix caching; >0 = rolling window.")
    p.add_argument("--retry_mode", default="standard", help="nanobot provider retry mode (default: standard).")
    p.add_argument("--wait_env_s", type=float, default=180.0)
    p.add_argument("--expect_task", default="", help="Wait until /health reports this task_id before starting.")
    p.add_argument(
        "--env_idempotent_retries",
        type=int,
        default=1,
        help="Attempts for /tool and /end_turn (default 1 = no blind retries; all requests carry request_id).",
    )
    p.add_argument("--local_out_dir", default="", help="Optional local directory to also save summary.json and episode_log.json.")
    p.add_argument("--no_finalize", action="store_true", help="Exit without calling POST /finalize (for container-isolated Harbor verifier grading).")
    p.add_argument("--trace_out", default="", help="Optional JSON file path to persist agent metadata and turn trace.")
    return p


def cli_main(argv: list[str] | None = None) -> int:
    args = build_cli_parser().parse_args(argv)
    cfg = NanobotEpisodeConfig(
        env_url=args.env_url,
        model=args.model or None,
        provider_name=args.provider or None,
        api_base=args.api_base or None,
        api_key=args.api_key or None,
        nanobot_config=args.nanobot_config or None,
        preset_name=args.preset or None,
        max_calls=args.max_calls,
        max_wall_s=args.max_wall_s,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        reasoning_effort=args.reasoning_effort,
        preserve_reasoning_history=args.preserve_reasoning_history,
        keep_image_turns=args.keep_image_turns,
        retry_mode=args.retry_mode,
        wait_env_s=args.wait_env_s,
        expect_task=args.expect_task,
        env_idempotent_retries=args.env_idempotent_retries,
        local_out_dir=args.local_out_dir,
        proxy=args.proxy,
        no_finalize=args.no_finalize,
        trace_out=args.trace_out,
    )
    res = asyncio.run(run_nanobot_episode(cfg))
    if res.get("status") == "infra_interrupted":
        return EXIT_INFRA_ERROR
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
