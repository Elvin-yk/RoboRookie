#!/usr/bin/env python3
"""Lightweight Pure-Python OpenAI-Compatible VLM Agent Client for RoboRookie.

Zero Isaac Sim / GPU / third-party dependencies — connects over HTTP to a decoupled
`roborookie/env_server.py` instance and any OpenAI-compatible multimodal endpoint
(e.g. local vLLM, OpenAI/Claude/Gemini gateways).

For multi-provider evaluation via `pip install nanobot-ai` (OpenAI, Anthropic, Gemini,
Qwen, DeepSeek, OpenRouter, Azure, Bedrock, vLLM, OAuth), prefer
`scripts/run_nanobot_agent.py`.

Canonical 3-Track Agent-First Protocol:
  - Track-scoped perception & tools (`standard`, `depth_3d`, `privileged`).
  - Active Perception: reset() and physical actions NEVER push camera images automatically;
    the Agent must explicitly invoke observe() whenever it wants camera images or proprioception.
  - Minimal Atomic Action Space: `observe`, `move_arm` (or `set_joints`), `done` (+ track tool if applicable).
  - Unbounded by default: NO budget/remaining limits are ever shown to the Agent.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from roborookie.protocol import (  # noqa: E402
    EXIT_INFRA_ERROR,
    RoboRookieEnvClient,
    get_prompt_and_tools,
    http_json,
    is_context_window_error,
    make_obs_image_message,
    normalize_track,
    prune_old_images,
)

_AUTO_REASONING_HINTS = ("qwen", "deepseek", "kimi", "mimo", "qwq", "r1", "thinking", "reason")


def _should_preserve_reasoning(mode: str, model: str, api_base: str) -> bool:
    """Decide whether to retain `reasoning_content` in assistant history (Issue #10)."""
    if mode == "never":
        return False
    if mode in ("always", "turn"):
        return True
    # mode == "auto": loopback/self-hosted servers or known reasoning model families
    host = (urlsplit(api_base).hostname or "").lower()
    if host in ("localhost", "127.0.0.1", "::1"):
        return True
    low = (model or "").lower()
    return any(tok in low for tok in _AUTO_REASONING_HINTS)


def _strip_prior_reasoning_before_new_user_turn(messages: list[dict[str, Any]]) -> None:
    """In `turn` mode, drop reasoning_content from earlier turns once a new user prompt starts."""
    for m in messages:
        if m.get("role") == "assistant" and "reasoning_content" in m:
            m.pop("reasoning_content", None)


def _model_window(config_path: str, api_base: str, model: str, headers: dict) -> int | None:
    """Read a local vLLM deployment's window and check it against the checkpoint."""
    loopback = urlsplit(api_base).hostname in ("localhost", "127.0.0.1", "::1")
    if not loopback and not config_path:
        return None
    try:
        models = http_json(api_base.rstrip("/") + "/models", headers=headers, timeout=15.0, retries=1)
    except (OSError, RuntimeError):
        if config_path:
            raise
        return None  # Some hosted-model proxies do not expose a models endpoint.
    record = next((m for m in models.get("data", []) if m.get("id") == model), {})
    served = record.get("max_model_len")
    root = Path(record.get("root") or "")
    if not config_path and loopback and root.is_absolute() and (root / "config.json").is_file():
        config_path = str(root / "config.json")
    expected = None
    if config_path:
        cfg = json.loads(Path(config_path).read_text())
        expected = int(cfg.get("text_config", cfg)["max_position_embeddings"])
    if expected is not None and served is not None and served != expected:
        raise ValueError(
            f"{model}: checkpoint context={expected}, server max_model_len={served}. "
            "Use a deployment serving the native context before starting an episode."
        )
    return served


def run_episode(args: argparse.Namespace) -> dict[str, Any]:
    api_key = "" if (not args.api_key or args.api_key == "EMPTY") else str(args.api_key)
    vlm_headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    window = _model_window(args.model_config, args.api_base, args.model, vlm_headers)
    env_client = RoboRookieEnvClient(args.env_url, env_retries=getattr(args, "env_idempotent_retries", 1))
    env_client.wait_ready(wait_s=args.wait_env_s, expect_task=args.expect_task)
    reset_res = env_client.reset()
    task_id = reset_res["task_id"]
    seed = reset_res["seed"]
    action_mode = reset_res.get("action_mode", "ee_pose")
    track = normalize_track(reset_res["track"])
    instruction = reset_res["instruction"]

    sys_prompt, tools = get_prompt_and_tools(action_mode, track=track)
    vlm_url = args.api_base.rstrip("/") + "/chat/completions"
    reasoning_mode = getattr(args, "preserve_reasoning_history", "auto")
    keep_reasoning = _should_preserve_reasoning(reasoning_mode, args.model, args.api_base)

    # Strictly NO automatic images or proprioception on reset!
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": f"Task: {instruction}"},
    ]

    run_uid = uuid4().hex[:8]
    t_wall_start = time.time()
    total_retry_wait_s = 0.0
    api_turns = 0
    total_infer_s = 0.0
    total_prompt_toks = 0
    total_cached_toks = 0
    total_comp_toks = 0
    total_reason_toks = 0
    peak_context_toks = 0
    terminated = False
    infra_error = False
    infra_error_detail = ""
    termination_reason = "running"
    trace: list[dict[str, Any]] = []

    print(
        f"\n========== [ROBOROOKIE AGENT] {task_id} seed={seed} mode={action_mode} track={track} model={args.model} ==========",
        flush=True,
    )

    while not terminated:
        if args.max_calls is not None and api_turns >= args.max_calls:
            termination_reason = "budget_calls_exhausted"
            break
        effective_wall_s = (time.time() - t_wall_start) - total_retry_wait_s
        if args.max_wall_s is not None and effective_wall_s >= args.max_wall_s:
            termination_reason = "budget_wall_time_exhausted"
            print(f"[WALL CAP] {task_id} reached max_wall_s={args.max_wall_s}s after {api_turns} turns; finalizing.", flush=True)
            break

        api_turns += 1
        req_msgs = prune_old_images(messages, args.keep_image_turns)
        payload: dict[str, Any] = {
            "model": args.model,
            "messages": req_msgs,
            "tools": tools,
            "tool_choice": "auto",
        }
        if args.max_tokens is not None:
            payload["max_tokens"] = args.max_tokens
        if args.temperature is not None:
            payload["temperature"] = args.temperature
        if args.reasoning_effort:
            payload["reasoning_effort"] = args.reasoning_effort

        turn_retry_wait_s = 0.0

        def _record_retry_wait(wait_s: float) -> None:
            nonlocal turn_retry_wait_s, total_retry_wait_s
            turn_retry_wait_s += wait_s
            total_retry_wait_s += wait_s

        t0 = time.time()
        timeout = args.api_timeout_s
        retries = max(1, int(getattr(args, "api_retries", 3)))
        if args.max_wall_s is not None:
            remaining = max(0.001, args.max_wall_s - ((t0 - t_wall_start) - total_retry_wait_s))
            timeout = min(timeout, remaining) if timeout is not None else remaining
        try:
            resp = http_json(
                vlm_url,
                payload=payload,
                headers=vlm_headers,
                timeout=timeout,
                retries=retries,
                on_retry_wait=_record_retry_wait,
            )
        except Exception as e:
            dt_err = max(0.0, (time.time() - t0) - turn_retry_wait_s)
            total_infer_s += dt_err
            print(f"[API ERROR] {task_id} turn {api_turns}: {e}", flush=True)
            if is_context_window_error(str(e)):
                termination_reason = "context_window_exhausted"
            else:
                # Issue #6: Do NOT overwrite api_error with budget_wall_time_exhausted and do NOT call /finalize!
                termination_reason = f"api_error:{type(e).__name__}"
                infra_error = True
                infra_error_detail = str(e)
            break
        dt_infer = max(0.0, (time.time() - t0) - turn_retry_wait_s)
        total_infer_s += dt_infer

        usage = resp.get("usage") or {}
        pt = int(usage.get("prompt_tokens", 0))
        ct = int(usage.get("completion_tokens", 0))
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        rt = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
        total_prompt_toks += pt
        total_cached_toks += cached
        total_comp_toks += ct
        total_reason_toks += rt
        peak_context_toks = max(peak_context_toks, pt + ct)

        finish_reason = resp["choices"][0].get("finish_reason")
        msg = resp["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
        tool_calls = msg.get("tool_calls") or []

        asst_rec: dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning and keep_reasoning:
            asst_rec["reasoning_content"] = reasoning
        if tool_calls:
            asst_rec["tool_calls"] = tool_calls
        messages.append(asst_rec)

        if not tool_calls:
            try:
                et = env_client.end_turn(
                    had_physical_action=False,
                    request_id=f"{run_uid}-t{api_turns}-end",
                )
            except Exception as e:
                print(f"[ENV ERROR] {task_id} turn {api_turns} /end_turn: {e}", flush=True)
                termination_reason = f"env_error:{type(e).__name__}"
                infra_error = True
                infra_error_detail = str(e)
                break
            terminated = bool(et.get("terminated", False))
            termination_reason = str(et.get("termination_reason", termination_reason))
            print(f"  [T{api_turns:02d}] text-only ({dt_infer:.1f}s, {ct} tok): {content[:120]}", flush=True)
            trace.append({
                "turn": api_turns, "finish_reason": finish_reason, "infer_s": round(dt_infer, 2),
                "prompt_tokens": pt, "cached_tokens": cached, "completion_tokens": ct, "reasoning_tokens": rt,
                "content": content[:400], "tools": [],
            })
            if not terminated and finish_reason == "length" and window and pt + ct >= window:
                termination_reason = "context_window_exhausted"
                break
            if not terminated:
                if reasoning_mode == "turn":
                    _strip_prior_reasoning_before_new_user_turn(messages)
                messages.append({"role": "user", "content": "No tool was called. Use one of the available tools."})
            continue

        turn_tools_log = []
        had_physical = False
        latest_obs_imgs: dict[str, str] = {}
        for tc_idx, tc in enumerate(tool_calls):
            fn = tc["function"]["name"]
            tc_id = tc.get("id", f"call_{api_turns}_{tc_idx}")
            raw_args = tc["function"].get("arguments")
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
                        parse_err = f"Tool arguments for '{fn}' must be a JSON object, got {type(decoded).__name__}."
                    else:
                        parsed_args = decoded
                except json.JSONDecodeError as je:
                    # Issue #9: Do NOT silently coerce malformed JSON into {} (which could mis-trigger done()).
                    parse_err = f"Invalid JSON arguments for '{fn}': {je}. Please fix the JSON and call '{fn}' again."
            else:
                parse_err = f"Tool arguments for '{fn}' must be a JSON object."

            if parse_err is not None:
                res = {"status": "error", "message": parse_err}
                turn_tools_log.append({"name": fn, "raw_args": str(raw_args)[:200], "result": res, "returned_cameras": []})
                print(f"  [T{api_turns:02d}] {fn}(<invalid JSON>) -> error: {parse_err}", flush=True)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": json.dumps(res, ensure_ascii=False),
                })
                continue

            req_id = f"{run_uid}-t{api_turns}-c{tc_idx}-{tc_id}"
            try:
                tool_resp = env_client.call_tool(fn, parsed_args, request_id=req_id)
            except Exception as e:
                print(f"[ENV ERROR] {task_id} turn {api_turns} /tool {fn}: {e}", flush=True)
                termination_reason = f"env_error:{type(e).__name__}"
                infra_error = True
                infra_error_detail = str(e)
                break

            res = tool_resp.get("result") or {}
            imgs_b64 = tool_resp.get("images_b64") or {}
            terminated = bool(tool_resp.get("terminated", False))
            termination_reason = str(tool_resp.get("termination_reason", termination_reason))
            t_sim = tool_resp.get("sim_time_s", 0.0)

            if fn in ("move_arm", "set_joints") and res.get("moved"):
                had_physical = True
            if imgs_b64:
                latest_obs_imgs.update(imgs_b64)

            turn_tools_log.append({"name": fn, "args": parsed_args, "result": res, "returned_cameras": list(imgs_b64.keys())})
            print(
                f"  [T{api_turns:02d}] {fn}({json.dumps(parsed_args, ensure_ascii=False)[:100]}) "
                f"-> {res.get('status')} | imgs={list(imgs_b64.keys())} | t_sim={t_sim:.1f}s ({dt_infer:.1f}s infer, pt={pt}, cache={cached})",
                flush=True,
            )
            messages.append({
                "role": "tool",
                "tool_call_id": tc_id,
                "content": json.dumps(res, ensure_ascii=False),
            })
            if terminated:
                break

        if infra_error:
            trace.append({
                "turn": api_turns, "finish_reason": finish_reason, "infer_s": round(dt_infer, 2),
                "prompt_tokens": pt, "cached_tokens": cached, "completion_tokens": ct, "reasoning_tokens": rt,
                "reasoning": reasoning[:500], "content": content[:300], "tools": turn_tools_log,
            })
            break

        if not terminated:
            try:
                et = env_client.end_turn(
                    had_physical_action=had_physical,
                    request_id=f"{run_uid}-t{api_turns}-end",
                )
            except Exception as e:
                print(f"[ENV ERROR] {task_id} turn {api_turns} /end_turn: {e}", flush=True)
                termination_reason = f"env_error:{type(e).__name__}"
                infra_error = True
                infra_error_detail = str(e)
                break
            terminated = bool(et.get("terminated", False))
            termination_reason = str(et.get("termination_reason", termination_reason))

        trace.append({
            "turn": api_turns,
            "finish_reason": finish_reason,
            "infer_s": round(dt_infer, 2),
            "prompt_tokens": pt,
            "cached_tokens": cached,
            "completion_tokens": ct,
            "reasoning_tokens": rt,
            "reasoning": reasoning[:500],
            "content": content[:300],
            "tools": turn_tools_log,
        })

        # ONLY attach camera images if the Agent explicitly called observe()!
        if latest_obs_imgs and not terminated:
            if reasoning_mode == "turn":
                _strip_prior_reasoning_before_new_user_turn(messages)
            messages.append(make_obs_image_message(latest_obs_imgs))

    t_wall_s = max(0.0, (time.time() - t_wall_start) - total_retry_wait_s)
    cache_rate = (total_cached_toks / total_prompt_toks) if total_prompt_toks > 0 else 0.0
    agent_meta = {
        "harness": "run_vlm_agent",
        "track": track,
        "model": args.model,
        "served_context_tokens": window,
        "max_output_override": args.max_tokens,
        "keep_image_turns": args.keep_image_turns,
        "preserve_reasoning_history": reasoning_mode,
        "api_base": args.api_base,
        "reasoning_effort": args.reasoning_effort,
        "api_turns": api_turns,
        "T_infer_s": round(total_infer_s, 2),
        "T_retry_wait_s": round(total_retry_wait_s, 2),
        "T_wall_s": round(t_wall_s, 2),
        "prompt_tokens": total_prompt_toks,
        "cached_tokens": total_cached_toks,
        "cache_hit_rate": round(cache_rate, 4),
        "uncached_prompt_tokens": max(0, total_prompt_toks - total_cached_toks),
        "completion_tokens": total_comp_toks,
        "reasoning_tokens": total_reason_toks,
        "peak_context_tokens": peak_context_toks,
        "client_termination_reason": termination_reason,
    }

    # Issue #6: On infrastructure / transient network error, DO NOT call /finalize
    # (preserves live simulation server and prevents false FAIL pollution on the leaderboard).
    if infra_error:
        interrupted_record = {
            "status": "infra_interrupted",
            "task_id": task_id,
            "seed": seed,
            "termination_reason": termination_reason,
            "error": infra_error_detail,
            "finalized": False,
            "agent": agent_meta,
            "trace": trace,
        }
        if args.local_out_dir:
            out_dir = Path(args.local_out_dir) / f"{task_id}_seed{seed}"
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "interrupted.json").write_text(json.dumps(interrupted_record, indent=2, ensure_ascii=False))
        print(
            f"[AGENT INTERRUPTED] {task_id} seed={seed} | Reason={termination_reason} "
            f"| /finalize NOT called (live env server preserved); exit={EXIT_INFRA_ERROR}",
            flush=True,
        )
        return interrupted_record

    fin = env_client.finalize(agent_meta=agent_meta, trace=trace)
    summary = fin["summary"]

    if args.local_out_dir:
        out_dir = Path(args.local_out_dir) / f"{task_id}_seed{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        (out_dir / "episode_log.json").write_text(json.dumps({"summary": summary, "trace": trace}, indent=2, ensure_ascii=False))

    percent = f"{summary['recovered'] / summary['K_total']:.0%}" if summary["K_total"] else "empty"
    print(
        f"[AGENT DONE] {task_id} seed={seed} | Outcome={summary['outcome']} "
        f"B={summary['B_success']} W={summary['W_world_complete']} "
        f"Targets={summary['recovered']}/{summary['K_total']} ({percent}) "
        f"Spill={summary['spill_ratio']:.1%} | T_sim={summary['sim_time_s']}s T_infer={total_infer_s:.1f}s "
        f"T_wall={t_wall_s:.1f}s Turns={api_turns} Obs={summary['observe_calls']} Act={summary['action_calls']} "
        f"Tok={total_prompt_toks}/{total_comp_toks} (cache={cache_rate:.0%}) Reason={summary['termination_reason']}",
        flush=True,
    )
    return summary


def main():
    p = argparse.ArgumentParser(description="Run VLM Agent against RoboRookie HTTP Env Server")
    p.add_argument("--env_url", required=True, help="Base URL of RoboRookie HTTP env_server (e.g. http://127.0.0.1:18900)")
    p.add_argument("--api_base", type=str, default="http://127.0.0.1:18767/v1")
    p.add_argument("--model", type=str, required=True, help="Model ID served by --api_base.")
    p.add_argument("--api_key", type=str, default=os.environ.get("VLM_API_KEY", ""))
    p.add_argument("--max_calls", type=int, default=None, help="Optional client-side safety turn cap (None = unbounded).")
    p.add_argument("--max_wall_s", type=float, default=None, help="Optional client-side wall-clock safety cap in seconds (None = unbounded, invisible to Agent).")
    p.add_argument("--model_config", default="", help="For local checkpoints, verify the served window against this config.json before reset.")
    p.add_argument("--max_tokens", type=int, help="Explicit per-reply override for diagnostics; omitted for benchmark runs.")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--reasoning_effort", type=str, default="")
    p.add_argument(
        "--preserve_reasoning_history",
        choices=["auto", "never", "turn", "always"],
        default="auto",
        help="Control multi-turn reasoning_content history passback (default: auto).",
    )
    p.add_argument("--keep_image_turns", type=int, default=0, help="0 = keep all images for prefix caching; >0 = rolling window.")
    p.add_argument("--wait_env_s", type=float, default=180.0)
    p.add_argument("--expect_task", type=str, default="", help="Wait until /health reports this task_id before starting.")
    p.add_argument("--api_timeout_s", type=float, help="Optional transport timeout for model inference.")
    p.add_argument("--api_retries", type=int, default=3, help="Transient retries for stateless LLM API calls.")
    p.add_argument(
        "--env_idempotent_retries",
        type=int,
        default=1,
        help="Attempts for /tool and /end_turn (default 1 = no blind retries; all requests carry request_id).",
    )
    p.add_argument("--local_out_dir", type=str, default="")
    args = p.parse_args()
    res = run_episode(args)
    if res.get("status") == "infra_interrupted":
        raise SystemExit(EXIT_INFRA_ERROR)


if __name__ == "__main__":
    main()
