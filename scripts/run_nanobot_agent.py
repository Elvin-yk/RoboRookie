#!/usr/bin/env python3
"""Run a RoboRookie Agent episode via `nanobot-ai` (`uv sync` / `pip install nanobot-ai`).

`nanobot-ai` is used STRICTLY as the Agent/Provider caller (supporting OpenAI,
Anthropic, Gemini, Qwen/DashScope, DeepSeek, OpenRouter, vLLM,
Azure, Bedrock, OAuth, and `~/.nanobot/config.json` presets).

RoboRookie exposes ONLY its fixed track-scoped System Prompt and minimal atomic
tools (`observe`, `move_arm` / `set_joints`, `done`, plus track tool on `depth_3d` / `privileged`),
with ZERO nanobot built-in tools, memory, skills, or workspace prompts loaded.

Examples:
  # 1. Recommended via uv (auto-installs Python >=3.11 & nanobot-ai):
  uv run roborookie-agent --env_url http://127.0.0.1:18900 --model claude-sonnet-4-6

  # 2. Explicit OpenAI-compatible / local vLLM endpoint (no ~/.nanobot/config.json needed):
  uv run roborookie-agent \
    --env_url http://127.0.0.1:18900 \
    --provider vllm --api_base http://127.0.0.1:18767/v1 --model Qwen4-35B-A3B

  # 3. Direct script invocation (pip install nanobot-ai):
  python3 scripts/run_nanobot_agent.py \
    --env_url http://127.0.0.1:18900 --provider anthropic --model claude-opus-4-6
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from roborookie.nanobot_harness import build_cli_parser as build_parser  # noqa: E402,F401
from roborookie.nanobot_harness import cli_main as main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
