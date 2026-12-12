"""Native Harbor 0.28.0 BaseAgent running RoboRookie's isolated `nanobot-ai` harness.

Invokes ``python3 -m roborookie.nanobot_harness`` inside the isolated ``main`` container
(supporting OpenAI, Anthropic, Gemini, DeepSeek, Qwen, OpenRouter, Bedrock,
vLLM, and any custom OpenAI-compatible endpoint via ``nanobot-ai``).

Key properties:
  - Container-hard isolation: ``main`` holds ONLY ``protocol.py`` and ``nanobot_harness.py``
    (zero scenes, assets, or verifier) and talks to ``http://sim:18900`` with ``--no_finalize``.
    Harbor's ``separate`` verifier triggers ``POST http://127.0.0.1:18900/finalize`` inside
    ``sim`` after agent exit.
  - Fault isolation: ``EXIT_INFRA_ERROR=75`` maps to Harbor's retryable
    ``NetworkConnectionError`` so transient API/network failures are retried rather than
    scored as ``FAIL``.
  - Native ATIF v1.6 export: converts ``roborookie_trace.json`` into ``trajectory.json``
    so ``harbor view`` and ``harbor analyze`` work out of the box.
"""
from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any, ClassVar

try:
    from typing import override
except ImportError:  # Python 3.11 compatibility
    def override(func):  # type: ignore[misc]
        return func

from harbor.agents.agent_auth_resolution import ModelConnectionSpec
from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import NetworkConnectionError
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.model_api_format import ModelApiFormat

from roborookie.protocol import EXIT_INFRA_ERROR

_FORMAT_TO_NANOBOT_PROVIDER: dict[ModelApiFormat, str] = {
    ModelApiFormat.OPENAI_CHAT_COMPLETIONS: "openai",
    ModelApiFormat.OPENAI_RESPONSES: "openai",
    ModelApiFormat.ANTHROPIC_MESSAGES: "anthropic",
    ModelApiFormat.GOOGLE_GENERATE_CONTENT: "gemini",
    ModelApiFormat.BEDROCK_CONVERSE: "bedrock",
}


def trace_record_to_atif(record: dict[str, Any], *, trial_id: str = "") -> dict[str, Any]:
    """Convert RoboRookie ``roborookie_trace.json`` into strict Harbor ATIF v1.6 ``trajectory.json``."""
    agent_meta = record.get("agent") or {}
    model_name = str(agent_meta.get("model") or "")
    trace = record.get("trace") or []
    steps: list[dict[str, Any]] = []
    for entry in trace:
        turn = int(entry.get("turn", len(steps) + 1))
        tool_calls = []
        obs_results = []
        for idx, t in enumerate(entry.get("tools") or []):
            cid = f"call_{turn}_{idx}"
            tool_calls.append(
                {
                    "tool_call_id": cid,
                    "function_name": str(t.get("name", "")),
                    "arguments": t.get("args") if isinstance(t.get("args"), dict) else {},
                }
            )
            if "result" in t:
                obs_results.append(
                    {
                        "source_call_id": cid,
                        "content": json.dumps(t["result"], ensure_ascii=False),
                    }
                )
        metrics: dict[str, Any] = {}
        for k in ("prompt_tokens", "completion_tokens", "cached_tokens"):
            if entry.get(k) is not None:
                metrics[k] = int(entry[k])
        metrics_extra: dict[str, Any] = {}
        if entry.get("infer_s") is not None:
            metrics_extra["infer_s"] = float(entry["infer_s"])
        if entry.get("reasoning_tokens") is not None:
            metrics_extra["reasoning_tokens"] = int(entry["reasoning_tokens"])
        if metrics_extra:
            metrics["extra"] = metrics_extra

        step: dict[str, Any] = {
            "step_id": turn,
            "source": "agent",
            "message": entry.get("content") or "",
        }
        if model_name:
            step["model_name"] = model_name
        if metrics:
            step["metrics"] = metrics
        if tool_calls:
            step["tool_calls"] = tool_calls
        if obs_results:
            step["observation"] = {"results": obs_results}
        if entry.get("reasoning"):
            step["reasoning_content"] = entry["reasoning"]
        steps.append(step)

    pt = int(agent_meta.get("prompt_tokens") or 0)
    ct = int(agent_meta.get("completion_tokens") or 0)
    final_extra: dict[str, Any] = {
        k: v
        for k, v in {
            "infer_time_s": agent_meta.get("T_infer_s"),
            "wall_time_s": agent_meta.get("T_wall_s"),
            "peak_context_tokens": agent_meta.get("peak_context_tokens"),
            "reasoning_tokens": agent_meta.get("reasoning_tokens"),
            "client_termination_reason": agent_meta.get("client_termination_reason"),
        }.items()
        if v is not None
    }
    final_metrics: dict[str, Any] = {
        "total_prompt_tokens": pt,
        "total_completion_tokens": ct,
        "total_steps": int(agent_meta.get("api_turns") or len(steps)),
    }
    if agent_meta.get("cached_tokens") is not None:
        final_metrics["total_cached_tokens"] = int(agent_meta["cached_tokens"])
    if final_extra:
        final_metrics["extra"] = final_extra

    agent_info: dict[str, Any] = {
        "name": f"roborookie-{agent_meta.get('harness', 'nanobot-ai')}",
        "version": str(agent_meta.get("nanobot_version") or "1.0"),
    }
    if model_name:
        agent_info["model_name"] = model_name
    return {
        "schema_version": "ATIF-v1.6",
        "session_id": trial_id or "roborookie-session",
        "agent": agent_info,
        "steps": steps,
        "final_metrics": final_metrics,
    }


class RoboRookieHarborOptions(AgentOptions):
    env_url: str = "http://sim:18900"
    provider: str = ""
    temperature: float | None = None
    max_tokens: int | None = None
    max_calls: int | None = None
    keep_image_turns: int = 0
    reasoning_effort: str = ""
    preserve_reasoning_history: str = ""
    retry_mode: str = "standard"
    api_timeout_s: float = 600.0
    env_idempotent_retries: int = 2
    wait_env_s: float = 180.0
    client_root: str = "/opt/roborookie-client"


class RoboRookieHarborAgent(BaseAgent):
    """Harbor 0.28.0 BaseAgent running RoboRookie's isolated ``nanobot-ai`` harness."""

    options_model = RoboRookieHarborOptions
    options: RoboRookieHarborOptions

    capabilities: ClassVar[AgentCapabilities] = AgentCapabilities(
        base_url=True,
        atif=True,
        mcp_servers=False,
        reasoning_effort=True,
    )
    MODEL_CONNECTION: ClassVar[ModelConnectionSpec] = ModelConnectionSpec(
        default_provider="openai",
        supported_api_formats=list(ModelApiFormat),
    )

    @staticmethod
    @override
    def name() -> str:
        return "roborookie-nanobot"

    @override
    def version(self) -> str | None:
        return "1.0"

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        return None

    def _resolve_provider_name(self, access: Any) -> str:
        if self.options.provider:
            return self.options.provider
        for fmt in (
            getattr(access, "api_format", None),
            getattr(access, "model_api_format", None),
            getattr(self, "_model_api_format", None),
            getattr(self, "model_api_format", None),
        ):
            if isinstance(fmt, ModelApiFormat) and fmt in _FORMAT_TO_NANOBOT_PROVIDER:
                return _FORMAT_TO_NANOBOT_PROVIDER[fmt]
            if isinstance(fmt, str):
                try:
                    return _FORMAT_TO_NANOBOT_PROVIDER[ModelApiFormat(fmt)]
                except ValueError:
                    pass
        provider = str(getattr(access, "provider", "") or "")
        if provider and provider != "harbor-skip-parsing":
            return provider
        return "openai"

    @override
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        if not self.model_name:
            raise ValueError("RoboRookieHarborAgent requires --model")

        access = self.model_connection
        api_base = self._execution_base_url or access.resolved_base_url or ""
        api_key = access.api_key or ""
        model_id = access.model_id or self.model_name
        provider_name = self._resolve_provider_name(access)
        remote_trace = (self.environment_logs_dir / "roborookie_trace.json").as_posix()

        cmd: list[str] = [
            "python3",
            "-u",
            "-m",
            "roborookie.nanobot_harness",
            "--env_url",
            self.options.env_url,
            "--model",
            model_id,
            "--provider",
            provider_name,
            "--keep_image_turns",
            str(self.options.keep_image_turns),
            "--retry_mode",
            self.options.retry_mode,
            "--wait_env_s",
            str(self.options.wait_env_s),
            "--env_idempotent_retries",
            str(self.options.env_idempotent_retries),
            "--no_finalize",
            "--trace_out",
            remote_trace,
        ]
        if api_base:
            cmd += ["--api_base", api_base]
        if self.options.preserve_reasoning_history:
            cmd += ["--preserve_reasoning_history", self.options.preserve_reasoning_history]
        if self.options.temperature is not None:
            cmd += ["--temperature", str(self.options.temperature)]
        if self.options.max_tokens is not None:
            cmd += ["--max_tokens", str(self.options.max_tokens)]
        if self.options.max_calls is not None:
            cmd += ["--max_calls", str(self.options.max_calls)]
        if self.options.reasoning_effort:
            cmd += ["--reasoning_effort", self.options.reasoning_effort]

        env = {
            "PYTHONPATH": self.options.client_root,
            "VLM_API_KEY": api_key,
            "OPENAI_API_KEY": api_key,
            "ANTHROPIC_API_KEY": api_key,
            "GEMINI_API_KEY": api_key,
            "NANOBOT_OPENAI_COMPAT_TIMEOUT_S": str(self.options.api_timeout_s),
            "PYTHONUNBUFFERED": "1",
        }
        trial_id = self.logs_dir.parent.name if self.logs_dir else ""

        async def _export_atif_and_context() -> None:
            local_trace = self.logs_dir / "roborookie_trace.json"
            if not local_trace.is_file():
                try:
                    local_trace.parent.mkdir(parents=True, exist_ok=True)
                    await environment.download_file(remote_trace, local_trace)
                except Exception:
                    return
            if not local_trace.is_file():
                return
            try:
                record = json.loads(local_trace.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return
            atif = trace_record_to_atif(record, trial_id=trial_id)
            traj_path = self.logs_dir / "trajectory.json"
            traj_path.write_text(json.dumps(atif, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            agent_meta = record.get("agent") or {}
            context.n_input_tokens = agent_meta.get("prompt_tokens")
            context.n_cache_tokens = agent_meta.get("cached_tokens")
            context.n_output_tokens = agent_meta.get("completion_tokens")
            context.metadata = {
                "harness": agent_meta.get("harness", "nanobot-ai"),
                "track": agent_meta.get("track"),
                "provider": provider_name,
                "model": model_id,
                "trial_id": trial_id or None,
                "api_turns": agent_meta.get("api_turns"),
                "T_infer_s": agent_meta.get("T_infer_s"),
                "T_wall_s": agent_meta.get("T_wall_s"),
                "reasoning_tokens": agent_meta.get("reasoning_tokens"),
                "peak_context_tokens": agent_meta.get("peak_context_tokens"),
                "client_termination_reason": agent_meta.get("client_termination_reason"),
            }

        try:
            res = await environment.exec(" ".join(shlex.quote(c) for c in cmd), env=env)
            if self.logs_dir:
                self.logs_dir.mkdir(parents=True, exist_ok=True)
                if res.stdout:
                    (self.logs_dir / "agent_stdout.log").write_text(res.stdout, encoding="utf-8")
                if res.stderr:
                    (self.logs_dir / "agent_stderr.log").write_text(res.stderr, encoding="utf-8")
            if res.return_code == EXIT_INFRA_ERROR:
                raise NetworkConnectionError(
                    f"RoboRookie nanobot agent exited with EXIT_INFRA_ERROR (75): {res.stderr or res.stdout}"
                )
            if res.return_code != 0:
                raise RuntimeError(
                    f"RoboRookie nanobot agent exited with code {res.return_code}: {res.stderr or res.stdout}"
                )
        finally:
            await _export_atif_and_context()
