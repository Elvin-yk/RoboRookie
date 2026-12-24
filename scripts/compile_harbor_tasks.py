#!/usr/bin/env python3
"""Compile RoboRookie benchmark episodes into native Harbor 0.28.0 task directories and job YAML.

Zero Isaac Sim / PyTorch dependencies — runs in the host Harbor Python 3.12 environment.

Architecture:
  - ``sim`` sidecar runs unmodified ``roborookie/env_server.py`` with ``--loopback_finalize``
    directly on the container main thread (zero MCP shim overhead).
  - ``main`` container holds ONLY the lightweight client image (zero scenes, USD assets, or verifier)
    and cannot reach ``POST /finalize`` (HTTP 403 for non-loopback clients).
  - ``verifier`` runs in Harbor ``separate`` mode: Harbor's ``collect`` hook posts to
    ``http://127.0.0.1:18900/finalize`` inside ``sim``, collects ``summary.json`` + videos/logs,
    and ``tests/test.sh`` writes Harbor's ``/logs/verifier/reward.json``.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import tomli_w
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from roborookie.protocol import (  # noqa: E402
    ALL_EVAL_SEEDS,
    HIGH_PRECISION_EVAL_SEEDS,
    OFFICIAL_EVAL_REPEATS,
    OFFICIAL_EVAL_SEEDS,
    PILOT_MAX_CALLS,
    PILOT_MAX_CONSECUTIVE_NON_PHYSICAL,
    PILOT_MAX_SIM_TIME_S,
    VALID_TRACKS,
    normalize_track,
)

SEARCH_TASKS: tuple[str, ...] = tuple(OFFICIAL_EVAL_SEEDS.keys())
MANIPULATION_TASKS: tuple[str, ...] = tuple(HIGH_PRECISION_EVAL_SEEDS.keys())
ALL_TASKS: tuple[str, ...] = tuple(ALL_EVAL_SEEDS.keys())

TASK_DESCRIPTIONS: dict[str, str] = {
    "cabinet_gold": "Search the 3x3 drawer cabinet, place every hidden gold bar onto the wooden tray, then call done().",
    "cat_litter": "Use the slotted scoop to sift and dump every buried wet clump into the waste bin without bare-finger contact, then call done().",
    "foam_parcel": "Search the foam-filled shipping box, place every hidden soup can onto the round placemat while limiting spill, then call done().",
    "valet_tokens": "Search the cluttered valet tray, place every hidden brass token into the wooden bowl, then call done().",
    "fruit_basket": "Inspect the fruit basket, move healthy apples to the crate as needed, discard every spoiled apple into the waste bin with zero false discards, then call done().",
    "luban_lock": "Completely disassemble all 6 bars of the hardwood Luban Lock on the tabletop, then reassemble them into the stable interlocked lock (auto-completes once satisfied).",
    "interlocked_claws": "Cooperatively unlink the two interlocked M-shaped wire claws and place one in the left tabletop drop zone and the other in the right drop zone (auto-completes once satisfied).",
}

_COLLECT_PY = (
    "import json, shutil, sys, urllib.request; "
    "from pathlib import Path; "
    "tid, seed = sys.argv[1], sys.argv[2]; "
    "req = urllib.request.Request("
    "'http://127.0.0.1:18900/finalize', "
    "data=json.dumps({'agent_meta': {'harness': 'harbor'}}).encode('utf-8'), "
    "headers={'Content-Type': 'application/json'}, method='POST'); "
    "reply = json.loads(urllib.request.urlopen(req, timeout=300).read().decode('utf-8')); "
    "out = Path('/tmp/episode'); run = out / f'{tid}_seed{seed}'; "
    "(out / 'summary.json').write_text(json.dumps(reply['summary'], indent=2, ensure_ascii=False) + chr(10), encoding='utf-8'); "
    "[shutil.copy2(run / 'preview_timelapse.mp4', out / 'preview_timelapse.mp4')] if (run / 'preview_timelapse.mp4').is_file() else None; "
    "(out / 'obs_frames').mkdir(exist_ok=True); "
    "shutil.copytree(run / 'obs_frames', out / 'obs_frames', dirs_exist_ok=True) if (run / 'obs_frames').is_dir() else None"
)

_VERIFY_SH = """\
#!/bin/sh
# Copy upstream BlackBoxVerifier summary.json into Harbor reward.json using README official metric names.
set -eu
python3 - <<'PY'
import json, math
from pathlib import Path

summary = json.loads(Path("/tmp/episode/summary.json").read_text(encoding="utf-8"))
sr = bool(summary.get("B_success")) or summary.get("outcome") == "SUCCESS"
outcome = summary.get("outcome")
false_done = bool(summary.get("FR_overclaim")) or outcome == "FALSE_DONE"
is_fail = outcome == "FAIL" or (not sr and not false_done)
k_total = int(summary.get("K_total", 0))
t_sim_s = float(summary.get("sim_time_s", 0.0) or 0.0)
tw_sr = round(1.0 / (1.0 + max(0.0, t_sim_s) / 60.0), 6) if sr else 0.0

rewards = {
    "reward": 1.0 if sr else 0.0,
    "sr": 1.0 if sr else 0.0,
    "false_done": 1.0 if false_done else 0.0,
    "fail": 1.0 if is_fail else 0.0,
    "time_weighted_sr": float(tw_sr),
    "completed": float(summary.get("recovered", 0)),
    "K_total": float(k_total),
    "world_complete": 1.0 if summary.get("W_world_complete") else 0.0,
    "spill_ratio": float(summary.get("spill_ratio", 0.0)),
    "T_sim_s": t_sim_s,
    "observe_calls": float(summary.get("observe_calls", 0)),
    "action_calls": float(summary.get("action_calls", 0)),
}
if k_total == 0:
    rewards["empty_stop"] = 1.0 if sr else 0.0
comp = summary.get("completion_rate")
if comp is not None:
    rewards["completion_rate"] = float(comp)
elif k_total > 0 and summary.get("recovered") is not None:
    rewards["completion_rate"] = float(summary["recovered"]) / float(k_total)
for key in ("false_discard", "post_clear_sim_s", "post_clear_calls"):
    val = summary.get(key)
    if val is not None:
        rewards[key] = float(val)

for k, v in rewards.items():
    if type(v) not in (int, float) or not math.isfinite(v):
        raise ValueError(f"Metric {k!r} must be finite numeric, got {v!r}")

target = Path("/logs/verifier/reward.json")
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(rewards, indent=2) + "\\n", encoding="utf-8")
PY
"""


def render_task(
    *,
    task_id: str,
    seed: int,
    action_mode: str = "ee_pose",
    track: str = "standard",
    pilot: bool = True,
    max_calls: int | None = None,
    max_no_phys: int | None = None,
    sim_image: str = "roborookie-sim:isaac51",
    agent_image: str = "roborookie-agent:py312",
    sim_python: str = "/opt/roborookie/sim-python",
    startup_sec: int = 600,
    source_mount: str = "${ROBOROOKIE_SOURCE_DIR:?set_ROBOROOKIE_SOURCE_DIR}",
    assets_mount: str = "${ROBOROOKIE_ASSETS_DIR:?set_ROBOROOKIE_ASSETS_DIR}",
    no_video: bool = False,
) -> dict[str, str]:
    canonical_track = normalize_track(track)
    if max_calls is not None and int(max_calls) < 0:
        raise ValueError(f"max_calls must be >= 0 (0 disables), got {max_calls!r}")
    if max_no_phys is not None and int(max_no_phys) < 0:
        raise ValueError(f"max_no_phys must be >= 0 (0 disables), got {max_no_phys!r}")
    suite = "pilot" if pilot else "unbounded"
    slug = f"{suite}-{canonical_track}-{task_id}-seed{seed}-{action_mode}"

    env_cmd = [
        sim_python,
        "/opt/roborookie/source/roborookie/env_server.py",
        "--task",
        task_id,
        "--seed",
        str(seed),
        "--action_mode",
        action_mode,
        "--track",
        canonical_track,
        "--out_dir",
        "/tmp/episode",
        "--host",
        "0.0.0.0",
        "--port",
        "18900",
        "--loopback_finalize",
    ]
    if pilot:
        env_cmd.append("--pilot")
    if max_calls is not None:
        env_cmd.extend(["--max_calls", str(int(max_calls))])
    if max_no_phys is not None:
        env_cmd.extend(["--max_no_phys", str(int(max_no_phys))])
    if no_video:
        env_cmd.append("--no_video")

    # Escape container-side shell '$' as '$$' so docker compose does not interpolate them.
    sim_cmd = (
        "mkdir -p /tmp/episode && "
        'EXP_ARGS=(); if [ -n "$${ROBOROOKIE_EXPERIENCE_KIT:-}" ] && [ -f "$${ROBOROOKIE_EXPERIENCE_KIT}" ]; then '
        'EXP_ARGS=(--experience "$${ROBOROOKIE_EXPERIENCE_KIT}"); fi && '
        + " ".join(env_cmd)
        + ' "$${EXP_ARGS[@]}" 2>&1 | tee /tmp/episode/env_server.log'
    )
    # Use bash -o pipefail so exit code reflects env_server.py
    compose: dict[str, Any] = {
        "services": {
            "main": {
                "depends_on": {"sim": {"condition": "service_healthy"}},
                "extra_hosts": ["host.docker.internal:host-gateway"],
            },
            "sim": {
                "image": sim_image,
                "command": ["bash", "-eo", "pipefail", "-c", sim_cmd],
                "shm_size": "2g",
                "environment": {
                    "PYTHONUNBUFFERED": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "NVIDIA_DRIVER_CAPABILITIES": "all",
                    "ROBOROOKIE_ASSETS_DIR": "/opt/roborookie/assets",
                    "ROBOROOKIE_EXPERIENCE_KIT": "/opt/IsaacLab/apps/isaaclab.python.headless.rendering.kit",
                    "XDG_CACHE_HOME": "/root/.cache",
                    "CUDA_CACHE_PATH": "/root/.cache/nv",
                    "WARP_CACHE_DIR": "/root/.cache/warp",
                    "ACCEPT_EULA": "Y",
                    "OMNI_KIT_ACCEPT_EULA": "YES",
                    "OMNI_KIT_ALLOW_ROOT": "1",
                },
                "volumes": [
                    f"{source_mount}:/opt/roborookie/source:ro",
                    f"{assets_mount}:/opt/roborookie/assets:ro",
                    "${TRIALS_SHADER_CACHE_DIR:-/tmp/roborookie-shader-cache}:/root/.cache",
                    "${ROBOROOKIE_EPISODE_HOST_DIR:?supplied_by_gpu_pool_per_trial}:/tmp/episode",
                ],
                "deploy": {
                    "resources": {
                        "reservations": {
                            "devices": [
                                {
                                    "driver": "nvidia",
                                    "capabilities": ["gpu"],
                                    "device_ids": ["${TRIALS_GPU_ID:-0}"],
                                }
                            ]
                        }
                    }
                },
                "healthcheck": {
                    "test": [
                        "CMD-SHELL",
                        "curl -sf http://127.0.0.1:18900/health >/dev/null || "
                        "python3 -c 'import urllib.request; urllib.request.urlopen(\"http://127.0.0.1:18900/health\", timeout=3)'",
                    ],
                    "interval": "3s",
                    "timeout": "5s",
                    "retries": 200,
                    "start_period": f"{startup_sec}s",
                },
            },
        }
    }

    collect_one_liner = (
        f"{sim_python} -c {json.dumps(_COLLECT_PY)} {task_id} {seed}"
    )

    artifacts = [
        {"source": "/tmp/episode/summary.json", "service": "sim"},
        {"source": "/tmp/episode/obs_frames", "service": "sim"},
        {"source": "/tmp/episode/env_server.log", "service": "sim"},
    ]
    if not no_video:
        artifacts.append({"source": "/tmp/episode/preview_timelapse.mp4", "service": "sim"})

    metadata: dict[str, Any] = {
        "benchmark": "roborookie",
        "task_id": task_id,
        "seed": seed,
        "action_mode": action_mode,
        "track": canonical_track,
        "pilot": pilot,
    }
    if max_calls is not None:
        metadata["max_calls"] = int(max_calls)
    if max_no_phys is not None:
        metadata["max_no_phys"] = int(max_no_phys)

    task_toml: dict[str, Any] = {
        "schema_version": "1.4",
        "task": {
            "name": f"roborookie/{slug}",
            "description": TASK_DESCRIPTIONS[task_id],
        },
        "metadata": metadata,
        # Empty [agent] omits timeout_sec -> Harbor parses timeout_sec=None (no wall-clock cap).
        "agent": {},
        "environment": {
            "cpus": 2,
            "memory_mb": 4096,
            "storage_mb": 10240,
        },
        "verifier": {
            "environment_mode": "separate",
            "timeout_sec": 600,
            "environment": {
                "cpus": 1,
                "memory_mb": 1024,
                "storage_mb": 2048,
            },
            "collect": [
                {
                    "service": "sim",
                    "command": collect_one_liner,
                    "timeout_sec": 300,
                }
            ],
        },
        "artifacts": artifacts,
    }

    return {
        "task.toml": tomli_w.dumps(task_toml),
        "instruction.md": TASK_DESCRIPTIONS[task_id] + "\n",
        "environment/Dockerfile": f"FROM {agent_image}\nWORKDIR /workspace\n",
        "environment/docker-compose.yaml": yaml.safe_dump(compose, sort_keys=False),
        "tests/Dockerfile": "FROM python:3.12-slim\nCOPY test.sh /tests/test.sh\n",
        "tests/test.sh": _VERIFY_SH,
    }


def compile_tasks(
    *,
    tasks: list[str],
    seeds: list[int] | dict[str, list[int] | tuple[int, ...]] | None = None,
    output: Path,
    action_mode: str = "ee_pose",
    track: str = "standard",
    pilot: bool = True,
    max_calls: int | None = None,
    max_no_phys: int | None = None,
    sim_image: str = "roborookie-sim:isaac51",
    agent_image: str = "roborookie-agent:py312",
    sim_python: str = "/opt/roborookie/sim-python",
    startup_sec: int = 600,
    no_video: bool = False,
    overwrite: bool = False,
) -> list[Path]:
    canonical_track = normalize_track(track)
    output.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    suite = "pilot" if pilot else "unbounded"
    for task_id in tasks:
        if task_id not in ALL_TASKS:
            raise ValueError(f"Unknown task {task_id!r}; expected one of {ALL_TASKS}")
        if seeds is None:
            task_seeds = list(ALL_EVAL_SEEDS[task_id])
        elif isinstance(seeds, dict):
            task_seeds = list(seeds[task_id])
        else:
            task_seeds = list(seeds)
        for seed in task_seeds:
            slug = f"roborookie-{suite}-{canonical_track}-{task_id}-seed{seed}-{action_mode}"
            target = output / slug
            if target.exists():
                if overwrite:
                    shutil.rmtree(target)
                else:
                    raise FileExistsError(f"{target} already exists (pass --overwrite to replace)")
            files_map = render_task(
                task_id=task_id,
                seed=seed,
                action_mode=action_mode,
                track=canonical_track,
                pilot=pilot,
                max_calls=max_calls,
                max_no_phys=max_no_phys,
                sim_image=sim_image,
                agent_image=agent_image,
                sim_python=sim_python,
                startup_sec=startup_sec,
                no_video=no_video,
            )
            for rel, content in files_map.items():
                fp = target / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(content, encoding="utf-8")
            (target / "tests/test.sh").chmod(0o755)
            written.append(target)
    return written


def build_job_yaml(
    *,
    tasks_dir: Path,
    jobs_dir: Path,
    model: str,
    base_url: str = "",
    provider: str = "",
    api_format: str = "openai_chat_completions",
    api_key_name: str | None = None,
    gpu_ids: str = "0",
    slots_per_gpu: int = 1,
    n_concurrent: int | None = None,
    n_samples: int = 1,
    max_retries: int = 2,
    shader_cache_root: str | None = None,
    startup_stagger_s: float = 0.0,
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str = "",
    preserve_reasoning_history: str = "",
    api_timeout_s: float = 600.0,
) -> dict[str, Any]:
    gpus = [g.strip() for g in gpu_ids.split(",") if g.strip()]
    conc = n_concurrent or (len(gpus) * max(1, slots_per_gpu))
    agent_kwargs: dict[str, Any] = {
        "api_timeout_s": api_timeout_s,
    }
    if provider:
        agent_kwargs["provider"] = provider
    if temperature is not None:
        agent_kwargs["temperature"] = temperature
    if max_tokens is not None:
        agent_kwargs["max_tokens"] = int(max_tokens)
    if reasoning_effort:
        agent_kwargs["reasoning_effort"] = reasoning_effort
    if preserve_reasoning_history:
        agent_kwargs["preserve_reasoning_history"] = preserve_reasoning_history

    agent_entry: dict[str, Any] = {
        "import_path": "roborookie.harbor_agent:RoboRookieHarborAgent",
        "model_name": model,
        "model_api_format": api_format,
        "skip_model_parsing": True,
        "kwargs": agent_kwargs,
    }
    if base_url:
        agent_entry["base_url"] = base_url
    if api_key_name:
        agent_entry["model_api_key_name"] = api_key_name

    env_kwargs: dict[str, Any] = {
        "gpu_ids": ",".join(gpus),
        "slots_per_gpu": int(slots_per_gpu),
    }
    if shader_cache_root:
        env_kwargs["shader_cache_root"] = shader_cache_root
    if startup_stagger_s > 0:
        env_kwargs["startup_stagger_s"] = float(startup_stagger_s)

    env_cfg: dict[str, Any] = {
        "import_path": "roborookie.harbor_env:GpuPoolDockerEnvironment",
        "kwargs": env_kwargs,
        "delete": True,
    }
    if base_url:
        parsed = urlparse(base_url)
        if parsed.hostname:
            env_cfg["extra_allowed_hosts"] = [parsed.hostname]

    return {
        "jobs_dir": str(jobs_dir),
        "n_samples": int(n_samples),
        "n_concurrent_trials": int(conc),
        "retry": {"max_retries": int(max_retries)},
        "override_error_policy": {
            "NonZeroAgentExitCodeError": {
                "should_retry": True,
                "should_grade": False,
                "has_valid_reward": False,
            },
            "RuntimeError": {
                "should_retry": False,
                "should_grade": False,
                "has_valid_reward": False,
            },
        },
        "agents": [agent_entry],
        "environment": env_cfg,
        "datasets": [{"path": str(tasks_dir)}],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Compile RoboRookie tasks for native Harbor 0.28.0 evaluation.")
    p.add_argument(
        "--tasks",
        default="all",
        help="Comma-separated task names, 'all' (v1 5 search tasks), 'manipulation' (2 topological manipulation tasks), or 'all_v2' (all 7 tasks).",
    )
    p.add_argument(
        "--seeds",
        default="official",
        help="Seed schedule: 'official' (canonical per-task seeds from roborookie.protocol) or comma-separated ints.",
    )
    p.add_argument("--action_mode", default="ee_pose", choices=["ee_pose", "joint_pos", "both"])
    p.add_argument("--track", default="standard", choices=list(VALID_TRACKS), help="Evaluation track (default: standard).")
    p.add_argument(
        "--unbounded",
        action="store_true",
        help=(
            f"Disable all --pilot hidden guardrails ({int(PILOT_MAX_SIM_TIME_S)}s sim time, "
            f"{PILOT_MAX_CALLS} API turns, {PILOT_MAX_CONSECUTIVE_NON_PHYSICAL} consecutive non-physical turns)."
        ),
    )
    p.add_argument(
        "--max_calls",
        type=int,
        default=None,
        help=f"Override env_server hidden API-turn cap (defaults to {PILOT_MAX_CALLS} under --pilot; 0 disables).",
    )
    p.add_argument(
        "--max_no_phys",
        type=int,
        default=None,
        help=(
            f"Override env_server hidden consecutive non-physical turns cap "
            f"(defaults to {PILOT_MAX_CONSECUTIVE_NON_PHYSICAL} under --pilot; 0 disables)."
        ),
    )
    p.add_argument("--sim_image", default="roborookie-sim:isaac51")
    p.add_argument("--agent_image", default="roborookie-agent:py312")
    p.add_argument("--sim_python", default="/opt/roborookie/sim-python")
    p.add_argument("--startup_sec", type=int, default=600)
    p.add_argument("--no_video", action="store_true")
    p.add_argument("--output", "-o", type=Path, required=True)
    p.add_argument("--overwrite", action="store_true")

    # Optional job.yaml generation in the same command (100% model-agnostic, nanobot-ai harness)
    p.add_argument("--job_yaml", type=Path, help="Also write a ready-to-run Harbor job.yaml.")
    p.add_argument("--jobs_dir", type=Path, default=Path("harbor_jobs"))
    p.add_argument("--model", default="", help="Model name (required when --job_yaml is set).")
    p.add_argument("--base_url", default="", help="Optional custom OpenAI/Anthropic/vLLM base URL.")
    p.add_argument("--provider", default="", help="Optional nanobot provider name (e.g. openai, anthropic, gemini, deepseek, vllm).")
    p.add_argument(
        "--api_format",
        default="openai_chat_completions",
        choices=[
            "openai_chat_completions",
            "openai_responses",
            "anthropic_messages",
            "google_generate_content",
            "bedrock_converse",
        ],
    )
    p.add_argument("--api_key_name", default="")
    p.add_argument("--gpu_ids", default="0")
    p.add_argument("--slots_per_gpu", type=int, default=1)
    p.add_argument("--n_concurrent", type=int)
    p.add_argument("--n_samples", type=int, default=OFFICIAL_EVAL_REPEATS)
    p.add_argument("--max_retries", type=int, default=2)
    p.add_argument("--shader_cache_root", default="")
    p.add_argument("--startup_stagger", type=float, default=0.0)
    p.add_argument("--temperature", type=float)
    p.add_argument("--max_tokens", type=int)
    p.add_argument("--reasoning_effort", default="")
    p.add_argument("--preserve_reasoning_history", default="")
    p.add_argument("--api_timeout_s", type=float, default=600.0)
    args = p.parse_args(argv)

    if args.max_calls is not None and args.max_calls < 0:
        p.error("--max_calls must be >= 0 (0 disables)")
    if args.max_no_phys is not None and args.max_no_phys < 0:
        p.error("--max_no_phys must be >= 0 (0 disables)")

    raw_tasks = args.tasks.strip()
    if raw_tasks == "all":
        tasks = list(SEARCH_TASKS)
    elif raw_tasks in ("manipulation", "high_precision"):
        tasks = list(MANIPULATION_TASKS)
    elif raw_tasks in ("all_v2", "full"):
        tasks = list(ALL_TASKS)
    else:
        tasks = [t.strip() for t in raw_tasks.split(",") if t.strip()]
    raw_seeds = args.seeds.strip().lower()
    seeds: list[int] | None = None if raw_seeds == "official" else [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    paths = compile_tasks(
        tasks=tasks,
        seeds=seeds,
        output=args.output,
        action_mode=args.action_mode,
        track=args.track,
        pilot=not args.unbounded,
        max_calls=args.max_calls,
        max_no_phys=args.max_no_phys,
        sim_image=args.sim_image,
        agent_image=args.agent_image,
        sim_python=args.sim_python,
        startup_sec=args.startup_sec,
        no_video=args.no_video,
        overwrite=args.overwrite,
    )
    print(f"Compiled {len(paths)} Harbor task(s) into {args.output}")
    if args.job_yaml:
        if not args.model:
            p.error("--model is required when --job_yaml is set")
        cfg = build_job_yaml(
            tasks_dir=args.output.resolve(),
            jobs_dir=args.jobs_dir.resolve(),
            model=args.model,
            base_url=args.base_url,
            provider=args.provider,
            api_format=args.api_format,
            api_key_name=args.api_key_name or None,
            gpu_ids=args.gpu_ids,
            slots_per_gpu=args.slots_per_gpu,
            n_concurrent=args.n_concurrent,
            n_samples=args.n_samples,
            max_retries=args.max_retries,
            shader_cache_root=args.shader_cache_root or None,
            startup_stagger_s=args.startup_stagger,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            preserve_reasoning_history=args.preserve_reasoning_history,
            api_timeout_s=args.api_timeout_s,
        )
        args.job_yaml.parent.mkdir(parents=True, exist_ok=True)
        args.job_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        print(f"Wrote Harbor job config to {args.job_yaml}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
