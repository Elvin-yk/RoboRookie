# RoboRookie Native Harbor 0.28.0 Evaluation

Model-agnostic, container-isolated, multi-GPU concurrent evaluation for RoboRookie using upstream [Harbor](https://github.com/harbor-framework/harbor) (`0.28.0`) and `nanobot-ai`, with zero changes to RoboRookie's frozen tasks, physics, `env_server.py` protocol, or `BlackBoxVerifier`.

## Architecture

- **`sim` container** (`docker/sim.Dockerfile`, based on `nvcr.io/nvidia/isaac-sim:5.1.0` + `IsaacLab v2.3.2` + `cuRobo v2.0.0` `curobov2_release` + `warp-lang 1.12.1`): runs `roborookie/env_server.py --loopback_finalize` directly on the container main thread. Source and `v1.0` assets are mounted read-only into `sim` only.
- **`main` container** (`docker/agent.Dockerfile`, based on `python:3.12-slim` + `nanobot-ai`): holds **only** client code (`protocol.py`, `nanobot_harness.py`)—zero scenes, USD assets, or verifier. Talks to `http://sim:18900` with `--no_finalize`; calling `/finalize` from `main` returns HTTP 403.
- **`verifier` container** (Harbor `separate` mode): Harbor's `collect` hook posts `http://127.0.0.1:18900/finalize` inside `sim` (triggering `BlackBoxVerifier`), collects `summary.json`, per-`observe()` RGB images (`obs_frames/`), optional `preview_timelapse.mp4` (disable with `--no_video`), and `env_server.log`, and writes README-aligned metrics into Harbor's `/logs/verifier/reward.json`.
- **Multi-GPU & multi-slot concurrency**: `roborookie.harbor_env:GpuPoolDockerEnvironment` allocates `(gpu_id, slot_idx)` round-robin across `gpu_ids`, isolating per-slot shader caches and per-trial `/tmp/episode` directories, with optional `startup_stagger_s`.
- **Multi-provider `nanobot-ai` harness & ATIF**: `roborookie.harbor_agent:RoboRookieHarborAgent` supports all Harbor API formats (`openai_chat_completions`, `openai_responses`, `anthropic_messages`, `google_generate_content`, `bedrock_converse`) plus any self-hosted OpenAI-compatible endpoint, maps `EXIT_INFRA_ERROR=75` to Harbor's retryable `NetworkConnectionError`, and exports ATIF v1.6 `trajectory.json` for `harbor view` and `harbor analyze`.

## Quickstart

Install Harbor (`>=0.28.0`, Python 3.12+) in a dedicated host orchestrator virtualenv (separate from the agent container's `nanobot-ai`, because Harbor 0.28 requires `mcp>=2.3` while `nanobot-ai` pins `mcp<2.0`):

```bash
# 0. Host Harbor orchestrator env (Python 3.12+)
uv venv --python 3.12 .venv-harbor && source .venv-harbor/bin/activate
uv pip install "harbor>=0.28.0" "tomli-w>=1.0" "pyyaml>=6.0"
export PYTHONPATH="$(pwd)"

# 1. Build isolated agent & simulator images
docker build -f docker/agent.Dockerfile -t roborookie-agent:py312 .
docker build -f docker/sim.Dockerfile -t roborookie-sim:isaac51 .

# 2. One-time asset prep (download v1.0 assets + create SimReady MDL symlinks for read-only sim mounts)
export ROBOROOKIE_SOURCE_DIR=/path/to/RoboRookie
export ROBOROOKIE_ASSETS_DIR=/path/to/roborookie_assets
python roborookie/assets_check.py --dir "$ROBOROOKIE_ASSETS_DIR" --repair --strict-size
docker run --rm -v "$ROBOROOKIE_ASSETS_DIR:/opt/roborookie/assets:rw" roborookie-sim:isaac51 \
  /opt/roborookie/sim-python -c "import os; from pathlib import Path; root=Path('/opt/roborookie/assets'); mdls=list(Path('/isaac-sim/kit/mdl/core/Base').glob('*.mdl')); [((d/'source_assets').mkdir(exist_ok=True), [os.symlink(m, d/'source_assets'/m.name) for m in mdls if not (d/'source_assets'/m.name).exists()], [os.symlink(os.path.join('..','Textures',t.name), d/'source_assets'/t.name) for t in ((d/'Textures').iterdir() if (d/'Textures').is_dir() else []) if t.is_file() and not (d/'source_assets'/t.name).exists()]) for d in ([p/'simready_usd' for p in (root/'simready').iterdir() if (p/'simready_usd').is_dir()] + [p for p in (root/'rotten_apples').iterdir() if p.is_dir() and p.name.startswith('rotten_apple_')])]"

# 3. Compile Harbor tasks and generate job.yaml (works with any cloud or self-hosted model)
# Look up the target model's official limits & sampling config to set --max_tokens and --temperature explicitly.
# Select track via --track {standard,depth_3d,privileged} (default: standard).
# Example A: Cloud provider (e.g. Anthropic / OpenAI / Gemini / DeepSeek)
python scripts/compile_harbor_tasks.py \
  --tasks all --seeds official --track standard \
  --output ./harbor_tasks/official \
  --job_yaml ./job.yaml \
  --jobs_dir ./harbor_jobs \
  --model claude-sonnet-4-6 \
  --api_format anthropic_messages \
  --api_key_name ANTHROPIC_API_KEY \
  --max_tokens <MODEL_MAX_TOKENS> --temperature <MODEL_TEMPERATURE> \
  --gpu_ids 0,1,2,3 --slots_per_gpu 2 --startup_stagger 15 \
  --n_samples 3 --shader_cache_root ./cache/shader

# Example B: Any self-hosted OpenAI-compatible server / load-balanced replica pool
python scripts/compile_harbor_tasks.py \
  --tasks all --seeds official \
  --output ./harbor_tasks/official \
  --job_yaml ./job.yaml \
  --jobs_dir ./harbor_jobs \
  --model my-local-model \
  --base_url http://host.docker.internal:8000/v1 \
  --max_tokens <MODEL_MAX_TOKENS> --temperature <MODEL_TEMPERATURE> --api_timeout_s 1200 \
  --gpu_ids 0,1 --slots_per_gpu 2 --n_samples 3 \
  --shader_cache_root ./cache/shader

# 4. Run, resume, and inspect via standard Harbor CLI
harbor run -c ./job.yaml
harbor job resume ./harbor_jobs/<job_name>
harbor view ./harbor_jobs/<job_name>

# 5. Export unified 35-column GitHub tables & publish trials + obs_frames to Hugging Face Public
# (Requires one-time `pip install huggingface_hub && huggingface-cli login`; see leaderboard/results/README.md)
python scripts/export_harbor_results.py \
  --jobs_dir ./harbor_jobs/<job_name> \
  --out_dir leaderboard/results/<results_dir> \
  --model_name "<Model Display Name>" \
  --model_slug <model_slug> \
  --track standard \
  --organization "<Org>" \
  --family <Proprietary|Open-Weight> \
  --hf_repo <your_hf_username>/roborookie-eval-media \
  --hf_upload \
  --init_matrix
```

> **Generation parameters (`--max_tokens`, `--temperature`, `--reasoning_effort`)**: Do not rely on `nanobot-ai`'s built-in defaults—look up the target model's official docs or `generation_config.json` (output cap, context window, and recommended sampling settings), set `--max_tokens` and `--temperature` (plus `--reasoning_effort` if supported) explicitly when compiling `job.yaml`, and record them in `DEPLOYMENT.md`.

> **Hidden `--pilot` server-side guardrails**: By default, compiled Harbor tasks launch `env_server.py --pilot`, which enforces three hidden server-side safety caps (invisible to the Agent, zero changes to prompts or tools):
> - `--max_sim_s 300`: `300.0 s` simulation time (`budget_sim_time_exhausted`)
> - `--max_no_phys 30`: `30` consecutive API turns with no executed physical joint motion (`budget_consecutive_no_physical_action`, covering `observe()`, `pixel_to_3d()`, `get_privileged_state()`, text-only replies, and rejected unreachable `move_arm` calls with `"moved": []`)
> - `--max_calls 1000`: `1,000` total API turns (`budget_calls_exhausted`)
>
> Pass `--max_calls <N>` / `--max_no_phys <N>` to `scripts/compile_harbor_tasks.py` to override individual caps (pass `0` to disable a specific cap while keeping `--pilot`), or pass `--unbounded` to disable all `--pilot` guardrails.

See [`leaderboard/results/README.md`](../leaderboard/results/README.md) for the complete 35-column table template, metric definitions, and a copy-paste `For AI Agents` submission prompt.
