# Qwen4-35B-A3B (`privileged`) Evaluation Deployment Notes

Reproducibility configuration for the official 60-episode **Qwen4-35B-A3B** evaluation on RoboRookie (`privileged` track — Known K + GT Pose). See [`episodes.md`](episodes.md) and [`aggregate.json`](aggregate.json) for full per-episode and aggregate metrics.

## Configuration

| Setting | Value |
|---|---|
| **Model / Slug** | `Qwen4-35B-A3B` (`qwen4-35b-a3b`, Open-Weight MoE 35B total / 3B active) |
| **Serving Backends** | `11/60` episodes on self-hosted BF16 `llama.cpp b13091` (`-fa on`, `--spec-type draft-mtp`, `-c 1048576 -np 1`); `49/60` episodes on Alibaba Cloud DashScope (`qwen4-35b-a3b`, OpenAI-compatible Chat Completions) |
| **Track & Matrix** | `privileged` — 60 episodes (`5 tasks × 4 official seeds × 3 repeats`, exact `K` + `get_privileged_state()`, `--pilot` 300 s sim-time cap, no agent turn/wall cap) |
| **Harness & Revision** | `roborookie-nanobot` (`nanobot-ai`, Harbor `0.28.0`, container-isolated `roborookie-agent:py312`, `action_mode=ee_pose`), RoboRookie `main@0f048a2` (exported `main@8a95735`) |
| **Context & Images** | Unbounded history (`keep_image_turns=0`), zero truncation/resizing (`head`: `640×480`, wrists: `384×288`); observed peak `670,320` tokens |
| **Sampling & CoT** | `max_tokens=32768`, `temperature=1.0`, `api_timeout_s=1800.0`; native multi-turn `reasoning_content` preserved (`--jinja --reasoning-format deepseek` locally; provider-default thinking on DashScope); local `top_p=0.95`/`top_k=20`/`min_p=0.0`, DashScope at provider defaults |
| **Artifacts (HF Public)** | [`Elvinky/roborookie-eval-media/qwen4-35b-a3b--privileged`](https://huggingface.co/datasets/Elvinky/roborookie-eval-media/tree/main/qwen4-35b-a3b--privileged) (`60` `transcript.md`, `60` ATIF v1.6 `episode.json`, `2,244` `obs_frames/*.jpg`; `.mp4` videos omitted by policy) |

## Hardware & Execution

- **Host**: `8× NVIDIA A800-SXM4-80GB`, `128` vCPUs, `2.0 TiB` RAM, Docker images `roborookie-sim:isaac51` & `roborookie-agent:py312`.
- **Two-Stage Serving**: Episodes `1–11` ran on the 4-replica self-hosted BF16 `llama-server` cluster (`4` concurrent trials on odd GPUs via a local zero-mutation session-sticky reverse proxy); the remaining `49` episodes ran against Alibaba Cloud DashScope across all `8` GPUs (up to `4` slots/GPU, peak `25.2 GiB` VRAM/card) via a local zero-mutation pass-through retry proxy (up to 4 transient retries on `408`/`429`/`5xx`/network errors; no prompt or sampling modifications).
- **Verification**: All `60/60` episodes passed ATIF v1.6 schema validation, `summary.json`/`reward.json` consistency checks, and `2,364`-file (`60` transcripts + `60` episode JSONs + `2,244` frames) Hugging Face parity checks. `cost_usd` is left blank because neither backend returns per-request USD billing.
