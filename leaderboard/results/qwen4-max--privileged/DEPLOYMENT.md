# Qwen4-Max (`privileged`) Evaluation Deployment Notes

Reproducibility configuration for the official 60-episode **Qwen4-Max** evaluation on RoboRookie (`privileged` track — Known K + GT Pose). See [`episodes.md`](episodes.md) and [`aggregate.json`](aggregate.json) for full per-episode and aggregate metrics.

## Configuration

| Setting | Value |
|---|---|
| **Model / Slug** | `Qwen4-Max` (`qwen4-max`, Proprietary) |
| **Served Model ID** | `qwen4-max` (Alibaba Cloud DashScope, OpenAI-compatible Chat Completions) |
| **Track & Matrix** | `privileged` — 60 episodes (`5 tasks × 4 official seeds × 3 repeats`, exact `K` + `get_privileged_state()`, `--pilot` 300 s sim-time cap, no agent turn/wall cap) |
| **Harness & Revision** | `roborookie-nanobot` (`nanobot-ai`, Harbor `0.28.0`, container-isolated `roborookie-agent:py312`, `action_mode=ee_pose`), RoboRookie `main@2b988ce` |
| **Context & Images** | Unbounded history (`keep_image_turns=0`), zero truncation/resizing (`head`: `640×480`, wrists: `384×288`); observed peak `434,506` tokens |
| **Sampling & CoT** | `max_tokens=32768`, `temperature=1.0`, `api_timeout_s=600.0`; native multi-turn `reasoning_content` preserved (`0` `<think>` leaks); `top_p`/`top_k`/`reasoning_effort` at provider defaults |
| **Artifacts (HF Public)** | [`Elvinky/roborookie-eval-media/qwen4-max--privileged`](https://huggingface.co/datasets/Elvinky/roborookie-eval-media/tree/main/qwen4-max--privileged) (`60` `transcript.md`, `60` ATIF v1.6 `episode.json`, `1,060` `obs_frames/*.jpg`; `.mp4` videos omitted by policy) |

## Hardware & Execution

- **Host**: `4× NVIDIA RTX 4090 D` (24 GB VRAM each), `90` vCPUs, `354 GiB` RAM, Docker images `roborookie-sim:isaac51` & `roborookie-agent:py312`, `3` concurrent Isaac Sim slots per GPU (`n_concurrent_trials=12`, peak `20.4 GiB` VRAM/card).
- **Pass-Through Retry Gateway**: Local zero-mutation SSE proxy forwarding `/v1/chat/completions` payloads unmodified with up to 3 transient retries on `408`/`429`/`5xx`/network errors (no prompt or sampling modifications).
- **Verification**: All `60/60` episodes passed ATIF v1.6 schema validation, `summary.json`/`reward.json` consistency checks, `829/829` zero-error `get_privileged_state()` checks, and `1,180`-file (`60` transcripts + `60` episode JSONs + `1,060` frames) Hugging Face parity checks. `cost_usd` is left blank because the upstream endpoint does not return per-request USD billing.
