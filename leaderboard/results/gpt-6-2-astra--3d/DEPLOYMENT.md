# GPT-6.2 Astra (`depth_3d`) Evaluation Deployment Notes

Reproducibility configuration for the official 60-episode **GPT-6.2 Astra** evaluation on RoboRookie (`depth_3d` track — `+3D Tools`). See [`episodes.md`](episodes.md) and [`aggregate.json`](aggregate.json) for full per-episode and aggregate metrics.

## Configuration

| Setting | Value |
|---|---|
| **Model / Slug** | `GPT-6.2 Astra` (`gpt-6-2-astra`, Proprietary, OpenAI) |
| **Served Model ID** | `gpt-6.2-astra` (OpenAI-compatible Chat Completions) |
| **Track & Matrix** | `depth_3d` — 60 episodes (`5 tasks × 4 official seeds × 3 repeats`, `--pilot` hidden guardrails: `300 s` sim time, `1,000` API turns, `30` consecutive non-physical turns) |
| **Harness & Revision** | `roborookie-nanobot` (`nanobot-ai 0.5.0`, Harbor `0.28.0`, container-isolated `roborookie-agent:py312`, `action_mode=ee_pose`), RoboRookie `main@96d6200` (default `--pilot` guardrails) |
| **Context & Images** | Unbounded history (`keep_image_turns=0`), zero truncation/resizing (`head`: `640×480`, wrists: `384×288`); observed peak `269,585` tokens |
| **3D Depth Tool (`pixel_to_3d`)** | Rendered `distance_to_image_plane` on all 3 cameras with live camera pose tracking (`update_latest_camera_pose=True`); `1,260` calls, `4,052/4,052` (`100.0%`) valid points, `0` non-finite outputs, `0` errors |
| **Sampling & CoT** | `reasoning_effort=medium`, `max_tokens=128000`, `api_timeout_s=1800.0`, provider defaults for `temperature`/`top_p`/`top_k`; native reasoning preserved (`0` `<think>` leaks) |
| **Artifacts (HF Public)** | [`Elvinky/roborookie-eval-media/gpt-6-2-astra--3d`](https://huggingface.co/datasets/Elvinky/roborookie-eval-media/tree/main/gpt-6-2-astra--3d) (`60` `transcript.md`, `60` ATIF v1.6 `episode.json`, `6,362` `obs_frames/*.jpg`; `.mp4` videos omitted by policy) |

## Hardware & Execution

- **Host**: `8× NVIDIA A800-SXM4-80GB`, `128` vCPUs, `2.0 TiB` RAM, Docker images `roborookie-sim:isaac51` & `roborookie-agent:py312`, up to `3` concurrent Isaac Sim slots per GPU (`n_concurrent_trials=24`, peak `25.7 GiB` VRAM/card).
- **Pass-Through Retry Gateway**: Local zero-mutation HTTP/SSE retry proxy forwarding `/v1/chat/completions` payloads unmodified with exponential backoff on transient `5xx`/network errors (no prompt or sampling modifications; `4xx`/quota errors passed through verbatim).
- **Verification**: All `60/60` episodes passed ATIF v1.6 schema validation, `summary.json`/`reward.json` consistency checks, exact `5 tasks × 4 seeds × 3 repeats` matrix checks, default `--pilot` guardrail verification (`0` mismatched limits), zero-NaN `pixel_to_3d` trace verification, and `6,482`-file (`60` transcripts + `60` episode JSONs + `6,362` frames) Hugging Face parity checks (`0` trial exceptions). `cost_usd` is left blank because the upstream endpoint does not return per-request USD billing.
