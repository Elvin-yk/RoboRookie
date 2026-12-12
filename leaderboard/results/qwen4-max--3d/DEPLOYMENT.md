# Qwen4-Max (`depth_3d`) Evaluation Deployment Notes

Reproducibility configuration for the official 60-episode **Qwen4-Max** evaluation on RoboRookie (`depth_3d` track — `+3D Tools`). See [`episodes.md`](episodes.md) and [`aggregate.json`](aggregate.json) for full per-episode and aggregate metrics.

## Configuration

| Setting | Value |
|---|---|
| **Model / Slug** | `Qwen4-Max` (`qwen4-max`, Proprietary) |
| **Served Model ID** | `qwen4-max` (Alibaba Cloud DashScope, OpenAI-compatible Chat Completions) |
| **Track & Matrix** | `depth_3d` — 60 episodes (`5 tasks × 4 official seeds × 3 repeats`, `--pilot` 300 s sim-time cap, no agent turn/wall cap) |
| **Harness & Revision** | `roborookie-nanobot` (`nanobot-ai`, Harbor `0.28.0`, container-isolated `roborookie-agent:py312`, `action_mode=ee_pose`), RoboRookie `main@2b988ce` |
| **Context & Images** | Unbounded history (`keep_image_turns=0`), zero truncation/resizing (`head`: `640×480`, wrists: `384×288`); observed peak `256,462` tokens |
| **3D Depth Tool (`pixel_to_3d`)** | Rendered `distance_to_image_plane` on all 3 cameras with live camera pose tracking (`update_latest_camera_pose=True`); `905` calls, `6,319/6,324` (`99.92%`) valid points, `0` non-finite outputs |
| **Sampling & CoT** | `max_tokens=32768`, `temperature=1.0`, `api_timeout_s=1800.0`; native multi-turn `reasoning_content` preserved (`0` `<think>` leaks); `top_p`/`top_k`/`reasoning_effort` at provider defaults |
| **Artifacts (HF Public)** | [`Elvinky/roborookie-eval-media/qwen4-max--3d`](https://huggingface.co/datasets/Elvinky/roborookie-eval-media/tree/main/qwen4-max--3d) (`60` `transcript.md`, `60` ATIF v1.6 `episode.json`, `2,882` `obs_frames/*.jpg`; `.mp4` videos omitted by policy) |

## Hardware & Execution

- **Host**: `8× NVIDIA A800-SXM4-80GB`, `128` vCPUs, `2.0 TiB` RAM, Docker images `roborookie-sim:isaac51` & `roborookie-agent:py312`, `3` concurrent Isaac Sim slots per GPU (`n_concurrent_trials=24`, peak `25.2 GiB` VRAM/card).
- **Pass-Through Retry Gateway**: Local zero-mutation HTTP/SSE proxy forwarding `/v1/chat/completions` payloads unmodified with up to 4 transient retries on `408`/`429`/`5xx`/network errors (no prompt or sampling modifications).
- **Verification**: All `60/60` episodes passed ATIF v1.6 schema validation, `summary.json`/`reward.json` consistency checks, zero-NaN `pixel_to_3d` trace verification, and `3,002`-file (`60` transcripts + `60` episode JSONs + `2,882` frames) Hugging Face parity checks. `cost_usd` is left blank because the upstream endpoint does not return per-request USD billing.
