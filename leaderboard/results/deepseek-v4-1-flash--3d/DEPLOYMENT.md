# DeepSeek-V4.1-Flash (`depth_3d`) Evaluation Deployment Notes

Reproducibility configuration for the official 60-episode **DeepSeek-V4.1-Flash** evaluation on RoboRookie (`depth_3d` track — `+3D Tools`). See [`episodes.md`](episodes.md) and [`aggregate.json`](aggregate.json) for full per-episode and aggregate metrics.

## Configuration

| Setting | Value |
|---|---|
| **Model / Slug** | `DeepSeek-V4.1-Flash` (`deepseek-v4-1-flash`, Open-Weight) |
| **Served Model ID** | `deepseek-v4.1-flash-1017` (OpenAI-compatible Chat Completions endpoint) |
| **Track & Matrix** | `depth_3d` — 60 episodes (`5 tasks × 4 official seeds × 3 repeats`, `--pilot` 300 s sim-time cap, no agent turn/wall cap) |
| **Harness & Revision** | `roborookie-nanobot` (`nanobot-ai`, Harbor `0.28.0`, container-isolated `roborookie-agent:py312`, `action_mode=ee_pose`), RoboRookie `main@8a95735` |
| **Context & Images** | Unbounded history (`keep_image_turns=0`), zero truncation/resizing (`head`: `640×480`, wrists: `384×288`); observed peak `408,774` tokens |
| **3D Depth Tool (`pixel_to_3d`)** | Rendered `distance_to_image_plane` on all 3 cameras with live camera pose tracking (`update_latest_camera_pose=True`); `1,234` calls, `13,182/13,196` (`99.9%`) valid points, `0` non-finite outputs |
| **Sampling & CoT** | `max_tokens=32768`, `temperature=1.0`, `api_timeout_s=600.0`; native `reasoning_content` preserved; `top_p`/`top_k`/`reasoning_effort` at provider defaults |
| **Artifacts (HF Public)** | [`Elvinky/roborookie-eval-media/deepseek-v4-1-flash--3d`](https://huggingface.co/datasets/Elvinky/roborookie-eval-media/tree/main/deepseek-v4-1-flash--3d) (`60` `transcript.md`, `60` ATIF v1.6 `episode.json`, `6,095` `obs_frames/*.jpg`; `.mp4` videos omitted by policy) |

## Hardware & Execution

- **Host**: `4× NVIDIA RTX 4090 D` (24 GB VRAM each), `90` vCPUs, `354 GiB` RAM, Docker images `roborookie-sim:isaac51` & `roborookie-agent:py312`, `3` concurrent Isaac Sim slots per GPU (`n_concurrent_trials=12`, peak `20.4 GiB` VRAM/card).
- **Pass-Through Retry Gateway**: Local zero-mutation SSE proxy forwarding `/v1/chat/completions` payloads unmodified with up to 3 transient retries on `408`/`429`/`5xx`/network errors (no prompt or sampling modifications).
- **Verification**: All `60/60` episodes passed ATIF v1.6 schema validation, `summary.json`/`reward.json` consistency checks, zero-NaN `pixel_to_3d` trace verification, and `6,215`-file (`60` transcripts + `60` episode JSONs + `6,095` frames) Hugging Face parity checks. `cost_usd` is left blank because the upstream endpoint does not return per-request USD billing.
