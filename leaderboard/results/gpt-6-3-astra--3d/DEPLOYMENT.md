# GPT-6.3 Astra (`depth_3d`) Evaluation Deployment Notes

Reproducibility configuration for the official 60-episode **GPT-6.3 Astra** evaluation on RoboRookie (`depth_3d` track — `+3D Tools`). See [`episodes.md`](episodes.md) and [`aggregate.json`](aggregate.json) for full per-episode and aggregate metrics.

## Configuration

| Setting | Value |
|---|---|
| **Model / Slug** | `GPT-6.3 Astra` (`gpt-6-3-astra`, OpenAI) |
| **Served Model ID** | `gpt-6.3-astra` (OpenAI-compatible Chat Completions) |
| **Track & Matrix** | `depth_3d` — 60 episodes (`5 tasks × 4 official seeds × 3 repeats`, 3-camera RGB + depth query `pixel_to_3d(cam, points)`, unknown `K ≥ 0`, `--pilot` hidden guardrails: `300 s` sim time, `1,000` API turns, `30` consecutive non-physical turns) |
| **Harness & Revision** | `roborookie-nanobot` (`nanobot-ai 0.5.0`, Harbor `0.28.0`, container-isolated `roborookie-agent:py312`, `action_mode=ee_pose`), RoboRookie `main@96d6200` (protocol/env identical to `main@bf63bde9`, default `--pilot` guardrails) |
| **Context & Images** | Unbounded history (`keep_image_turns=0`), zero truncation/resizing (`head`: `640×480`, wrists: `384×288`); observed peak `146,816` tokens (`97.67%` prompt cache hit rate) |
| **3D Depth Tool (`pixel_to_3d`)** | Rendered `distance_to_image_plane` on all 3 cameras with live camera pose tracking (`update_latest_camera_pose=True`); `1,016` calls, `5,328/5,328` (`100.0%`) valid points, `0` non-finite outputs, `0` errors (`3,208` `observe()`, `7,336` `move_arm()`, `54` `done()`, `0` `get_privileged_state()`) |
| **Sampling & CoT** | `reasoning_effort=medium`, `max_tokens=128000`, `api_timeout_s=1800.0`, provider defaults for `temperature`/`top_p`/`top_k`; native reasoning preserved (`0` `<think>` leaks) |
| **Artifacts (HF Public)** | [`Elvinky/roborookie-eval-media/gpt-6-3-astra--3d`](https://huggingface.co/datasets/Elvinky/roborookie-eval-media/tree/main/gpt-6-3-astra--3d) (`60` `transcript.md`, `60` ATIF v1.6 `episode.json`, `5,379` `obs_frames/*.jpg`; `.mp4` videos omitted by policy) |

## Hardware & Execution

- **Host**: `8× NVIDIA A800-SXM4-80GB`, `128` vCPUs, `2.0 TiB` RAM, Docker images `roborookie-sim:isaac51` & `roborookie-agent:py312`, `2` concurrent Isaac Sim slots per GPU (`n_concurrent_trials=16`, `~8.6 GiB` VRAM/slot, `startup_stagger_s=25.0`).
- **Pass-Through Retry Gateway**: Local zero-mutation HTTP/SSE retry proxy forwarding `/v1/chat/completions` payloads unmodified with exponential backoff on transient `5xx`/network errors (no prompt or sampling modifications; `4xx`/quota errors passed through verbatim).
- **Guardrails & Verification**: Server-side `--pilot` guardrails (`sim=300 s`, `calls=1,000`, `no_phys=30`) were enforced across all `60/60` episodes (`0` mismatched limits; `54/60` `agent_called_done`, `4/60` `budget_sim_time_exhausted`, `2/60` `budget_consecutive_no_physical_action`, `0/60` `budget_api_turns_exhausted`). All `60/60` episodes passed ATIF v1.6 schema validation, `summary.json`/`reward.json` consistency checks, exact `5 tasks × 4 seeds × 3 repeats` matrix checks, zero-NaN `pixel_to_3d` trace verification, and `5,499`-file (`60` transcripts + `60` episode JSONs + `5,379` frames) Hugging Face parity checks (`0` trial exceptions). `cost_usd` is left blank because the upstream endpoint does not return per-request USD billing.
