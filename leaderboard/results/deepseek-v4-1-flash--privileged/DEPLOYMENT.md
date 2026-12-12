# DeepSeek-V4.1-Flash (`privileged`) Evaluation Deployment Notes

Reproducibility configuration for the official 60-episode **DeepSeek-V4.1-Flash** evaluation on RoboRookie (`privileged` track — Known K + GT Pose). See [`episodes.md`](episodes.md) and [`aggregate.json`](aggregate.json) for full per-episode and aggregate metrics.

## Configuration

| Setting | Value |
|---|---|
| **Model / Slug** | `DeepSeek-V4.1-Flash` (`deepseek-v4-1-flash`, Open-Weight) |
| **Served Model ID** | `deepseek-v4.1-flash-1017` (OpenAI-compatible Chat Completions endpoint) |
| **Track & Matrix** | `privileged` — 60 episodes (`5 tasks × 4 official seeds × 3 repeats`, exact `K` + `get_privileged_state()`, `--pilot` 300 s sim-time cap, no agent turn/wall cap) |
| **Harness & Revision** | `roborookie-nanobot` (`nanobot-ai`, Harbor `0.28.0`, container-isolated `roborookie-agent:py312`, `action_mode=ee_pose`), RoboRookie `main@57b984e` (exported `main@39507f9`) |
| **Context & Images** | Unbounded history (`keep_image_turns=0`), zero truncation/resizing (`head`: `640×480`, wrists: `384×288`); observed peak `514,507` tokens |
| **Sampling & CoT** | `max_tokens=32768`, `temperature=1.0`, `api_timeout_s=600.0`; native `reasoning_content` preserved; `top_p`/`top_k`/`reasoning_effort` at provider defaults |
| **Artifacts (HF Public)** | [`Elvinky/roborookie-eval-media/deepseek-v4-1-flash--privileged`](https://huggingface.co/datasets/Elvinky/roborookie-eval-media/tree/main/deepseek-v4-1-flash--privileged) (`60` `transcript.md`, `60` ATIF v1.6 `episode.json`, `3,293` `obs_frames/*.jpg`; `.mp4` videos omitted by policy) |

## Hardware & Execution

- **Host**: `4× NVIDIA RTX 4090 D` (24 GB VRAM each), `90` vCPUs, `354 GiB` RAM, Docker images `roborookie-sim:isaac51` & `roborookie-agent:py312`, up to `2` concurrent Isaac Sim slots per GPU (`~13.2–13.5 GiB` VRAM/card).
- **Pass-Through Retry Gateway**: Local zero-mutation SSE proxy forwarding `/v1/chat/completions` payloads unmodified with up to 3 transient retries on `408`/`429`/`5xx`/network errors (no prompt or sampling modifications).
- **Verification**: All `60/60` episodes passed ATIF v1.6 schema validation, `summary.json`/`reward.json` consistency checks, and `3,413`-file (`60` transcripts + `60` episode JSONs + `3,293` frames) Hugging Face parity checks. `cost_usd` is left blank because the upstream endpoint does not return per-request USD billing.
