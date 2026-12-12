# GPT-6.3 Astra (`standard`) Evaluation Deployment Notes

Reproducibility configuration for the official 60-episode **GPT-6.3 Astra** evaluation on RoboRookie (`standard` track — Pure RGB). See [`episodes.md`](episodes.md) and [`aggregate.json`](aggregate.json) for full per-episode and aggregate metrics.

## Configuration

| Setting | Value |
|---|---|
| **Model / Slug** | `GPT-6.3 Astra` (`gpt-6-3-astra`, Proprietary, OpenAI) |
| **Served Model ID** | `gpt-6.3-astra` (OpenAI-compatible Chat Completions) |
| **Track & Matrix** | `standard` — 60 episodes (`5 tasks × 4 official seeds × 3 repeats`, 3-camera pure RGB `observe()`, unknown `K ≥ 0`, `--pilot` hidden guardrails: `300 s` sim time, `1,000` API turns, `30` consecutive non-physical turns) |
| **Harness & Revision** | `roborookie-nanobot` (`nanobot-ai 0.5.0`, Harbor `0.28.0`, container-isolated `roborookie-agent:py312`, `action_mode=ee_pose`), RoboRookie `main@96d6200` (default `--pilot` guardrails) |
| **Context & Images** | Unbounded history (`keep_image_turns=0`), zero truncation/resizing (`head`: `640×480`, wrists: `384×288`); observed peak `161,372` tokens (`98.05%` prompt cache hit rate) |
| **Tool Usage (Pure RGB)** | `4,560` `observe()` calls, `8,870` `move_arm()` calls, `50` `done()` calls across `60/60` episodes (`0` `pixel_to_3d` calls, `0` `get_privileged_state` calls) |
| **Sampling & CoT** | `reasoning_effort=medium`, `max_tokens=128000`, `api_timeout_s=1800.0`, provider defaults for `temperature`/`top_p`/`top_k`; native reasoning preserved (`0` `<think>` leaks) |
| **Artifacts (HF Public)** | [`Elvinky/roborookie-eval-media/gpt-6-3-astra`](https://huggingface.co/datasets/Elvinky/roborookie-eval-media/tree/main/gpt-6-3-astra) (`60` `transcript.md`, `60` ATIF v1.6 `episode.json`, `8,798` `obs_frames/*.jpg`; `.mp4` videos omitted by policy) |

## Hardware & Execution

- **Host**: `8× NVIDIA A800-SXM4-80GB`, `128` vCPUs, `2.0 TiB` RAM, Docker images `roborookie-sim:isaac51` & `roborookie-agent:py312`, up to `7` concurrent Isaac Sim slots per GPU (`n_concurrent_trials=56`, peak `59.3 GiB` VRAM/card).
- **Pass-Through Retry Gateway**: Local zero-mutation HTTP/SSE retry proxy forwarding `/v1/chat/completions` payloads unmodified with exponential backoff on transient `5xx`/network errors (no prompt or sampling modifications; `4xx`/quota errors passed through verbatim).
- **Guardrails & Verification**: Server-side `--pilot` guardrails (`sim=300 s`, `calls=1,000`, `no_phys=30`) were enforced across all `60/60` episodes (`0` mismatched limits; `50/60` `agent_called_done`, `9/60` `budget_sim_time_exhausted`, `1/60` `budget_consecutive_no_physical_action`, `0/60` `budget_api_turns_exhausted`). All `60/60` episodes passed ATIF v1.6 schema validation, `summary.json`/`reward.json` consistency checks, exact `5 tasks × 4 seeds × 3 repeats` matrix checks, and `8,918`-file (`60` transcripts + `60` episode JSONs + `8,798` frames) Hugging Face parity checks (`0` trial exceptions in valid set). `cost_usd` is left blank because the upstream endpoint does not return per-request USD billing.
