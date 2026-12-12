# GPT-6.2 Astra (`privileged`) Evaluation Deployment Notes

Reproducibility configuration for the official 60-episode **GPT-6.2 Astra** evaluation on RoboRookie (`privileged` track — Known K + GT Pose). See [`episodes.md`](episodes.md) and [`aggregate.json`](aggregate.json) for full per-episode and aggregate metrics.

## Configuration

| Setting | Value |
|---|---|
| **Model / Slug** | `GPT-6.2 Astra` (`gpt-6-2-astra`, Proprietary, OpenAI) |
| **Served Model ID** | `gpt-6.2-astra` (OpenAI-compatible Chat Completions) |
| **Track & Matrix** | `privileged` — 60 episodes (`5 tasks × 4 official seeds × 3 repeats`, exact `K` + `get_privileged_state()`, `--pilot` hidden guardrails: `300 s` sim time, `1,000` API turns, `30` consecutive non-physical turns) |
| **Harness & Revision** | `roborookie-nanobot` (`nanobot-ai 0.5.0`, Harbor `0.28.0`, container-isolated `roborookie-agent:py312`, `action_mode=ee_pose`), RoboRookie `main@96d6200` (default `--pilot` guardrails) |
| **Context & Images** | Unbounded history (`keep_image_turns=0`), zero truncation/resizing (`head`: `640×480`, wrists: `384×288`); observed peak `192,116` tokens (`96.07%` prompt cache hit rate) |
| **Privileged State (`get_privileged_state`)** | Exact target count `K` disclosed in `reset()` (`15/15` `100.0%` empty-stop accuracy on `K = 0` episodes); `1,106` calls across `60` episodes (`0` errors, `0` non-finite outputs, `0` `pixel_to_3d` calls) |
| **Sampling & CoT** | `reasoning_effort=medium`, `max_tokens=128000`, `api_timeout_s=1800.0`, provider defaults for `temperature`/`top_p`/`top_k`; native reasoning preserved (`0` `<think>` leaks) |
| **Artifacts (HF Public)** | [`Elvinky/roborookie-eval-media/gpt-6-2-astra--privileged`](https://huggingface.co/datasets/Elvinky/roborookie-eval-media/tree/main/gpt-6-2-astra--privileged) (`60` `transcript.md`, `60` ATIF v1.6 `episode.json`, `1,644` `obs_frames/*.jpg` across `55` episodes with `observe()` calls; `5` episodes solved with `observe_calls=0`; `.mp4` videos omitted by policy) |

## Hardware & Execution

- **Host**: `8× NVIDIA A800-SXM4-80GB`, `128` vCPUs, `2.0 TiB` RAM, Docker images `roborookie-sim:isaac51` & `roborookie-agent:py312`, up to `3` concurrent Isaac Sim slots per GPU (`n_concurrent_trials=24`, single-round completion in `1h 41m 25s`, `0` trial exceptions).
- **Pass-Through Retry Gateway**: Local zero-mutation HTTP/SSE retry proxy forwarding `/v1/chat/completions` payloads unmodified with exponential backoff on transient `5xx`/network errors (no prompt or sampling modifications; `4xx`/quota errors passed through verbatim).
- **Guardrails & Verification**: Server-side `--pilot` guardrails (`sim=300 s`, `calls=1,000`, `no_phys=30`) were enforced across all `60/60` episodes (`0` mismatched limits; `51/60` `agent_called_done`, `6/60` `budget_sim_time_exhausted`, `3/60` `budget_consecutive_no_physical_action`, `0/60` `budget_api_turns_exhausted`). All `60/60` episodes passed ATIF v1.6 schema validation, `summary.json`/`reward.json` consistency checks, exact `5 tasks × 4 seeds × 3 repeats` matrix checks, `1,106/1,106` zero-error `get_privileged_state()` checks, and `1,764`-file (`60` transcripts + `60` episode JSONs + `1,644` frames) Hugging Face parity checks. `cost_usd` is left blank because the upstream endpoint does not return per-request USD billing.
