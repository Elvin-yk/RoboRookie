# GPT-6.3 Astra (`privileged`) Evaluation Deployment Notes

Reproducibility configuration for the official 60-episode **GPT-6.3 Astra** evaluation on RoboRookie (`privileged` track — Known K + GT Pose). See [`episodes.md`](episodes.md) and [`aggregate.json`](aggregate.json) for full per-episode and aggregate metrics.

## Configuration

| Setting | Value |
|---|---|
| **Model / Slug** | `GPT-6.3 Astra` (`gpt-6-3-astra`, OpenAI) |
| **Served Model ID** | `gpt-6.3-astra` (OpenAI-compatible Chat Completions) |
| **Track & Matrix** | `privileged` — 60 episodes (`5 tasks × 4 official seeds × 3 repeats`, exact `K` + `get_privileged_state()`, `--pilot` hidden guardrails: `300 s` sim time, `1,000` API turns, `30` consecutive non-physical turns) |
| **Harness & Revision** | `roborookie-nanobot` (`nanobot-ai 0.5.0`, Harbor `0.28.0`, container-isolated `roborookie-agent:py312`, `action_mode=ee_pose`), RoboRookie `main@96d6200` / `main@872d677` (byte-identical protocol/env/harbor compiler, default `--pilot` guardrails) |
| **Context & Images** | Unbounded history (`keep_image_turns=0`), zero truncation/resizing (`head`: `640×480`, wrists: `384×288`); observed peak `225,610` tokens (`97.14%` prompt cache hit rate) |
| **Privileged State (`get_privileged_state`)** | Exact target count `K` disclosed in `reset()` (`15/15` `100.0%` empty-stop accuracy on `K = 0` episodes); `1,468` calls across `60` episodes (`0` errors, `0` non-finite outputs, `0` `pixel_to_3d` calls; `1,205` `observe()`, `5,747` `move_arm()`, `50` `done()`) |
| **Sampling & CoT** | `reasoning_effort=medium`, `max_tokens=128000`, `api_timeout_s=1800.0`, provider defaults for `temperature`/`top_p`/`top_k`; native reasoning preserved (`0` `<think>` leaks) |
| **Artifacts (HF Public)** | [`Elvinky/roborookie-eval-media/gpt-6-3-astra--privileged`](https://huggingface.co/datasets/Elvinky/roborookie-eval-media/tree/main/gpt-6-3-astra--privileged) (`60` `transcript.md`, `60` ATIF v1.6 `episode.json`, `1,754` `obs_frames/*.jpg` across `59` episodes with `observe()` calls; `1` episode solved with `observe_calls=0`; `.mp4` videos omitted by policy) |

## Hardware & Execution

- **Hosts**: Split across two identical Docker setups (`roborookie-sim:isaac51` & `roborookie-agent:py312`, identical model endpoint, harness, and `--pilot` guardrails): `29` episodes on `8× NVIDIA A800-SXM4-80GB` (`2` concurrent slots/GPU, `n_concurrent_trials=16`, `startup_stagger_s=25.0`) and the remaining `31` episodes on `4× NVIDIA GeForce RTX 4090 D` (`2` concurrent slots/GPU, `n_concurrent_trials=8`, `startup_stagger_s=15.0`, peak `13.95 GiB` VRAM/card).
- **Pass-Through Retry Gateway**: Local zero-mutation HTTP/SSE retry proxy forwarding `/v1/chat/completions` payloads unmodified with exponential backoff on transient `5xx`/network errors (no prompt or sampling modifications; `4xx`/quota errors passed through verbatim).
- **Guardrails & Verification**: Server-side `--pilot` guardrails (`sim=300 s`, `calls=1,000`, `no_phys=30`) were enforced across all `60/60` episodes (`0` mismatched limits; `50/60` `agent_called_done`, `7/60` `budget_sim_time_exhausted`, `3/60` `budget_consecutive_no_physical_action`, `0/60` `budget_api_turns_exhausted`). All `60/60` episodes passed ATIF v1.6 schema validation, `summary.json`/`reward.json` consistency checks, exact `5 tasks × 4 seeds × 3 repeats` matrix checks, `1,468/1,468` zero-error `get_privileged_state()` checks, and `1,874`-file (`60` transcripts + `60` episode JSONs + `1,754` frames) Hugging Face parity checks (`0` trial exceptions). `cost_usd` is left blank because the upstream endpoint does not return per-request USD billing.
