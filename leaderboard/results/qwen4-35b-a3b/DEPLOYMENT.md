# Qwen4-35B-A3B (`standard`) Evaluation Deployment Notes

Reproducibility configuration for the official 60-episode **Qwen4-35B-A3B** evaluation on RoboRookie (`standard` track). See [`episodes.md`](episodes.md) and [`aggregate.json`](aggregate.json) for full per-episode and aggregate metrics.

## Configuration

| Setting | Value |
|---|---|
| **Model / Slug** | `Qwen4-35B-A3B` (`qwen4-35b-a3b`, Open-Weight MoE 35B total / 3B active) |
| **Serving Engine & Precision** | `llama.cpp b13091` (`llama-server`), unquantized **BF16** (`Qwen4-35B-A3B-BF16.gguf` + `mmproj-Qwen4-35B-A3B-BF16.gguf`), FlashAttention (`-fa on`), lossless MTP speculative decoding (`--spec-type draft-mtp`), PLE table on host RAM (`-ot per_layer_token_embd=CPU`) |
| **Track & Matrix** | `standard` — 60 episodes (`5 tasks × 4 official seeds × 3 repeats`, `--pilot` 300 s sim-time cap, no agent turn/wall cap) |
| **Harness & Revision** | `roborookie-nanobot` (`nanobot-ai`, Harbor `0.28.0`, container-isolated `roborookie-agent:py312`, `action_mode=ee_pose`), RoboRookie `main@57b984e` |
| **Context & Images** | Native `1,048,576`-token context (`-c 1048576 -np 1`), unbounded history (`keep_image_turns=0`), zero truncation/resizing (`head`: `640×480`, wrists: `384×288`); observed peak `1,048,576` tokens (`2/60` hit 1M cap) |
| **Sampling & CoT** | `max_tokens=32768`, `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `api_timeout_s=1800.0`; native multi-turn `reasoning_content` preserved (`--jinja --reasoning-format deepseek`) |
| **Artifacts (HF Public)** | [`Elvinky/roborookie-eval-media/qwen4-35b-a3b`](https://huggingface.co/datasets/Elvinky/roborookie-eval-media/tree/main/qwen4-35b-a3b) (`60` `transcript.md`, `60` ATIF v1.6 `episode.json`, `9,806` `obs_frames/*.jpg`; `.mp4` videos omitted by policy) |

## Hardware & Execution

- **Host**: `8× NVIDIA A800-SXM4-80GB`, `128` vCPUs, `2.0 TiB` RAM, Docker images `roborookie-sim:isaac51` & `roborookie-agent:py312`, `4` concurrent trials (`n_concurrent_trials=4`, peak `50.6 GiB` even GPUs / `62.3 GiB` odd GPUs + Isaac Sim).
- **Self-Hosted Serving**: Four BF16 `llama-server` replicas (`2` GPUs each via `-ngl 99 -sm layer`) co-located with `4` Isaac Sim containers on odd GPUs (`GPU 1, 3, 5, 7`) behind a local zero-mutation session-sticky reverse proxy preserving KV prefix affinity (no prompt or sampling modifications).
- **Verification**: All `60/60` episodes passed ATIF v1.6 schema validation, `summary.json`/`reward.json` consistency checks, and `9,926`-file (`60` transcripts + `60` episode JSONs + `9,806` frames) Hugging Face parity checks. `cost_usd` is left blank for self-hosted inference.
