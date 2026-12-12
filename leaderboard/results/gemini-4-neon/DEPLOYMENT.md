# Gemini 4 Neon (`standard`) Evaluation Deployment Notes

Reproducibility configuration for the official 60-episode **Gemini 4 Neon** evaluation on RoboRookie (`standard` track). See [`episodes.md`](episodes.md) and [`aggregate.json`](aggregate.json) for full per-episode and aggregate metrics.

## Configuration

| Setting | Value |
|---|---|
| **Model / Slug** | `Gemini 4 Neon` (`gemini-4-neon`, Proprietary, Google DeepMind) |
| **Served Model ID** | `gemini-4-neon-medium` (`reasoning_effort=medium`) |
| **Track & Matrix** | `standard` — 60 episodes (`5 tasks × 4 official seeds × 3 repeats`, `--pilot` 300 s sim-time cap, no agent turn/wall cap) |
| **Harness & Revision** | `roborookie-nanobot` (`21/60`, `nanobot-ai 0.5.0`) + `agy-cli` (`39/60`, Antigravity CLI `1.5.28` + RoboRookie MCP); Harbor `0.28.0`, container-isolated `roborookie-agent:py312`, `action_mode=ee_pose`, RoboRookie `main@57b984e` |
| **Context & Images** | Unbounded history (`keep_image_turns=0`), zero truncation/resizing (`head`: `640×480`, wrists: `384×288`); observed peak `428,713` tokens |
| **Sampling & CoT** | `reasoning_effort=medium`, `max_tokens=65536` (`roborookie-nanobot`), provider defaults for `temperature`/`top_p`/`top_k`; native reasoning preserved across both harnesses (`0` `<think>` leaks) |
| **Artifacts (HF Public)** | [`Elvinky/roborookie-eval-media/gemini-4-neon`](https://huggingface.co/datasets/Elvinky/roborookie-eval-media/tree/main/gemini-4-neon) (`60` `transcript.md`, `60` ATIF v1.6 `episode.json`, `6,502` `obs_frames/*.jpg`; `.mp4` videos omitted by policy) |

## Hardware & Execution

- **Host**: `2× NVIDIA RTX 5090` (32 GB VRAM each), `32` vCPUs, `118 GiB` RAM, Docker images `roborookie-sim:isaac51` & `roborookie-agent:py312`, up to `3` concurrent Isaac Sim slots per GPU (`n_concurrent_trials=6`, `~6.7 GiB` VRAM/slot).
- **Harness Parity & Tool Isolation**: Both harnesses share the identical `roborookie/protocol.py` system prompt and atomic tool set (`observe`, `move_arm`, `done`); `agy-cli` enforces a strict pre-tool allowlist restricting calls to RoboRookie MCP tools plus read-only `read_file` on `observe()` frames (`0` denied calls).
- **Verification**: All `60/60` episodes passed ATIF v1.6 schema validation, `summary.json`/`reward.json` consistency checks, and `6,622`-file (`60` transcripts + `60` episode JSONs + `6,502` frames) Hugging Face parity checks. `cost_usd` is left blank because per-request USD billing is not returned.
