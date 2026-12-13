# GPT-6.2 Astra (`standard`) Evaluation Deployment Notes

Reproducibility configuration for the official 60-episode **GPT-6.2 Astra** evaluation on RoboRookie (`standard` track). See [`episodes.md`](episodes.md) and [`aggregate.json`](aggregate.json) for full per-episode and aggregate metrics.

## Configuration

| Setting | Value |
|---|---|
| **Model / Slug** | `GPT-6.2 Astra` (`gpt-6-2-astra`, OpenAI) |
| **Served Model ID** | `gpt-6.2-astra` (OpenAI-compatible Chat Completions) |
| **Track & Matrix** | `standard` — 60 episodes (`5 tasks × 4 official seeds × 3 repeats`, `--pilot` 300 s sim-time cap; final episode `cat_litter_seed3_r3` finalized at `1,014` API turns under default `--pilot` `--max_calls 1000` guardrail as `budget_calls_exhausted` / `FAIL`) |
| **Harness & Revision** | `roborookie-nanobot` (`nanobot-ai 0.5.0`, Harbor-compatible ATIF v1.6 layout, `action_mode=ee_pose`), RoboRookie `main` (`Dec 9` snapshot + `--max_calls 1000` cap on episode 60) |
| **Context & Images** | Unbounded history (`keep_image_turns=0`), zero truncation/resizing (`head`: `640×480`, wrists: `384×288`); observed peak `298,159` tokens |
| **Sampling & CoT** | `reasoning_effort=medium`, `max_tokens=128000` (initial trial `cabinet_gold_seed0_r1` at `32768`), provider defaults for `temperature`/`top_p`/`top_k` |
| **Artifacts (HF Public)** | [`Elvinky/roborookie-eval-media/gpt-6-2-astra`](https://huggingface.co/datasets/Elvinky/roborookie-eval-media/tree/main/gpt-6-2-astra) (`60` `transcript.md`, `60` ATIF v1.6 `episode.json`, `11,090` `obs_frames/*.jpg`; `.mp4` videos omitted by policy) |

## Hardware & Execution

- **Host**: `1× NVIDIA A800-SXM4-80GB` (80 GB VRAM), `144` vCPUs, `976 GiB` RAM, Isaac Sim `5.1` / PhysX `5`, up to `8` concurrent simulation slots on GPU 0.
- **Pass-Through Retry Gateway**: Local zero-mutation HTTP retry proxy forwarding `/v1/chat/completions` payloads unmodified with exponential backoff on transient `5xx`/network errors (no prompt or sampling modifications; `4xx`/quota errors passed through verbatim).
- **Verification**: All `60/60` episodes passed ATIF v1.6 schema validation, `summary.json` consistency checks, and `11,210`-file (`60` transcripts + `60` episode JSONs + `11,090` frames) Hugging Face parity checks (`0` trial exceptions). `cost_usd` is left blank because per-request USD billing is not returned; `cat_litter_seed3_r3` token totals (`98,445,754` prompt / `98,086,912` cached / `11,765` completion) are summed from its `1,014` recorded trajectory steps in `episode.json`.
