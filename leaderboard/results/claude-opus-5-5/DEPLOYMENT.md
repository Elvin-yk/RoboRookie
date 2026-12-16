# Claude Opus 5.5 (`standard`) Evaluation Deployment Notes

Reproducibility configuration for the **Claude Opus 5.5** evaluation on RoboRookie (`standard` track — currently **In Progress, 36/60 trials** completed with `0` exceptions; remaining 24 slots are marked `PENDING` in [`episodes.md`](episodes.md) and [`episodes.csv`](episodes.csv) for continuation). See [`aggregate.json`](aggregate.json) for interim metrics on the completed 36-episode subset.

## Configuration

| Setting | Value |
|---|---|
| **Model / Slug** | `Claude Opus 5.5` (`claude-opus-5-5`, Proprietary, Anthropic) |
| **Served Model ID** | `claude-opus-5-5` (`--effort medium` via Claude Code) / `claude-opus-5-5-medium` (`reasoning_effort=medium` via `agy-cli`) |
| **Track & Matrix** | `standard` — `36/60` completed (`cabinet_gold`: `10/12`, `cat_litter`: `8/12`, `foam_parcel`: `8/12`, `fruit_basket`: `7/12`, `valet_tokens`: `3/12`; `24/60` `PENDING`), `5 tasks × 4 official seeds × 3 repeats`, `--pilot` hidden guardrails (`300 s` sim time, `1,000` API turns, `30` consecutive non-physical turns) |
| **Harness & Revision** | `claude-code` (`31/36`, Claude Code CLI `2.1.346` + strict RoboRookie MCP) + `agy-cli` (`5/36`, Antigravity CLI `1.5.29` / `1.5.30` + RoboRookie MCP); Harbor `0.28.0`, container-isolated `roborookie-sim:isaac51` & `roborookie-agent:py312`, `action_mode=ee_pose`, RoboRookie `main@f74d461` |
| **Context & Images** | Unbounded history (`keep_image_turns=0`), zero truncation/resizing (`head`: `640×480`, wrists: `384×288`); `861.6M` input tokens (`852.9M` cached, `98.99%` cache hit rate), `3.06M` output tokens, observed peak `372,500` tokens |
| **Sampling & CoT** | `effort=medium` / `reasoning_effort=medium`, provider defaults for `max_tokens`/`temperature`/`top_p`/`top_k` (for native `roborookie-nanobot` continuation, set `--reasoning_effort medium` plus official `--max_tokens` and `--temperature` per `docs/HARBOR_EVAL.md`); native multi-turn reasoning preserved (`0` `<think>` leaks) |
| **Artifacts (HF Public)** | [`Elvinky/roborookie-eval-media/claude-opus-5-5`](https://huggingface.co/datasets/Elvinky/roborookie-eval-media/tree/main/claude-opus-5-5) (`36` `transcript.md`, `36` ATIF v1.6 `episode.json`, `8,948` `obs_frames/*.jpg`; `.mp4` videos omitted by policy) |

## Hardware, Continuation & Verification

- **Host & Concurrency**: `2× NVIDIA RTX 5090` (32 GB VRAM each), `32` vCPUs, `118 GiB` RAM, Docker images `roborookie-sim:isaac51` & `roborookie-agent:py312`, `n_concurrent_trials=1` per harness (`~6.8 GiB` VRAM/slot).
- **Harness Parity & Tool Isolation**: Both `claude-code` (`--tools ""` + `--strict-mcp-config`) and `agy-cli` (strict pre-tool allowlist) share RoboRookie's canonical `standard` system prompt and expose strictly the three atomic RoboRookie tools (`observe`, `move_arm`, `done`), with per-turn `/end_turn` non-physical accounting (`move_arm` calls with empty `moved` do not reset the non-physical streak).
- **Continuation (`24/60` remaining `PENDING` slots)**: Follow [`docs/HARBOR_EVAL.md`](../../../docs/HARBOR_EVAL.md) to run only the remaining `PENDING` slots in [`episodes.csv`](episodes.csv):
  - `cabinet_gold`: `seed=2` (`r3`), `seed=6` (`r3`) — `2` episodes
  - `cat_litter`: `seed=0, 3, 5, 19` (`r3` each) — `4` episodes
  - `foam_parcel`: `seed=0, 1, 5, 14` (`r3` each) — `4` episodes
  - `fruit_basket`: `seed=0, 2, 4` (`r3` each), `seed=8` (`r2–3`) — `5` episodes
  - `valet_tokens`: `seed=0` (`r2–3`), `seed=1` (`r2–3`), `seed=11` (`r2–3`), `seed=12` (`r1–3`) — `9` episodes
  - Compile with `scripts/compile_harbor_tasks.py --track standard --action_mode ee_pose --no_video --api_format anthropic_messages --provider anthropic --api_key_name ANTHROPIC_API_KEY --reasoning_effort medium --api_timeout_s 1800` (or equivalent `claude-code` / `agy-cli` medium-effort harness), re-export the combined `60/60` set via `scripts/export_harbor_results.py --track standard --hf_repo <hf_user>/roborookie-eval-media --hf_upload --init_matrix`, and sync to `leaderboard/leaderboard.json` and root `README.md` once all `60/60` trials complete.
- **Verification**: All `36/36` completed episodes passed `exc=None` checks, ATIF v1.6 schema validation, `summary.json`/`reward.json` consistency checks, and `9,020`-file (`36` transcripts + `36` episode JSONs + `8,948` frames) Hugging Face parity checks. Interim metrics in `aggregate.json` (`status="in_progress"`, `SR=30.6%` / `11/36`, `Completion=36.7%`) reflect only the completed `36/60` subset (not balanced across all 5 tasks) and are intentionally excluded from `leaderboard/leaderboard.json` and the ranked 60-episode table in root `README.md` until `60/60` completion. `cost_usd` is left blank because per-request USD billing is not returned.
