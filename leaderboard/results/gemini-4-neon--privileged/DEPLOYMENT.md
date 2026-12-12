# Gemini 4 Neon (`privileged`) Evaluation Deployment Notes

Reproducibility configuration for the official 60-episode **Gemini 4 Neon** evaluation on RoboRookie (`privileged` track — Known K + GT Pose). See [`episodes.md`](episodes.md) and [`aggregate.json`](aggregate.json) for full per-episode and aggregate metrics.

## Configuration

| Setting | Value |
|---|---|
| **Model / Slug** | `Gemini 4 Neon` (`gemini-4-neon`, Proprietary, Google DeepMind) |
| **Served Model ID** | `gemini-4-neon-medium` (`reasoning_effort=medium`) |
| **Track & Matrix** | `privileged` — 60 episodes (`5 tasks × 4 official seeds × 3 repeats`, exact `K` + `get_privileged_state()`, `--pilot` hidden guardrails: `300 s` sim time, `1,000` API turns, `30` consecutive non-physical turns) |
| **Harness & Revision** | `agy-cli` (Antigravity CLI `1.5.29` + RoboRookie MCP); Harbor `0.28.0`, container-isolated `roborookie-agent:py312`, `action_mode=ee_pose`, RoboRookie `main@7748a56` |
| **Context & Images** | Unbounded history (`keep_image_turns=0`), zero truncation/resizing (`head`: `640×480`, wrists: `384×288`); observed peak `397,543` tokens (`96.84%` prompt cache hit rate) |
| **Privileged State (`get_privileged_state`)** | Exact target count `K` disclosed in `reset()` (`15/15` `100.0%` empty-stop accuracy on `K = 0` episodes); `1,626` calls across `60/60` episodes (`0` errors, `0` non-finite outputs, `0` `pixel_to_3d` calls) |
| **Sampling & CoT** | `reasoning_effort=medium`, provider defaults for `max_tokens`/`temperature`/`top_p`/`top_k`; native multi-turn reasoning preserved (`0` `<think>` leaks) |
| **Artifacts (HF Public)** | [`Elvinky/roborookie-eval-media/gemini-4-neon--privileged`](https://huggingface.co/datasets/Elvinky/roborookie-eval-media/tree/main/gemini-4-neon--privileged) (`60` `transcript.md`, `60` ATIF v1.6 `episode.json`, `757` `obs_frames/*.jpg`; `.mp4` videos omitted by policy) |

## Hardware & Execution

- **Host**: `2× NVIDIA RTX 5090` (32 GB VRAM each), `32` vCPUs, `118 GiB` RAM, Docker images `roborookie-sim:isaac51` & `roborookie-agent:py312`, `3` concurrent Isaac Sim slots per GPU (`n_concurrent_trials=6`, total runtime `3h 41m 39s`).
- **Tool Isolation & Guardrails**: `agy-cli` runs with RoboRookie's canonical `privileged` system prompt and MCP tool set (`observe`, `move_arm`, `get_privileged_state`, `done`), enforcing a strict pre-tool allowlist restricting calls to RoboRookie MCP tools plus read-only `read_file` on `observe()` frames (`0` denied calls across all 60 episodes). Server-side `--pilot` guardrails (`sim=300 s`, `calls=1,000`, `no_phys=30`) are enforced per turn via `PostInvocation` `/end_turn` hooks (`3,107` turns recorded; rejected unreachable `move_arm` calls with empty `moved` do not reset the non-physical streak; `7/60` episodes terminated on `budget_sim_time_exhausted`, `0/60` on turn or non-physical caps).
- **Verification**: All `60/60` episodes passed ATIF v1.6 schema validation, `summary.json`/`reward.json` consistency checks, `1,626/1,626` zero-error `get_privileged_state()` checks, `0` non-empty stderr logs, and `877`-file (`60` transcripts + `60` episode JSONs + `757` frames) Hugging Face parity checks. `cost_usd` is left blank because per-request USD billing is not returned.
