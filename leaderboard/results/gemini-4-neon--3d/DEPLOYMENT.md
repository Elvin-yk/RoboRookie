# Gemini 4 Neon (`depth_3d`) Evaluation Deployment Notes

Reproducibility configuration for the official 60-episode **Gemini 4 Neon** evaluation on RoboRookie (`depth_3d` track — `+3D Tools`). See [`episodes.md`](episodes.md) and [`aggregate.json`](aggregate.json) for full per-episode and aggregate metrics.

## Configuration

| Setting | Value |
|---|---|
| **Model / Slug** | `Gemini 4 Neon` (`gemini-4-neon`, Proprietary, Google DeepMind) |
| **Served Model ID** | `gemini-4-neon-medium` (`reasoning_effort=medium`) |
| **Track & Matrix** | `depth_3d` — 60 episodes (`5 tasks × 4 official seeds × 3 repeats`, `--pilot` 300 s sim-time cap, no agent turn/wall cap) |
| **Harness & Revision** | `agy-cli` (Antigravity CLI `1.5.28` + RoboRookie MCP); Harbor `0.28.0`, container-isolated `roborookie-agent:py312`, `action_mode=ee_pose`, RoboRookie `main@83e3357` |
| **Context & Images** | Unbounded history (`keep_image_turns=0`), zero truncation/resizing (`head`: `640×480`, wrists: `384×288`); observed peak `369,805` tokens |
| **3D Depth Tool (`pixel_to_3d`)** | Rendered `distance_to_image_plane` on all 3 cameras with live camera pose tracking (`update_latest_camera_pose=True`); `1,029` calls across `60/60` episodes (`head=368`, `left_wrist=321`, `right_wrist=340`), `2,893/2,893` (`100.0%`) valid points, `0` non-finite outputs |
| **Sampling & CoT** | `reasoning_effort=medium`, provider defaults for `max_tokens`/`temperature`/`top_p`/`top_k`; native multi-turn reasoning preserved (`0` `<think>` leaks) |
| **Artifacts (HF Public)** | [`Elvinky/roborookie-eval-media/gemini-4-neon--3d`](https://huggingface.co/datasets/Elvinky/roborookie-eval-media/tree/main/gemini-4-neon--3d) (`60` `transcript.md`, `60` ATIF v1.6 `episode.json`, `3,867` `obs_frames/*.jpg`; `.mp4` videos omitted by policy) |

## Hardware & Execution

- **Host**: `2× NVIDIA RTX 5090` (32 GB VRAM each), `32` vCPUs, `118 GiB` RAM, Docker images `roborookie-sim:isaac51` & `roborookie-agent:py312`, `3` concurrent Isaac Sim slots per GPU (`n_concurrent_trials=6`, `~7.1 GiB` VRAM/slot, total runtime `8h 11m 29s`).
- **Tool Isolation**: `agy-cli` runs with RoboRookie's canonical `depth_3d` system prompt and MCP tool set (`observe`, `move_arm`, `pixel_to_3d`, `done`), enforcing a strict pre-tool allowlist restricting calls to RoboRookie MCP tools plus read-only `read_file` on `observe()` frames (`0` denied calls across all 60 episodes).
- **Verification**: All `60/60` episodes passed ATIF v1.6 schema validation, `summary.json`/`reward.json` consistency checks, zero-NaN `pixel_to_3d` trace verification, `0` non-empty stderr logs, and `3,987`-file (`60` transcripts + `60` episode JSONs + `3,867` frames) Hugging Face parity checks. `cost_usd` is left blank because per-request USD billing is not returned.
