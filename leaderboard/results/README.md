# RoboRookie Experiment Results & Evaluation Artifacts

This directory stores complete per-episode evaluation tables, linked Chain-of-Thought (CoT) traces, merged episode JSONs, and model deployment notes for all evaluated models. It is the canonical experiment log used by collaborators and for paper reporting.

> **Artifact Storage Policy (Lightweight Summaries Only in GitHub)**: Commit **only 4 lightweight summary files per `(model, track)`** to GitHub (`episodes.md`, `episodes.csv`, `aggregate.json`, `DEPLOYMENT.md`). Upload all per-trial artifacts (`trials/<task>_seed<S>_r<R>/{transcript.md, episode.json, obs_frames/*.jpg}`) to a **public Hugging Face Dataset** under your own HF account and link them via `transcript_url`, `episode_json_url`, and `obs_frames_url`. Timelapse `.mp4` videos are omitted by default (synthesize locally from frames if needed).

---

## For AI Agents (Copy & Paste Prompt)

Collaborators evaluating a new model can paste this prompt directly into their AI coding agent (Claude Code, Codex, Cursor, etc.):

```text
Follow https://github.com/Elvin-yk/RoboRookie/blob/main/leaderboard/results/README.md and docs/HARBOR_EVAL.md to evaluate <MODEL_NAME> and submit the complete per-episode results:

1. Before compiling `job.yaml` (`scripts/compile_harbor_tasks.py`), look up `<MODEL_NAME>`'s official output-token limit, context window, and recommended sampling settings, and explicitly set `--max_tokens` and `--temperature` (plus `--reasoning_effort` if supported) rather than relying on harness defaults. Specify `--track <standard|depth_3d|privileged>` (default `standard`).
2. Run the official 60-episode RoboRookie Harbor evaluation (5 tasks × 4 canonical seeds × 3 repeats, action_mode=ee_pose) using `harbor run -c job.yaml` (or locate the existing Harbor job output directory under `<HARBOR_JOBS_DIR>`).
3. Verify Hugging Face CLI authentication (`huggingface-cli whoami`); if not signed in, ask me to log into my Hugging Face account (`huggingface-cli login` or `HF_TOKEN`).
4. Run `scripts/export_harbor_results.py` to export the unified 35-column tables and publish per-observe() RGB frames to my public Hugging Face Dataset:
   python scripts/export_harbor_results.py \
     --jobs_dir <HARBOR_JOBS_DIR> \
     --out_dir leaderboard/results/<RESULTS_DIR> \
     --model_name "<MODEL_NAME>" \
     --model_slug <MODEL_SLUG> \
     --track <standard|depth_3d|privileged> \
     --organization "<ORG>" \
     --hf_repo <MY_HF_USERNAME>/roborookie-eval-media \
     --hf_upload \
     --init_matrix
   (Directory convention: `<model_slug>` for `standard`, `<model_slug>--3d` for `depth_3d`, `<model_slug>--privileged` for `privileged`.)
5. Add `leaderboard/results/<RESULTS_DIR>/DEPLOYMENT.md` documenting hardware, precision, exact generation/sampling parameters (`max_tokens`, `temperature`, `reasoning_effort`, `top_p`/`top_k`), and any serving optimizations (if self-hosted), and add a row to the Model Index table in `leaderboard/results/README.md`.
6. Verify that ZERO `trials/` files or media files (`*.jpg`, `*.png`, `*.mp4`) are staged in Git (only `episodes.md`, `episodes.csv`, `aggregate.json`, `DEPLOYMENT.md`), all 35 columns match between `episodes.csv` and `episodes.md` with working Hugging Face links (`transcript_url`, `episode_json_url`, `obs_frames_url`), run `pytest -v tests/test_export_results.py`, and open a Pull Request to `Elvin-yk/RoboRookie`.
```

---

## Model Index

| Model | Track | Directory | Harness | Status | Per-Episode Table | Raw CSV | Deployment / Reproducibility |
|---|---|---|---|---|---|---|---|
| GPT-6.3 Astra | `standard` | `gpt-6-3-astra` | `roborookie-nanobot` | Completed (60/60 trials) | [`episodes.md`](gpt-6-3-astra/episodes.md) | [`episodes.csv`](gpt-6-3-astra/episodes.csv) | [`DEPLOYMENT.md`](gpt-6-3-astra/DEPLOYMENT.md) |
| GPT-6.3 Astra | `depth_3d` | `gpt-6-3-astra--3d` | `roborookie-nanobot` | Completed (60/60 trials) | [`episodes.md`](gpt-6-3-astra--3d/episodes.md) | [`episodes.csv`](gpt-6-3-astra--3d/episodes.csv) | [`DEPLOYMENT.md`](gpt-6-3-astra--3d/DEPLOYMENT.md) |
| GPT-6.3 Astra | `privileged` | `gpt-6-3-astra--privileged` | `roborookie-nanobot` | Completed (60/60 trials) | [`episodes.md`](gpt-6-3-astra--privileged/episodes.md) | [`episodes.csv`](gpt-6-3-astra--privileged/episodes.csv) | [`DEPLOYMENT.md`](gpt-6-3-astra--privileged/DEPLOYMENT.md) |
| GPT-6.2 Astra | `standard` | `gpt-6-2-astra` | `roborookie-nanobot` | Completed (60/60 trials) | [`episodes.md`](gpt-6-2-astra/episodes.md) | [`episodes.csv`](gpt-6-2-astra/episodes.csv) | [`DEPLOYMENT.md`](gpt-6-2-astra/DEPLOYMENT.md) |
| GPT-6.2 Astra | `depth_3d` | `gpt-6-2-astra--3d` | `roborookie-nanobot` | Completed (60/60 trials) | [`episodes.md`](gpt-6-2-astra--3d/episodes.md) | [`episodes.csv`](gpt-6-2-astra--3d/episodes.csv) | [`DEPLOYMENT.md`](gpt-6-2-astra--3d/DEPLOYMENT.md) |
| GPT-6.2 Astra | `privileged` | `gpt-6-2-astra--privileged` | `roborookie-nanobot` | Completed (60/60 trials) | [`episodes.md`](gpt-6-2-astra--privileged/episodes.md) | [`episodes.csv`](gpt-6-2-astra--privileged/episodes.csv) | [`DEPLOYMENT.md`](gpt-6-2-astra--privileged/DEPLOYMENT.md) |
| Gemini 4 Neon | `standard` | `gemini-4-neon` | `roborookie-nanobot + agy-cli` | Completed (60/60 trials) | [`episodes.md`](gemini-4-neon/episodes.md) | [`episodes.csv`](gemini-4-neon/episodes.csv) | [`DEPLOYMENT.md`](gemini-4-neon/DEPLOYMENT.md) |
| Gemini 4 Neon | `depth_3d` | `gemini-4-neon--3d` | `agy-cli` | Completed (60/60 trials) | [`episodes.md`](gemini-4-neon--3d/episodes.md) | [`episodes.csv`](gemini-4-neon--3d/episodes.csv) | [`DEPLOYMENT.md`](gemini-4-neon--3d/DEPLOYMENT.md) |
| Gemini 4 Neon | `privileged` | `gemini-4-neon--privileged` | `agy-cli` | Completed (60/60 trials) | [`episodes.md`](gemini-4-neon--privileged/episodes.md) | [`episodes.csv`](gemini-4-neon--privileged/episodes.csv) | [`DEPLOYMENT.md`](gemini-4-neon--privileged/DEPLOYMENT.md) |
| Qwen4-Max | `standard` | `qwen4-max` | `roborookie-nanobot` | Completed (60/60 trials) | [`episodes.md`](qwen4-max/episodes.md) | [`episodes.csv`](qwen4-max/episodes.csv) | [`DEPLOYMENT.md`](qwen4-max/DEPLOYMENT.md) |
| Qwen4-Max | `depth_3d` | `qwen4-max--3d` | `roborookie-nanobot` | Completed (60/60 trials) | [`episodes.md`](qwen4-max--3d/episodes.md) | [`episodes.csv`](qwen4-max--3d/episodes.csv) | [`DEPLOYMENT.md`](qwen4-max--3d/DEPLOYMENT.md) |
| Qwen4-Max | `privileged` | `qwen4-max--privileged` | `roborookie-nanobot` | Completed (60/60 trials) | [`episodes.md`](qwen4-max--privileged/episodes.md) | [`episodes.csv`](qwen4-max--privileged/episodes.csv) | [`DEPLOYMENT.md`](qwen4-max--privileged/DEPLOYMENT.md) |
| Qwen4-35B-A3B | `standard` | `qwen4-35b-a3b` | `roborookie-nanobot` | Completed (60/60 trials) | [`episodes.md`](qwen4-35b-a3b/episodes.md) | [`episodes.csv`](qwen4-35b-a3b/episodes.csv) | [`DEPLOYMENT.md`](qwen4-35b-a3b/DEPLOYMENT.md) |
| Qwen4-35B-A3B | `depth_3d` | `qwen4-35b-a3b--3d` | `roborookie-nanobot` | Completed (60/60 trials) | [`episodes.md`](qwen4-35b-a3b--3d/episodes.md) | [`episodes.csv`](qwen4-35b-a3b--3d/episodes.csv) | [`DEPLOYMENT.md`](qwen4-35b-a3b--3d/DEPLOYMENT.md) |
| Qwen4-35B-A3B | `privileged` | `qwen4-35b-a3b--privileged` | `roborookie-nanobot` | Completed (60/60 trials) | [`episodes.md`](qwen4-35b-a3b--privileged/episodes.md) | [`episodes.csv`](qwen4-35b-a3b--privileged/episodes.csv) | [`DEPLOYMENT.md`](qwen4-35b-a3b--privileged/DEPLOYMENT.md) |
| DeepSeek-V4.1-Flash | `standard` | `deepseek-v4-1-flash` | `roborookie-nanobot` | Completed (60/60 trials) | [`episodes.md`](deepseek-v4-1-flash/episodes.md) | [`episodes.csv`](deepseek-v4-1-flash/episodes.csv) | [`DEPLOYMENT.md`](deepseek-v4-1-flash/DEPLOYMENT.md) |
| DeepSeek-V4.1-Flash | `depth_3d` | `deepseek-v4-1-flash--3d` | `roborookie-nanobot` | Completed (60/60 trials) | [`episodes.md`](deepseek-v4-1-flash--3d/episodes.md) | [`episodes.csv`](deepseek-v4-1-flash--3d/episodes.csv) | [`DEPLOYMENT.md`](deepseek-v4-1-flash--3d/DEPLOYMENT.md) |
| DeepSeek-V4.1-Flash | `privileged` | `deepseek-v4-1-flash--privileged` | `roborookie-nanobot` | Completed (60/60 trials) | [`episodes.md`](deepseek-v4-1-flash--privileged/episodes.md) | [`episodes.csv`](deepseek-v4-1-flash--privileged/episodes.csv) | [`DEPLOYMENT.md`](deepseek-v4-1-flash--privileged/DEPLOYMENT.md) |
| Claude Opus 5.5 | `standard` | `claude-opus-5-5` | `claude-code + agy-cli` | In Progress (36/60 trials) | [`episodes.md`](claude-opus-5-5/episodes.md) | [`episodes.csv`](claude-opus-5-5/episodes.csv) | [`DEPLOYMENT.md`](claude-opus-5-5/DEPLOYMENT.md) |

---

## Standard Directory Layout (Per Model × Track)

Directory naming convention under `leaderboard/results/`:
- `standard`: `<model_slug>/`
- `depth_3d` (`+3D Tools`): `<model_slug>--3d/`
- `privileged` (`Known K + GT Pose`): `<model_slug>--privileged/`

To sync all `leaderboard/results/*/aggregate.json` records into `leaderboard/leaderboard.json` and render the README or full 3-track Markdown tables:

```bash
python scripts/summarize_leaderboard.py --sync_results leaderboard/results --markdown --readme
python scripts/summarize_leaderboard.py --markdown --all_tracks
```

**1. Committed to GitHub (`leaderboard/results/<results_dir>/` — strictly 4 lightweight summary files, ZERO `trials/`):**

```text
leaderboard/results/<results_dir>/
├── episodes.md          # Complete 60-row table (5 tasks × 4 official seeds × 3 repeats), identical 35 columns as CSV
├── episodes.csv         # Machine-readable CSV (exact same 35 column names and order as episodes.md)
├── aggregate.json       # Model-level summary matching leaderboard/leaderboard.json schema
└── DEPLOYMENT.md        # Concise reproducibility notes (model ID, harness/revision, sampling, hardware & verification)
```

**2. Hosted on Public Hugging Face Dataset (`<your_hf_user>/<dataset_repo>/<results_dir>/`):**

```text
<results_dir>/trials/<task_id>_seed<S>_r<R>/
├── transcript.md        # Human-readable turn-by-turn CoT, tool calls, env feedback & per-observe() HF image links
├── episode.json         # Unified machine-readable JSON (ATIF v1.6 trajectory + verifier summary + metrics)
└── obs_frames/
    ├── obs_001_head.jpg         # Exact RGB frames returned to the agent on observe() call #1
    ├── obs_001_left_wrist.jpg
    ├── obs_001_right_wrist.jpg
    └── ...
```

---

## Output Files Produced Per Trial

| Output File | Contents | Storage Location |
|---|---|---|
| `transcript.md` | Turn-by-turn Chain-of-Thought (`reasoning_content`), tool calls, env feedback, episode metrics, and clickable per-`observe()` HF image links | **Hugging Face Public Dataset** (`transcript_url`) |
| `episode.json` | Single unified machine-readable JSON combining the complete Harbor ATIF v1.6 trajectory (full untruncated CoT, actions, per-turn token usage) and the authoritative `BlackBoxVerifier` summary | **Hugging Face Public Dataset** (`episode_json_url`) |
| `obs_frames/obs_<N>_<cam>.jpg` | Every RGB camera image returned to the agent during each `observe()` call | **Hugging Face Public Dataset** (`obs_frames_url`) |

---

## Per-Episode Table Template (Unified 35 Columns)

`episodes.md` and `episodes.csv` share the **exact same 35 column names and column order**, aligned 1-to-1 with root [`README.md`](../../README.md#scoring--metrics) and [`leaderboard/leaderboard.json`](../leaderboard.json).

### Markdown Template (`episodes.md`)

```markdown
| model | track | harness | action_mode | task_id | seed | repeat | outcome | sr | false_done | fail | time_weighted_sr | completion_rate | completed | K_total | empty_stop | world_complete | spill_ratio | false_discard | T_sim_s | post_clear_sim_s | post_clear_calls | observe_calls | action_calls | T_infer_s | T_wall_s | prompt_tokens | cached_tokens | completion_tokens | peak_context_tokens | cost_usd | termination_reason | transcript_url | episode_json_url | obs_frames_url |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|
| ExampleModel | `standard` | roborookie-nanobot | ee_pose | `cabinet_gold` | 0 | 1 | `SUCCESS` | 1 | 0 | 0 | 0.571 | 1.00 | 2 | 2 | — | 1 | 0.000 | 0 | 45.0 | 6.2 | 2 | 4 | 4 | 32.4 | 48.1 | 28400 | 20480 | 1850 | 9200 | 0.0420 | `agent_called_done` | [transcript.md](https://huggingface.co/datasets/<hf_user>/<dataset>/blob/main/<results_dir>/trials/cabinet_gold_seed0_r1/transcript.md) | [episode.json](https://huggingface.co/datasets/<hf_user>/<dataset>/resolve/main/<results_dir>/trials/cabinet_gold_seed0_r1/episode.json) | [obs_frames (HF)](https://huggingface.co/datasets/<hf_user>/<dataset>/tree/main/<results_dir>/trials/cabinet_gold_seed0_r1/obs_frames) |
| ExampleModel | `standard` | roborookie-nanobot | ee_pose | `cabinet_gold` | 0 | 2 | `PENDING` | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
```

### CSV Template (`episodes.csv`)

```csv
model,track,harness,action_mode,task_id,seed,repeat,outcome,sr,false_done,fail,time_weighted_sr,completion_rate,completed,K_total,empty_stop,world_complete,spill_ratio,false_discard,T_sim_s,post_clear_sim_s,post_clear_calls,observe_calls,action_calls,T_infer_s,T_wall_s,prompt_tokens,cached_tokens,completion_tokens,peak_context_tokens,cost_usd,termination_reason,transcript_url,episode_json_url,obs_frames_url
ExampleModel,standard,roborookie-nanobot,ee_pose,cabinet_gold,0,1,SUCCESS,True,False,False,0.571429,1.0,2,2,,True,0.0,0,45.0,6.2,2,4,4,32.4,48.1,28400,20480,1850,9200,0.042,agent_called_done,https://huggingface.co/datasets/<hf_user>/<dataset>/blob/main/<results_dir>/trials/cabinet_gold_seed0_r1/transcript.md,https://huggingface.co/datasets/<hf_user>/<dataset>/resolve/main/<results_dir>/trials/cabinet_gold_seed0_r1/episode.json,https://huggingface.co/datasets/<hf_user>/<dataset>/tree/main/<results_dir>/trials/cabinet_gold_seed0_r1/obs_frames
```

---

## Official Metric Dictionary (35 Columns)

| Column Group | Columns | Meaning |
|---|---|---|
| **Identity (7)** | `model`, `track`, `harness`, `action_mode`, `task_id`, `seed`, `repeat` | Model name, evaluation track (`standard` / `depth_3d` / `privileged`), evaluation harness, action interface (`ee_pose` / `joint_pos` / `both`), task ID, official seed, repeat (`1..3`) |
| **Core Outcomes (9)** | `outcome`, `sr`, `false_done`, `fail`, `time_weighted_sr`, `completion_rate`, `completed`, `K_total`, `empty_stop` | Mutually exclusive 3-way verdict (`SR + False Done + Fail = 100%`): `SUCCESS` (`sr=1`), `FALSE_DONE` (`false_done=1`), `FAIL` (`fail=1`); `Time-Weighted SR = I(SUCCESS) / (1 + T_sim / 60)`; `Completion Rate = completed / K_total` (`K_total > 0`); `K = 0 Empty Stop` accuracy when `K_total == 0` |
| **Key Diagnostics (8)** | `world_complete`, `spill_ratio`, `false_discard`, `T_sim_s`, `post_clear_sim_s`, `post_clear_calls`, `observe_calls`, `action_calls` | `world_complete`: physical clearance regardless of `done()` (`world_complete - sr` quantifies tasks solved physically where the agent failed to stop); `spill_ratio`: fraction of clean pellets/foam/apples spilled (diagnostic only, never a failure); `false_discard`: healthy apples mistakenly thrown in the waste bin (`fruit_basket` only); `T_sim_s`: simulated physical seconds; `post_clear_sim_s` / `post_clear_calls`: extra verification time and tool calls spent after physical completion before calling `done()`; `observe_calls` / `action_calls`: active perception vs physical manipulation call counts |
| **Runtime & Cost (8)** | `T_infer_s`, `T_wall_s`, `prompt_tokens`, `cached_tokens`, `completion_tokens`, `peak_context_tokens`, `cost_usd`, `termination_reason` | Pure model inference seconds (`T_infer_s`), real-world end-to-end seconds (`T_wall_s`), cumulative token breakdown (`prompt_tokens`, `cached_tokens`, `completion_tokens`), peak single-turn context length, USD cost, and episode termination reason / exception name |
| **Artifact Links (3)** | `transcript_url`, `episode_json_url`, `obs_frames_url` | Public **Hugging Face Dataset URLs** to `transcript.md` (CoT), `episode.json` (unified trace + verifier JSON), and `obs_frames/` |

---

## Collaborator Manual CLI: Export Results & Publish RGB Frames to Hugging Face

1. **Authenticate to your own Hugging Face account** (one-time per machine; public Dataset repos are free):
   ```bash
   pip install huggingface_hub
   huggingface-cli login   # or export HF_TOKEN=hf_...
   ```
2. **Export the Harbor job & auto-publish `obs_frames/` to your public HF Dataset**:
   ```bash
   python scripts/export_harbor_results.py \
     --jobs_dir ./harbor_jobs/<job_timestamp> \
     --out_dir leaderboard/results/<results_dir> \
     --model_name "<Model Display Name>" \
     --model_slug <model_slug> \
     --track standard \
     --organization "<Org>" \
     --hf_repo <your_hf_username>/roborookie-eval-media \
     --hf_upload \
     --init_matrix
   ```
   - Prefer manual upload? Replace `--hf_upload` with `--media_dir ./hf_media_staging` and run:
     ```bash
     huggingface-cli upload --repo-type dataset <your_hf_username>/roborookie-eval-media ./hf_media_staging/<results_dir> <results_dir>
     ```
3. **Commit `leaderboard/results/<results_dir>/` (including `DEPLOYMENT.md`) and open a PR.**
