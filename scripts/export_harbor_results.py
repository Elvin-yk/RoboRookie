#!/usr/bin/env python3
"""Export Harbor 0.28.0 RoboRookie job outputs into GitHub-ready per-episode tables and HF-linked RGB frames.

Generates inside ``--out_dir`` (typically ``leaderboard/results/<results_dir>/``, lightweight summaries ONLY):
  - ``episodes.csv``   : 35-column per-episode table aligned 1-to-1 with root README.md official metrics (including ``track``).
  - ``episodes.md``    : GitHub Markdown table using the EXACT same 35 column names and order as ``episodes.csv``,
                         with clickable Hugging Face links to ``transcript.md``, ``episode.json``, and ``obs_frames/``.
  - ``aggregate.json`` : Model-level summary compatible with ``leaderboard/leaderboard.json``.

Per-trial artifacts (Hugging Face Public Dataset — NEVER committed to GitHub):
  - Stages ``trials/<task>_seed<S>_r<R>/{transcript.md, episode.json, obs_frames/obs_001_<cam>.jpg}``
    outside Git (skips ``preview_timelapse.mp4`` by default).
  - Pass ``--hf_repo <hf_user>/<dataset> --hf_upload`` to publish ``trials/`` to your public HF Dataset
    using your own Hugging Face login (``huggingface-cli login`` / ``HF_TOKEN``) and populate
    ``transcript_url``, ``episode_json_url``, and ``obs_frames_url``.

Zero third-party dependencies for exporting (optional ``huggingface_hub`` only when ``--hf_upload`` is used).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from roborookie.protocol import (  # noqa: E402
    ALL_EVAL_SEEDS,
    HIGH_PRECISION_EVAL_SEEDS,
    OFFICIAL_EVAL_REPEATS,
    OFFICIAL_EVAL_SEEDS,
    VALID_TRACKS,
    normalize_track,
    track_results_dirname,
)
from scripts.summarize_leaderboard import aggregate_summaries  # noqa: E402

# Streamlined 35-column schema shared identically by BOTH episodes.csv and episodes.md.
CSV_COLUMNS: tuple[str, ...] = (
    # Identity (7)
    "model",
    "track",
    "harness",
    "action_mode",
    "task_id",
    "seed",
    "repeat",
    # Core Official Metrics — root README.md (9)
    "outcome",
    "sr",
    "false_done",
    "fail",
    "time_weighted_sr",
    "completion_rate",
    "completed",
    "K_total",
    "empty_stop",
    # Key Behavioral Diagnostics (8)
    "world_complete",
    "spill_ratio",
    "false_discard",
    "T_sim_s",
    "post_clear_sim_s",
    "post_clear_calls",
    "observe_calls",
    "action_calls",
    # Runtime & Resource Cost (8)
    "T_infer_s",
    "T_wall_s",
    "prompt_tokens",
    "cached_tokens",
    "completion_tokens",
    "peak_context_tokens",
    "cost_usd",
    "termination_reason",
    # Artifact Links — all per-trial files hosted on Hugging Face Public Dataset (3)
    "transcript_url",
    "episode_json_url",
    "obs_frames_url",
)

_RIGHT_ALIGN_COLS: frozenset[str] = frozenset(
    {
        "seed",
        "repeat",
        "sr",
        "false_done",
        "fail",
        "time_weighted_sr",
        "completion_rate",
        "completed",
        "K_total",
        "empty_stop",
        "world_complete",
        "spill_ratio",
        "false_discard",
        "T_sim_s",
        "post_clear_sim_s",
        "post_clear_calls",
        "observe_calls",
        "action_calls",
        "T_infer_s",
        "T_wall_s",
        "prompt_tokens",
        "cached_tokens",
        "completion_tokens",
        "peak_context_tokens",
        "cost_usd",
    }
)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _find_first_file(trial_dir: Path, candidates: tuple[str, ...]) -> Path | None:
    for rel in candidates:
        p = trial_dir / rel
        if p.is_file():
            return p
    return None


def _find_first_dir(trial_dir: Path, candidates: tuple[str, ...]) -> Path | None:
    for rel in candidates:
        p = trial_dir / rel
        if p.is_dir():
            return p
    return None


def build_hf_url(hf_repo: str, rel_path: str, *, kind: str = "resolve", revision: str = "main") -> str:
    """Build a direct public Hugging Face Dataset URL (`resolve` for file, `tree` for folder)."""
    repo = hf_repo.strip().strip("/")
    rev = revision.strip().strip("/") or "main"
    clean_rel = "/".join(quote(part) for part in rel_path.strip("/").split("/") if part)
    return f"https://huggingface.co/datasets/{repo}/{kind}/{rev}/{clean_rel}"


def upload_media_to_hf(
    *,
    staging_root: Path,
    hf_repo: str,
    hf_path_prefix: str,
    revision: str = "main",
) -> None:
    """Upload staged RGB observation frames to a public Hugging Face Dataset repo."""
    repo = hf_repo.strip().strip("/")
    prefix = hf_path_prefix.strip("/")
    src_dir = staging_root / prefix if prefix else staging_root
    if not src_dir.exists():
        print(f"[hf-upload] No media staged at {src_dir}; skipping upload.")
        return

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required for --hf_upload. Install it (`pip install huggingface_hub`) "
            "and authenticate (`huggingface-cli login` or export HF_TOKEN), or upload manually via:\n"
            f"  huggingface-cli upload --repo-type dataset {repo} {src_dir} {prefix or '.'}"
        ) from exc

    api = HfApi()
    api.create_repo(repo_id=repo, repo_type="dataset", private=False, exist_ok=True)
    api.upload_folder(
        repo_id=repo,
        repo_type="dataset",
        folder_path=str(src_dir),
        path_in_repo=prefix or "",
        revision=revision,
        commit_message=f"Upload RoboRookie evaluation trials and RGB frames ({prefix or repo})",
    )
    print(f"[hf-upload] Published trials & RGB frames -> https://huggingface.co/datasets/{repo}/tree/{revision}/{prefix}")


def render_cot_transcript_md(
    *,
    model: str,
    track: str = "standard",
    task_id: str,
    seed: int,
    repeat: int,
    trial_id: str,
    metrics: dict[str, Any],
    atif: dict[str, Any] | None,
    raw_trace: dict[str, Any] | None,
    obs_frames_url: str = "",
    obs_frame_urls_by_call: dict[int, list[tuple[str, str]]] | None = None,
) -> str:
    """Render a clean, GitHub-browsable Markdown Chain-of-Thought + action transcript."""
    lines: list[str] = [
        f"# {model} (`{track}`) — `{task_id}` (seed `{seed}`, repeat `{repeat}`)",
        "",
        f"- **Track**: `{track}` | **Outcome**: `{metrics.get('outcome', 'UNKNOWN')}` | "
        f"`sr={_fmt(metrics.get('sr'))}` | `world_complete={_fmt(metrics.get('world_complete'))}` | "
        f"`completed/K={_fmt(metrics.get('completed'), 0)}/{_fmt(metrics.get('K_total'), 0)}` | "
        f"`T_sim_s={_fmt(metrics.get('T_sim_s'), 1)}` | "
        f"`observe_calls={_fmt(metrics.get('observe_calls'), 0)}` | "
        f"`action_calls={_fmt(metrics.get('action_calls'), 0)}`",
        f"- **Tokens & Timing**: `prompt={_fmt(metrics.get('prompt_tokens'), 0)}` "
        f"(cached=`{_fmt(metrics.get('cached_tokens'), 0)}`), "
        f"`completion={_fmt(metrics.get('completion_tokens'), 0)}`, "
        f"`T_infer_s={_fmt(metrics.get('T_infer_s'), 1)}`, `T_wall_s={_fmt(metrics.get('T_wall_s'), 1)}`",
        f"- **Trial Ref**: `{trial_id}` | **Machine-Readable JSON**: [`episode.json`](episode.json)",
    ]
    if obs_frames_url:
        lines.append(f"- **RGB Observation Frames (Hugging Face Public)**: [`obs_frames/`]({obs_frames_url})")
    lines.append("")

    steps = (atif or {}).get("steps") or []
    if not steps and raw_trace:
        for idx, entry in enumerate(raw_trace.get("trace") or [], 1):
            steps.append(
                {
                    "step_id": entry.get("turn", idx),
                    "reasoning_content": entry.get("reasoning") or "",
                    "message": entry.get("content") or "",
                    "metrics": {
                        "prompt_tokens": entry.get("prompt_tokens"),
                        "completion_tokens": entry.get("completion_tokens"),
                        "cached_tokens": entry.get("cached_tokens"),
                        "extra": {"infer_s": entry.get("infer_s")},
                    },
                    "tool_calls": [
                        {"function_name": t.get("name", ""), "arguments": t.get("args", {})}
                        for t in (entry.get("tools") or [])
                    ],
                    "observation": {
                        "results": [
                            {"content": json.dumps(t.get("result", {}), ensure_ascii=False)}
                            for t in (entry.get("tools") or [])
                            if "result" in t
                        ]
                    },
                }
            )

    if not steps:
        lines.append("_No agent steps recorded._")
        return "\n".join(lines) + "\n"

    obs_counter = 0
    obs_map = obs_frame_urls_by_call or {}
    for st in steps:
        sid = st.get("step_id", "?")
        m = st.get("metrics") or {}
        m_extra = m.get("extra") or {}
        meta_parts = []
        if m.get("prompt_tokens") is not None:
            meta_parts.append(f"pt={m['prompt_tokens']}")
        if m.get("cached_tokens"):
            meta_parts.append(f"cached={m['cached_tokens']}")
        if m.get("completion_tokens") is not None:
            meta_parts.append(f"ct={m['completion_tokens']}")
        if m_extra.get("infer_s") is not None:
            meta_parts.append(f"infer={m_extra['infer_s']}s")
        meta_str = f" ({', '.join(meta_parts)})" if meta_parts else ""
        lines.append(f"## Turn {sid}{meta_str}")
        lines.append("")
        reasoning = (st.get("reasoning_content") or "").strip()
        if reasoning:
            lines.append("<details><summary>Reasoning / Chain-of-Thought</summary>")
            lines.append("")
            lines.append("```text")
            lines.append(reasoning)
            lines.append("```")
            lines.append("</details>")
            lines.append("")
        msg = (st.get("message") or "").strip()
        if msg:
            lines.append(f"**Assistant Message**: {msg}")
            lines.append("")
        turn_obs_links: list[str] = []
        for tc in st.get("tool_calls") or []:
            fn = tc.get("function_name", "")
            args_str = json.dumps(tc.get("arguments", {}), ensure_ascii=False)
            lines.append(f"- **Tool Call**: `{fn}({args_str})`")
            if fn == "observe":
                obs_counter += 1
                for cam_lbl, url in obs_map.get(obs_counter, []):
                    turn_obs_links.append(f"[{cam_lbl} (HF)]({url})")
        obs = (st.get("observation") or {}).get("results") or []
        for ob in obs:
            lines.append(f"- **Env Result**: `{ob.get('content', '')}`")
        if turn_obs_links:
            lines.append("- **Observed RGB Frames**: " + " · ".join(turn_obs_links))
        lines.append("")

    return "\n".join(lines) + "\n"


def _parse_task_seed_mode(
    trial_dir: Path, result: dict[str, Any] | None, summary: dict[str, Any] | None
) -> tuple[str, int, str]:
    if summary and "task_id" in summary and "seed" in summary:
        return (
            str(summary["task_id"]),
            int(summary["seed"]),
            str(summary.get("action_mode") or "ee_pose"),
        )
    task_name = str((result or {}).get("task_name") or trial_dir.name)
    for tid in ALL_EVAL_SEEDS:
        if tid in task_name:
            rest = task_name.split(tid, 1)[1]
            seed = -1
            if "-seed" in rest:
                tail = rest.split("-seed", 1)[1]
                digits = ""
                for ch in tail:
                    if ch.isdigit():
                        digits += ch
                    else:
                        break
                if digits:
                    seed = int(digits)
            mode = "joint_pos" if "joint_pos" in rest else "both" if "-both" in rest else "ee_pose"
            return tid, seed, mode
    return task_name, -1, "ee_pose"


def collect_harbor_trials(jobs_dirs: list[Path]) -> list[Path]:
    """Find all Harbor trial directories (containing trial result.json) under jobs_dirs."""
    found: list[Path] = []
    seen: set[Path] = set()
    for root in jobs_dirs:
        if not root.exists():
            continue
        for p in sorted(root.rglob("result.json")):
            parent = p.parent
            data = _read_json(p)
            if data and ("trial_name" in data or "task_name" in data):
                rp = parent.resolve()
                if rp not in seen:
                    seen.add(rp)
                    found.append(parent)
    return found


def _fmt(val: Any, digits: int = 2) -> str:
    if val is None or val == "":
        return "—"
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, float):
        if not math.isfinite(val):
            return "—"
        if val.is_integer() and digits == 0:
            return str(int(val))
        return f"{val:.{digits}f}"
    return str(val)


def _format_md_cell(col: str, val: Any) -> str:
    if val is None or val == "":
        return "—"
    if col in ("track", "task_id", "outcome", "termination_reason"):
        return f"`{val}`"
    if col == "transcript_url":
        return f"[transcript.md]({val})"
    if col == "episode_json_url":
        return f"[episode.json]({val})"
    if col == "obs_frames_url":
        return f"[obs_frames (HF)]({val})"
    if col in ("sr", "false_done", "fail", "empty_stop", "world_complete"):
        return _fmt(val)
    if col == "time_weighted_sr":
        return _fmt(val, 3)
    if col == "completion_rate":
        return _fmt(val, 2)
    if col == "spill_ratio":
        return _fmt(val, 3)
    if col == "cost_usd":
        return _fmt(val, 4)
    if col in ("T_sim_s", "post_clear_sim_s", "T_infer_s", "T_wall_s"):
        return _fmt(val, 1)
    if col in (
        "seed",
        "repeat",
        "completed",
        "K_total",
        "false_discard",
        "post_clear_calls",
        "observe_calls",
        "action_calls",
        "prompt_tokens",
        "cached_tokens",
        "completion_tokens",
        "peak_context_tokens",
    ):
        return _fmt(val, 0)
    return str(val)


def _parse_obs_call_idx(filename: str) -> tuple[int | None, str]:
    """Parse `obs_001_head.jpg` -> (1, 'head')."""
    stem = Path(filename).stem
    parts = stem.split("_", 2)
    if len(parts) == 3 and parts[0] == "obs" and parts[1].isdigit():
        return int(parts[1]), parts[2]
    return None, stem


def export_results(
    *,
    jobs_dirs: list[Path],
    out_dir: Path,
    model_name: str,
    model_slug: str,
    track: str = "standard",
    organization: str = "",
    harness: str = "roborookie-nanobot",
    action_mode: str = "ee_pose",
    media_dir: Path | None = None,
    hf_repo: str = "",
    hf_revision: str = "main",
    hf_path_prefix: str = "",
    hf_upload: bool = False,
    include_video: bool = False,
    init_matrix: bool = False,
    task_suite: str = "search",
) -> tuple[list[dict[str, Any]], Path, Path]:
    """Export all discovered Harbor trials into lightweight summaries in ``out_dir`` and HF-staged ``trials/``.

    GitHub ``out_dir`` contains ONLY lightweight summaries (``episodes.csv``, ``episodes.md``, ``aggregate.json``).
    All per-trial artifacts (``transcript.md``, ``episode.json``, and ``obs_frames/*.jpg``) are staged under
    ``media_dir`` (or a temporary staging directory when ``hf_upload=True``) and linked via public HF Dataset URLs.
    """
    canonical_track = normalize_track(track)
    out_dir.mkdir(parents=True, exist_ok=True)

    prefix = (hf_path_prefix or track_results_dirname(model_slug, canonical_track)).strip("/")
    tmp_media_ctx: tempfile.TemporaryDirectory[str] | None = None
    staging_root = media_dir
    if staging_root is None and hf_upload:
        tmp_media_ctx = tempfile.TemporaryDirectory(prefix="roborookie_hf_media_")
        staging_root = Path(tmp_media_ctx.name)

    try:
        trial_dirs = collect_harbor_trials(jobs_dirs)
        repeat_counters: dict[tuple[str, int], int] = defaultdict(int)
        rows: list[dict[str, Any]] = []
        valid_summaries: list[dict[str, Any]] = []
        seen_slots: set[tuple[str, int, int]] = set()
        staged_artifact_count = 0

        for td in trial_dirs:
            result = _read_json(td / "result.json") or {}
            reward = _read_json(td / "verifier" / "reward.json") or {}
            summary_src = _find_first_file(
                td,
                (
                    "host_episode/summary.json",
                    "artifacts/sim/tmp/episode/summary.json",
                    "verifier/summary.json",
                ),
            )
            summary = _read_json(summary_src) if summary_src else None
            raw_trace = _read_json(td / "agent" / "roborookie_trace.json")
            atif = _read_json(td / "agent" / "trajectory.json")

            task_id, seed, mode = _parse_task_seed_mode(td, result, summary)
            repeat_counters[(task_id, seed)] += 1
            repeat = repeat_counters[(task_id, seed)]
            seen_slots.add((task_id, seed, repeat))

            trial_id = str(result.get("trial_name") or td.name)
            slot_slug = f"{task_id}_seed{seed}_r{repeat}"

            # Collect visual RGB frames (NEVER copied into GitHub out_dir!)
            obs_src_dir = _find_first_dir(
                td,
                (
                    "host_episode/obs_frames",
                    f"host_episode/{task_id}_seed{seed}/obs_frames",
                    "artifacts/sim/tmp/episode/obs_frames",
                    "artifacts/tmp/episode/obs_frames",
                ),
            )
            vid_src = (
                _find_first_file(
                    td,
                    (
                        "host_episode/preview_timelapse.mp4",
                        f"host_episode/{task_id}_seed{seed}/preview_timelapse.mp4",
                        "artifacts/sim/tmp/episode/preview_timelapse.mp4",
                        "artifacts/tmp/episode/preview_timelapse.mp4",
                    ),
                )
                if include_video
                else None
            )

            trial_rel_dir = f"{prefix}/trials/{slot_slug}" if prefix else f"trials/{slot_slug}"
            obs_rel_dir = f"{trial_rel_dir}/obs_frames"
            obs_frame_files: list[str] = []
            obs_frame_urls_by_call: dict[int, list[tuple[str, str]]] = defaultdict(list)

            src_images: list[Path] = []
            if obs_src_dir is not None:
                src_images = sorted(
                    p for p in obs_src_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
                )

            for img_p in src_images:
                obs_frame_files.append(img_p.name)
                img_rel = f"{obs_rel_dir}/{img_p.name}"
                if staging_root is not None:
                    dst_img = staging_root / img_rel
                    dst_img.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(img_p, dst_img)
                    staged_artifact_count += 1
                if hf_repo:
                    call_idx, cam_lbl = _parse_obs_call_idx(img_p.name)
                    if call_idx is not None:
                        obs_frame_urls_by_call[call_idx].append(
                            (cam_lbl, build_hf_url(hf_repo, img_rel, kind="resolve", revision=hf_revision))
                        )

            if vid_src is not None and staging_root is not None:
                vid_rel = f"{trial_rel_dir}/preview_timelapse.mp4"
                dst_vid = staging_root / vid_rel
                dst_vid.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(vid_src, dst_vid)
                staged_artifact_count += 1

            obs_frames_url = (
                build_hf_url(hf_repo, obs_rel_dir, kind="tree", revision=hf_revision)
                if (hf_repo and obs_frame_files)
                else ""
            )
            transcript_url = (
                build_hf_url(hf_repo, f"{trial_rel_dir}/transcript.md", kind="blob", revision=hf_revision)
                if (hf_repo and (atif or raw_trace))
                else ""
            )
            episode_json_url = (
                build_hf_url(hf_repo, f"{trial_rel_dir}/episode.json", kind="resolve", revision=hf_revision)
                if hf_repo
                else ""
            )

            agent_meta = (raw_trace or {}).get("agent") or {}
            agent_res = result.get("agent_result") or {}
            agent_res_meta = agent_res.get("metadata") or {}
            exc_info = result.get("exception_info") or {}
            exc_type = str(exc_info.get("exception_type") or "")

            sr_val = (
                bool(summary.get("B_success"))
                if summary and "B_success" in summary
                else (
                    bool(reward.get("sr", 0) >= 0.5)
                    if reward
                    else None
                )
            )
            false_done_val = (
                bool(summary.get("FR_overclaim"))
                if summary and "FR_overclaim" in summary
                else (
                    bool(reward.get("false_done", 0) >= 0.5)
                    if reward
                    else None
                )
            )
            world_complete_val = (
                bool(summary.get("W_world_complete"))
                if summary and "W_world_complete" in summary
                else (
                    bool(reward.get("world_complete", 0) >= 0.5)
                    if reward
                    else None
                )
            )
            outcome = str(
                (summary or {}).get("outcome")
                or (
                    "ERROR"
                    if exc_type
                    else (
                        "SUCCESS"
                        if sr_val
                        else ("FALSE_DONE" if false_done_val else ("FAIL" if reward else "PENDING"))
                    )
                )
            )
            fail_val = (outcome == "FAIL") if outcome in ("SUCCESS", "FALSE_DONE", "FAIL") else None

            t_sim = (summary or {}).get("sim_time_s", reward.get("T_sim_s"))
            tw_sr = reward.get("time_weighted_sr")
            if tw_sr is None and sr_val is not None:
                tw_sr = round(1.0 / (1.0 + max(0.0, float(t_sim or 0.0)) / 60.0), 6) if sr_val else 0.0

            k_total = (summary or {}).get("K_total", reward.get("K_total"))
            completed_targets = (summary or {}).get("recovered", reward.get("completed"))
            comp_rate = (summary or {}).get("completion_rate", reward.get("completion_rate"))
            if comp_rate is None and k_total and int(k_total) > 0 and completed_targets is not None:
                comp_rate = round(float(completed_targets) / float(k_total), 6)

            empty_ep = (int(k_total) == 0) if k_total is not None else None
            empty_stop = (bool(sr_val) if empty_ep else None) if empty_ep is not None and sr_val is not None else None

            prompt_toks = agent_meta.get("prompt_tokens", agent_res.get("n_input_tokens"))
            cached_toks = agent_meta.get("cached_tokens", agent_res.get("n_cache_tokens"))
            comp_toks = agent_meta.get("completion_tokens", agent_res.get("n_output_tokens"))
            cost_usd = agent_meta.get("cost_usd")
            if cost_usd is None:
                cost_usd = agent_res.get("cost_usd")

            summary_term = str((summary or {}).get("termination_reason") or "").strip()
            client_term = str(
                agent_meta.get("client_termination_reason")
                or agent_res_meta.get("client_termination_reason")
                or ""
            ).strip()
            if exc_type:
                term_reason = exc_type
            elif summary_term and summary_term != "running":
                term_reason = summary_term
            elif client_term and client_term != "running":
                term_reason = client_term
            else:
                term_reason = summary_term or client_term

            row_harness = harness or agent_meta.get("harness") or agent_res_meta.get("harness") or "roborookie-nanobot"
            if summary is not None:
                raw_summary_track = summary.get("track")
                if not raw_summary_track:
                    raise ValueError(f"{td}: summary.json missing required 'track' field (expected {canonical_track!r})")
                summary_track = normalize_track(str(raw_summary_track))
                if summary_track != canonical_track:
                    raise ValueError(
                        f"{td}: summary.json track={summary_track!r} does not match --track {canonical_track!r}"
                    )
            for src_label, meta_obj in (("roborookie_trace.json", agent_meta), ("result.json agent_result.metadata", agent_res_meta)):
                raw_meta_track = meta_obj.get("track")
                if raw_meta_track:
                    meta_track = normalize_track(str(raw_meta_track))
                    if meta_track != canonical_track:
                        raise ValueError(
                            f"{td}: {src_label} track={meta_track!r} does not match --track {canonical_track!r}"
                        )
            row_track = canonical_track
            row: dict[str, Any] = {
                "model": model_name,
                "track": row_track,
                "harness": row_harness,
                "action_mode": mode or action_mode,
                "task_id": task_id,
                "seed": seed,
                "repeat": repeat,
                "outcome": outcome,
                "sr": sr_val,
                "false_done": false_done_val,
                "fail": fail_val,
                "time_weighted_sr": tw_sr,
                "completion_rate": comp_rate,
                "completed": completed_targets,
                "K_total": k_total,
                "empty_stop": empty_stop,
                "world_complete": world_complete_val,
                "spill_ratio": (summary or {}).get("spill_ratio", reward.get("spill_ratio")),
                "false_discard": (summary or {}).get("false_discard", reward.get("false_discard")),
                "T_sim_s": t_sim,
                "post_clear_sim_s": (summary or {}).get("post_clear_sim_s", reward.get("post_clear_sim_s")),
                "post_clear_calls": (summary or {}).get("post_clear_calls", reward.get("post_clear_calls")),
                "observe_calls": (summary or {}).get("observe_calls", reward.get("observe_calls")),
                "action_calls": (summary or {}).get("action_calls", reward.get("action_calls")),
                "T_infer_s": agent_meta.get("T_infer_s", agent_res_meta.get("T_infer_s")),
                "T_wall_s": agent_meta.get("T_wall_s", agent_res_meta.get("T_wall_s")),
                "prompt_tokens": prompt_toks,
                "cached_tokens": cached_toks,
                "completion_tokens": comp_toks,
                "peak_context_tokens": agent_meta.get("peak_context_tokens", agent_res_meta.get("peak_context_tokens")),
                "cost_usd": cost_usd,
                "termination_reason": term_reason,
                "transcript_url": transcript_url,
                "episode_json_url": episode_json_url,
                "obs_frames_url": obs_frames_url,
            }

            # Stage per-trial artifacts (episode.json + transcript.md) outside Git for HF Dataset upload
            if staging_root is not None:
                stage_trial_dir = staging_root / trial_rel_dir
                stage_trial_dir.mkdir(parents=True, exist_ok=True)
                episode_record: dict[str, Any] = {
                    "schema_version": "roborookie-episode-v1",
                    "trial_id": trial_id,
                    "provider": agent_meta.get("provider") or agent_res_meta.get("provider") or "",
                    "metrics": {
                        k: row[k]
                        for k in CSV_COLUMNS
                        if k not in ("transcript_url", "episode_json_url")
                    },
                    "media": {
                        "obs_frames_url": obs_frames_url,
                        "obs_frames": obs_frame_files,
                    },
                    "summary": summary,
                    "reward": reward or None,
                    "trajectory": atif or raw_trace,
                }
                (stage_trial_dir / "episode.json").write_text(
                    json.dumps(episode_record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
                staged_artifact_count += 1

                if atif or raw_trace:
                    md_txt = render_cot_transcript_md(
                        model=model_name,
                        track=row_track,
                        task_id=task_id,
                        seed=seed,
                        repeat=repeat,
                        trial_id=trial_id,
                        metrics=row,
                        atif=atif,
                        raw_trace=raw_trace,
                        obs_frames_url=obs_frames_url,
                        obs_frame_urls_by_call=obs_frame_urls_by_call,
                    )
                    (stage_trial_dir / "transcript.md").write_text(md_txt, encoding="utf-8")
                    staged_artifact_count += 1

            rows.append(row)

            if summary and "task_id" in summary and "outcome" in summary:
                merged = dict(summary)
                merged_agent: dict[str, Any] = {}
                if isinstance(merged.get("agent"), dict):
                    merged_agent.update(merged["agent"])
                if agent_res_meta:
                    merged_agent.update({k: v for k, v in agent_res_meta.items() if v is not None})
                if agent_meta:
                    merged_agent.update({k: v for k, v in agent_meta.items() if v is not None})
                if cost_usd is not None and merged_agent.get("cost_usd") is None:
                    merged_agent["cost_usd"] = cost_usd
                if merged_agent:
                    merged["agent"] = merged_agent
                valid_summaries.append(merged)

        suite_key = task_suite.strip().lower()
        if suite_key == "search":
            matrix_seeds = OFFICIAL_EVAL_SEEDS
        elif suite_key in ("manipulation", "high_precision"):
            matrix_seeds = HIGH_PRECISION_EVAL_SEEDS
        elif suite_key in ("all", "all_v2", "full"):
            matrix_seeds = ALL_EVAL_SEEDS
        else:
            raise ValueError(f"Unknown task_suite {task_suite!r}; expected 'search', 'manipulation', or 'all'.")
        expected_total_episodes = sum(len(s) for s in matrix_seeds.values()) * OFFICIAL_EVAL_REPEATS

        if init_matrix:
            for tid, seeds in matrix_seeds.items():
                for s in seeds:
                    for rep in range(1, OFFICIAL_EVAL_REPEATS + 1):
                        if (tid, s, rep) not in seen_slots:
                            rows.append(
                                {
                                    col: (
                                        model_name if col == "model"
                                        else canonical_track if col == "track"
                                        else harness if col == "harness"
                                        else action_mode if col == "action_mode"
                                        else tid if col == "task_id"
                                        else s if col == "seed"
                                        else rep if col == "repeat"
                                        else "PENDING" if col == "outcome"
                                        else ""
                                    )
                                    for col in CSV_COLUMNS
                                }
                            )

        task_order = {t: i for i, t in enumerate(ALL_EVAL_SEEDS.keys())}
        rows.sort(
            key=lambda r: (
                task_order.get(str(r["task_id"]), 99),
                int(r["seed"]) if str(r["seed"]).lstrip("-").isdigit() else 999,
                int(r["repeat"]) if str(r["repeat"]).isdigit() else 999,
            )
        )

        # Write episodes.csv
        csv_path = out_dir / "episodes.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS))
            writer.writeheader()
            for r in rows:
                writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in CSV_COLUMNS})

        # Write aggregate.json if we have at least one valid summary
        agg: dict[str, Any] | None = None
        if valid_summaries:
            agg = aggregate_summaries(
                valid_summaries,
                model_id=model_name,
                organization=organization,
                harness=harness,
                action_mode=action_mode,
                track=canonical_track,
                status="verified" if len(valid_summaries) >= expected_total_episodes else "in_progress",
                slug=model_slug,
            )
            (out_dir / "aggregate.json").write_text(json.dumps(agg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        # Write episodes.md using the EXACT same 35 column headers as episodes.csv
        md_path = out_dir / "episodes.md"
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        completed_n = sum(1 for r in rows if r["outcome"] in ("SUCCESS", "FALSE_DONE", "FAIL"))
        md: list[str] = [
            f"# RoboRookie Per-Episode Results — {model_name} (`{canonical_track}`)",
            "",
            f"- **Model**: `{model_name}` (`{model_slug}`) | **Track**: `{canonical_track}`",
            f"- **Harness**: `{harness}` | **Action Mode**: `{action_mode}` | **Completed Episodes**: `{completed_n}/{len(rows)}`",
            f"- **Updated**: `{now_iso}` | **Raw CSV**: [`episodes.csv`](episodes.csv)",
        ]
        if hf_repo:
            repo_clean = hf_repo.strip().strip("/")
            md.append(
                f"- **Per-Trial Artifacts & RGB Frames (Hugging Face Public)**: "
                f"[`{repo_clean}`](https://huggingface.co/datasets/{repo_clean}/tree/{hf_revision}/{prefix})"
            )
        if (out_dir / "DEPLOYMENT.md").is_file():
            md.append("- **Deployment & Serving Reproducibility**: [`DEPLOYMENT.md`](DEPLOYMENT.md)")
        md.append("")

        if agg:
            m = agg["metrics"]
            pt = agg["per_task"]
            has_manip = (suite_key != "search") or any(pt.get(t) is not None for t in HIGH_PRECISION_EVAL_SEEDS)
            pt_cols = list(ALL_EVAL_SEEDS.keys()) if has_manip else list(OFFICIAL_EVAL_SEEDS.keys())
            agg_headers = [
                "episodes", "sr (%)", "time_weighted_sr", "completion_rate (%)",
                "false_done (%)", "fail (%)", "empty_stop (%)", "avg_T_sim_s", "avg_T_wall_s",
                *pt_cols,
            ]
            agg_vals = [
                str(agg["episodes"]),
                _fmt(m["sr"], 1),
                _fmt(m["time_weighted_sr"], 3),
                _fmt(m["completion_rate"], 1),
                _fmt(m["false_done"], 1),
                _fmt(m["fail"], 1),
                _fmt(m["empty_stop"], 1),
                _fmt(m["avg_t_sim_s"], 1),
                _fmt(m["avg_t_wall_s"], 1),
                *[_fmt(pt.get(t), 1) for t in pt_cols],
            ]
            md += [
                "## Aggregate Summary",
                "",
                "| " + " | ".join(agg_headers) + " |",
                "|" + "|".join("---:" for _ in agg_headers) + "|",
                "| " + " | ".join(agg_vals) + " |",
                "",
            ]

        header_row = "| " + " | ".join(CSV_COLUMNS) + " |"
        sep_row = "|" + "|".join("---:" if c in _RIGHT_ALIGN_COLS else "---" for c in CSV_COLUMNS) + "|"
        md += [
            "## All Episodes (Per-Task × Per-Seed × Per-Repeat)",
            "",
            header_row,
            sep_row,
        ]
        for r in rows:
            md.append("| " + " | ".join(_format_md_cell(c, r.get(c)) for c in CSV_COLUMNS) + " |")
        md.append("")
        md_path.write_text("\n".join(md), encoding="utf-8")

        if hf_upload:
            if not hf_repo:
                raise ValueError("--hf_upload requires --hf_repo <owner>/<dataset_name>")
            if staging_root is not None and staged_artifact_count > 0:
                upload_media_to_hf(
                    staging_root=staging_root,
                    hf_repo=hf_repo,
                    hf_path_prefix=prefix,
                    revision=hf_revision,
                )

        return rows, csv_path, md_path
    finally:
        if tmp_media_ctx is not None:
            tmp_media_ctx.cleanup()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Export Harbor RoboRookie results to unified 35-column summary tables (GitHub) and HF-hosted trials."
    )
    p.add_argument("--jobs_dir", type=Path, action="append", default=[], help="Harbor jobs directory (repeatable).")
    p.add_argument("--out_dir", "-o", type=Path, required=True, help="Target GitHub results directory (e.g. leaderboard/results/<model_slug>[--3d|--privileged]).")
    p.add_argument("--model_name", required=True, help="Human-readable model name (e.g. Qwen4-35B-A3B).")
    p.add_argument("--model_slug", required=True, help="Directory/URL slug (e.g. qwen4-35b-a3b).")
    p.add_argument(
        "--track",
        default="standard",
        choices=list(VALID_TRACKS),
        help="Evaluation track (default: standard).",
    )
    p.add_argument("--organization", default="")
    p.add_argument("--harness", default="roborookie-nanobot")
    p.add_argument("--action_mode", default="ee_pose", choices=["ee_pose", "joint_pos", "both"])
    p.add_argument(
        "--media_dir",
        type=Path,
        default=None,
        help="Optional local staging directory (OUTSIDE Git) for per-observe() RGB frames.",
    )
    p.add_argument(
        "--hf_repo",
        default="",
        help="Public Hugging Face Dataset repo (<hf_user>/<dataset_name>) hosting per-observe() RGB frames.",
    )
    p.add_argument("--hf_revision", default="main", help="Hugging Face Dataset git revision (default: main).")
    p.add_argument("--hf_path_prefix", default="", help="Subfolder inside the HF Dataset repo (defaults to canonical results dirname for --model_slug and --track).")
    p.add_argument(
        "--hf_upload",
        action="store_true",
        help="Create (public) and upload staged RGB frames to --hf_repo using your logged-in Hugging Face account.",
    )
    p.add_argument(
        "--include_video",
        action="store_true",
        help="Optional: also stage preview_timelapse.mp4 for HF upload (omitted by default).",
    )
    p.add_argument("--init_matrix", action="store_true", help="Fill missing official matrix slots as PENDING rows.")
    p.add_argument(
        "--suite",
        default="search",
        choices=["search", "manipulation", "all"],
        help="Evaluation task suite for --init_matrix and aggregate columns (default: search).",
    )
    args = p.parse_args(argv)

    rows, csv_path, md_path = export_results(
        jobs_dirs=args.jobs_dir,
        out_dir=args.out_dir,
        model_name=args.model_name,
        model_slug=args.model_slug,
        track=args.track,
        organization=args.organization,
        harness=args.harness,
        action_mode=args.action_mode,
        media_dir=args.media_dir,
        hf_repo=args.hf_repo,
        hf_revision=args.hf_revision,
        hf_path_prefix=args.hf_path_prefix,
        hf_upload=args.hf_upload,
        include_video=args.include_video,
        init_matrix=args.init_matrix,
        task_suite=args.suite,
    )
    print(f"Exported {len(rows)} episode row(s) -> {csv_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
