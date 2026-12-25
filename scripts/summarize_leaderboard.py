#!/usr/bin/env python3
"""Aggregate RoboRookie episode summary.json logs into a validated Leaderboard record.

Zero third-party dependencies. Supports:
  - Scanning any directory tree of episode `summary.json` files
  - Computing official RoboRookie metrics (SR, Time-Weighted SR, Completion Rate, False Done, Fail,
    K=0 empty stop, spill_ratio, T_sim, T_wall, post_clear, tokens, per-task SR)
  - Exporting a model aggregate JSON (`leaderboard/results/<results_dir>/aggregate.json`)
  - Optionally merging into `leaderboard/leaderboard.json`
  - Rendering a clean GitHub-Flavored Markdown leaderboard table (`--markdown`)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from roborookie.protocol import (  # noqa: E402
    ALL_EVAL_SEEDS,
    HIGH_PRECISION_EVAL_SEEDS,
    OFFICIAL_EVAL_SEEDS,
    VALID_TRACKS,
    normalize_track,
)

SEARCH_TASKS = tuple(OFFICIAL_EVAL_SEEDS.keys())
MANIPULATION_TASKS = tuple(HIGH_PRECISION_EVAL_SEEDS.keys())
ALL_TASKS = tuple(ALL_EVAL_SEEDS.keys())
TASKS = SEARCH_TASKS  # Backward-compatible alias for v1 5-task search leaderboard

TASK_DISPLAY_NAMES: dict[str, str] = {
    "cabinet_gold": "Cabinet Gold",
    "cat_litter": "Cat Litter",
    "foam_parcel": "Foam Parcel",
    "valet_tokens": "Valet Tokens",
    "fruit_basket": "Fruit Basket",
    "luban_lock": "Luban Lock",
    "interlocked_claws": "Interlocked Claws",
}


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")
    return slug or "model"


def load_episode_summaries(runs_dir: Path) -> list[dict[str, Any]]:
    """Recursively load all valid RoboRookie `summary.json` episode records under `runs_dir`."""
    summaries: list[dict[str, Any]] = []
    for p in sorted(runs_dir.rglob("summary.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and "task_id" in data and "outcome" in data:
            data["_source_path"] = str(p)
            summaries.append(data)
    return summaries


def aggregate_summaries(
    summaries: list[dict[str, Any]],
    *,
    model_id: str,
    organization: str = "",
    open_weights: bool | None = None,
    self_hosted: bool = False,
    harness: str = "roborookie-nanobot",
    action_mode: str = "ee_pose",
    track: str = "standard",
    status: str = "verified",
    deviation: bool = False,
    notes: str = "",
    slug: str | None = None,
) -> dict[str, Any]:
    """Compute official RoboRookie leaderboard entry metrics from raw episode summaries."""
    if not summaries:
        raise ValueError("No valid RoboRookie summary.json records found.")
    canonical_track = normalize_track(track)

    n = len(summaries)
    sr_cnt = sum(1 for s in summaries if bool(s.get("B_success")) or s.get("outcome") == "SUCCESS")
    fr_cnt = sum(1 for s in summaries if s.get("outcome") == "FALSE_DONE")
    fail_cnt = sum(1 for s in summaries if s.get("outcome") == "FAIL")

    # Time-Weighted SR in [0, 1] (no T_ref): I(SUCCESS) / (1 + T_sim / 60)
    tw_scores: list[float] = []
    for s in summaries:
        ok = bool(s.get("B_success")) or s.get("outcome") == "SUCCESS"
        if not ok:
            tw_scores.append(0.0)
        elif s.get("sim_time_s") is not None:
            tw_scores.append(1.0 / (1.0 + max(0.0, float(s["sim_time_s"])) / 60.0))
        else:
            tw_scores.append(1.0)
    time_weighted_sr = round(sum(tw_scores) / n, 3)

    # Completion Rate across non-empty episodes (K_total > 0)
    comp_vals: list[float] = []
    for s in summaries:
        if s.get("completion_rate") is not None:
            comp_vals.append(float(s["completion_rate"]) * 100.0)
        elif int(s.get("K_total", 0)) > 0 and s.get("recovered") is not None:
            comp_vals.append(100.0 * float(s["recovered"]) / float(s["K_total"]))
    completion_rate = round(sum(comp_vals) / len(comp_vals), 1) if comp_vals else None

    # Empty episodes (K_total == 0)
    empty_eps = [s for s in summaries if int(s.get("K_total", -1)) == 0]
    empty_stop = (
        round(
            100.0
            * sum(1 for s in empty_eps if bool(s.get("B_success")) or s.get("outcome") == "SUCCESS")
            / len(empty_eps),
            1,
        )
        if empty_eps
        else None
    )

    # Per-task SR (always includes the 5 v1 search tasks; adds manipulation tasks when present)
    present_tasks = {str(s.get("task_id")) for s in summaries}
    task_keys = list(SEARCH_TASKS) + [t for t in MANIPULATION_TASKS if t in present_tasks]
    per_task: dict[str, float | None] = {}
    for t in task_keys:
        t_eps = [s for s in summaries if s.get("task_id") == t]
        per_task[t] = (
            round(
                100.0
                * sum(1 for s in t_eps if bool(s.get("B_success")) or s.get("outcome") == "SUCCESS")
                / len(t_eps),
                1,
            )
            if t_eps
            else None
        )

    # Category breakdown when topological manipulation tasks are included
    suite_metrics: dict[str, Any] | None = None
    if any(t in present_tasks for t in MANIPULATION_TASKS):
        def _subset_sr(sub: list[dict[str, Any]]) -> float | None:
            if not sub:
                return None
            ok = sum(1 for s in sub if bool(s.get("B_success")) or s.get("outcome") == "SUCCESS")
            return round(100.0 * ok / len(sub), 1)

        s_eps = [s for s in summaries if s.get("task_id") in SEARCH_TASKS]
        m_eps = [s for s in summaries if s.get("task_id") in MANIPULATION_TASKS]
        suite_metrics = {
            "search_episodes": len(s_eps),
            "search_sr": _subset_sr(s_eps),
            "manipulation_episodes": len(m_eps),
            "manipulation_sr": _subset_sr(m_eps),
        }

    def _mean(vals: list[float]) -> float | None:
        return round(sum(vals) / len(vals), 2) if vals else None

    sim_times = [float(s["sim_time_s"]) for s in summaries if s.get("sim_time_s") is not None]
    wall_times = [
        float(s["agent"]["T_wall_s"])
        for s in summaries
        if isinstance(s.get("agent"), dict) and s["agent"].get("T_wall_s") is not None
    ]
    post_clear_times = [float(s["post_clear_sim_s"]) for s in summaries if s.get("post_clear_sim_s") is not None]
    spills = [float(s["spill_ratio"]) * 100.0 for s in summaries if s.get("spill_ratio") is not None]
    costs = [
        float(s["agent"]["cost_usd"])
        for s in summaries
        if isinstance(s.get("agent"), dict) and s["agent"].get("cost_usd") is not None
    ]
    prompt_tokens = [
        int(float(s["agent"]["prompt_tokens"]))
        for s in summaries
        if isinstance(s.get("agent"), dict) and s["agent"].get("prompt_tokens") is not None
    ]
    cached_tokens = [
        int(float(s["agent"].get("cached_tokens") or 0))
        for s in summaries
        if isinstance(s.get("agent"), dict) and s["agent"].get("prompt_tokens") is not None
    ]
    completion_tokens = [
        int(float(s["agent"].get("completion_tokens") or 0))
        for s in summaries
        if isinstance(s.get("agent"), dict) and s["agent"].get("prompt_tokens") is not None
    ]

    entry: dict[str, Any] = {
        "slug": slug or _slugify(model_id),
        "model": model_id,
        "organization": organization,
        "open": open_weights,
        "harness": harness,
        "action_mode": action_mode,
        "track": canonical_track,
        "status": status,
        "deviation": bool(deviation),
        "episodes": n,
        "metrics": {
            "sr": round(100.0 * sr_cnt / n, 1),
            "time_weighted_sr": time_weighted_sr,
            "completion_rate": completion_rate,
            "false_done": round(100.0 * fr_cnt / n, 1),
            "fail": round(100.0 * fail_cnt / n, 1),
            "empty_stop": empty_stop,
            "avg_t_sim_s": _mean(sim_times),
            "avg_t_wall_s": _mean(wall_times),
            "avg_post_clear_sim_s": _mean(post_clear_times),
            "avg_spill_pct": _mean(spills),
            "avg_cost_usd": _mean(costs),
            "token_episodes": len(prompt_tokens) if prompt_tokens else None,
            "total_prompt_tokens": sum(prompt_tokens) if prompt_tokens else None,
            "total_cached_tokens": sum(cached_tokens) if prompt_tokens else None,
            "total_completion_tokens": sum(completion_tokens) if prompt_tokens else None,
            "est_total_cost_usd": round(sum(costs) * n / len(costs), 2) if costs else None,
        },
        "per_task": per_task,
        "notes": notes,
    }
    if suite_metrics is not None:
        entry["suite_metrics"] = suite_metrics
    if self_hosted:
        entry["self_hosted"] = True
    return entry


def _fmt_metric(v: Any, suffix: str = "", digits: int = 1) -> str:
    if v is None:
        return "—"
    return f"{v:.{digits}f}{suffix}" if isinstance(v, (int, float)) else str(v)


def _fmt_open(v: Any) -> str:
    if v is True:
        return "Yes"
    if v is False:
        return "No"
    return "—"


def _is_token_scaled(entry: dict[str, Any]) -> bool:
    m = entry.get("metrics") or {}
    tok_eps = m.get("token_episodes")
    eps = entry.get("episodes")
    return isinstance(tok_eps, int) and isinstance(eps, int) and 0 < tok_eps < eps


def _fmt_millions(val: float, *, compact_int: bool) -> str:
    m_val = val / 1e6
    if compact_int and m_val >= 10.0:
        return f"{m_val:,.0f}M"
    if m_val >= 100.0:
        return f"{m_val:,.0f}M"
    if m_val >= 10.0:
        return f"{m_val:.1f}M"
    return f"{m_val:.2f}M"


def _fmt_tokens_in_out(entry: dict[str, Any]) -> str:
    m = entry.get("metrics") or {}
    in_tok = m.get("total_prompt_tokens")
    out_tok = m.get("total_completion_tokens")
    if in_tok is None or out_tok is None:
        return "—"
    factor = (entry["episodes"] / m["token_episodes"]) if _is_token_scaled(entry) else 1.0
    in_s = _fmt_millions(float(in_tok) * factor, compact_int=True)
    out_s = _fmt_millions(float(out_tok) * factor, compact_int=False)
    return f"{in_s} / {out_s}"


def _fmt_est_cost(entry: dict[str, Any]) -> str:
    m = entry.get("metrics") or {}
    cost = m.get("est_total_cost_usd")
    if cost is None and m.get("avg_cost_usd") is not None and entry.get("episodes"):
        cost = float(m["avg_cost_usd"]) * int(entry["episodes"])
    if cost is None:
        return "—"
    cost_f = float(cost)
    if cost_f >= 1.0:
        return f"~${cost_f:,.0f}"
    return f"~${cost_f:.2f}"


def _sorted_track_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = list(entries)
    ordered.sort(
        key=lambda e: (
            (e.get("metrics") or {}).get("sr") is None,
            -((e.get("metrics") or {}).get("sr") or -1.0),
            -((e.get("metrics") or {}).get("time_weighted_sr") or -1.0),
        )
    )
    return ordered


def render_overview_markdown_table(leaderboard: dict[str, Any]) -> str:
    """Render the 6-model x 3-track SR comparison overview table."""
    tracks = leaderboard.get("tracks") or {}
    std_entries = _sorted_track_entries((tracks.get("standard") or {}).get("entries") or [])

    # Preserve standard leaderboard rank order, adding any extra slugs discovered in other tracks.
    model_meta: list[tuple[str, str]] = []
    seen_slugs: set[str] = set()
    for e in std_entries:
        slug = str(e.get("slug") or "")
        if slug and slug not in seen_slugs:
            seen_slugs.add(slug)
            model_meta.append((slug, str(e.get("model") or slug)))
    for tk in VALID_TRACKS:
        for e in (tracks.get(tk) or {}).get("entries") or []:
            slug = str(e.get("slug") or "")
            if slug and slug not in seen_slugs:
                seen_slugs.add(slug)
                model_meta.append((slug, str(e.get("model") or slug)))

    by_track_slug: dict[str, dict[str, dict[str, Any]]] = {
        tk: {str(e.get("slug") or ""): e for e in ((tracks.get(tk) or {}).get("entries") or [])}
        for tk in VALID_TRACKS
    }

    lines = [
        "| Model | Standard (RGB) | +3D Tools | Known K + GT Pose |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for slug, model_name in model_meta:
        cells = []
        for tk in VALID_TRACKS:
            entry = by_track_slug[tk].get(slug)
            metrics = (entry.get("metrics") or {}) if entry else {}
            sr = metrics.get("sr")
            comp = metrics.get("completion_rate")
            if sr is not None and comp is not None:
                cells.append(f"`{_fmt_metric(sr, '%')} / {_fmt_metric(comp, '%')}`")
            elif sr is not None:
                cells.append(f"`{_fmt_metric(sr, '%')}`")
            else:
                cells.append("—")
        lines.append(f"| {model_name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_markdown_table(
    leaderboard: dict[str, Any],
    track: str = "standard",
    *,
    include_per_task: bool | None = None,
    include_status: bool = True,
    compact_readme: bool = False,
) -> str:
    """Render a clean GitHub-Flavored Markdown table for a given leaderboard track."""
    track_id = normalize_track(track)
    t_obj = leaderboard["tracks"][track_id]
    entries = _sorted_track_entries(t_obj.get("entries", []))
    show_per_task = (track_id == "standard") if include_per_task is None else bool(include_per_task)

    if compact_readme:
        header = "| # | Model | Open | SR | Completion | Time-Weighted SR | Tokens (In / Out) | Est. Cost |"
        align = "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
    else:
        header = "| # | Model | Open | SR | Completion | Time-Weighted SR | False Done | Fail | K=0 Empty Stop | Tokens (In / Out) | Est. Cost |"
        align = "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    if include_status:
        header += " Status |"
        align += " :---: |"
    lines = [header, align]
    for idx, e in enumerate(entries, start=1):
        m = e["metrics"]
        star = "*" if e.get("deviation") else ""
        rank = str(idx) if m.get("sr") is not None else "—"
        if compact_readme:
            row = (
                f"| {rank} | {e['model']}{star} | {_fmt_open(e.get('open'))} "
                f"| {_fmt_metric(m.get('sr'), '%')} | {_fmt_metric(m.get('completion_rate'), '%')} "
                f"| {_fmt_metric(m.get('time_weighted_sr'), '', 3)} "
                f"| {_fmt_tokens_in_out(e)} | {_fmt_est_cost(e)} |"
            )
        else:
            row = (
                f"| {rank} | {e['model']}{star} | {_fmt_open(e.get('open'))} "
                f"| {_fmt_metric(m.get('sr'), '%')} | {_fmt_metric(m.get('completion_rate'), '%')} "
                f"| {_fmt_metric(m.get('time_weighted_sr'), '', 3)} | {_fmt_metric(m.get('false_done'), '%')} "
                f"| {_fmt_metric(m.get('fail'), '%')} | {_fmt_metric(m.get('empty_stop'), '%')} "
                f"| {_fmt_tokens_in_out(e)} | {_fmt_est_cost(e)} |"
            )
        if include_status:
            row += f" `{e.get('status', 'scheduled')}` |"
        lines.append(row)

    if show_per_task:
        has_manip = any(
            any((e.get("per_task") or {}).get(t) is not None for t in MANIPULATION_TASKS)
            for e in entries
        )
        pt_tasks = list(ALL_TASKS) if has_manip else list(SEARCH_TASKS)
        pt_header = "| Model | " + " | ".join(TASK_DISPLAY_NAMES[t] for t in pt_tasks) + " |"
        pt_align = "| :--- | " + " | ".join(":---:" for _ in pt_tasks) + " |"
        lines.extend([
            "",
            "#### Per-Task Success Rate (SR)",
            "",
            pt_header,
            pt_align,
        ])
        for e in entries:
            pt = e.get("per_task") or {}
            star = "*" if e.get("deviation") else ""
            cells = " | ".join(_fmt_metric(pt.get(t), "%") for t in pt_tasks)
            lines.append(f"| {e['model']}{star} | {cells} |")
    return "\n".join(lines)


def render_readme_leaderboard_markdown(leaderboard: dict[str, Any]) -> str:
    """Render the concise 2-table README Leaderboard section (Main Standard table + 3-track SR overview)."""
    tracks = leaderboard.get("tracks") or {}
    std_track = tracks.get("standard") or {}
    std_subtitle = str(std_track.get("subtitle") or "").strip()

    blocks: list[str] = [
        "### Main Leaderboard — Standard (Pure RGB)",
        "",
    ]
    if std_subtitle:
        blocks.extend([f"_{std_subtitle}_", ""])
    blocks.append(
        render_markdown_table(
            leaderboard,
            track="standard",
            include_per_task=False,
            include_status=False,
            compact_readme=True,
        )
    )

    main_note = (
        "Metrics across 60 episodes (`5 tasks × 4 seeds × 3 repeats`): **Open** = open-weight model; "
        "**SR** = full task success with autonomous `done()`; "
        "**Completion** = average share of hidden targets retrieved on non-empty (`K > 0`) episodes; "
        "**Time-Weighted SR** = `1 / (1 + T_sim / 60)` on successful episodes (`0` on failure), rewarding faster completion; "
        "**Tokens (In / Out)** and **Est. Cost** = 60-episode totals using standard API pricing incl. prompt caching."
    )

    diag_note = (
        "Each cell shows `SR / Completion` across the same 60 episodes and robot control: "
        "`Standard (RGB)` (paper: *RGB*) uses raw images only, `+3D Tools` (paper: *RGB-D*) adds camera depth queries (`pixel_to_3d`), "
        "and `Known K + GT Pose` (paper: *Oracle*) reveals target counts and exact object poses (`—`: not yet evaluated)."
    )

    blocks.extend([
        "",
        f"> _{main_note}_",
        "",
        "### Diagnostic Tracks — SR / Completion Overview",
        "",
        "`5 tasks × 4 fixed seeds × 3 repeats = 60 episodes / (model, track)`:",
        "",
        render_overview_markdown_table(leaderboard),
        "",
        f"> _{diag_note}_",
    ])
    return "\n".join(blocks)


def render_full_leaderboard_markdown(leaderboard: dict[str, Any]) -> str:
    """Render the complete 3-track README Leaderboard section (Overview matrix + 3 track tables)."""
    tracks = leaderboard.get("tracks") or {}
    blocks: list[str] = [
        "### Overview — SR / Completion Across All 3 Tracks",
        "",
        "`5 tasks × 4 fixed seeds × 3 repeats = 60 episodes / (model, track)`:",
        "",
        render_overview_markdown_table(leaderboard),
    ]
    track_headings = [
        ("standard", "### Track 1: Standard (Pure RGB — Main Leaderboard)", True),
        ("depth_3d", "### Track 2: +3D Tools", False),
        ("privileged", "### Track 3: Known K + GT Pose", False),
    ]
    for tk, heading, show_pt in track_headings:
        if tk not in tracks:
            continue
        subtitle = str((tracks[tk] or {}).get("subtitle") or "").strip()
        blocks.extend(["", heading, ""])
        if subtitle:
            blocks.extend([f"_{subtitle}_", ""])
        blocks.append(render_markdown_table(leaderboard, track=tk, include_per_task=show_pt))
    return "\n".join(blocks)


def sync_leaderboard_from_results(results_root: Path, leaderboard_path: Path) -> list[tuple[str, str]]:
    """Sync all `leaderboard/results/*/aggregate.json` records into `leaderboard.json`."""
    lb = json.loads(leaderboard_path.read_text(encoding="utf-8"))
    updated: list[tuple[str, str]] = []
    for agg_path in sorted(results_root.glob("*/aggregate.json")):
        entry = json.loads(agg_path.read_text(encoding="utf-8"))
        if not isinstance(entry, dict) or not entry.get("slug"):
            raise ValueError(f"{agg_path} must be a JSON object with a non-empty 'slug'")
        if "track" not in entry:
            raise ValueError(f"{agg_path} missing required canonical 'track' field")
        track_id = normalize_track(str(entry["track"]))
        if track_id not in lb.get("tracks", {}):
            raise ValueError(f"Track {track_id!r} from {agg_path} not present in {leaderboard_path}")
        entry = dict(entry)
        entry["track"] = track_id
        slug = str(entry["slug"])
        entries = lb["tracks"][track_id]["entries"]
        replaced = False
        for i, existing in enumerate(entries):
            if existing.get("slug") == slug:
                entries[i] = entry
                replaced = True
                break
        if not replaced:
            entries.append(entry)
        updated.append((track_id, slug))

    if updated:
        lb["updated_at"] = date.today().isoformat()
        leaderboard_path.write_text(json.dumps(lb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return updated


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Aggregate RoboRookie episode summaries into Leaderboard JSON / Markdown.")
    p.add_argument("--runs_dir", default="", help="Directory containing RoboRookie episode summary.json files.")
    p.add_argument("--model_id", default="", help="Display name of evaluated model.")
    p.add_argument("--organization", default="", help="Model/team organization.")
    p.add_argument("--harness", default="roborookie-nanobot")
    p.add_argument("--action_mode", default="ee_pose", choices=["ee_pose", "joint_pos", "both"])
    p.add_argument("--track", default="standard", choices=list(VALID_TRACKS))
    p.add_argument("--status", default="verified", choices=["verified", "reference", "in_progress", "scheduled"])
    p.add_argument("--deviation", action="store_true", help="Mark entry with * for documented evaluation deviation.")
    p.add_argument("--notes", default="")
    p.add_argument("--out", default="", help="Write single aggregate JSON to this path.")
    p.add_argument("--leaderboard", default="leaderboard/leaderboard.json", help="Path to canonical leaderboard.json.")
    p.add_argument("--update_leaderboard", action="store_true", help="Upsert entry into --leaderboard.")
    p.add_argument("--sync_results", default="", help="Directory containing per-model aggregate.json subdirs to sync into --leaderboard.")
    p.add_argument("--markdown", action="store_true", help="Print Markdown table for --track (or all tracks with --all_tracks, or 2-table README view with --readme).")
    p.add_argument("--readme", action="store_true", help="With --markdown, render the concise 2-table README view (Main Standard + 3-track SR overview).")
    p.add_argument("--all_tracks", action="store_true", help="With --markdown, render overview matrix + all 3 tracks.")
    args = p.parse_args(argv)

    lb_path = Path(args.leaderboard)
    track_id = normalize_track(args.track)

    if args.sync_results:
        synced = sync_leaderboard_from_results(Path(args.sync_results), lb_path)
        print(f"[leaderboard] Synced {len(synced)} entry(ies) into {lb_path}: {synced}")

    if args.runs_dir:
        if not args.model_id:
            p.error("--model_id is required when --runs_dir is provided.")
        summaries = load_episode_summaries(Path(args.runs_dir))
        entry = aggregate_summaries(
            summaries,
            model_id=args.model_id,
            organization=args.organization,
            harness=args.harness,
            action_mode=args.action_mode,
            track=track_id,
            status=args.status,
            deviation=args.deviation,
            notes=args.notes,
        )
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(entry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"[leaderboard] Wrote aggregate record -> {out_path} ({entry['episodes']} episodes, SR={entry['metrics']['sr']}%)")
        else:
            print(json.dumps(entry, indent=2, ensure_ascii=False))

        if args.update_leaderboard:
            lb = json.loads(lb_path.read_text(encoding="utf-8"))
            entries = lb["tracks"][track_id]["entries"]
            replaced = False
            for i, existing in enumerate(entries):
                if existing.get("slug") == entry["slug"]:
                    entries[i] = entry
                    replaced = True
                    break
            if not replaced:
                entries.append(entry)
            lb["tracks"][track_id]["entries"] = entries
            lb["updated_at"] = date.today().isoformat()
            payload = json.dumps(lb, indent=2, ensure_ascii=False) + "\n"
            lb_path.write_text(payload, encoding="utf-8")
            print(f"[leaderboard] Updated {lb_path} (track={track_id}, slug={entry['slug']})")

    if args.markdown:
        lb = json.loads(lb_path.read_text(encoding="utf-8"))
        if args.readme:
            print(render_readme_leaderboard_markdown(lb))
        elif args.all_tracks:
            print(render_full_leaderboard_markdown(lb))
        else:
            print(render_markdown_table(lb, track=track_id))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
