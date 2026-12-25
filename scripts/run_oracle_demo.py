#!/usr/bin/env python3
"""Unified Oracle Demo runner for RoboRookie (all 5 tasks).

Examples:
  # Run a single task (auto-spawns roborookie/env_server.py --track privileged --pilot --exit_on_finalize)
  python scripts/run_oracle_demo.py --task cabinet_gold --seed 0 --out_dir ./oracle_runs \
    --sim_python /path/to/isaac_sim/bin/python --gpu 0

  # Run all 5 tasks sequentially
  python scripts/run_oracle_demo.py --task all --seed 0 --out_dir ./oracle_runs \
    --sim_python /path/to/isaac_sim/bin/python --gpu 0

  # Connect to an already-running env_server.py
  python scripts/run_oracle_demo.py --task cat_litter --seed 0 --base_url http://127.0.0.1:18900
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from oracle_demos import ORACLE_RUNNERS
from oracle_demos.common import OracleClient


def _clean_env(gpu: str | None) -> dict[str, str]:
    env = dict(os.environ)
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(k, None)
    if gpu is not None and str(gpu).strip() != "":
        env["CUDA_VISIBLE_DEVICES"] = str(gpu).strip()
    return env


def run_one(
    task_id: str,
    seed: int,
    out_dir: Path,
    base_url: str | None,
    port: int,
    sim_python: str,
    gpu: str | None,
    pilot: bool,
    no_video: bool,
) -> dict[str, Any]:
    runner = ORACLE_RUNNERS[task_id]
    proc: subprocess.Popen[bytes] | None = None
    log_fh = None
    url = base_url or f"http://127.0.0.1:{port}"
    run_dir = out_dir / f"{task_id}_seed{seed}"

    try:
        if base_url is None:
            run_dir.mkdir(parents=True, exist_ok=True)
            log_path = run_dir / "env_server.log"
            log_fh = open(log_path, "wb")
            cmd = [
                sim_python, "-u", str(REPO_ROOT / "roborookie" / "env_server.py"),
                "--task", task_id,
                "--seed", str(seed),
                "--track", "privileged",
                "--port", str(port),
                "--out_dir", str(out_dir),
                "--exit_on_finalize",
            ]
            if pilot:
                cmd.append("--pilot")
            if no_video:
                cmd.append("--no_video")
            print(f"[RUNNER] Launching env_server for {task_id} (seed={seed}) on port {port}...", flush=True)
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                env=_clean_env(gpu),
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        client = OracleClient(base_url=url)
        client.wait_ready(task_id=task_id, timeout_s=420.0, require_fresh=True)
        t0 = time.monotonic()
        summary = runner(client, seed=seed)
        wall_s = round(time.monotonic() - t0, 1)
        summary["oracle_wall_s"] = wall_s

        print(f"\n[ORACLE {task_id}] SUMMARY (wall={wall_s}s):", flush=True)
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

        if proc is not None:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=15)
        return summary
    finally:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=10)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
        if log_fh is not None:
            log_fh.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Run reproducible RoboRookie Oracle Demos.")
    ap.add_argument(
        "--task",
        required=True,
        choices=[
            "cabinet_gold",
            "cat_litter",
            "foam_parcel",
            "valet_tokens",
            "fruit_basket",
            "luban_lock",
            "interlocked_claws",
            "all",
            "manipulation",
            "all_v2",
        ],
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "oracle_demos"))
    ap.add_argument("--base_url", type=str, default=None, help="Connect to existing env_server instead of spawning one.")
    ap.add_argument("--port", type=int, default=18900)
    ap.add_argument("--sim_python", type=str, default=sys.executable, help="Python executable for env_server.py (Isaac Sim env).")
    ap.add_argument("--gpu", type=str, default=None, help="Optional CUDA_VISIBLE_DEVICES value for spawned env_server.")
    ap.add_argument("--no_pilot", action="store_true", help="Disable 300s --pilot sim-time cap.")
    ap.add_argument("--no_video", action="store_true", help="Disable MP4 timelapse recording.")
    args = ap.parse_args()

    if args.task == "all":
        tasks = ["cabinet_gold", "cat_litter", "foam_parcel", "valet_tokens", "fruit_basket"]
    elif args.task == "manipulation":
        tasks = ["luban_lock", "interlocked_claws"]
    elif args.task == "all_v2":
        tasks = [
            "cabinet_gold",
            "cat_litter",
            "foam_parcel",
            "valet_tokens",
            "fruit_basket",
            "luban_lock",
            "interlocked_claws",
        ]
    else:
        tasks = [args.task]
    if args.base_url and len(tasks) > 1:
        raise ValueError("--base_url can only be used with a single --task.")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}
    all_ok = True

    for tid in tasks:
        summary = run_one(
            task_id=tid,
            seed=args.seed,
            out_dir=out_dir,
            base_url=args.base_url,
            port=args.port,
            sim_python=args.sim_python,
            gpu=args.gpu,
            pilot=not args.no_pilot,
            no_video=args.no_video,
        )
        results[tid] = summary
        if summary.get("outcome") != "SUCCESS" or not summary.get("B_success"):
            all_ok = False

    print("\n================== ORACLE DEMO SUMMARY ==================", flush=True)
    print(f"{'Task':<14} {'Outcome':<10} {'Targets':<10} {'Spill':<8} {'T_sim(s)':<9} {'Actions':<8}", flush=True)
    for tid in tasks:
        s = results[tid]
        print(
            f"{tid:<14} {str(s.get('outcome')):<10} "
            f"{s.get('recovered')}/{s.get('K_total'):<8} "
            f"{float(s.get('spill_ratio', 0.0)):.1%}   "
            f"{float(s.get('sim_time_s', 0.0)):<9.2f} "
            f"{int(s.get('action_calls', 0)):<8}",
            flush=True,
        )
    print("=========================================================", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
