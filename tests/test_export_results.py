"""Offline unit tests for scripts/export_harbor_results.py (zero external dependencies)."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import export_harbor_results as exporter  # noqa: E402


class ExportHarborResultsTests(unittest.TestCase):
    def test_unified_35_columns_2_file_archive_and_hf_obs_frames(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            trial = root / "jobs" / "2026-12-09__02-00-00" / "roborookie-pilot-standard-cabinet_gold-se__AbCd123"
            (trial / "agent").mkdir(parents=True)
            (trial / "verifier").mkdir(parents=True)
            (trial / "host_episode" / "obs_frames").mkdir(parents=True)

            (trial / "result.json").write_text(
                json.dumps(
                    {
                        "task_name": "roborookie/pilot-standard-cabinet_gold-seed0-ee_pose",
                        "trial_name": "roborookie-pilot-standard-cabinet_gold-se__AbCd123",
                        "agent_result": {
                            "n_input_tokens": 5200,
                            "n_cache_tokens": 3100,
                            "n_output_tokens": 410,
                            "cost_usd": 0.042,
                            "metadata": {"provider": "openai", "harness": "nanobot-ai", "track": "standard"},
                        },
                        "exception_info": None,
                    }
                ),
                encoding="utf-8",
            )
            (trial / "host_episode" / "summary.json").write_text(
                json.dumps(
                    {
                        "task_id": "cabinet_gold",
                        "seed": 0,
                        "action_mode": "ee_pose",
                        "track": "standard",
                        "outcome": "SUCCESS",
                        "B_success": True,
                        "W_world_complete": True,
                        "FR_overclaim": False,
                        "called_done": True,
                        "termination_reason": "agent_called_done",
                        "K_total": 2,
                        "recovered": 2,
                        "remaining": 0,
                        "completion_rate": 1.0,
                        "spill_ratio": 0.0,
                        "false_discard": 0,
                        "sim_time_s": 45.0,
                        "post_clear_sim_s": 6.2,
                        "post_clear_calls": 2,
                        "calls_used": 9,
                        "observe_calls": 4,
                        "action_calls": 4,
                        # Realistic Harbor _COLLECT_PY pre-populated agent stub
                        "agent": {"harness": "harbor"},
                    }
                ),
                encoding="utf-8",
            )
            (trial / "verifier" / "reward.json").write_text(
                json.dumps({"reward": 1.0, "sr": 1.0, "time_weighted_sr": 0.571429}),
                encoding="utf-8",
            )
            (trial / "host_episode" / "obs_frames" / "obs_001_head.jpg").write_bytes(b"\xff\xd8\xff\xd9")
            (trial / "host_episode" / "obs_frames" / "obs_001_left_wrist.jpg").write_bytes(b"\xff\xd8\xff\xd9")
            (trial / "host_episode" / "preview_timelapse.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
            (trial / "agent" / "roborookie_trace.json").write_text(
                json.dumps(
                    {
                        "agent": {
                            "harness": "nanobot-ai",
                            "track": "standard",
                            "provider": "openai",
                            "model": "TestModel-1",
                            "api_turns": 2,
                            "prompt_tokens": 5200,
                            "cached_tokens": 3100,
                            "completion_tokens": 410,
                            "peak_context_tokens": 3600,
                            "T_infer_s": 12.5,
                            "T_wall_s": 15.0,
                            "client_termination_reason": "agent_called_done",
                        },
                        "trace": [],
                    }
                ),
                encoding="utf-8",
            )
            (trial / "agent" / "trajectory.json").write_text(
                json.dumps(
                    {
                        "schema_version": "ATIF-v1.6",
                        "session_id": "roborookie-pilot-standard-cabinet_gold-se__AbCd123",
                        "agent": {"name": "roborookie-nanobot-ai", "version": "0.5.0", "model_name": "TestModel-1"},
                        "steps": [
                            {
                                "step_id": 1,
                                "source": "agent",
                                "message": "",
                                "reasoning_content": "I will observe the cabinet first.",
                                "metrics": {"prompt_tokens": 1800, "completion_tokens": 120, "extra": {"infer_s": 3.2}},
                                "tool_calls": [
                                    {"tool_call_id": "call_1_0", "function_name": "observe", "arguments": {"cameras": ["head", "left_wrist"]}}
                                ],
                                "observation": {"results": [{"source_call_id": "call_1_0", "content": '{"status": "ok"}'}]},
                            }
                        ],
                        "final_metrics": {"total_prompt_tokens": 5200, "total_completion_tokens": 410, "total_steps": 2},
                    }
                ),
                encoding="utf-8",
            )

            out_dir = root / "results" / "test-model"
            media_dir = root / "hf_media_staging"
            rc = exporter.main(
                [
                    "--jobs_dir",
                    str(root / "jobs"),
                    "--out_dir",
                    str(out_dir),
                    "--media_dir",
                    str(media_dir),
                    "--hf_repo",
                    "alice/roborookie-eval-media",
                    "--model_name",
                    "TestModel-1",
                    "--model_slug",
                    "test-model",
                    "--init_matrix",
                ]
            )
            self.assertEqual(rc, 0)

            # GitHub out_dir holds ONLY lightweight summary files — ZERO trials/ dir, ZERO images/videos
            self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ["aggregate.json", "episodes.csv", "episodes.md"])
            self.assertFalse((out_dir / "trials").exists())
            self.assertEqual(list(out_dir.rglob("*.jpg")), [])
            self.assertEqual(list(out_dir.rglob("*.mp4")), [])

            # Per-trial artifacts (transcript.md, episode.json, obs_frames/*.jpg) staged under media_dir for HF upload; mp4 skipped
            staged_slot = media_dir / "test-model/trials/cabinet_gold_seed0_r1"
            self.assertEqual(sorted(p.name for p in staged_slot.iterdir()), ["episode.json", "obs_frames", "transcript.md"])
            staged_obs = staged_slot / "obs_frames"
            self.assertEqual(sorted(p.name for p in staged_obs.iterdir()), ["obs_001_head.jpg", "obs_001_left_wrist.jpg"])
            self.assertEqual(list(media_dir.rglob("*.mp4")), [])

            # Unified 35 columns identical between episodes.csv and episodes.md
            with (out_dir / "episodes.csv").open(encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                csv_cols = reader.fieldnames or []
                csv_rows = list(reader)
            self.assertEqual(len(csv_cols), 35)
            self.assertEqual(csv_cols, list(exporter.CSV_COLUMNS))
            self.assertEqual(len(csv_rows), 60)

            md_lines = (out_dir / "episodes.md").read_text(encoding="utf-8").splitlines()
            ep_idx = md_lines.index("## All Episodes (Per-Task × Per-Seed × Per-Repeat)")
            md_header_cols = [c.strip() for c in md_lines[ep_idx + 2].strip("|").split("|")]
            self.assertEqual(md_header_cols, csv_cols)

            first = csv_rows[0]
            self.assertEqual(first["track"], "standard")
            self.assertEqual(first["outcome"], "SUCCESS")
            self.assertEqual(first["sr"], "True")
            self.assertEqual(first["world_complete"], "True")
            self.assertEqual(first["T_sim_s"], "45.0")
            self.assertEqual(first["cost_usd"], "0.042")
            self.assertEqual(first["termination_reason"], "agent_called_done")
            self.assertEqual(
                first["transcript_url"],
                "https://huggingface.co/datasets/alice/roborookie-eval-media/blob/main/test-model/trials/cabinet_gold_seed0_r1/transcript.md",
            )
            self.assertEqual(
                first["episode_json_url"],
                "https://huggingface.co/datasets/alice/roborookie-eval-media/resolve/main/test-model/trials/cabinet_gold_seed0_r1/episode.json",
            )
            expected_obs_url = "https://huggingface.co/datasets/alice/roborookie-eval-media/tree/main/test-model/trials/cabinet_gold_seed0_r1/obs_frames"
            self.assertEqual(first["obs_frames_url"], expected_obs_url)

            ep_json = json.loads((staged_slot / "episode.json").read_text(encoding="utf-8"))
            self.assertEqual(ep_json["trial_id"], "roborookie-pilot-standard-cabinet_gold-se__AbCd123")
            self.assertEqual(ep_json["media"]["obs_frames"], ["obs_001_head.jpg", "obs_001_left_wrist.jpg"])
            self.assertEqual(ep_json["trajectory"]["schema_version"], "ATIF-v1.6")

            agg = json.loads((out_dir / "aggregate.json").read_text(encoding="utf-8"))
            self.assertEqual(agg["track"], "standard")
            self.assertNotIn("protocol", agg)
            self.assertEqual(agg["family"], "Open-Weight")
            self.assertAlmostEqual(agg["metrics"]["avg_t_wall_s"], 15.0, places=2)
            self.assertAlmostEqual(agg["metrics"]["avg_cost_usd"], 0.04, places=2)
            self.assertEqual(first["harness"], agg["harness"])
            self.assertEqual(csv_rows[1]["harness"], agg["harness"])

            transcript = (staged_slot / "transcript.md").read_text(encoding="utf-8")
            self.assertIn("I will observe the cabinet first.", transcript)
            self.assertIn("obs_001_head.jpg", transcript)
            self.assertIn("obs_001_left_wrist.jpg", transcript)

    def test_client_stop_termination_reason_overrides_running_summary(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            trial = root / "jobs" / "2026-12-09__02-00-00" / "roborookie-pilot-standard-cabinet_gold-se__XyZ999"
            (trial / "agent").mkdir(parents=True)
            (trial / "verifier").mkdir(parents=True)
            (trial / "host_episode").mkdir(parents=True)
            (trial / "result.json").write_text(
                json.dumps(
                    {
                        "task_name": "roborookie/pilot-standard-cabinet_gold-seed2-ee_pose",
                        "trial_name": "roborookie-pilot-standard-cabinet_gold-se__XyZ999",
                        "agent_result": {"metadata": {"harness": "nanobot-ai", "track": "standard", "T_wall_s": 120.5}},
                        "exception_info": None,
                    }
                ),
                encoding="utf-8",
            )
            (trial / "host_episode" / "summary.json").write_text(
                json.dumps(
                    {
                        "task_id": "cabinet_gold",
                        "seed": 2,
                        "action_mode": "ee_pose",
                        "track": "standard",
                        "outcome": "FAIL",
                        "B_success": False,
                        "W_world_complete": False,
                        "FR_overclaim": False,
                        "called_done": False,
                        "termination_reason": "running",
                        "K_total": 4,
                        "recovered": 0,
                        "remaining": 4,
                        "completion_rate": 0.0,
                        "spill_ratio": 0.0,
                        "false_discard": 0,
                        "sim_time_s": 210.0,
                        "observe_calls": 40,
                        "action_calls": 90,
                        "agent": {"harness": "harbor"},
                    }
                ),
                encoding="utf-8",
            )
            (trial / "agent" / "roborookie_trace.json").write_text(
                json.dumps(
                    {
                        "agent": {
                            "harness": "nanobot-ai",
                            "track": "standard",
                            "model": "TestModel-1",
                            "T_wall_s": 120.5,
                            "client_termination_reason": "context_window_exhausted",
                        },
                        "trace": [],
                    }
                ),
                encoding="utf-8",
            )

            out_dir = root / "results" / "test-model"
            rc = exporter.main(
                [
                    "--jobs_dir",
                    str(root / "jobs"),
                    "--out_dir",
                    str(out_dir),
                    "--model_name",
                    "TestModel-1",
                    "--model_slug",
                    "test-model",
                ]
            )
            self.assertEqual(rc, 0)
            with (out_dir / "episodes.csv").open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(rows[0]["termination_reason"], "context_window_exhausted")
            agg = json.loads((out_dir / "aggregate.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(agg["metrics"]["avg_t_wall_s"], 120.5, places=1)

    def test_track_scoped_hf_prefix_and_35col_schema(self):
        with tempfile.TemporaryDirectory() as d:
            results_root = Path(d) / "results"
            media_root = Path(d) / "media"
            rc = exporter.main(
                [
                    "--out_dir",
                    str(results_root / "model-a--3d"),
                    "--media_dir",
                    str(media_root),
                    "--hf_repo",
                    "alice/roborookie-eval-media",
                    "--model_name",
                    "ModelA",
                    "--model_slug",
                    "model-a",
                    "--track",
                    "depth_3d",
                    "--init_matrix",
                ]
            )
            self.assertEqual(rc, 0)
            with (results_root / "model-a--3d" / "episodes.csv").open(encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                self.assertEqual(reader.fieldnames, list(exporter.CSV_COLUMNS))
                rows = list(reader)
            self.assertEqual(len(rows), 60)
            self.assertEqual({r["track"] for r in rows}, {"depth_3d"})
            md_txt = (results_root / "model-a--3d" / "episodes.md").read_text(encoding="utf-8")
            self.assertIn("alice/roborookie-eval-media/tree/main/model-a--3d", md_txt)

    def test_committed_results_are_lightweight_and_canonical_35col(self):
        results_root = REPO_ROOT / "leaderboard" / "results"
        # ZERO trials/ folders, media files, or combined all_episodes.csv may be committed under leaderboard/results/
        self.assertEqual(list(results_root.rglob("trials")), [])
        self.assertEqual(list(results_root.rglob("*.jpg")), [])
        self.assertEqual(list(results_root.rglob("*.mp4")), [])
        self.assertFalse((results_root / "all_episodes.csv").exists())

        ep_csvs = sorted(results_root.glob("*/episodes.csv"))
        self.assertGreaterEqual(len(ep_csvs), 2)
        for ep_csv in ep_csvs:
            with ep_csv.open(encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                self.assertEqual(reader.fieldnames, list(exporter.CSV_COLUMNS), f"Mismatch in {ep_csv}")

        for agg_path in sorted(results_root.glob("*/aggregate.json")):
            agg = json.loads(agg_path.read_text(encoding="utf-8"))
            self.assertIn("track", agg)
            self.assertNotIn("protocol", agg)

    def test_agent_env_saves_per_observe_rgb_frames(self):
        src = (REPO_ROOT / "roborookie" / "agent_env.py").read_text(encoding="utf-8")
        self.assertIn('obs_dir = self.out_dir / "obs_frames"', src)
        self.assertIn('obs_{self.observe_calls:03d}_{cam_name}.jpg', src)

    def test_export_rejects_missing_or_mismatched_track(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            trial = root / "jobs" / "2026-12-10__02-00-00" / "roborookie-pilot-standard-cabinet_gold-se__Bad001"
            (trial / "agent").mkdir(parents=True)
            (trial / "verifier").mkdir(parents=True)
            (trial / "host_episode").mkdir(parents=True)
            (trial / "result.json").write_text(
                json.dumps({"task_name": "roborookie/pilot-standard-cabinet_gold-seed0-ee_pose", "trial_name": "t1"}),
                encoding="utf-8",
            )
            base_summary = {
                "task_id": "cabinet_gold",
                "seed": 0,
                "action_mode": "ee_pose",
                "outcome": "SUCCESS",
                "B_success": True,
                "W_world_complete": True,
                "FR_overclaim": False,
                "called_done": True,
                "termination_reason": "agent_called_done",
                "K_total": 0,
                "recovered": 0,
                "remaining": 0,
                "completion_rate": None,
                "spill_ratio": 0.0,
                "sim_time_s": 10.0,
            }
            # 1. Missing track in summary.json must fail (zero legacy fallback)
            (trial / "host_episode" / "summary.json").write_text(json.dumps(base_summary), encoding="utf-8")
            with self.assertRaises(ValueError):
                exporter.export_results(
                    jobs_dirs=[root / "jobs"],
                    out_dir=root / "out1",
                    model_name="TestModel",
                    model_slug="test-model",
                    track="standard",
                )

            # 2. Mismatched track in summary.json must fail
            (trial / "host_episode" / "summary.json").write_text(
                json.dumps({**base_summary, "track": "privileged"}), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                exporter.export_results(
                    jobs_dirs=[root / "jobs"],
                    out_dir=root / "out2",
                    model_name="TestModel",
                    model_slug="test-model",
                    track="standard",
                )

            # 3. Mismatched track in roborookie_trace.json must fail
            (trial / "host_episode" / "summary.json").write_text(
                json.dumps({**base_summary, "track": "standard"}), encoding="utf-8"
            )
            (trial / "agent" / "roborookie_trace.json").write_text(
                json.dumps({"agent": {"track": "depth_3d"}, "trace": []}), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                exporter.export_results(
                    jobs_dirs=[root / "jobs"],
                    out_dir=root / "out3",
                    model_name="TestModel",
                    model_slug="test-model",
                    track="standard",
                )


if __name__ == "__main__":
    unittest.main()
