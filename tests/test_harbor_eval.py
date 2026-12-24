"""Offline unit tests for native Harbor 0.28.0 integration in RoboRookie."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

pytest.importorskip("harbor")
pytest.importorskip("tomli_w")
yaml = pytest.importorskip("yaml")

from roborookie.harbor_agent import RoboRookieHarborAgent, trace_record_to_atif  # noqa: E402
from roborookie.harbor_env import GpuPoolDockerEnvironment, parse_gpu_ids  # noqa: E402
from roborookie.protocol import EXIT_INFRA_ERROR, OFFICIAL_EVAL_SEEDS  # noqa: E402
from scripts import compile_harbor_tasks as compiler  # noqa: E402


class HarborCompileAndVerifierTests(unittest.TestCase):
    def test_compile_official_20_tasks_validates_with_harbor(self):
        from harbor.models.task.config import TaskConfig
        from harbor.models.task.task import Task

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "tasks"
            job_yaml = Path(d) / "job.yaml"
            rc = compiler.main(
                [
                    "--tasks",
                    "all",
                    "--seeds",
                    "official",
                    "--output",
                    str(out),
                    "--job_yaml",
                    str(job_yaml),
                    "--model",
                    "gpt-4o",
                    "--base_url",
                    "http://host.docker.internal:8000/v1",
                    "--gpu_ids",
                    "2,3",
                    "--slots_per_gpu",
                    "2",
                    "--n_samples",
                    "3",
                    "--max_tokens",
                    "16384",
                ]
            )
            self.assertEqual(rc, 0)
            task_dirs = sorted(out.iterdir())
            self.assertEqual(len(task_dirs), 20)
            expected_slugs = {
                f"roborookie-pilot-standard-{tid}-seed{s}-ee_pose"
                for tid, s_list in OFFICIAL_EVAL_SEEDS.items()
                for s in s_list
            }
            self.assertEqual({p.name for p in task_dirs}, expected_slugs)

            for td in task_dirs[:3]:
                self.assertTrue(Task.is_valid_dir(td))
                Task(td)
                cfg = TaskConfig.model_validate(tomllib.loads((td / "task.toml").read_text()))
                self.assertIsNone(cfg.agent.timeout_sec)
                self.assertEqual(cfg.verifier.environment_mode, "separate")
                compose = yaml.safe_load((td / "environment/docker-compose.yaml").read_text())
                sim_cmd = compose["services"]["sim"]["command"][-1]
                self.assertIn("--loopback_finalize", sim_cmd)
                self.assertIn("--track standard", sim_cmd)
                self.assertNotIn("--exit_on_finalize", sim_cmd)
                self.assertIn("$${EXP_ARGS[@]}", sim_cmd)
                self.assertIn("--pilot", sim_cmd)
                self.assertNotIn("--max_calls", sim_cmd)
                self.assertNotIn("--max_no_phys", sim_cmd)
                self.assertTrue(any(getattr(a, "source", a) == "/tmp/episode/obs_frames" for a in cfg.artifacts))

            job = yaml.safe_load(job_yaml.read_text())
            self.assertEqual(job["n_samples"], 3)
            self.assertEqual(job["n_concurrent_trials"], 4)
            self.assertEqual(job["environment"]["import_path"], "roborookie.harbor_env:GpuPoolDockerEnvironment")
            self.assertEqual(job["environment"]["extra_allowed_hosts"], ["host.docker.internal"])
            self.assertEqual(job["agents"][0]["import_path"], "roborookie.harbor_agent:RoboRookieHarborAgent")
            self.assertEqual(job["agents"][0]["kwargs"]["max_tokens"], 16384)
            self.assertNotIn("backend", job["agents"][0]["kwargs"])

    def test_verify_script_writes_harbor_reward_json(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "tasks"
            paths = compiler.compile_tasks(tasks=["cabinet_gold"], seeds=[0], output=out)
            test_sh = (paths[0] / "tests/test.sh").read_text()

            ep = Path(d) / "episode"
            ep.mkdir()
            (ep / "summary.json").write_text(
                json.dumps(
                    {
                        "task_id": "cabinet_gold",
                        "seed": 0,
                        "outcome": "SUCCESS",
                        "B_success": True,
                        "W_world_complete": True,
                        "FR_overclaim": False,
                        "called_done": True,
                        "K_total": 2,
                        "recovered": 2,
                        "remaining": 0,
                        "completion_rate": 1.0,
                        "spill_ratio": 0.0,
                        "sim_time_s": 60.0,
                        "calls_used": 10,
                        "observe_calls": 4,
                        "action_calls": 5,
                    }
                )
            )
            reward_dst = Path(d) / "logs/verifier/reward.json"
            patched = test_sh.replace("/tmp/episode/summary.json", str(ep / "summary.json")).replace(
                "/logs/verifier/reward.json", str(reward_dst)
            )
            subprocess.run(["sh", "-c", patched], check=True)
            data = json.loads(reward_dst.read_text())
            self.assertEqual(data["reward"], 1.0)
            self.assertEqual(data["sr"], 1.0)
            self.assertEqual(data["false_done"], 0.0)
            self.assertEqual(data["fail"], 0.0)
            self.assertEqual(data["world_complete"], 1.0)
            self.assertEqual(data["completed"], 2.0)
            self.assertEqual(data["T_sim_s"], 60.0)
            self.assertAlmostEqual(data["time_weighted_sr"], 0.5, places=6)
            self.assertEqual(data["observe_calls"], 4.0)
            self.assertEqual(data["action_calls"], 5.0)

    def test_compile_harbor_task_validates_with_budget_overrides(self):
        from harbor.models.task.config import TaskConfig
        from harbor.models.task.task import Task

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "tasks"
            rc = compiler.main(
                [
                    "--tasks",
                    "cat_litter",
                    "--seeds",
                    "0",
                    "--max_calls",
                    "600",
                    "--max_no_phys",
                    "0",
                    "--output",
                    str(out),
                ]
            )
            self.assertEqual(rc, 0)
            td = out / "roborookie-pilot-standard-cat_litter-seed0-ee_pose"
            self.assertTrue(Task.is_valid_dir(td))
            Task(td)
            cfg = TaskConfig.model_validate(tomllib.loads((td / "task.toml").read_text()))
            self.assertEqual(cfg.metadata["max_calls"], 600)
            self.assertEqual(cfg.metadata["max_no_phys"], 0)
            compose = yaml.safe_load((td / "environment/docker-compose.yaml").read_text())
            sim_cmd = compose["services"]["sim"]["command"][-1]
            self.assertIn("--pilot", sim_cmd)
            self.assertIn("--max_calls 600", sim_cmd)
            self.assertIn("--max_no_phys 0", sim_cmd)


class HarborGpuPoolAndAgentTests(unittest.TestCase):
    def test_parse_gpu_ids_variants(self):
        self.assertEqual(parse_gpu_ids("0,1, 2,1"), ("0", "1", "2"))
        self.assertEqual(parse_gpu_ids(3), ("3",))
        self.assertEqual(parse_gpu_ids([0, "2"]), ("0", "2"))

    def test_gpu_pool_isolates_slots_shader_cache_and_episode_dir(self):
        from harbor.environments.docker.docker import DockerEnvironment

        async def run_test():
            with tempfile.TemporaryDirectory() as d:
                envs = []
                for idx in range(4):
                    env = object.__new__(GpuPoolDockerEnvironment)
                    env.options = GpuPoolDockerEnvironment.options_model(
                        gpu_ids="2,3",
                        slots_per_gpu=2,
                        shader_cache_root=str(Path(d) / "cache/rr"),
                        startup_stagger_s=0.0,
                    )
                    env._gpu_ids = ("2", "3")
                    env._slots_per_gpu = 2
                    env._startup_stagger_s = 0.0
                    env._assigned_slot = None
                    env._assigned_pool = None
                    env._persistent_env = {}
                    env.trial_paths = SimpleNamespace(trial_dir=Path(d) / f"trial_{idx}")
                    envs.append(env)

                with (
                    mock.patch.object(DockerEnvironment, "start", new=mock.AsyncMock()),
                    mock.patch.object(DockerEnvironment, "stop", new=mock.AsyncMock()),
                ):
                    await asyncio.gather(*(e.start(False) for e in envs))
                    gpus = sorted(e._persistent_env["TRIALS_GPU_ID"] for e in envs)
                    caches = sorted(e._persistent_env["TRIALS_SHADER_CACHE_DIR"] for e in envs)
                    eps = [e._persistent_env["ROBOROOKIE_EPISODE_HOST_DIR"] for e in envs]
                    self.assertEqual(gpus, ["2", "2", "3", "3"])
                    self.assertEqual(len(set(caches)), 4)
                    self.assertEqual(len(set(eps)), 4)
                    self.assertTrue(all(Path(c).is_dir() for c in caches))
                    await asyncio.gather(*(e.stop(True) for e in envs))

        asyncio.run(run_test())

    def test_nanobot_agent_supports_all_api_formats_and_exit_75_retry(self):
        from harbor.agents.installed.base import NetworkConnectionError
        from harbor.models.agent.context import AgentContext
        from harbor.models.model_api_format import ModelApiFormat
        from harbor.models.trajectories.trajectory import Trajectory

        self.assertEqual(
            set(RoboRookieHarborAgent.MODEL_CONNECTION.supported_api_formats),
            set(ModelApiFormat),
        )

        atif = trace_record_to_atif(
            {
                "agent": {
                    "harness": "nanobot-ai",
                    "model": "claude-sonnet-4-6",
                    "api_turns": 2,
                    "prompt_tokens": 1200,
                    "cached_tokens": 200,
                    "completion_tokens": 300,
                    "reasoning_tokens": 180,
                    "T_infer_s": 40.5,
                    "T_wall_s": 44.0,
                },
                "trace": [
                    {
                        "turn": 1,
                        "prompt_tokens": 300,
                        "completion_tokens": 60,
                        "reasoning": "Let me look first.",
                        "content": "",
                        "tools": [{"name": "observe", "args": {"cameras": ["head"]}}],
                    }
                ],
            },
            trial_id="trial_1",
        )
        parsed_atif = Trajectory.model_validate(atif)
        self.assertEqual(parsed_atif.schema_version, "ATIF-v1.6")
        self.assertEqual(parsed_atif.agent.name, "roborookie-nanobot-ai")
        self.assertEqual(parsed_atif.agent.model_name, "claude-sonnet-4-6")
        self.assertEqual(parsed_atif.steps[0].tool_calls[0].function_name, "observe")
        self.assertEqual(parsed_atif.final_metrics.total_prompt_tokens, 1200)

        async def test_invocation_and_retry():
            with tempfile.TemporaryDirectory() as d:
                agent = RoboRookieHarborAgent(
                    logs_dir=Path(d),
                    model_name="claude-sonnet-4-6",
                    model_api_format=ModelApiFormat.ANTHROPIC_MESSAGES,
                    skip_model_parsing=True,
                    api_timeout_s=900.0,
                    max_tokens=16384,
                )
                fake_env = mock.MagicMock()
                fake_env.exec = mock.AsyncMock(
                    return_value=SimpleNamespace(return_code=EXIT_INFRA_ERROR, stdout="", stderr="API 502")
                )
                fake_env.download_file = mock.AsyncMock(side_effect=FileNotFoundError)
                with self.assertRaises(NetworkConnectionError):
                    await agent.run("instr", fake_env, AgentContext())

                cmd_str = fake_env.exec.call_args.args[0]
                env_passed = fake_env.exec.call_args.kwargs["env"]
                self.assertIn("roborookie.nanobot_harness", cmd_str)
                self.assertIn("--provider anthropic", cmd_str)
                self.assertIn("--max_tokens 16384", cmd_str)
                self.assertIn("--no_finalize", cmd_str)
                self.assertEqual(env_passed["NANOBOT_OPENAI_COMPAT_TIMEOUT_S"], "900.0")

        asyncio.run(test_invocation_and_retry())

    def test_compile_manipulation_and_all_v2_harbor_tasks(self):
        from harbor.models.task.task import Task

        with tempfile.TemporaryDirectory() as d:
            out_m = Path(d) / "manip"
            rc_m = compiler.main(["--tasks", "manipulation", "--seeds", "official", "--output", str(out_m)])
            self.assertEqual(rc_m, 0)
            m_dirs = sorted(out_m.iterdir())
            self.assertEqual(len(m_dirs), 8)
            self.assertTrue(all(Task.is_valid_dir(td) for td in m_dirs))
            self.assertEqual(
                {p.name for p in m_dirs},
                {
                    f"roborookie-pilot-standard-{tid}-seed{s}-ee_pose"
                    for tid in ("luban_lock", "interlocked_claws")
                    for s in (0, 1, 2, 3)
                },
            )

            out_all = Path(d) / "all7"
            rc_all = compiler.main(["--tasks", "all_v2", "--seeds", "official", "--output", str(out_all)])
            self.assertEqual(rc_all, 0)
            self.assertEqual(len(list(out_all.iterdir())), 28)

    def test_nanobot_harness_module_entrypoint_runs_cli(self):
        proc = subprocess.run(
            [sys.executable, "-m", "roborookie.nanobot_harness", "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--no_finalize", proc.stdout)
        self.assertIn("--trace_out", proc.stdout)


if __name__ == "__main__":
    unittest.main()
