"""Exercise the Agent's public X5 tools on Isaac Sim, with no model/API calls."""
import argparse
import os
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = args.enable_cameras = True
app = AppLauncher(args).app

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roborookie.agent_env import BudgetCfg, RoboRookieAgentEnv
from roborookie.core import PHYSICS_DT


def main():
    sim_limit = 300.0
    tick_limit = round(sim_limit / PHYSICS_DT)
    env = RoboRookieAgentEnv("cabinet_gold", action_mode="both", out_dir="/tmp/x5-control", record_video=False,
                           budget=BudgetCfg(max_sim_time_s=sim_limit))
    left, right = env.env.ik_l, env.env.ik_r

    def move(**kwargs):
        result, images = env.execute_tool("move_arm", kwargs)
        print(f"[MOVE] {kwargs} -> {result}", flush=True)
        assert not images
        return result

    def target(x, y, z, pitch=0):
        return dict(x=x, y=y, z=z, roll=0, pitch=pitch, yaw=90)

    # One arm per call, both together, and the same down-facing target from
    # two different preceding orientations. The other arm holds its pose.
    r_before = right.tip_pose_w()[0]
    assert move(left=target(-0.30, -0.18, 1.04))["status"] == "ok"
    assert float((right.tip_pose_w()[0] - r_before).norm()) < 0.002
    l_before = left.tip_pose_w()[0]
    assert move(right=target(0.30, -0.22, 1.02))["status"] == "ok"
    assert float((left.tip_pose_w()[0] - l_before).norm()) < 0.002
    assert move(left=target(-0.30, -0.10, 1.00, 90), right=target(0.31, -0.18, 1.04))["status"] == "ok"
    assert move(left=target(-0.30, -0.20, 0.98, 45))["status"] == "ok"
    assert move(left=target(-0.30, -0.10, 1.00, 90))["status"] == "ok"

    # Map a small section of the contested forward workspace, outside the
    # left edge of the cabinet so the result measures wrist/tip reach.
    for pitch in (0, 90):
        for y in (0.0, 0.10, 0.20, 0.30):
            result = move(left=target(-0.36, y, 1.04, pitch))
            print(f"[REACH] y={y:.2f} pitch={pitch} {result['status']}", flush=True)

    # A distant target for one arm must not move either arm in a paired command.
    tick = env.sim_steps
    result = move(left=target(0.61, 0.33, 1.18), right=target(0.30, -0.20, 1.02))
    assert result["status"] == "target_not_reached" and not result["moved"] and env.sim_steps == tick
    assert move(left={"yaw": None})["status"] == "error" and env.sim_steps == tick
    _, images = env.execute_tool("observe", {"cameras": ["head"]})
    assert set(images) == {"head"} and env.sim_steps == tick

    # Hold the current pose until a regular joint command crosses the budget.
    while not env.is_terminated:
        res, images = env.execute_tool("set_joints", {"left_joints": left.state_7().tolist(), "duration_s": 3.0})
        assert res["status"] == "ok" and not images
    assert env.sim_steps == tick_limit
    assert env.termination_reason == "budget_sim_time_exhausted"
    assert env.execute_tool("done", {})[0]["status"] == "terminated"
    score = env.finalize_and_save()
    assert env.sim_steps == tick_limit and score["termination_reason"] == "budget_sim_time_exhausted"
    print(f"[PASS] single/dual arms, alternate starts, rejected target, active observe, "
          f"cutoff at {env.sim_steps} ticks / {env.sim_time_s:.2f} s", flush=True)


try:
    main()
except Exception:
    traceback.print_exc()
    os._exit(1)
os._exit(0)
