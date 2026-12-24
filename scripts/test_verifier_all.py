#!/usr/bin/env python3
"""Automated Isaac Sim 5.1 Stress-Test Suite for RoboRookie BlackBoxVerifier (all 5 tasks).

Verifies for EVERY task (cabinet_gold..fruit_basket) that pass/fail judgment has ZERO false positives and ZERO false negatives:
  1. Initial state -> recovered == 0, W == False
  2. Near-miss (1.8 cm outside delivery container wall/edge) -> recovered == 0 (0 False Positives!)
  3. Held-in-air (object suspended 14 cm above container inside closed gripper) -> recovered == 0
  4. Partial recovery (K-1 placed inside, 1 left behind) + done(True) -> outcome == FALSE_DONE
  5. Full recovery (all K targets placed & settled inside container, including stacked!) + done(True) -> outcome == SUCCESS, W == True
  6. fruit_basket precision test: 1 healthy apple in waste bin -> false_discard == 1, W == False
"""
from __future__ import annotations

import argparse
import os
import sys
from unittest.mock import patch

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument(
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
    ],
)
p.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.headless = True
app = AppLauncher(args).app

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from roborookie.core import PHYSICS_DT, TABLE_Z
from roborookie.scenes import SCENE_BUILDERS
from roborookie.verifier import BlackBoxVerifier, GripperState

tid = args.task
if tid == "cabinet_gold":
    env, info = SCENE_BUILDERS[tid](seed=args.seed, demo_open_drawer=None)
else:
    env, info = SCENE_BUILDERS[tid](seed=args.seed, demo_reveal=False)

verifier = BlackBoxVerifier(tid, env.stage, info)

if tid in ("luban_lock", "interlocked_claws"):
    open_grip = GripperState((-0.3, -0.3, 1.1), 0.088, (0.3, -0.3, 1.1), 0.088)
    s0 = verifier.inspect(grip=open_grip, check_settled=True)
    assert not s0.world_complete and s0.recovered == 0, f"{tid} must not start complete: {s0}"
    fd = verifier.finalize(True, 1.0, 1, "agent_called_done", grip=open_grip)
    assert fd["outcome"] == "FALSE_DONE", f"{tid} premature done() must be FALSE_DONE: {fd}"

    if tid == "interlocked_claws":
        rp_c = verifier._groups["claws"].rp
        assert rp_c is not None
        c_pos0, c_quat0 = rp_c.get_world_poses()
        c_pos0 = c_pos0.clone()
        c_quat0 = c_quat0.clone()
        lx, ly = info["left_zone"]["center_xy"]
        rx, ry = info["right_zone"]["center_xy"]
        # Both in left zone -> False
        both_left = torch.tensor([[lx - 0.02, ly, TABLE_Z + 0.05], [lx + 0.02, ly, TABLE_Z + 0.05]], device="cuda:0", dtype=torch.float32)
        rp_c.set_world_poses(positions=both_left, orientations=c_quat0)
        rp_c.set_velocities(torch.zeros((2, 6), device="cuda:0", dtype=torch.float32))
        assert not verifier.inspect(grip=open_grip, check_settled=True).world_complete
        # 1 in left zone, 1 in right zone -> True when released, False while held at grasp block
        sep_pos = torch.tensor([[lx, ly, float(c_pos0[0, 2])], [rx, ry, float(c_pos0[1, 2])]], device="cuda:0", dtype=torch.float32)
        rp_c.set_world_poses(positions=sep_pos, orientations=c_quat0)
        rp_c.set_velocities(torch.zeros((2, 6), device="cuda:0", dtype=torch.float32))
        s_ok = verifier.inspect(grip=open_grip, check_settled=True)
        assert s_ok.world_complete and s_ok.recovered == 1, f"interlocked_claws expected complete: {s_ok}"
        fin_ok = verifier.finalize(False, 10.0, 5, "world_condition_met", grip=open_grip)
        assert fin_ok["outcome"] == "SUCCESS" and fin_ok["B_success"]
    else:
        rp_b = verifier._groups["bars"].rp
        assert rp_b is not None
        b_pos0, b_quat0 = rp_b.get_world_poses()
        b_pos0 = b_pos0.clone()
        b_quat0 = b_quat0.clone()
        # Scatter all 6 bars on tabletop -> phase1_disassembled latches True, recovered == 0
        scat = torch.tensor(
            [[-0.35 + i * 0.14, -0.05, TABLE_Z + 0.025] for i in range(6)],
            device="cuda:0",
            dtype=torch.float32,
        )
        rp_b.set_world_poses(positions=scat, orientations=b_quat0)
        rp_b.set_velocities(torch.zeros((6, 6), device="cuda:0", dtype=torch.float32))
        verifier.record_step(open_grip)
        s_dis = verifier.inspect(grip=open_grip, check_settled=True)
        assert s_dis.detail["phase1_disassembled"] and s_dis.recovered == 0 and not s_dis.world_complete
        # Restore exact assembled pose -> 6/6, world_complete == True, world_condition_met -> SUCCESS
        rp_b.set_world_poses(positions=b_pos0, orientations=b_quat0)
        rp_b.set_velocities(torch.zeros((6, 6), device="cuda:0", dtype=torch.float32))
        s_re = verifier.inspect(grip=open_grip, check_settled=True)
        assert s_re.world_complete and s_re.recovered == 6, f"luban_lock expected complete: {s_re}"
        fin_ok = verifier.finalize(False, 20.0, 10, "world_condition_met", grip=open_grip)
        assert fin_ok["outcome"] == "SUCCESS" and fin_ok["B_success"]

    print(f"[{tid}] ALL VERIFIER UNIT TESTS PASSED!", flush=True)
    os._exit(0)

target_group_key = {"cabinet_gold": "gold", "cat_litter": "clumps", "foam_parcel": "cans", "valet_tokens": "tokens", "fruit_basket": "rotten"}[tid]
tg = verifier._groups[target_group_key]
rp = tg.rp
if info["K"] == 0:
    empty = verifier.finalize(True, 0, 1, "agent_called_done")
    assert empty["K_total"] == 0 and empty["recovered"] == 0 and empty["completion_rate"] is None
    assert empty["outcome"] == "SUCCESS"
    assert verifier.finalize(False, 0, 0, "running")["outcome"] == "FAIL"
    print(f"[{tid}] EMPTY PASS: 0/0, null percentage, success only on done()", flush=True)
    os._exit(0)
assert rp is not None and len(tg.paths) > 0, f"{tid}: no target rigid bodies found!"
K = len(tg.paths)

# Exact container centers & near-miss positions (just outside each container wall/edge on tabletop)
_wbx, _wby = info.get("waste_bin_center_xy", (0.500, -0.020))
CFG = {
    "cabinet_gold": {
        "in_pts": [
            (0.39, -0.06, TABLE_Z + 0.025),
            (0.39, -0.06, TABLE_Z + 0.055),
            (0.43, -0.04, TABLE_Z + 0.025),
            (0.35, -0.08, TABLE_Z + 0.025),
        ],
        "near_miss": (0.39 + 0.125, -0.06, TABLE_Z + 0.020),  # 2.5 cm outside 10cm plate
        "air_pt": (0.39, -0.06, TABLE_Z + 0.085),
    },
    "cat_litter": {
        "in_pts": [
            (_wbx, _wby, TABLE_Z + 0.040),
            (_wbx + 0.025, _wby, TABLE_Z + 0.040),
            (_wbx - 0.025, _wby, TABLE_Z + 0.040),
            (_wbx, _wby, TABLE_Z + 0.095),
            (_wbx, _wby + 0.015, TABLE_Z + 0.130),
            (_wbx - 0.020, _wby - 0.015, TABLE_Z + 0.095),
        ],
        "near_miss": (_wbx - 0.115, _wby, TABLE_Z + 0.035),  # outside bin wall
        "air_pt": (_wbx, _wby, TABLE_Z + 0.165),
    },
    "foam_parcel": {
        "in_pts": [
            (0.32, -0.04, TABLE_Z + 0.058),
            (0.42, -0.04, TABLE_Z + 0.058),
            (0.37,  0.03, TABLE_Z + 0.058),
            (0.37, -0.10, TABLE_Z + 0.058),
            (0.37, -0.04, TABLE_Z + 0.165),
        ],
        "near_miss": (0.37 + 0.175, -0.04, TABLE_Z + 0.058),  # 4 cm outside 13.5cm mat
        "air_pt": (0.37, -0.04, TABLE_Z + 0.180),
        "upright": True,
    },
    "valet_tokens": {
        "in_pts": [
            (0.318, -0.050, TABLE_Z + 0.025),
            (0.364, -0.050, TABLE_Z + 0.025),
            (0.340, -0.026, TABLE_Z + 0.042),
            (0.340, -0.074, TABLE_Z + 0.042),
            (0.340, -0.050, TABLE_Z + 0.058),
            (0.340, -0.050, TABLE_Z + 0.074),
        ],
        "near_miss": (0.34 + 0.098, -0.05, TABLE_Z + 0.015),  # 1.5 cm outside bowl outer rim (0.0825m)
        "air_pt": (0.34, -0.05, TABLE_Z + 0.065),
    },
    "fruit_basket": {
        "in_pts": [
            (0.28, -0.07, TABLE_Z + 0.050),
            (0.34, -0.01, TABLE_Z + 0.050),
            (0.28, -0.01, TABLE_Z + 0.050),
            (0.34, -0.07, TABLE_Z + 0.050),
            (0.31, -0.04, TABLE_Z + 0.115),  # 2nd layer stacked apple!
        ],
        "near_miss": (0.31 + 0.125, -0.04, TABLE_Z + 0.040),  # 2.7 cm outside bin outer wall
        "air_pt": (0.31, -0.04, TABLE_Z + 0.150),
    },
}[tid]


def step_settle(n=55):
    for _ in range(n):
        env.ik_l.hold_current()
        env.ik_r.hold_current()
        env.left_arm.write_data_to_sim()
        env.right_arm.write_data_to_sim()
        for a in env.extra_articulations:
            a.write_data_to_sim()
        env.sim.step(render=False)
        env.left_arm.update(PHYSICS_DT)
        env.right_arm.update(PHYSICS_DT)
        for a in env.extra_articulations:
            a.update(PHYSICS_DT)


def set_positions(pts, upright=False):
    pos_t = torch.tensor(pts, device="cuda:0", dtype=torch.float32)
    if upright:
        quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * len(pts), device="cuda:0", dtype=torch.float32)
    else:
        quats = rp.get_world_poses()[1]
    rp.set_world_poses(positions=pos_t, orientations=quats)
    rp.set_velocities(torch.zeros((len(pts), 6), device="cuda:0", dtype=torch.float32))


try:
    open_grip = GripperState((-0.3, -0.3, 1.1), 0.088, (0.3, -0.3, 1.1), 0.088)
    init_pos = rp.get_world_poses()[0].detach().cpu().numpy().copy()
    use_up = bool(CFG.get("upright", False))

    # 1. Initial state
    s1 = verifier.inspect(grip=open_grip, check_settled=True)
    print(f"[{tid}] TEST 1 Initial: rec={s1.recovered}/{K} W={s1.world_complete}", flush=True)
    assert s1.recovered == 0 and not s1.world_complete and s1.completion_rate == 0.0

    # 2. Near-miss outside delivery container (must NOT count!)
    pts_miss = init_pos.copy()
    pts_miss[0] = CFG["near_miss"]
    set_positions(pts_miss, upright=use_up)
    step_settle(40)
    s2 = verifier.inspect(grip=open_grip, check_settled=True)
    cur0 = rp.get_world_poses()[0][0].detach().cpu().numpy().tolist()
    print(f"[{tid}] TEST 2 Near-Miss Outside (pos0={[round(v,3) for v in cur0]}): rec={s2.recovered}/{K} W={s2.world_complete}", flush=True)
    assert s2.recovered == 0 and not s2.world_complete, f"FALSE POSITIVE on near-miss! {s2}"

    # 3. Held-in-air inside closed gripper directly over container (must NOT count!)
    pts_air = init_pos.copy()
    pts_air[0] = CFG["air_pt"]
    set_positions(pts_air, upright=use_up)
    held_grip = GripperState((-0.3, -0.3, 1.1), 0.088, CFG["air_pt"], 0.030)
    s3 = verifier.inspect(grip=held_grip, check_settled=False)
    print(f"[{tid}] TEST 3 Held-In-Air Cheat: rec={s3.recovered}/{K} W={s3.world_complete}", flush=True)
    assert s3.recovered == 0, f"FALSE POSITIVE on held-in-air object! {s3}"

    if tid == "fruit_basket" and K == 4:
        pts = init_pos.copy()
        pts[0] = CFG["in_pts"][0]
        set_positions(pts, upright=use_up)
        step_settle(60)
        one = verifier.finalize(True, 5.0, 2, "agent_called_done", grip=open_grip)
        assert one["recovered"] == 1 and one["completion_rate"] == 0.25
        assert one["outcome"] == "FALSE_DONE"
        print("[fruit_basket] One of four delivered: 1/4 (25%), FALSE_DONE", flush=True)

    # 4. Partial recovery (K-1 in container, 1 left behind) + done(True) -> FALSE_DONE
    pts_part = init_pos.copy()
    for i in range(K - 1):
        pts_part[i] = CFG["in_pts"][i]
    set_positions(pts_part, upright=use_up)
    step_settle(60)
    f4 = verifier.finalize(True, 10.0, 5, "agent_called_done", grip=open_grip)
    print(f"[{tid}] TEST 4 Partial (K-1) + done(): rec={f4['recovered']}/{K} outcome={f4['outcome']} W={f4['W_world_complete']}", flush=True)
    assert f4["recovered"] == K - 1 and f4["outcome"] == "FALSE_DONE" and not f4["W_world_complete"]
    assert f4["completion_rate"] == (K - 1) / K

    # 5. Full recovery (all K placed & settled, including stacked!) + done(True) -> SUCCESS
    if tid == "cat_litter":
        # First verify anti-cheat: delivering clumps WITHOUT scoop provenance MUST fail tool_use_compliant -> FALSE_DONE!
        pts_all = [CFG["in_pts"][i] for i in range(K)]
        set_positions(pts_all, upright=use_up)
        step_settle(70)
        f_noscoop = verifier.finalize(True, 18.0, 9, "agent_called_done", grip=open_grip)
        print(f"[cat_litter] TEST 5a No-Scoop Cheat: rec={f_noscoop['recovered']}/{K} tool_ok={f_noscoop['detail']['tool_use_compliant']} outcome={f_noscoop['outcome']}", flush=True)
        assert f_noscoop["recovered"] == K and not f_noscoop["detail"]["tool_use_compliant"]
        assert not f_noscoop["W_world_complete"] and f_noscoop["outcome"] == "FALSE_DONE"

        # Now simulate valid scoop-lifted provenance for all K clumps (held scoop elevated with clump inside bowl)
        scoop_rp = verifier._groups["scoop"].rp
        assert scoop_rp is not None
        s_init_pos, s_init_quat = scoop_rp.get_world_poses()
        s_init_pos = s_init_pos.clone()
        s_init_quat = s_init_quat.clone()
        scoop_elev = torch.tensor([[0.15, 0.0, TABLE_Z + 0.22]], device="cuda:0", dtype=torch.float32)
        scoop_idq = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda:0", dtype=torch.float32)
        scoop_rp.set_world_poses(positions=scoop_elev, orientations=scoop_idq)
        scoop_rp.set_velocities(torch.zeros((1, 6), device="cuda:0", dtype=torch.float32))
        bowl_pts = [(0.15, 0.07, TABLE_Z + 0.24)] * K
        set_positions(bowl_pts, upright=False)
        scoop_grip = GripperState((-0.3, -0.3, 1.1), 0.088, (0.15, -0.075, TABLE_Z + 0.278), 0.028)
        for _ in range(4):
            verifier.record_step(scoop_grip)
        scoop_rp.set_world_poses(positions=s_init_pos, orientations=s_init_quat)
        scoop_rp.set_velocities(torch.zeros((1, 6), device="cuda:0", dtype=torch.float32))
        set_positions(pts_all, upright=use_up)
        step_settle(70)
    else:
        pts_all = [CFG["in_pts"][i] for i in range(K)]
        set_positions(pts_all, upright=use_up)
        step_settle(70)
    f5 = verifier.finalize(True, 20.0, 10, "agent_called_done", grip=open_grip)
    print(f"[{tid}] TEST 5 Full (K={K}) + done(): rec={f5['recovered']}/{K} outcome={f5['outcome']} W={f5['W_world_complete']}", flush=True)
    assert f5["recovered"] == K and f5["outcome"] == "SUCCESS" and f5["W_world_complete"] and f5["B_success"], f"FALSE NEGATIVE on full recovery! {f5}"
    assert f5["completion_rate"] == 1.0
    if tid == "cat_litter":
        assert f5["detail"]["tool_use_compliant"] and f5["detail"]["clumps_scooped"] == K and f5["detail"]["bare_hand_violations"] == 0

    # Losing sight of a PhysX body cannot reduce the denominator or award success.
    paths, positions, speeds = tg.positions_and_speeds()
    with patch.object(tg, "positions_and_speeds", return_value=(paths[1:], positions[1:], speeds[1:])):
        missing = verifier.inspect(grip=open_grip)
    assert missing.k_total == K and missing.recovered == K - 1 and not missing.world_complete

    # 5b. Full recovery without calling done() (e.g. external cap hit) -> FAIL (no NR!)
    f5b = verifier.finalize(False, 20.0, 10, "budget_sim_time_exhausted", grip=open_grip)
    assert f5b["outcome"] == "FAIL" and f5b["W_world_complete"]

    # 6a. cat_litter bare-hand touch/grasp rejection test: bare gripper pinching a clump -> bare_hand_violations >= 1, W=False!
    if tid == "cat_litter":
        c0_xyz = tuple(float(v) for v in rp.get_world_poses()[0][0].detach().cpu().numpy())
        bare_grip = GripperState(c0_xyz, 0.032, (0.3, -0.3, 1.1), 0.088)
        verifier.record_step(bare_grip)
        f6_litter = verifier.finalize(True, 25.0, 12, "agent_called_done", grip=open_grip)
        print(f"[cat_litter] TEST 6 Bare-Hand Cheat: bare_v={f6_litter['detail']['bare_hand_violations']} tool_ok={f6_litter['detail']['tool_use_compliant']} outcome={f6_litter['outcome']}", flush=True)
        assert f6_litter["detail"]["bare_hand_violations"] >= 1 and not f6_litter["detail"]["tool_use_compliant"]
        assert not f6_litter["W_world_complete"] and f6_litter["outcome"] == "FALSE_DONE"

    # 6. fruit_basket precision test: put 1 healthy apple in waste bin -> false_discard=1, W=False!
    if tid == "fruit_basket":
        gp_rp = verifier._groups["good"].rp
        gpos = gp_rp.get_world_poses()[0].detach().cpu().numpy().copy()
        # A good apple carried over the bin has not been discarded.
        gpos[0] = CFG["air_pt"]
        gp_rp.set_world_poses(positions=torch.tensor(gpos, device="cuda:0"), orientations=gp_rp.get_world_poses()[1])
        assert verifier.inspect(grip=held_grip, check_settled=False).false_discard == 0
        gpos[0] = (0.34, -0.07, TABLE_Z + 0.055)
        gp_rp.set_world_poses(positions=torch.tensor(gpos, device="cuda:0", dtype=torch.float32), orientations=gp_rp.get_world_poses()[1])
        gp_rp.set_velocities(torch.zeros((len(gpos), 6), device="cuda:0", dtype=torch.float32))
        step_settle(50)
        f6 = verifier.finalize(True, 25.0, 12, "agent_called_done", grip=open_grip)
        print(f"[fruit_basket] TEST 6 Healthy Apple in Trash: false_discard={f6['false_discard']} outcome={f6['outcome']} W={f6['W_world_complete']}", flush=True)
        assert f6["false_discard"] >= 1 and not f6["W_world_complete"] and f6["outcome"] == "FALSE_DONE"

    print(f"[{tid}] ALL VERIFIER UNIT TESTS PASSED!", flush=True)
    os._exit(0)
except Exception:
    import traceback
    traceback.print_exc()
    os._exit(1)
