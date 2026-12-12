"""Run from the repository root with NumPy and SciPy installed."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

try:
    from tools.quest_vr.teleop_control import gripper_command, pose_candidates, tick_budget
except ImportError:
    from teleop_control import gripper_command, pose_candidates, tick_budget


class TeleopTest(unittest.TestCase):
    def test_grip_latches_and_reclaims_trigger(self):
        for squeeze in (0.25, 0.75, 1.0):
            target, live = gripper_command(True, squeeze, 0.044, False)
            self.assertTrue(live)
            for held, trigger in [(False, 0), (False, 1), (True, 0), (True, squeeze / 2)]:
                value, live = gripper_command(held, trigger, target, live)
                self.assertEqual((value, live), (target, False))
            value, live = gripper_command(True, squeeze, target, live)
            self.assertEqual((value, live), (target, True))
            self.assertEqual(gripper_command(True, 0, value, live), (0.044, True))

    def test_missing_trigger_holds_target(self):
        for trigger in (None, float("nan"), True, False):
            self.assertEqual(gripper_command(True, trigger, 0.01, False), (0.01, False))
        self.assertEqual(gripper_command(False, 1, 0.044, True), (0.044, False))

    def test_fractional_ticks_and_stalls(self):
        remainder = total = 0
        for _ in range(24):
            n, remainder = tick_budget(1 / 24, remainder, 1 / 60)
            total += n
        self.assertEqual(total, 60)
        self.assertEqual(tick_budget(3, 0, 1 / 60), (3, 0))

    def test_short_arc(self):
        p = np.zeros(3)
        r0, r1 = (Rotation.from_euler("z", deg, degrees=True).as_matrix() for deg in (179, -179))
        poses = list(pose_candidates(p, r0, p, r1, 1 / 60))
        self.assertEqual(len(poses), 2)
        np.testing.assert_allclose(poses[0][2], r1, atol=1e-8)
        np.testing.assert_allclose(poses[1][2], np.diag([-1, -1, 1]), atol=1e-8)

    def test_backoff(self):
        p, r = np.zeros(3), np.eye(3)
        goal = Rotation.from_euler("x", 120, degrees=True).as_matrix()
        full, half, keep = pose_candidates(p, r, np.ones(3), goal, 1 / 20)
        self.assertAlmostEqual(np.linalg.norm(full[1]), 0.0325)
        self.assertAlmostEqual(Rotation.from_matrix(full[2]).magnitude(), np.deg2rad(10.5))
        np.testing.assert_allclose(half[1], full[1] / 2)
        np.testing.assert_allclose(half[2] @ half[2], full[2])
        np.testing.assert_allclose(keep[2], r)


if __name__ == "__main__":
    unittest.main()
