"""Motion limits and gripper control for Quest teleoperation, independent of Isaac Sim."""

import math
from collections.abc import Iterator

import numpy as np
from scipy.spatial.transform import Rotation


MAX_TICKS_PER_FRAME = 3
MAX_TRANSLATION_M_S = 0.65
MAX_ROTATION_RAD_S = math.radians(210)
FINGER_TRAVEL_M = 0.044


def tick_budget(elapsed: float, remainder: float, physics_dt: float) -> tuple[int, float]:
    """Return the physics step count and fractional tick credit for the next frame."""
    # Discard debt after stalls instead of replaying a long pause.
    ticks = min(MAX_TICKS_PER_FRAME, elapsed / physics_dt + remainder)
    count = max(1, int(ticks))
    return count, max(0.0, ticks - count)


def pose_candidates(
    p0: np.ndarray, r0: np.ndarray, goal_p: np.ndarray, goal_r: np.ndarray, dt: float
) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Try progressively easier poses along the shortest rotation arc."""
    dp = goal_p - p0
    dp *= min(1.0, MAX_TRANSLATION_M_S * dt / max(1e-12, np.linalg.norm(dp)))
    dr = Rotation.from_matrix(goal_r @ r0.T).as_rotvec()
    dr *= min(1.0, MAX_ROTATION_RAD_S * dt / max(1e-12, np.linalg.norm(dr)))
    yield "full", p0 + dp, Rotation.from_rotvec(dr).as_matrix() @ r0
    yield "half", p0 + dp * 0.5, Rotation.from_rotvec(dr * 0.5).as_matrix() @ r0
    if np.linalg.norm(dp) > 1e-5 and np.linalg.norm(dr) > 1e-4:
        yield "position", p0 + dp, r0


def gripper_command(
    held: bool, trigger: float | None, previous: float, engaged: bool
) -> tuple[float, bool]:
    """Latch the per-finger target until the same hand reclaims the trigger."""
    if not held:
        return previous, False
    if isinstance(trigger, bool) or not isinstance(trigger, (float, int)) or not math.isfinite(trigger):
        return previous, engaged
    squeeze = max(0.0, min(1.0, trigger))
    target = FINGER_TRAVEL_M * (1.0 - squeeze)
    # A relaxed trigger must not open a grasp on re-clutch. Allow a small
    # endpoint tolerance for controllers that cannot quite report 100%.
    if not engaged and target > previous:
        return previous, squeeze >= 0.99
    return target, True
