"""Zero-dependency camera depth unprojection for RoboRookie's `+3D Tools` (`depth_3d`) track.

Accepts both NumPy arrays (from Isaac Sim cameras) and plain Python sequences so all geometry math
and edge cases run offline in CI with zero Isaac Sim / PyTorch / NumPy requirements.
All depth values come strictly from Isaac Sim's rendered `distance_to_image_plane` sensor (zero GT poses).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import median
from typing import Any

MAX_POINTS_PER_CALL = 64


@dataclass(frozen=True)
class DepthFrame:
    """Cached rendered depth frame and camera calibration from the latest `observe()` call."""

    depth_m: Any              # 2D (H, W) depth buffer (distance_to_image_plane, meters)
    intrinsics: Any           # 3x3 pinhole K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    pos_w: Any                # (3,) camera optical center in world frame (meters)
    quat_w_ros: Any           # (4,) unit quaternion (w, x, y, z) from ROS camera frame (+X right, +Y down, +Z fwd) to world
    min_depth_m: float = 0.02
    max_depth_m: float = 10.0


def quat_wxyz_to_rotmat(q: Any) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Convert unit quaternion (w, x, y, z) to a 3x3 rotation matrix."""
    vals = [float(v) for v in q]
    if len(vals) != 4:
        raise ValueError(f"Expected 4 quaternion elements (w, x, y, z), got {len(vals)}")
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("Non-finite quaternion")
    norm = math.sqrt(sum(v * v for v in vals))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError("Zero-norm quaternion")
    w, x, y, z = (v / norm for v in vals)
    return (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)),
        (2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)),
        (2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)),
    )


def _depth_shape(depth: Any) -> tuple[int, int] | None:
    shape = getattr(depth, "shape", None)
    if shape is not None:
        if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
            return None
        return int(shape[0]), int(shape[1])
    if not isinstance(depth, (list, tuple)) or not depth:
        return None
    row0 = depth[0]
    if not isinstance(row0, (list, tuple)) or not row0:
        return None
    return len(depth), len(row0)


def unproject_normalized_uv(
    frame: DepthFrame,
    u: float,
    v: float,
    *,
    patch_radius: int = 1,
) -> dict[str, Any]:
    """Unproject one normalized pixel `[u, v]` in `[0.0, 1.0]` to world `[x, y, z]` meters.

    Uses a local `(2 * patch_radius + 1)^2` median depth filter around the queried pixel to resist
    single-pixel depth edges and invalid sky/clipping samples.
    """
    try:
        uf = float(u)
        vf = float(v)
    except (TypeError, ValueError):
        return {"uv": [u, v], "valid": False, "xyz": None, "reason": "non_numeric_uv"}

    if not (math.isfinite(uf) and math.isfinite(vf)):
        return {"uv": [u, v], "valid": False, "xyz": None, "reason": "non_finite_uv"}

    uv_out = [round(uf, 4), round(vf, 4)]
    if not (0.0 <= uf <= 1.0 and 0.0 <= vf <= 1.0):
        return {"uv": uv_out, "valid": False, "xyz": None, "reason": "uv_out_of_bounds"}

    dims = _depth_shape(frame.depth_m)
    if dims is None:
        return {"uv": uv_out, "valid": False, "xyz": None, "reason": "invalid_depth_buffer"}
    h, w = dims

    px = uf * float(w)
    py = vf * float(h)
    ix = min(w - 1, max(0, int(math.floor(px))))
    iy = min(h - 1, max(0, int(math.floor(py))))

    r = max(0, int(patch_radius))
    y0, y1 = max(0, iy - r), min(h, iy + r + 1)
    x0, x1 = max(0, ix - r), min(w, ix + r + 1)
    valid: list[float] = []
    for yy in range(y0, y1):
        row = frame.depth_m[yy]
        for xx in range(x0, x1):
            d = float(row[xx])
            if math.isfinite(d) and frame.min_depth_m <= d <= frame.max_depth_m:
                valid.append(d)
    if not valid:
        return {"uv": uv_out, "valid": False, "xyz": None, "reason": "invalid_depth"}

    z_c = float(median(valid))
    fx = float(frame.intrinsics[0][0])
    fy = float(frame.intrinsics[1][1])
    cx = float(frame.intrinsics[0][2])
    cy = float(frame.intrinsics[1][2])
    if (
        not all(math.isfinite(v) for v in (fx, fy, cx, cy))
        or abs(fx) < 1e-9
        or abs(fy) < 1e-9
    ):
        return {"uv": uv_out, "valid": False, "xyz": None, "reason": "invalid_intrinsics"}

    x_c = (px - cx) * z_c / fx
    y_c = (py - cy) * z_c / fy
    try:
        R = quat_wxyz_to_rotmat(frame.quat_w_ros)
        tx, ty, tz = (float(frame.pos_w[0]), float(frame.pos_w[1]), float(frame.pos_w[2]))
    except (TypeError, ValueError, IndexError):
        return {"uv": uv_out, "valid": False, "xyz": None, "reason": "invalid_camera_pose"}
    if not (math.isfinite(tx) and math.isfinite(ty) and math.isfinite(tz)):
        return {"uv": uv_out, "valid": False, "xyz": None, "reason": "invalid_camera_pose"}
    wx = tx + R[0][0] * x_c + R[0][1] * y_c + R[0][2] * z_c
    wy = ty + R[1][0] * x_c + R[1][1] * y_c + R[1][2] * z_c
    wz = tz + R[2][0] * x_c + R[2][1] * y_c + R[2][2] * z_c
    if not (math.isfinite(wx) and math.isfinite(wy) and math.isfinite(wz)):
        return {"uv": uv_out, "valid": False, "xyz": None, "reason": "non_finite_xyz"}
    return {
        "uv": uv_out,
        "valid": True,
        "xyz": [round(wx, 4), round(wy, 4), round(wz, 4)],
    }


def query_pixel_to_3d(
    frame: DepthFrame,
    *,
    cam_name: str,
    points: Any,
    patch_radius: int = 1,
) -> dict[str, Any]:
    """Validate and execute a `pixel_to_3d(cam, points)` tool call on a cached `DepthFrame`."""
    if not isinstance(points, (list, tuple)) or len(points) == 0:
        return {"status": "error", "message": "'points' must be a non-empty list of [u, v] pairs in [0.0, 1.0]."}
    if len(points) > MAX_POINTS_PER_CALL:
        return {
            "status": "error",
            "message": f"Too many points ({len(points)}); maximum is {MAX_POINTS_PER_CALL} per call.",
        }

    results: list[dict[str, Any]] = []
    for pt in points:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            results.append({"uv": pt, "valid": False, "xyz": None, "reason": "expected_uv_pair"})
            continue
        results.append(unproject_normalized_uv(frame, pt[0], pt[1], patch_radius=patch_radius))

    return {
        "status": "ok",
        "cam": cam_name,
        "results": results,
    }
