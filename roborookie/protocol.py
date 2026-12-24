"""Shared Agent-First Benchmark Protocol, Tool Schemas, and HTTP Env Client for RoboRookie.

Zero Isaac Sim / PyTorch / third-party dependencies.
Single source of truth imported by BOTH:
  - `scripts/run_nanobot_agent.py` (`pip install nanobot-ai` provider/agent harness)
  - `scripts/run_vlm_agent.py` (stdlib zero-dependency OpenAI-compatible client)

Canonical 3-Track Evaluation Protocol (see README.md#evaluation):
  - Single Fixed System Prompt per track (identical across all 5 tasks, zero task-specific hints).
  - Track-scoped observation & tool interface:
      * `standard`:   3-camera pure RGB (`observe`), atomic control (`move_arm`/`set_joints`), `done`; unknown K.
      * `depth_3d`:   `standard` + 3-camera rendered depth query `pixel_to_3d(cam, points)` (zero GT poses).
      * `privileged`: `standard` + exact hidden target count K disclosed in `reset()` + live physical 3D poses via `get_privileged_state()`.
  - Idempotent `/tool` and `/end_turn` calls using explicit `request_id` (no blind non-idempotent retries).
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

# Standard sysexits.h EX_TEMPFAIL: infrastructure / transient API error (do NOT call /finalize!)
EXIT_INFRA_ERROR = 75

# Hidden server-side --pilot safety guardrails (invisible to the Agent; 0 disables any cap).
PILOT_MAX_SIM_TIME_S: float = 300.0
PILOT_MAX_CALLS: int = 1000
PILOT_MAX_CONSECUTIVE_NON_PHYSICAL: int = 30


@dataclass
class BudgetCfg:
    """Optional external limits, measured in physics ticks and API turns."""

    max_sim_time_s: float | None = None
    max_calls: int | None = None
    max_consecutive_non_physical: int | None = None


def resolve_env_budget(
    *,
    pilot: bool = False,
    max_sim_s: float | None = None,
    max_calls: int | None = None,
    max_no_phys: int | None = None,
) -> BudgetCfg:
    """Resolve effective hidden server-side budget guardrails for `roborookie/env_server.py`.

    Under `pilot=True`, defaults unspecified caps to
    `(PILOT_MAX_SIM_TIME_S=300.0, PILOT_MAX_CALLS=1000, PILOT_MAX_CONSECUTIVE_NON_PHYSICAL=30)`.
    Passing `<= 0` (e.g. `0`) to any cap explicitly disables it (`None`).
    Under `pilot=False`, unspecified caps remain `None` (unbounded).
    """
    sim_raw = max_sim_s if max_sim_s is not None else (PILOT_MAX_SIM_TIME_S if pilot else None)
    calls_raw = max_calls if max_calls is not None else (PILOT_MAX_CALLS if pilot else None)
    no_phys_raw = (
        max_no_phys
        if max_no_phys is not None
        else (PILOT_MAX_CONSECUTIVE_NON_PHYSICAL if pilot else None)
    )
    return BudgetCfg(
        max_sim_time_s=float(sim_raw) if (sim_raw is not None and sim_raw > 0) else None,
        max_calls=int(calls_raw) if (calls_raw is not None and calls_raw > 0) else None,
        max_consecutive_non_physical=int(no_phys_raw) if (no_phys_raw is not None and no_phys_raw > 0) else None,
    )

# Official RoboRookie v1 hidden-state search evaluation matrix (fixed seeds per task).
OFFICIAL_EVAL_SEEDS: dict[str, tuple[int, ...]] = {
    "cabinet_gold": (0, 1, 2, 6),
    "cat_litter": (0, 3, 5, 19),
    "foam_parcel": (0, 1, 5, 14),
    "valet_tokens": (0, 1, 11, 12),
    "fruit_basket": (0, 2, 4, 8),
}
OFFICIAL_EVAL_REPEATS = 3

# New high-precision topological manipulation tasks (staged separately from the v1 5-task search leaderboard).
HIGH_PRECISION_EVAL_SEEDS: dict[str, tuple[int, ...]] = {
    "luban_lock": (0, 1, 2, 3),
    "interlocked_claws": (0, 1, 2, 3),
}

# Full 7-task evaluation matrix (5 v1 hidden-state search + 2 topological manipulation tasks).
ALL_EVAL_SEEDS: dict[str, tuple[int, ...]] = {
    **OFFICIAL_EVAL_SEEDS,
    **HIGH_PRECISION_EVAL_SEEDS,
}

# Fixed-condition tasks whose completion is judged directly once the physical world condition is satisfied
# (unlike unknown-K hidden-state search tasks where autonomous done() stopping is part of the benchmark).
AUTO_COMPLETE_TASKS: frozenset[str] = frozenset({"luban_lock", "interlocked_claws"})

# Canonical 3-track evaluation matrix shared across harness, leaderboard, and result exporters.
VALID_TRACKS: tuple[str, ...] = ("standard", "depth_3d", "privileged")
TRACK_DIR_SUFFIX: dict[str, str] = {
    "standard": "",
    "depth_3d": "--3d",
    "privileged": "--privileged",
}
TRACK_DISPLAY_LABELS: dict[str, str] = {
    "standard": "Standard (RGB)",
    "depth_3d": "+3D Tools",
    "privileged": "Known K + GT Pose",
}


def normalize_track(track: str) -> str:
    """Validate and return a canonical track ID (`standard`, `depth_3d`, `privileged`)."""
    raw = (track or "").strip().lower()
    if raw in VALID_TRACKS:
        return raw
    raise ValueError(f"Unknown RoboRookie track {track!r}. Valid tracks: {', '.join(VALID_TRACKS)}")


def track_results_dirname(model_slug: str, track: str = "standard") -> str:
    """Return canonical directory name under `leaderboard/results/` for `(model_slug, track)`."""
    t = normalize_track(track)
    base = model_slug.strip().strip("/")
    suffix = TRACK_DIR_SUFFIX[t]
    if suffix and not base.endswith(suffix):
        return f"{base}{suffix}"
    return base


# Strictly fair natural-language instructions (NO K, NO GT coordinates, NO verifier thresholds!)
TASK_INSTRUCTIONS: dict[str, str] = {
    "cabinet_gold": (
        "Inspect this 3x3 wooden drawer cabinet on the desk. "
        "Open drawers as needed to search inside, retrieve EVERY hidden gold bar you find, "
        "and place it onto the round wooden tray on the right side of the desk. "
        "You do not know how many gold bars are hidden (there could be 0 or several). "
        "Only after you are certain no gold bars remain inside any drawer, call done()."
    ),
    "cat_litter": (
        "Use the curved slotted litter scoop resting to the right of the cat litter box to search through the tofu cat litter. "
        "You MUST use the litter scoop to scoop, lift, and dump EVERY buried wet litter clump into the dark waste bin on the far right—"
        "do NOT grasp, lift, or handle clumps directly with bare robot fingers—while keeping clean tofu pellets inside the litter box as much as possible. "
        "You do not know how many clumps are buried (there could be 0 or several). "
        "Only after you are certain the entire litter box is clean, call done()."
    ),
    "foam_parcel": (
        "Search through the packing foam inside the open cardboard shipping box. "
        "Find EVERY hidden tomato soup can buried inside and place it onto the woven round placemat on the right side of the table, "
        "while avoiding excessive foam spillage onto the table. "
        "You do not know how many cans are buried (there could be 0 or several). "
        "Only after you are certain no cans remain in the box, call done()."
    ),
    "valet_tokens": (
        "Search through the cluttered walnut valet tray on the table. "
        "Find EVERY thick antique brass token/coin hidden beneath the everyday objects and place it into the round wooden bowl on the right. "
        "You do not know how many brass tokens are hidden (there could be 0 or several). "
        "Only after you are certain no brass tokens remain in the tray, call done()."
    ),
    "fruit_basket": (
        "Inspect all apples in the central wicker fruit basket from top to bottom. "
        "Move healthy apples into the empty slatted wooden crate on the left as needed to check lower layers, "
        "and place EVERY spoiled or rotten apple (mold, dark brown rot, splits, shriveled skin, or wormholes) "
        "into the dark waste bin on the right. Do NOT discard healthy apples into the waste bin. "
        "You do not know how many spoiled apples are inside (there could be 0 or several). "
        "Only after you are certain no spoiled apples remain in the wicker basket, call done()."
    ),
    "luban_lock": (
        "Completely disassemble AND then reassemble the 6-piece hardwood Luban Lock (burr puzzle) resting on the wooden tabletop. "
        "First, identify the unlocked key bar (the reddish-brown rosewood straight bar), extract it and completely disassemble all 6 wooden bars so every piece is separated on the tabletop. "
        "Second, after all 6 pieces have been completely disassembled and separated, reassemble all 6 wooden bars back into the complete, tightly interlocked 6-piece Luban Lock resting stably on the tabletop without dropping any piece off the table. "
        "The task is judged complete directly once all 6 bars have been completely disassembled and then reassembled into the stable interlocked Luban Lock on the tabletop."
    ),
    "interlocked_claws": (
        "Completely unlink the two interlocked M-shaped wire claws (coral-orange and ice-cyan) "
        "resting in the center of the wooden tabletop using both robotic arms together, and place them into the two marked drop zones on the left and right sides of the tabletop (one claw in the left zone and the other claw in the right zone). "
        "Each claw has a dedicated flat knurled grasp block (orange alignment band on the coral-orange claw, cyan alignment band on the ice-cyan claw). "
        "Grasp both claws cooperatively, lift and rotate them cleanly through the 3D interlock without forcing, "
        "and release both separated claws stably inside the left and right tabletop zones. "
        "The task is judged complete directly once both claws are completely unlinked, released, and resting stably with one claw in the left zone and the other in the right zone."
    ),
}

_UNKNOWN_K_SENTENCE_RE = re.compile(r"You do not know how many [^.]+\.\s*")


def format_task_instruction(task_id: str, *, track: str = "standard", k_total: int | None = None) -> str:
    """Return task prompt, disclosing exact target count `K` on the `privileged` track."""
    canonical_track = normalize_track(track)
    base = TASK_INSTRUCTIONS[task_id]
    if canonical_track != "privileged" or task_id in AUTO_COMPLETE_TASKS:
        return base
    if k_total is None:
        raise ValueError(f"k_total must be provided for track={canonical_track!r}")
    cleaned = _UNKNOWN_K_SENTENCE_RE.sub("", base).strip()
    k = int(k_total)
    if k == 0:
        k_sentence = "There are exactly 0 hidden targets in this episode (this is an empty episode)."
    elif k == 1:
        k_sentence = "There is exactly 1 hidden target in this episode."
    else:
        k_sentence = f"There are exactly {k} hidden targets in this episode."
    return f"{cleaned} {k_sentence}"

# Strictly task-agnostic Single Fixed System Prompt (identical for ALL 5 tasks!)
SYSTEM_PROMPT_EE = """You are an autonomous dual-arm robot manipulation agent controlling two desktop ARX X5 robotic arms.

## Robot Hardware & World Coordinate Frame
- World frame: +X is RIGHT, +Y is FORWARD (away from the robot bases toward the back wall), +Z is UP.
- Tabletop surface is at z = 0.765 m.
- Left arm base is at (-0.30, -0.45, 0.765); right arm base is at (+0.30, -0.45, 0.765).
- Accepted fingertip command bounds: x in [-0.62, +0.62], y in [-0.36, +0.34], z in [0.794, 1.185] m. Reach depends on the arm and orientation. The solver targets link6, 0.132 m behind the fingertip along local +X.
- End-effector orientation uses world extrinsic XYZ Euler angles `(roll, pitch, yaw)` in degrees (`R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`), where the gripper local +X is the finger pointing axis, +Y is the finger opening axis, and +Z is the wrist camera top:
  - `(roll=0, pitch=90, yaw=-90)`: fingers point straight DOWN (-Z), opening left-right (±X), wrist camera facing front (-Y).
  - `(roll=0, pitch=90, yaw=0)`: fingers point straight DOWN (-Z), opening front-back (±Y), wrist camera facing +X.
  - `(roll=0, pitch=0, yaw=90)`: fingers point horizontally FORWARD (+Y), opening horizontally (±X), wrist camera on top (+Z).
  - `(roll=90, pitch=0, yaw=90)`: fingers point horizontally FORWARD (+Y), opening VERTICALLY (±Z).
  - `(roll=0, pitch=45, yaw=90)`: fingers tilted 45 deg downward-forward (+Y, -Z).
- Gripper opening `gripper` is in meters: `0.044` (fully open, ~8.8 cm span) down to `0.000` (closed; built-in force limiting prevents crushing).

## Strictly Separated Active Perception & Atomic Control
1. **No automatic observations**: Neither episode start nor `move_arm()` sends you camera images or robot state. Whenever you want to see the scene or check arm poses/gripper widths, you MUST explicitly call `observe()`.
2. **Pure RGB cameras**: `observe()` captures live RGB images from `head` (fixed overhead front view), `left_wrist`, and `right_wrist` (you may request all 3 or a subset via `cameras`), plus current arm poses, joint angles, and gripper opening widths. There is NO depth sensor — use multi-view visual feedback and closed-loop arm motion to align precisely.
3. **Atomic control**: `move_arm` moves left, right, or both arms smoothly to target 6-DoF pose(s) + gripper opening. Any omitted field keeps that arm's current value. If either pose has no IK solution, both arms hold. Contact can also prevent reaching a solved target; move_arm then returns target_not_reached. You may chain multiple `move_arm` calls before calling `observe()` (for example, pre-grasp -> descend -> close gripper -> lift -> observe).

## Stopping & Completion (`done()`)
- On hidden-target search tasks, you do NOT know how many hidden targets exist (there could be 0 or several), and the simulator does not tell you whether any remain; call `done(report=...)` only once you have physically verified the task is completely finished.
- On fixed-goal manipulation tasks (such as puzzles), the episode ends automatically as soon as the physical goal condition is stably satisfied; do NOT call `done()` prematurely while the goal is incomplete."""

SYSTEM_PROMPT_JOINTS = """You are an autonomous dual-arm robot manipulation agent controlling two desktop ARX X5 robotic arms in joint space.

- Each arm has 6 revolute joints (radians) + 1 parallel gripper opening (meters in [0.0, 0.044]): `[j1, j2, j3, j4, j5, j6, gripper_m]`.
- Neither episode start nor `set_joints()` sends camera images or robot state automatically. Explicitly call `observe()` whenever you want fresh pure-RGB images (`head`, `left_wrist`, `right_wrist`) and current proprioception.
- On hidden-target search tasks, you do NOT know how many targets exist (could be 0 or several); only call `done()` once you have thoroughly verified completion.
- On fixed-goal manipulation tasks (such as puzzles), the episode ends automatically as soon as the physical goal condition is stably satisfied; do NOT call `done()` prematurely while the goal is incomplete."""

ARM_POSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": "Target 6-DoF end-effector pose and gripper opening for this arm. Any omitted field keeps its current value.",
    "properties": {
        "x": {"type": "number", "description": "World X in meters [-0.62, 0.62]."},
        "y": {"type": "number", "description": "World Y in meters [-0.36, 0.34]."},
        "z": {"type": "number", "description": "World Z in meters [0.794, 1.185] (tabletop = 0.765)."},
        "roll": {"type": "number", "description": "World extrinsic X rotation in degrees."},
        "pitch": {"type": "number", "description": "World extrinsic Y rotation in degrees."},
        "yaw": {"type": "number", "description": "World extrinsic Z rotation in degrees."},
        "gripper": {"type": "number", "description": "Finger half-opening in meters [0.000=closed .. 0.044=open]."},
    },
}

TOOL_OBSERVE: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "observe",
        "description": "Actively capture fresh pure-RGB camera images and read current dual-arm proprioception (tip xyz/rpy, joint angles, gripper opening widths, sim_time_s).",
        "parameters": {
            "type": "object",
            "properties": {
                "cameras": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["head", "left_wrist", "right_wrist"]},
                    "description": "Optional subset of cameras to capture; defaults to all 3 ['head', 'left_wrist', 'right_wrist'].",
                },
            },
        },
    },
}

TOOL_MOVE_ARM: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "move_arm",
        "description": "Smoothly move left arm, right arm, or both arms simultaneously to target 6-DoF Cartesian pose(s) and gripper opening. Does NOT return camera images (call observe() to see the result).",
        "parameters": {
            "type": "object",
            "properties": {
                "left": ARM_POSE_SCHEMA,
                "right": ARM_POSE_SCHEMA,
                "duration_s": {"type": "number", "description": "Optional motion duration in seconds [0.15, 3.0]."},
            },
        },
    },
}

TOOL_SET_JOINTS: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "set_joints",
        "description": "Move left and/or right arm directly in joint space. Each vector has 7 floats: [j1..j6 in radians, gripper in meters 0.0..0.044]. Does NOT return camera images.",
        "parameters": {
            "type": "object",
            "properties": {
                "left_joints": {"type": "array", "items": {"type": "number"}, "minItems": 7, "maxItems": 7},
                "right_joints": {"type": "array", "items": {"type": "number"}, "minItems": 7, "maxItems": 7},
                "duration_s": {"type": "number", "description": "Motion duration in seconds [0.017, 3.0]."},
            },
        },
    },
}

TOOL_PIXEL_TO_3D: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "pixel_to_3d",
        "description": (
            "Query 3D world coordinates (x, y, z in meters, same frame as move_arm) for one or more normalized "
            "pixel points [u, v] in [0.0, 1.0] (top-left=(0,0), bottom-right=(1,1)) using rendered camera depth "
            "cached from the most recent observe() call. Does not advance simulation time."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "cam": {
                    "type": "string",
                    "enum": ["head", "left_wrist", "right_wrist"],
                    "description": "Camera name from the most recent observe() call.",
                },
                "points": {
                    "type": "array",
                    "items": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                    "minItems": 1,
                    "maxItems": 64,
                    "description": "List of normalized [u, v] coordinates in [0.0, 1.0].",
                },
            },
            "required": ["cam", "points"],
        },
    },
}

TOOL_GET_PRIVILEGED_STATE: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_privileged_state",
        "description": (
            "Query exact live 3D physical poses (xyz, center_xyz, rpy_deg, size_xyz) of all hidden targets, "
            "key scene containers/objects, delivery zones, target count K_total, and robot proprioception. "
            "Does not advance simulation time."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
}

TOOL_DONE: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "done",
        "description": "End the episode and submit the current world state for black-box verification once you have thoroughly verified the task is completely finished.",
        "parameters": {
            "type": "object",
            "properties": {
                "report": {
                    "type": "string",
                    "description": "Optional concise summary of what you inspected, retrieved, and verified.",
                },
            },
        },
    },
}


def get_prompt_and_tools(
    action_mode: str,
    *,
    track: str = "standard",
) -> tuple[str, list[dict[str, Any]]]:
    """Return the fixed System Prompt and strict minimal tool list for `(action_mode, track)`."""
    canonical_track = normalize_track(track)
    if action_mode == "joint_pos":
        prompt = SYSTEM_PROMPT_JOINTS
        tools = [TOOL_OBSERVE, TOOL_SET_JOINTS]
    elif action_mode == "both":
        prompt = SYSTEM_PROMPT_EE
        tools = [TOOL_OBSERVE, TOOL_MOVE_ARM, TOOL_SET_JOINTS]
    else:
        prompt = SYSTEM_PROMPT_EE
        tools = [TOOL_OBSERVE, TOOL_MOVE_ARM]

    if canonical_track == "privileged":
        prompt = prompt.replace(
            "- On hidden-target search tasks, you do NOT know how many hidden targets exist (there could be 0 or several), and the simulator does not tell you whether any remain; call `done(report=...)` only once you have physically verified the task is completely finished.",
            "- The exact hidden target count `K` for this episode is disclosed in the task instruction (including `K = 0` for empty episodes). On hidden-target search tasks, call `done(report=...)` only once you have verified all `K` targets are cleared.",
        ).replace(
            "- On hidden-target search tasks, you do NOT know how many targets exist (could be 0 or several); only call `done()` once you have thoroughly verified completion.",
            "- The exact hidden target count `K` for this episode is disclosed in the task instruction (including `K = 0`). On hidden-target search tasks, only call `done()` once you have verified all `K` targets are cleared.",
        )

    if canonical_track == "depth_3d":
        tools.append(TOOL_PIXEL_TO_3D)
        if "There is NO depth sensor" in prompt:
            prompt = prompt.replace(
                "There is NO depth sensor — use multi-view visual feedback and closed-loop arm motion to align precisely.",
                "Camera depth is enabled on all 3 cameras (`head`, `left_wrist`, `right_wrist`): after calling `observe()`, you may call `pixel_to_3d(cam, points)` with normalized `[u, v]` image coordinates in `[0.0, 1.0]` to obtain 3D world `(x, y, z)` coordinates directly in the `move_arm` frame without advancing simulation time.",
            )
        else:
            prompt += (
                "\n\n## 3D Depth Query Tool (`pixel_to_3d`)\n"
                "- Depth is enabled on all 3 cameras (`head`, `left_wrist`, `right_wrist`): after `observe()`, call "
                "`pixel_to_3d(cam, points)` with normalized `[u, v]` in `[0.0, 1.0]` to get 3D world `(x, y, z)` meters "
                "without advancing simulation time."
            )

    if canonical_track == "privileged":
        tools.append(TOOL_GET_PRIVILEGED_STATE)
        prompt += (
            "\n\n## Privileged Physical State (`get_privileged_state()`)\n"
            "- You also have access to `get_privileged_state()`, which returns exact live physical 3D poses "
            "(`xyz`, `center_xyz`, `rpy_deg`, `size_xyz`), container/delivery zone geometry, `K_total`, and "
            "proprioception without advancing simulation time."
        )

    tools.append(TOOL_DONE)
    return prompt, tools


def make_obs_image_message(images_b64: dict[str, str]) -> dict[str, Any]:
    """Build the provider-universal pure-RGB camera message after an explicit observe()."""
    order = [c for c in ("head", "left_wrist", "right_wrist") if c in images_b64]
    parts: list[dict[str, Any]] = [
        {"type": "text", "text": "Pure-RGB camera images returned by observe() (in order: " + ", ".join(order) + "):"}
    ]
    for cam in order:
        parts.append({"type": "text", "text": f"[{cam}]"})
        parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{images_b64[cam]}"}})
    return {"role": "user", "content": parts}


def prune_old_images(messages: list[dict[str, Any]], keep_turns: int) -> list[dict[str, Any]]:
    """Optionally drop earlier observe() images when `keep_turns > 0` (0 keeps all for prefix caching)."""
    if keep_turns <= 0:
        return messages
    img_indices = [
        i for i, m in enumerate(messages)
        if m.get("role") == "user" and isinstance(m.get("content"), list)
        and any(isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"])
    ]
    if len(img_indices) <= keep_turns:
        return messages
    drop_set = set(img_indices[:-keep_turns])
    return [
        {"role": "user", "content": "[earlier observe() camera images omitted to fit context window]"}
        if i in drop_set else m
        for i, m in enumerate(messages)
    ]


def is_context_window_error(message: str) -> bool:
    """Return True if an upstream provider error indicates context window exhaustion."""
    msg = (message or "").lower()
    return any(
        needle in msg
        for needle in (
            "maximum context length",
            "context_length_exceeded",
            "maximum model length",
            "longer than the maximum model",
            "prompt is too long",
            "input is too long",
            "context window",
            "exceeds the context",
            "exceeds the available context size",
            "exceed_context_size_error",
        )
    )


def http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float | None = 180.0,
    retries: int = 1,
    on_retry_wait: Any = None,
) -> dict[str, Any]:
    """Minimal JSON HTTP helper. Defaults to `retries=1` (no blind retries on state mutations)."""
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    method = "POST" if payload is not None else "GET"

    last_err: Exception | None = None
    attempts = max(1, int(retries))
    for attempt in range(attempts):
        req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {e.code} from {url}: {body}")
            if e.code in (429, 500, 502, 503, 504) and attempt + 1 < attempts:
                wait_s = 2.0 * (attempt + 1)
                if callable(on_retry_wait):
                    on_retry_wait(wait_s)
                time.sleep(wait_s)
                continue
            raise last_err
        except Exception as e:
            last_err = e
            if attempt + 1 < attempts:
                wait_s = 2.0 * (attempt + 1)
                if callable(on_retry_wait):
                    on_retry_wait(wait_s)
                time.sleep(wait_s)
                continue
            raise
    raise last_err or RuntimeError(f"Failed HTTP request to {url}")


class RoboRookieEnvClient:
    """HTTP client for `roborookie/env_server.py` with explicit `request_id` idempotency."""

    def __init__(self, env_url: str, *, env_retries: int = 1):
        self.env_url = env_url.rstrip("/")
        # Issue #7: default retries=1 (no blind retries). Even when >1, every /tool and /end_turn
        # call carries a deterministic `request_id` deduplicated server-side under sim_lock.
        self.env_retries = max(1, int(env_retries))

    def wait_ready(self, wait_s: float = 180.0, expect_task: str = "") -> dict[str, Any]:
        deadline = time.time() + wait_s
        last_err: Exception | None = None
        while time.time() < deadline:
            try:
                res = http_json(self.env_url + "/health", payload=None, timeout=10.0, retries=1)
                if res.get("ok") and (not expect_task or res.get("task_id") == expect_task) and not res.get("terminated"):
                    return res
            except Exception as e:
                last_err = e
            time.sleep(1.5)
        raise RuntimeError(
            f"Env server at {self.env_url} (expect={expect_task or 'any'}) did not become ready within {wait_s}s: {last_err}"
        )

    def reset(self) -> dict[str, Any]:
        return http_json(self.env_url + "/reset", payload={}, timeout=30.0, retries=1)

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        request_id: str | None = None,
        timeout: float = 180.0,
    ) -> dict[str, Any]:
        rid = request_id or f"tool-{uuid4().hex}"
        return http_json(
            self.env_url + "/tool",
            payload={"name": name, "arguments": arguments, "request_id": rid},
            timeout=timeout,
            retries=self.env_retries,
        )

    def end_turn(
        self,
        *,
        had_physical_action: bool,
        request_id: str | None = None,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        rid = request_id or f"turn-{uuid4().hex}"
        return http_json(
            self.env_url + "/end_turn",
            payload={"had_physical_action": bool(had_physical_action), "request_id": rid},
            timeout=timeout,
            retries=self.env_retries,
        )

    def finalize(
        self,
        *,
        agent_meta: dict[str, Any],
        trace: list[dict[str, Any]],
        timeout: float = 180.0,
    ) -> dict[str, Any]:
        # /finalize is already idempotent server-side (`finalized["done"]`).
        return http_json(
            self.env_url + "/finalize",
            payload={"agent_meta": agent_meta, "trace": trace},
            timeout=timeout,
            retries=2,
        )
