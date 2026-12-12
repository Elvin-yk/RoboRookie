# Meta Quest 3S 6-DoF First-Person VR Teleoperation

<img src="../../docs/images/quest_vr_teleop.webp" alt="Meta Quest 3S 6-DoF First-Person Stereo VR Teleoperation in RoboRookie" width="100%"/>

Real-time WebXR stereoscopic first-person teleoperation for RoboRookie's dual-arm `ARX X5` workspace inside Meta Quest 3S.

## Key Features
- **First-Person 6-DoF Stereo**: Live Isaac Sim 5.1 RTX dual-eye rendering (`720×600`/eye, `6.4 cm` IPD) with 90 Hz Asynchronous Timewarp and dual 3D wrist-camera desk monitors.
- **Dual-Arm 6-DoF IK**: Hold `Grip` to clutch each `ARX X5` arm via cuRobo IK; squeeze analog `Trigger` for continuous gripper control.
- **Free-Roam & Task Switching**: Walk, lean, crouch, or thumbstick-roam around the desk; switch all 5 tasks/seeds from the web UI or press Left `X` to reset in VR.

## Quick Start

### 1. Prerequisites
Complete the [main RoboRookie setup](../../README.md#manual-setup) first (`scripts/init_assets.sh` and `scripts/setup.sh --sim_python ...`), then install the VR gateway dependencies into your Isaac Sim Python environment:

```bash
SIM_PYTHON=/path/to/isaac_sim/bin/python
"$SIM_PYTHON" -m pip install aiohttp opencv-python
# Linux workstation tools (openssl for WebXR HTTPS; adb for USB Direct):
sudo apt-get install -y openssl adb
```

### 2. Launch the VR Gateway
For **USB Direct (recommended)**, enable Developer Mode & USB Debugging on Quest 3S, plug it into the workstation, and accept the in-headset **"Allow USB debugging"** prompt first (`adb devices` should show `device`). Then launch:

```bash
SIM_PYTHON=/path/to/isaac_sim/bin/python \
bash tools/quest_vr/start_quest_vr.sh cabinet_gold 0
```

Wait ~25–35 s for Isaac Sim to load the scene (`[QUEST VR WORKER READY]`).

### 3. Connect in Meta Quest 3S Browser
- **USB Direct (Recommended — lowest latency, no HTTPS cert prompt)**: `start_quest_vr.sh` automatically runs `adb reverse tcp:8442`. Open `http://localhost:8442` in Quest Browser and tap the VR button once ready. *(If you plug in Quest 3S after launch, run `adb reverse tcp:8442 tcp:8442`.)*
- **Wi-Fi LAN**: Keep Quest 3S and the workstation on the same LAN (TCP port `8443` reachable), open `https://<WORKSTATION_IP>:8443` in Quest Browser, accept the self-signed certificate prompt, and enter VR. *(Override auto-detected IP with `VR_ADVERTISE_IP=<IP>` if needed.)*
- **Desktop Monitor**: Open `http://127.0.0.1:8442` on the workstation to view the live feed, switch tasks/seeds, or submit `done()`.

## Controller Bindings

| Input | Action |
| :--- | :--- |
| **Left / Right `Grip`** | Hold clutch to drive left / right `ARX X5` 6-DoF end-effector pose |
| **Left / Right `Trigger`** | Hold same-side Grip for continuous gripper open/close (`0.044 m` open → `0.000 m` closed) |
| **Left Stick / Click** | Walk and strafe / Toggle the VR task panel |
| **Right Stick / Click** | Smooth yaw turn & eye height / Recenter viewpoint in front of desk |
| **`X`** (Left) | Reset current task & seed to initial state |
| **`A` / `B`** (Right) | Submit `done()` verification / Return both arms to Home pose |
| **`☰` (Menu)** | Exit WebXR session |

### Reposition your hand without dropping an object

1. Hold Grip and squeeze Trigger to grasp the object.
2. Release Grip **before** relaxing Trigger. The arm holds its pose and the
   gripper keeps its last target. Each controller works independently.
3. Hold Grip again to move the arm. To open the gripper, squeeze Trigger back
   to its previous level, then ease off while holding Grip.

A missing controller or an input packet older than 250 ms also releases
tracking. A held gripper target cannot prevent an object from slipping.

### Wrist feedback

| IK result | Meaning |
| --- | --- |
| FULL | Accepted the rate-limited pose. |
| HALF | Accepted half the requested step. |
| POSITION | Applied translation with the previous orientation. |
| BLOCKED | Kept the last accepted command. |

### Quest task panel

Look above the left wrist monitor in immersive VR. Click the left stick to
hide or restore the panel. It uses the live verifier, refreshes roughly twice
per second and hides stale readings. It is excluded from desktop previews and
recordings. READY means the current scene meets the goal. Press A to submit.

| Task | Progress | Other readings |
| --- | --- | --- |
| Cabinet gold | Bars on the tray | Drawers opened at least 8 cm |
| Cat litter | Clumps in the bin and lifted with the scoop | Bare-hand violations persist until reset. Spills are informational. |
| Foam parcel | Cans on the mat | Foam outside the box |
| Valet tokens | Tokens in the bowl | Clutter off the table |
| Fruit basket | Rotten apples in the bin | Remove any good apples from the bin. Drops are informational. |

### Diagnostics and tests

The worker HUD and recording include per-arm tracking data. Controller
quaternions use `xyzw`. World targets and recorded fingertip poses use `wxyz`.
Packet age measures time from worker receipt to control processing only.

Run `python tools/quest_vr/test_teleop_control.py` from the repository root
with NumPy and SciPy installed. These tests do not start Isaac Sim.
