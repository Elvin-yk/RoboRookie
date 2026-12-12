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
| **Left / Right `Trigger`** | Continuous gripper open/close (`0.044 m` open → `0.000 m` closed) |
| **Left Stick** | Walk & strafe around workspace |
| **Right Stick / Click** | Smooth yaw turn & eye height / Recenter viewpoint in front of desk |
| **`X`** (Left) | Reset current task & seed to initial state |
| **`A` / `B`** (Right) | Submit `done()` verification / Return both arms to Home pose |
| **`☰` (Menu)** | Exit WebXR session |
