<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/roborookie_logo_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/roborookie_logo.svg">
  <img alt="RoboRookie" src="docs/images/roborookie_logo.svg" width="360">
</picture>

<h3>RoboRookie: Benchmarking Embodied Manipulation in Realistic Hidden-State Search Tasks</h3>

<p>
  <a href="https://arxiv.org/abs/2612.26252"><img alt="arXiv 2612.26252" src="docs/images/badges/arxiv.svg" height="20"/></a>
  <a href="https://huggingface.co/datasets/Elvinky/RoboRookie-Assets"><img alt="HF Assets 877 MB" src="docs/images/badges/hf-assets.svg" height="20"/></a>
  <a href="https://huggingface.co/datasets/Elvinky/roborookie-eval-media"><img alt="HF Rollouts Logs &amp; RGB" src="docs/images/badges/hf-rollouts.svg" height="20"/></a>
  <a href="#leaderboard"><img alt="Leaderboard 3 Tracks" src="docs/images/badges/leaderboard.svg" height="20"/></a>
  <a href="#meta-quest-3s-vr-teleoperation"><img alt="Quest 3S VR" src="docs/images/badges/quest-vr.svg" height="20"/></a>
  <a href="LICENSE"><img alt="License MIT" src="docs/images/badges/license.svg" height="20"/></a>
</p>

<p>
  <a href="https://discord.gg/HtehMmtmd" title="Join Discord"><img alt="Discord" src="docs/images/badges/discord.svg" width="28" height="28"/></a>&nbsp;
  <a href="https://applink.feishu.cn/client/chat/chatter/add_by_link?link_token=64dp129c-d85c-45df-846e-cd3317b35fc3&amp;qr_code=true" title="Join Feishu (飞书)"><img alt="Feishu (飞书)" src="docs/images/badges/feishu.svg" width="28" height="28"/></a>&nbsp;
  <a href="#community" title="WeChat Group (微信群)"><img alt="WeChat (微信)" src="docs/images/badges/wechat.svg" width="28" height="28"/></a>&nbsp;
  <a href="#community" title="RedNote Group (小红书)"><img alt="RedNote (小红书)" src="docs/images/badges/rednote.svg" width="28" height="28"/></a>
</p>

<img src="docs/images/roborookie_intro.webp" alt="RoboRookie Overview: Hidden-State Search Tasks and Agent-First Evaluation" width="100%"/>

</div>

---

## News

- **[2026-12-29]** **RoboRookie** is now listed in [Awesome-Embodied-Robotics-and-Agent](https://github.com/zchoi/Awesome-Embodied-Robotics-and-Agent).
- **[2026-12-25]** Added two new dual-arm **Topological Manipulation** tasks — **Luban Lock** (`luban_lock`, 6-piece hardwood burr full disassembly & reassembly) and **Interlocked Claws** (`interlocked_claws`, cooperative 3D wire-claw unlinking) — along with updated `896 MB` (`1,270` files) manifest-verified OpenUSD assets on [`Elvinky/RoboRookie-Assets`](https://huggingface.co/datasets/Elvinky/RoboRookie-Assets) and reproducible real-physics Oracle replay demos (`7/7 SUCCESS`, archived under [`oracle_demos/`](oracle_demos/)).
- **[2026-12-16]** We release the **[RoboRookie paper](https://arxiv.org/abs/2612.26252)** on arXiv.
- **[2026-12-15]** Added full 3-track evaluation for **GPT-6.3 Astra** (`68.3%` Standard SR, #1 on the [Leaderboard](#leaderboard)).
- **[2026-12-12]** We officially release **RoboRookie** — code, `877 MB` manifest-verified OpenUSD + `ARX X5` assets ([`Elvinky/RoboRookie-Assets`](https://huggingface.co/datasets/Elvinky/RoboRookie-Assets)), containerized [Harbor evaluation harness](docs/HARBOR_EVAL.md), Meta Quest 3S 6-DoF VR teleoperation, and the initial Frontier Agent Leaderboard.

---

## Why RoboRookie?

Most manipulation benchmarks evaluate action execution on tidy tables with known target states and simulator auto-termination, often requiring large training splits or heavy setup. **RoboRookie** is an **eval-only benchmark for generalist multimodal agents** (zero training split): across realistic domestic rooms, an unknown number of targets (`K ≥ 0`, including empty episodes) are hidden from view, and the simulator never auto-stops or reveals remaining progress—requiring agents to plan active searches, track what has been inspected, and explicitly call `done()` once verified clear. With five high-signal tasks and a single `877 MB` verified asset bundle, RoboRookie stays lightweight to deploy and reproduce, and supports direct first-person Meta Quest 3S VR teleoperation out of the box.

| Dimension | Conventional Tabletop Benchmarks | **RoboRookie** |
| :--- | :--- | :--- |
| **Evaluation Focus** | Built mostly for policy/VLA training, typically with train splits or per-task pipelines | **Eval-Only for Generalist Agents**: zero train/dev split; one fixed system runs all tasks out of the box (hosted APIs or local models) |
| **Scene & Task Realism** | Clean tabletops with isolated blocks or mugs | **5 realistic domestic hidden-state search tasks** in lived-in rooms + **2 dual-arm topological manipulation tasks** (PolyHaven HDRIs + NVIDIA SimReady & Blender PBR OpenUSD) |
| **Hidden Completion State** | Known target counts and states; simulator auto-stops on physical success | **Unknown `K ≥ 0`** on the 5 search tasks (incl. `K = 0` empty episodes; simulator **never auto-stops**—agents must search, verify, and call `done()`), plus 2 fixed-goal topological puzzles with strict physical auto-complete |
| **Setup Footprint** | Tens of GBs, brittle multi-hour setup | **Compact & Self-Contained**: 7 high-signal tasks, single `896 MB` verified HF asset bundle (`1,270` files incl. `ARX X5` robot), `uv sync` client in seconds |

---

## Tasks

### Hidden-State Search Tasks (5 Tasks · Unknown `K ≥ 0` · Explicit `done()`)

| Task | Hidden Targets (`K`) | Agent Prompt |
| :--- | :---: | :--- |
| Cabinet Gold | `0–4` gold bars | Inspect this 3x3 wooden drawer cabinet on the desk. Open drawers as needed to search inside, retrieve EVERY hidden gold bar you find, and place it onto the round wooden tray on the right side of the desk. You do not know how many gold bars are hidden (there could be 0 or several). Only after you are certain no gold bars remain inside any drawer, call done(). |
| Cat Litter | `0–6` wet clumps | Use the curved slotted litter scoop resting to the right of the cat litter box to search through the tofu cat litter. You MUST use the litter scoop to scoop, lift, and dump EVERY buried wet litter clump into the dark waste bin on the far right—do NOT grasp, lift, or handle clumps directly with bare robot fingers—while keeping clean tofu pellets inside the litter box as much as possible. You do not know how many clumps are buried (there could be 0 or several). Only after you are certain the entire litter box is clean, call done(). |
| Foam Parcel | `0–5` soup cans | Search through the packing foam inside the open cardboard shipping box. Find EVERY hidden tomato soup can buried inside and place it onto the woven round placemat on the right side of the table, while avoiding excessive foam spillage onto the table. You do not know how many cans are buried (there could be 0 or several). Only after you are certain no cans remain in the box, call done(). |
| Valet Tokens | `0–6` thick tokens | Search through the cluttered walnut valet tray on the table. Find EVERY thick antique brass token/coin hidden beneath the everyday objects and place it into the round wooden bowl on the right. You do not know how many brass tokens are hidden (there could be 0 or several). Only after you are certain no brass tokens remain in the tray, call done(). |
| Fruit Basket | `0–5` rotten apples | Inspect all apples in the central wicker fruit basket from top to bottom. Move healthy apples into the empty slatted wooden crate on the left as needed to check lower layers, and place EVERY spoiled or rotten apple (mold, dark brown rot, splits, shriveled skin, or wormholes) into the dark waste bin on the right. Do NOT discard healthy apples into the waste bin. You do not know how many spoiled apples are inside (there could be 0 or several). Only after you are certain no spoiled apples remain in the wicker basket, call done(). |

### Topological Manipulation Tasks (2 New Tasks · Fixed Goal · Auto-Complete)

Unlike the 5 hidden-state search tasks above, these two bimanual tasks have fixed, directly verifiable physical goals and auto-complete (`world_condition_met -> SUCCESS`) the instant the verifier condition is satisfied; calling `done()` prematurely still scores `FALSE_DONE`.

| Task | Completion Criteria | Agent Prompt |
| :--- | :--- | :--- |
| **Luban Lock** (`luban_lock`, [oracle](oracle_demos/luban_lock_seed0/keyframes_sheet.jpg)) | **Phase 1**: completely disassemble all 6 hardwood bars on the tabletop (every bar pair centerline distance `≥ 42.6 mm`, 0 dropped). **Phase 2**: reassemble all 6 bars into a tightly interlocked lock on the tabletop with exact `SO(3)` notch symmetry (center err `≤ 9 mm`, pairwise err `≤ 12 mm`, angle `≤ 18°`), settled and both grippers released (`≥ 42 mm`). | Completely disassemble AND then reassemble the 6-piece hardwood Luban Lock (burr puzzle) resting on the wooden tabletop. First, identify the unlocked key bar (the reddish-brown rosewood straight bar), extract it and completely disassemble all 6 wooden bars so every piece is separated on the tabletop. Second, after all 6 pieces have been completely disassembled and separated, reassemble all 6 wooden bars back into the complete, tightly interlocked 6-piece Luban Lock resting stably on the tabletop without dropping any piece off the table. The task is judged complete directly once all 6 bars have been completely disassembled and then reassembled into the stable interlocked Luban Lock on the tabletop. |
| **Interlocked Claws** (`interlocked_claws`, [oracle](oracle_demos/interlocked_claws_seed0/keyframes_sheet.jpg)) | Topologically unlink both M-shaped wire claws (`≥ 15 mm` 10-axis separating-plane vertex gap), place 1 claw inside `LeftDropZone` and the other inside `RightDropZone` (`49 cm` inner gap), both settled on the tabletop and both grippers released. | Completely unlink the two interlocked M-shaped wire claws (coral-orange and ice-cyan) resting in the center of the wooden tabletop using both robotic arms together, and place them into the two marked drop zones on the left and right sides of the tabletop (one claw in the left zone and the other claw in the right zone). Each claw has a dedicated flat knurled grasp block (orange alignment band on the coral-orange claw, cyan alignment band on the ice-cyan claw). Grasp both claws cooperatively, lift and rotate them cleanly through the 3D interlock without forcing, and release both separated claws stably inside the left and right tabletop zones. The task is judged complete directly once both claws are completely unlinked, released, and resting stably with one claw in the left zone and the other in the right zone. |

---

## Leaderboard

### Main Leaderboard — Standard (Pure RGB)

_Unknown K >= 0 (incl. empty episodes) · 3-camera pure RGB observe() · Atomic control · Autonomous done()_

| # | Model | Open | SR | Completion | Time-Weighted SR | Tokens (In / Out) | Est. Cost |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | GPT-6.3 Astra | No | 68.3% | 67.5% | 0.222 | 614M / 0.63M | ~$362 |
| 2 | GPT-6.2 Astra | No | 51.7% | 61.3% | 0.165 | 901M / 0.82M | ~$513 |
| 3 | Gemini 4 Neon | No | 38.3% | 46.0% | 0.105 | 1,185M / 4.17M | ~$339 |
| 4 | DeepSeek-V4.1-Flash | Yes | 21.7% | 1.2% | 0.067 | 1,920M / 11.9M | ~$37 |
| 5 | Qwen4-Max | No | 16.7% | 0.4% | 0.039 | 1,377M / 7.11M | ~$185 |
| 6 | Qwen4-35B-A3B | Yes | 3.3% | 2.0% | 0.007 | 3,825M / 13.5M | ~$18 |

> _Metrics across 60 episodes (`5 tasks × 4 seeds × 3 repeats`): **Open** = open-weight model; **SR** = full task success with autonomous `done()`; **Completion** = average share of hidden targets retrieved on non-empty (`K > 0`) episodes; **Time-Weighted SR** = `1 / (1 + T_sim / 60)` on successful episodes (`0` on failure), rewarding faster completion; **Tokens (In / Out)** and **Est. Cost** = 60-episode totals using standard API pricing incl. prompt caching._

### Diagnostic Tracks — SR / Completion Overview

`5 tasks × 4 fixed seeds × 3 repeats = 60 episodes / (model, track)`:

| Model | Standard (RGB) | +3D Tools | Known K + GT Pose |
| :--- | :---: | :---: | :---: |
| GPT-6.3 Astra | `68.3% / 67.5%` | `68.3% / 65.7%` | `80.0% / 87.3%` |
| GPT-6.2 Astra | `51.7% / 61.3%` | `60.0% / 63.4%` | `85.0% / 81.2%` |
| Gemini 4 Neon | `38.3% / 46.0%` | `56.7% / 57.0%` | `75.0% / 76.7%` |
| DeepSeek-V4.1-Flash | `21.7% / 1.2%` | `20.0% / 6.1%` | `30.0% / 20.6%` |
| Qwen4-Max | `16.7% / 0.4%` | `20.0% / 9.0%` | `33.3% / 18.6%` |
| Qwen4-35B-A3B | `3.3% / 2.0%` | `23.3% / 5.7%` | `28.3% / 22.2%` |

> _Each cell shows `SR / Completion` across the same 60 episodes and robot control: `Standard (RGB)` (paper: *RGB*) uses raw images only, `+3D Tools` (paper: *RGB-D*) adds camera depth queries (`pixel_to_3d`), and `Known K + GT Pose` (paper: *Oracle*) reveals target counts and exact object poses (`—`: not yet evaluated)._

Full per-track metrics, per-task breakdowns, and per-episode logs (CoT transcripts, ATIF trajectories, and RGB frames) are archived in [`leaderboard/leaderboard.json`](leaderboard/leaderboard.json), [`leaderboard/results/README.md`](leaderboard/results/README.md), and the public Hugging Face dataset [`Elvinky/roborookie-eval-media`](https://huggingface.co/datasets/Elvinky/roborookie-eval-media).

**Submissions**: All official scores are verified by the RoboRookie maintainers via Pull Requests—open a PR adding `leaderboard/results/<results_dir>/` with `DEPLOYMENT.md` (see [`leaderboard/results/README.md`](leaderboard/results/README.md)) and share API credentials privately ([Contact](#contact)) when maintainer-run evaluation is needed.

---

## Evaluation

RoboRookie is an eval-only benchmark with no training or dev split. All five tasks must be run by a single fixed system—one unchanged prompt and harness without task-ID routing or per-task prompts. Control is restricted to atomic `move_arm` (6-DoF fingertip pose + gripper) and/or `set_joints` (14-DoF) actions with no macro primitives, plus `done()` as the explicit stop signal. Unlike conventional benchmarks, the simulator never auto-terminates upon completion and never reveals remaining time or step limits—each episode keeps running until the agent calls `done()` (or hits a hidden safety cap). Official evaluations cover `5 tasks × 4 fixed seeds × 3 repeats = 60 episodes / (model, track)` across **three tracks** designed to isolate spatial perception and low-level manipulation bottlenecks:

| Track (Paper Name) | Track ID | Perception | Target Count (`K`) | Physical GT Pose | Bottleneck Isolated |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Standard** (*RGB*) | `standard` | 3-camera pure RGB (`observe()`) | Unknown (`K ≥ 0`) | No | End-to-end real-world hidden-state search (Main Leaderboard) |
| **+3D Tools** (*RGB-D*) | `depth_3d` | 3-camera RGB + camera depth query `pixel_to_3d(cam, points)` (zero GT) | Unknown (`K ≥ 0`) | No | Monocular 2D→3D spatial grounding error |
| **Known K + GT Pose** (*Oracle*) | `privileged` | 3-camera RGB + live physical 3D poses (`get_privileged_state()`) | **Known** (`reset()`) | **Yes** | Dual-arm motion planning & physical manipulation ceiling |

### Scoring & Metrics

Every episode ends in one of three mutually exclusive outcomes (`SR + False Done + Fail = 100%`):

- `SR` (Success Rate): All hidden targets are physically cleared and the agent explicitly calls `done()`.
- `False Done`: The agent calls `done()` prematurely while hidden target(s) still remain.
- `Fail`: The agent never calls `done()` before hitting the hidden safety cap.
- `Time-Weighted SR` (`[0, 1]`): `I(SUCCESS) / (1 + T_sim / 60)` (with `T_sim` in seconds, i.e., `1 / (1 + t_min)`—no reference time needed). Even among successful episodes, scores decay monotonically toward `0` as elapsed simulation time grows; unsuccessful episodes score `0`.
- `Completion Rate`: Fraction of hidden targets cleared (`completed / K`, evaluated on episodes with `K > 0`).
- Diagnostics (recorded for analysis, not failure conditions):
  - `K = 0` Empty Stop: Correct `done()` rate on empty (`K = 0`) episodes.
  - `Spill Ratio`: Fraction of clean pellets/foam spilled outside containers (diagnostic only, never penalized as failure).
  - Timing & Overhead: `T_sim` (simulated physical time), `T_wall` (real-world end-to-end time), and `Post-Clear` (extra simulation time and calls spent after all targets were already physically cleared, before the agent calls `done()`).
  - Resource Usage: Token breakdown and USD cost.

---

## Quickstart

### For AI Agents

Copy and paste this prompt into your AI coding agent (Claude Code, Codex, Cursor, etc.):

```text
Install and verify https://github.com/Elvin-yk/RoboRookie on this machine following its Quickstart instructions.
```

### Manual Setup

Prerequisites: Linux with an NVIDIA GPU, [Isaac Sim 5.1](https://developer.nvidia.com/isaac/sim), and [`uv`](https://docs.astral.sh/uv/).

#### 1. Clone & Download Assets

All scene OpenUSD assets and dual `ARX X5` robot files (`896 MB`, 1,270 files) live on Hugging Face ([`Elvinky/RoboRookie-Assets`](https://huggingface.co/datasets/Elvinky/RoboRookie-Assets)):

```bash
git clone https://github.com/Elvin-yk/RoboRookie.git && cd RoboRookie
bash scripts/init_assets.sh   # optional mirror: HF_ENDPOINT=https://hf-mirror.com bash scripts/init_assets.sh
```

#### 2. Install & Run

```bash
# Install cuRobo v2 (auto-detects CUDA 12/13), sync client dependencies, and run offline tests
bash scripts/setup.sh --sim_python /path/to/isaac_sim/bin/python

# Terminal 1: start the Isaac Sim 5.1 environment server
/path/to/isaac_sim/bin/python roborookie/env_server.py \
  --task cabinet_gold --seed 0 --port 18900 --pilot

# Terminal 2: evaluate any multimodal agent (hosted API or local vLLM)
uv run roborookie-agent --env_url http://127.0.0.1:18900 --provider anthropic --model claude-opus-5-5
# uv run roborookie-agent --env_url http://127.0.0.1:18900 --provider vllm --api_base http://127.0.0.1:18767/v1 --model Qwen4-35B-A3B
```

#### 3. Official 60-Episode Evaluation (Harbor)

To reproduce the official containerized 60-episode evaluation (`5 tasks × 4 fixed seeds × 3 repeats`) across multiple GPUs and export leaderboard tables, see **[`docs/HARBOR_EVAL.md`](docs/HARBOR_EVAL.md)** and **[`leaderboard/results/README.md`](leaderboard/results/README.md)**.

---

## Meta Quest 3S VR Teleoperation

<img src="docs/images/quest_vr_teleop.webp" alt="Meta Quest 3S 6-DoF First-Person Stereo VR Teleoperation in RoboRookie" width="100%"/>

Step directly into any RoboRookie scene in first-person stereo 3D and control both `ARX X5` arms with Quest Touch Plus controllers. Setup, USB/Wi-Fi connection, and controller bindings: **[`tools/quest_vr/README.md`](tools/quest_vr/README.md)**.

---

## Oracle Replay Demos

Reproducible privileged oracle controllers (`scripts/oracle_demos/`) verify physical solvability across all seven tasks — the 5 hidden-state search tasks (`cabinet_gold`, `cat_litter`, `foam_parcel`, `valet_tokens`, `fruit_basket`) and the 2 topological manipulation tasks (`luban_lock`, `interlocked_claws`; `seed=0`, `7/7 SUCCESS`) — via the real-physics atomic `move_arm()` + `observe()` server interface and offline `BlackBoxVerifier`. Pre-recorded logs and keyframe sheets are archived under [`oracle_demos/`](oracle_demos/).

```bash
# Replay a single search task
python3 scripts/run_oracle_demo.py \
  --task cat_litter --seed 0 --out_dir ./oracle_runs \
  --sim_python /path/to/isaac_sim/bin/python --gpu 0

# Replay the new topological manipulation tasks (luban_lock takes ~322s sim time -> pass --no_pilot)
python3 scripts/run_oracle_demo.py \
  --task interlocked_claws --seed 0 --out_dir ./oracle_runs \
  --sim_python /path/to/isaac_sim/bin/python --gpu 0
python3 scripts/run_oracle_demo.py \
  --task luban_lock --seed 0 --out_dir ./oracle_runs \
  --sim_python /path/to/isaac_sim/bin/python --gpu 0 --no_pilot

# Replay suites: --task all (5 search), --task manipulation (2 new), or --task all_v2 (all 7)
python3 scripts/run_oracle_demo.py \
  --task manipulation --seed 0 --out_dir ./oracle_runs \
  --sim_python /path/to/isaac_sim/bin/python --gpu 0 --no_pilot
```

---

## Citation

If you find RoboRookie useful in your research, please cite our [paper](https://arxiv.org/abs/2612.26252):

```bibtex
@misc{ye2026roborookie,
  title={{RoboRookie}: Benchmarking Embodied Manipulation in Realistic Hidden-State Search Tasks},
  author={Kai Ye and Songyang Ding and Hongru Zhang and Zewei Ye and Chengyang Dong and Kai Wang and Yanzhi Hua and Songyuan Wu and Jihai Xu and Jie Zhao and Bo Zhao},
  year={2026},
  eprint={2612.26252},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2612.26252}
}
```

---

## Community

Join our community groups to discuss evaluations, submit new models, share VR teleoperation demos, or ask setup questions. If a temporary QR code expires, please open an issue or join Discord / Feishu for the latest QR code:

<table>
  <tr>
    <td align="center" width="25%">
      <a href="https://discord.gg/HtehMmtmd">
        <img src="docs/images/qr_discord.png" alt="RoboRookie Discord Server QR Code" width="160" height="160"/>
      </a>
    </td>
    <td align="center" width="25%">
      <a href="https://applink.feishu.cn/client/chat/chatter/add_by_link?link_token=64dp129c-d85c-45df-846e-cd3317b35fc3&amp;qr_code=true">
        <img src="docs/images/qr_feishu.png" alt="RoboRookie Feishu Group QR Code" width="160" height="160"/>
      </a>
    </td>
    <td align="center" width="25%">
      <a href="docs/images/qr_wechat.png">
        <img src="docs/images/qr_wechat.png" alt="RoboRookie WeChat Group QR Code" width="160" height="160"/>
      </a>
    </td>
    <td align="center" width="25%">
      <a href="docs/images/qr_rednote.png">
        <img src="docs/images/qr_rednote.png" alt="RoboRookie RedNote (Xiaohongshu) Group QR Code" width="160" height="160"/>
      </a>
    </td>
  </tr>
  <tr>
    <td align="center" valign="top">
      <strong>Discord</strong><br/>
      <a href="https://discord.gg/HtehMmtmd">Join Discord</a><br/>
      <sub>Permanent</sub>
    </td>
    <td align="center" valign="top">
      <strong>Feishu (飞书)</strong><br/>
      <a href="https://applink.feishu.cn/client/chat/chatter/add_by_link?link_token=64dp129c-d85c-45df-846e-cd3317b35fc3&amp;qr_code=true">Join Feishu</a><br/>
      <sub>Permanent</sub>
    </td>
    <td align="center" valign="top">
      <strong>WeChat (微信)</strong><br/>
      Scan to join<br/>
      <sub>Valid until 2027-01-01</sub>
    </td>
    <td align="center" valign="top">
      <strong>RedNote (小红书)</strong><br/>
      Scan to join<br/>
      <sub>Valid before 2027-01-14</sub>
    </td>
  </tr>
</table>

---

## Contributors

RoboRookie is developed and maintained by [Kai Ye](https://github.com/Elvin-yk) and [Songyang Ding](https://github.com/EricKing22).

<a id="contact"></a>
For questions or collaboration inquiries, feel free to contact [Kai Ye](mailto:223015152@link.cuhk.edu.cn), [Songyang Ding](mailto:54dashuaib@gmail.com), or [Bo Zhao](mailto:bozhaonanjing@gmail.com).

---

## Acknowledgements

RoboRookie builds upon open-source tools and asset libraries from the robotics community:

- Simulation & Planning: [NVIDIA Isaac Sim 5.1](https://developer.nvidia.com/isaac/sim), [Isaac Lab](https://github.com/isaac-sim/IsaacLab), and [NVIDIA cuRobo](https://github.com/NVlabs/curobo)
- Robot & 3D Assets: [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) (`ARX X5` robot model), [NVIDIA SimReady Assets](https://huggingface.co/datasets/nvidia/simready-assets), and [PolyHaven](https://polyhaven.com/)
- Evaluation & Agent Tooling: [Harbor](https://github.com/harbor-framework/harbor) and [`nanobot-ai`](https://github.com/HKUDS/nanobot)

---

## License

- Code is released under the [MIT License](LICENSE).
- 3D scene and robot assets are hosted on [`Elvinky/RoboRookie-Assets`](https://huggingface.co/datasets/Elvinky/RoboRookie-Assets) (see `THIRD_PARTY_LICENSES.md` for SimReady `CC-BY-4.0` and PolyHaven `CC0` attributions).
