# ME 239 Planar Biped Walking (MuJoCo) / 二维双足行走仿真

All the code used for our ME 239 (Group 5) biped project, in one place, with exact commands and the results you should get.
本仓库收集了 ME 239 第 5 组双足项目里用到的全部代码，每个任务都给出运行命令和应得到的结果，可以直接复现。

**The robot / 机器人模型:** 2-D (sagittal plane) biped, 9 DOF (pelvis x / z / pitch + hip / knee / ankle per leg),
44 kg including a 20 kg torso, 6 torque motors (hip and knee limit 100 N·m, ankle 60 N·m), time step 0.002 s.
The model XML is embedded in `walker/planar_walk_live.py`; `biped_model.xml` is the same model exported for reading only.
二维双足，9 个自由度，总质量 44 kg（含 20 kg 躯干），6 个力矩电机。模型写在 `walker/planar_walk_live.py` 里面。

Controller (not LQR): LIPM-based gait plan + analytic leg IK, task-space inverse dynamics with PD feedback,
foot forces constrained by CoP / friction, and (in the fast version) a torque-limit QP. Equations: `docs/CONTROLLER_EQUATIONS.md`,
4-page summary: `docs/Fast_Walking_Model_Summary.pdf`.
控制器不是 LQR，是"步态规划 + 逆运动学 + 任务空间逆动力学 + PD 反馈"（快走版再加力矩上限 QP）。

## Folders / 目录

| Folder | Task / 任务 |
|---|---|
| `walker/` | Shared walking model + controller. `planar_walk_live.py` = baseline walker (0.395 m/s); `fast_walk.py` = faster walking (up to 0.91 m/s), imports the baseline without changing it. 行走模型和控制器（基线 + 快走）。 |
| `joint_torque_analysis/` | Joint torques vs time at 0.652 m/s, MuJoCo vs our hand derivation (Steps 1-11) in numpy. 关节力矩分析，仿真 vs 手推公式。 |
| `final_presentation/` | Group task: start at rest, 6 steps, 1.000 m, stop at rest in 8 s; torque plots and motor sizing figures. 期末展示：走 1 m 停下。 |
| `assignment4/` | Individual homework 4: 2-DOF stance model, hip torque T_H and point-O torque T_O (no MuJoCo). 作业 4。 |
| `docs/` | Controller equations and model summary PDF. 公式说明。 |
| `expected_output/` | Our own outputs, for comparison. 我们的参考输出。 |

The scripts print some messages in Chinese; the numbers are what matter.

## 1. Setup (once) / 安装（只需一次）

Python **3.12 or 3.13** (64-bit). 需要 Python 3.12 或 3.13。

macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_install.py
```
Windows (PowerShell):
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install -r requirements.txt
python check_install.py
```
`check_install.py` should end with `All good: your setup reproduces our result.` (a few seconds).
看到 `All good` 就说明环境装对了。

## 2. Run each task / 运行每个任务

Run every command from the repository root with the venv activated. 以下命令都在仓库根目录运行。

### Task 1: baseline walker / 基线行走
```bash
python walker/planar_walk_live.py --headless --steps 24      # numbers only
python walker/planar_walk_live.py                            # 3-D viewer (macOS: mjpython walker/planar_walk_live.py)
```
Expected: 24 alternating touchdowns, steady speed **0.3947 m/s**, 7.326 m in 19.26 s, peak torque hip / knee / ankle
91.3 / 47.4 / 35.3 N·m, 0 saturated steps, no joint-limit violation. Full output: `expected_output/baseline_planar_walk_live_24steps.json`
(save yours with `--metrics my.json`).

### Task 2: fast walking / 快走（不是跑步）
```bash
python walker/fast_walk.py --headless                  # 4 presets, 120 steps each, about 1 min
python walker/fast_walk.py                             # 4 robots side by side in the viewer
python walker/fast_walk.py --preset fastest            # one robot; presets: default | smooth | qp | fastest
```
Expected (`expected_output/fast_walk_headless.txt`):

| Preset | Speed | Step length | Step period | Joint-limit overshoot | Peak torque hip/knee/ankle (N·m) |
|---|---|---|---|---|---|
| NOW (= baseline gait) | 0.395 m/s | 0.300 m | 0.760 s | 0.00° | 91 / 47 / 35 |
| SMOOTH SWING | 0.652 m/s | 0.300 m | 0.460 s | 0.09° | 98 / 48 / 48 |
| + TORQUE QP | 0.826 m/s | 0.328 m | 0.397 s | 0.39° | 100 / 46 / 47 |
| FASTEST | 0.910 m/s | 0.364 m | 0.400 s | 0.40° | 100 / 51 / 51 |

No preset exceeds a torque limit. Always at least one foot on the ground (fast walking, not running).

### Task 3: joint torque analysis / 关节力矩分析
```bash
python joint_torque_analysis/code/joint_torque_log.py                                   # 0.652 m/s (preset smooth)
python joint_torque_analysis/code/joint_torque_log.py --preset default --steady-steps 24 # original 0.395 m/s gait
```
Writes plots, CSV and `summary.json` to `joint_torque_analysis/output/<preset>/` (30-60 s).
Expected at 0.652 m/s: steady speed 0.6521 m/s, steady peaks hip 96 / knee 41 / ankle 48 N·m (limits 100 / 100 / 60, never reached),
derivation vs MuJoCo max difference about 0.018 N·m, planned vs simulated joint angles within about 0.3° RMS.
The four figures already in `joint_torque_analysis/figures/` are the ones we shared with the group
(same plots as the script's `torque_math_vs_code.png`, `torque_left_vs_right_3cycles.png`, `gait_cycle_left.png`, `angle_planned_vs_sim.png`).
Sign convention: + hip / knee = flexion, + ankle = toe up.

### Task 4: final presentation, 1 m walk / 期末展示：走 1 m
```bash
python final_presentation/code/goal_walk.py        # simulate, writes data/goal_walk_log.csv + goal_walk_metrics.json
python final_presentation/code/make_figures.py     # slide figures from the CSV -> figures/slide*.png
```
Expected (`final_presentation/data/goal_walk_metrics.json`): CoM displacement **1.000 m**, 6 touchdowns, 8 s total,
final feet both at 1.000 m, final speed ≈ 0, peak torque hip 31 / knee 47 / ankle 32 N·m, 0 saturated steps.
The CSV we committed is byte-identical to a fresh run.

Videos and pose pictures need an OpenGL context (works on a normal desktop; on a headless Linux server use
`MUJOCO_GL=glfw xvfb-run -a python ...`):
```bash
python final_presentation/code/render_goal.py      # figures/goal_walk_1m.mp4 + snap_qpos.npy
python final_presentation/code/pose_panels.py      # figures/pose_0..3.png (used by make_figures.py)
python final_presentation/code/filmstrip.py        # figures/filmstrip_raw.png (overlaid poses, needs snap_qpos.npy)
```
`make_figures.py` also prints the motor-sizing numbers (RMS / peak torque and speed per joint) used on slide 3.

### Task 5: Assignment 4 / 作业 4
```bash
python assignment4/code/a4_derive.py     # symbolic Lagrange equations of the 2-DOF stance model
python assignment4/code/a4_compute.py    # numbers (JSON)
python assignment4/code/a4_plots.py      # figures -> assignment4/figures/
```
Expected: stance time 0.628 s, hip torque T_H between **±27.4 N·m** (±0.43 N·m/kg), point-O torque T_O between **±21.4 N·m**.

## 3. If results differ / 结果不一样时

* `ModuleNotFoundError: mujoco` → venv not activated or a different Python; activate it and re-run `pip install -r requirements.txt`.
* On macOS the viewer must be started with `mjpython` (installed with mujoco); plain `python` only works with `--headless`.
* `pip` cannot find `numpy==2.5.4` → Python older than 3.12; install 3.13.
* A different MuJoCo version can change the numbers; use `mujoco==3.15.0`.
* The simulation is deterministic: same versions give the same numbers to 3-4 digits; another CPU / OS may change the last decimals.

Scope: flat ground, planar constraint, no disturbances. Verified on 2026-11-27 (Linux, Python 3.13, MuJoCo 3.15.0, NumPy 2.5.4).
