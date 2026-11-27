#!/usr/bin/env python3
r"""提速版二维行走：逐步加速 + 平滑摆腿 + 力矩上限 QP（不修改 planar_walk_live.py）。

和 planar_walk_live.py 放在同一个文件夹。模型、关节限位、电机力矩上限（髋/膝 100、
踝 60 N*m）、接触和"只发六个关节力矩"都和原脚本一样，改的只有步态规划和控制器：

  1. 逐步加速：先按原步态起步，再用十几步把步长、摆动时间、双脚着地时间平滑地
     过渡到目标值；每一步的落脚点按身体轨迹算，保证双脚着地阶段不用补位置差。
  2. 平滑摆腿：摆动脚前进方向改用 minimum-jerk（离地、落地时加速度为 0），
     原来一离地就要最大加速度，是髋电机顶满的主要原因。
  3. 力矩上限 QP（单脚支撑）：原控制器先算力矩再削到上限；现在把"力矩不超上限"
     和原有的压力中心、摩擦约束一起放进一个小二次规划，电机不够时优先让骨盆前后
     加速度和躯干俯仰让一点，摆动脚和支撑脚尽量照计划走。

    python fast_walk.py                     四条跑道并排对比（窗口）
    python fast_walk.py --preset fastest    单独看最快的一台（窗口，操作同原脚本）
    python fast_walk.py --headless          只计算，打印每种走法的核验指标
    （Windows 上用 .\.venv-walk\Scripts\python.exe 代替 python）

窗口按键：Space 暂停/继续，R 从头播放，S 切换视角，Esc 关闭。
只在平地、无外力推扰下验证过。
"""
import argparse
import importlib.util
import sys
import threading
import time
from pathlib import Path

import numpy as np
import mujoco as mj

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('planar_walk_live', HERE / 'planar_walk_live.py')
pw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pw)


def smooth(x):
    x = np.clip(x, 0., 1.)
    return x * x * (3 - 2 * x)


def min_jerk(u):
    return u ** 3 * (10 - 15 * u + 6 * u * u)


# ---------------------------------------------------------------- gait planner

class FastPlanner(pw.DynamicPlanner):
    """Original stand + launch, then a per-step ramp to the target gait.

    target: step, swing, shift, height (same meaning as DynamicPlanner).
    hold / ramp: steps kept at the original gait, then steps used to reach the target.
    bob: the pelvis dips by up to `bob` m around each double support; lean: forward
    torso pitch (rad). Both are scaled in with the ramp.
    """

    def __init__(self, target=None, base=None, hold=2, ramp=12, bob=0., lean=0., steps=400):
        super().__init__(**(base or {}))
        b = dict(step=self.step, swing=self.swing, shift=self.shift, height=self.height)
        g = dict(b, **(target or {}))
        self.base, self.target, self.bob, self.lean = b, g, bob, lean
        n = np.arange(steps + 2)
        self.f = smooth((n - hold) / ramp)               # 0 = original gait, 1 = target gait
        mix = lambda key: b[key] + self.f * (g[key] - b[key])
        s, self.Ts, self.Td = mix('step'), mix('swing'), mix('shift')
        # Each single support is the linear-inverted-pendulum arc of the original planner.
        kappa = self.omega / np.tanh(self.omega * self.Ts / 2)
        self.An = s / (2 + kappa * self.Td)
        self.vn = kappa * self.An
        self.an = self.omega ** 2 * self.An
        # Footholds follow the body plan: each step is exactly what the transfer needs
        # (A_n + A_n+1 + mean speed x Td_n). In steady walking this equals `step`.
        self.s = self.An[:-1] + self.An[1:] + .5 * (self.vn[:-1] + self.vn[1:]) * self.Td[:-1]
        self.P = np.concatenate([[-b['step'], 0.], np.cumsum(self.s)])   # P[k + 1]: stance foot of step k
        self.t0 = self.stand + self.launch
        self.tstart = self.t0 + np.concatenate([[0.], np.cumsum(self.Ts + self.Td)])
        self.mid = self.tstart[:-1] + self.Ts[:len(self.tstart) - 1] / 2   # mid single support
        self.th0, self.th1 = self.tstart[hold], self.tstart[hold + ramp]
        # Fields read by Simulation.report(): describe the target gait.
        self.step, self.swing, self.shift = g['step'], g['swing'], g['shift']
        self.period = self.swing + self.shift

    def phase_start(self, n):
        return float(self.tstart[n])

    def reference(self, t):
        b, g = self.base, self.target
        xfeet = np.array([-b['step'], 0.]); z = np.full(2, .075); angle = np.zeros(2)
        support = [0, 1]; weights = np.array([.5, .5]); phase = 'stand'; count = 0
        px = self.initial_x
        if self.stand <= t < self.t0:
            u = (t - self.stand) / self.launch
            px = pw.quintic(self.initial_x, 0, 0, self.center - self.An[0], self.vn[0], -self.an[0], self.launch, u)
            phase = 'launch'
        elif t >= self.t0:
            n = int(np.searchsorted(self.tstart, t, side='right') - 1)
            local = t - self.tstart[n]
            Ts, Td, A = self.Ts[n], self.Td[n], self.An[n]
            back, here, ahead = self.P[n], self.P[n + 1], self.P[n + 2]
            move = n % 2; stance = 1 - move
            xfeet[stance] = here; xfeet[move] = back
            if local < Ts:
                u = local / Ts
                px = here + self.center + A * np.sinh(self.omega * (local - Ts / 2)) / np.sinh(self.omega * Ts / 2)
                xfeet[move] = back + (ahead - back) * min_jerk(u)     # was 3u^2 - 2u^3
                z[move] += self.lift * np.sin(np.pi * u) ** 2
                relax_u = np.clip((u - .35) / .65, 0., 1.)
                relax = 1 - .6 * (10 * relax_u ** 3 - 15 * relax_u ** 4 + 6 * relax_u ** 5)
                angle[move] = self.pitch * np.sin(np.pi * u) ** 2 * relax
                support = [stance]; weights[:] = 0; weights[stance] = 1
                phase = 'left swing' if move == 0 else 'right swing'; count = n
            else:
                u = (local - Ts) / Td
                xfeet[move] = ahead
                px = pw.quintic(here + self.center + A, self.vn[n], self.an[n],
                                ahead + self.center - self.An[n + 1], self.vn[n + 1], -self.an[n + 1], Td, u)
                phase = 'transfer'; count = n + 1
        ramp_t = smooth((t - self.th0) / (self.th1 - self.th0))
        height = b['height'] + (g['height'] - b['height']) * ramp_t
        if t >= self.mid[0]:
            k = int(np.searchsorted(self.mid, t, side='right') - 1)
            x = (t - self.mid[k]) / (self.mid[k + 1] - self.mid[k])
            height -= self.bob * self.f[k] * np.sin(np.pi * x) ** 2
        ref = np.array([px, height, self.lean * ramp_t, xfeet[0], z[0], angle[0], xfeet[1], z[1], angle[1]])
        return ref, support, phase, count, weights


# ---------------------------------------------------------------- controller

def small_qp(H, A, b, iters=12, tol=1e-9):
    """min 1/2 x'diag(H)x  s.t.  A x <= b, by a small dual active-set loop."""
    Hi = 1. / H
    x = np.zeros(len(H)); W = []
    for _ in range(iters):
        viol = A @ x - b
        i = int(np.argmax(viol))
        if viol[i] <= tol * (1 + abs(b[i])):
            break
        if i not in W:
            W.append(i)
        while W:
            Aw = A[W]
            lam = -np.linalg.lstsq((Aw * Hi) @ Aw.T, b[W], rcond=None)[0]
            if lam.min() >= -1e-12:
                x = -Hi * (Aw.T @ lam)
                break
            W.pop(int(np.argmin(lam)))
        else:
            x = np.zeros(len(H))
    return x


class TorqueQPController(pw.TorqueControllerBase):
    """WalkingController with a torque-aware single support.

    Same task feedback and inverse dynamics as the original. In single support the
    original relaxes only the forward pelvis acceleration to keep the pressure centre
    inside the foot, then clips the joint torques. Here five task accelerations may
    relax (pelvis x, pelvis pitch, swing foot x / z / pitch) and the QP keeps the
    pressure centre in the sole, Fz >= 50 N, |Fx| <= 0.75 Fz AND every joint torque
    within its motor limit, at the smallest weighted change. Double support unchanged.
    """
    weights = np.array([.2, 1., 10., 40., 4.])   # pelvis x, pelvis pitch, swing x, z, pitch

    def control(self):
        m, d = self.m, self.d
        ref, vel, acc, support, phase, count, weights = self.plan.state(d.time)
        actual, J, Jdq = self.coordinates()
        command = acc + self.kp * (ref - actual) + self.kd * (vel - J @ d.qvel) - Jdq
        Jinv = np.linalg.inv(J)
        M = np.zeros((9, 9))
        mj.mj_fullM(m, d, M)
        required = M @ (Jinv @ command) + d.qfrc_bias - d.qfrc_passive
        if len(support) == 1:
            st = support[0]; sw = 1 - st
            R = M @ Jinv[:, [0, 2, 3 + 3 * sw, 4 + 3 * sw, 5 + 3 * sw]]   # d(required)/d(relaxation)
            Jc = J[3 + 3 * st:6 + 3 * st]
            Bt = np.linalg.inv(Jc[:, :3].T)          # stance wrench from the floating-base rows
            f0, F = Bt @ required[:3], Bt @ R[:3]
            tau0 = required[3:] - Jc[:, 3:].T @ f0
            T = R[3:] - Jc[:, 3:].T @ F
            (fx0, fz0, my0), (fx1, fz1, my1) = f0, F
            lower, upper = -.065, .175               # pressure centre limits, as in the original
            A = np.vstack([np.array([-my1 - .075 * fx1 - upper * fz1, my1 + .075 * fx1 + lower * fz1, -fz1,
                                     fx1 - .75 * fz1, -fx1 - .75 * fz1]), T, -T])
            b = np.concatenate([[my0 + .075 * fx0 + upper * fz0, -(my0 + .075 * fx0 + lower * fz0), fz0 - 50,
                                 .75 * fz0 - fx0, .75 * fz0 + fx0], self.limit - tau0, self.limit + tau0])
            required = required + R @ small_qp(self.weights, A, b)
        Jc = np.concatenate([J[3 + 3 * i:6 + 3 * i] for i in support], axis=0)
        if len(support) == 2 and required[1] > 1:
            cop = d.qpos[0] - (required[2] + actual[1] * required[0]) / required[1]
            foot_x = np.array([actual[3], actual[6]])
            back, front = np.argsort(foot_x)
            frac = np.clip((cop - foot_x[back] - .035) / max(.01, foot_x[front] - foot_x[back]), 0, 1)
            weights[front] = frac; weights[back] = 1 - frac
        force = np.zeros(3 * len(support))
        for k, i in enumerate(support): force[k * 3:k * 3 + 2] = weights[i] * required[:2]
        residual = required[2] - (Jc.T @ force)[2]
        for k, i in enumerate(support): force[k * 3 + 2] = weights[i] * residual
        tau = (required - Jc.T @ force)[3:]
        self.max_raw = max(self.max_raw, float(np.max(abs(tau))))
        self.saturated += int(np.any(abs(tau) > self.limit + 1e-6))
        d.ctrl[:] = np.clip(tau, -self.limit, self.limit)
        return phase, count, ref, force


# ---------------------------------------------------------------- presets

PRESETS = {
    'default': dict(label='NOW', planner=None, qp=False),
    'smooth': dict(label='SMOOTH SWING', qp=False,
                   planner=dict(target=dict(step=.30, swing=.40, shift=.06), ramp=10)),
    'qp': dict(label='+ TORQUE QP', qp=True,
               planner=dict(target=dict(step=.328, swing=.366, shift=.031, height=.903), ramp=15,
                            bob=.007, lean=.019, base=dict(center=.024))),
    'fastest': dict(label='FASTEST', qp=True,
                    planner=dict(target=dict(step=.364, swing=.362, shift=.038, height=.898), ramp=13,
                                 bob=.002, lean=.059, base=dict(center=.019))),
}


class FastSim(pw.Simulation):
    """The original Simulation (same checks and report) with a chosen planner and controller."""

    def __init__(self, preset='fastest'):
        cfg = PRESETS[preset]
        self.preset = preset
        self.model = mj.MjModel.from_xml_string(pw.MODEL_XML)
        self.data = mj.MjData(self.model)
        self.plan = FastPlanner(**cfg['planner']) if cfg['planner'] else pw.DynamicPlanner()
        self.reset()

    def reset(self):
        super().reset()
        if PRESETS[self.preset]['qp']:
            self.controller = TorqueQPController(self.model, self.data, self.plan)


def phase_times(plan, n):
    """Start of step n for either planner."""
    if isinstance(plan, FastPlanner):
        return plan.phase_start(n)
    return plan.stand + plan.launch + n * plan.period


def verify(preset, steps=120):
    """Run `steps` steps after reaching speed; return the numbers used in the comparison."""
    sim = FastSim(preset); m, d, p = sim.model, sim.data, sim.plan
    ramp_steps = 2 + PRESETS[preset]['planner']['ramp'] if PRESETS[preset]['planner'] else 0
    t_meas, t_end = phase_times(p, ramp_steps + 2), phase_times(p, ramp_steps + 2 + steps)
    x0 = None; pitch_err = 0.; swing_err = 0.
    try:
        while d.time < t_end - 1e-9:
            sim.step()
            if d.time >= t_meas:
                if x0 is None:
                    x0 = (float(d.time), float(d.qpos[0]))
                ref = p.reference(d.time)[0]
                pitch_err = max(pitch_err, abs(float(d.qpos[2]) - ref[2]))
                if 'swing' in sim.last_phase:
                    sw = 0 if sim.last_phase.startswith('left') else 1
                    foot = sim.controller.feet[sw]
                    swing_err = max(swing_err, abs(d.xpos[foot, 0] - ref[3 + 3 * sw]), abs(d.xpos[foot, 2] - ref[4 + 3 * sw]))
        fell = None
    except RuntimeError:
        fell = float(d.time)
    r = sim.report()
    return dict(preset=preset, fell=fell, steps=steps,
                speed=(float(d.qpos[0]) - x0[1]) / (float(d.time) - x0[0]) if x0 and not fell else None,
                step=p.step, period=p.period,
                torque_over_limit_timesteps=sim.controller.saturated,
                joint_limit_penetration_deg=r['maximum_joint_limit_penetration_deg'],
                pitch_error_deg=float(np.rad2deg(pitch_err)),
                swing_foot_error_mm=1000 * swing_err,
                peak_torque_Nm=r['peak_joint_torques_Nm'],
                non_foot_contact=r['non_foot_ground_contact'])


# ---------------------------------------------------------------- four-lane comparison

LANES = ['default', 'smooth', 'qp', 'fastest']
COLORS = {'default': None, 'smooth': (.25, .68, .38, 1), 'qp': (.58, .38, .80, 1), 'fastest': (.86, .24, .24, 1)}
LANE_RISE = 1.8   # height between stacked lanes, m (lane 0 is on the real ground)
RACE_S = 20.      # simulated time per run, s
HOLD_S = 3.       # pause at the finish before replaying, s
SAMPLE = 5        # keep every 5th physics step (0.01 s)
VIEW_BOTTOM = -.4
HUD_SHARE = .22
MARKS = 18        # metre marks on the track


def record(preset):
    sim = FastSim(preset)
    dt = sim.model.opt.timestep
    frames = [sim.data.qpos.copy()]
    fell = None
    for k in range(int(round(RACE_S / dt))):
        try:
            sim.step()
        except RuntimeError:
            fell = float(sim.data.time)
            frames.append(sim.data.qpos.copy())
            break
        if (k + 1) % SAMPLE == 0:
            frames.append(sim.data.qpos.copy())
    p = sim.plan
    return dict(preset=preset, name=PRESETS[preset]['label'], rgba=COLORS[preset], frames=np.array(frames),
                dt=SAMPLE * dt, fell=fell, speed=p.step / p.period, step=p.step, period=p.period)


def frame_at(run, t):
    return run['frames'][min(int(t / run['dt']), len(run['frames']) - 1)]


def walked(run, t):
    return float(frame_at(run, t)[0] - run['frames'][0][0])


def speed_now(run, t, window=2.):
    if t < window:
        return walked(run, t) / max(t, 1e-6)
    return (walked(run, t) - walked(run, t - window)) / window


def lane_z(i):
    return i * LANE_RISE


def _add(scn, kind, size, pos, rgba, label=''):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mj.mjv_initGeom(g, kind, np.asarray(size, float), np.asarray(pos, float),
                    np.eye(3).ravel(), np.asarray(rgba, np.float32))
    g.label = label
    scn.ngeom += 1


def add_track(scn, lanes):
    for i in range(1, lanes):
        _add(scn, mj.mjtGeom.mjGEOM_BOX, (MARKS / 2 + 1, .3, .02), (MARKS / 2, 0, lane_z(i) - .02), (.80, .84, .89, 1))
    top = lane_z(lanes - 1) + 1.65
    for k in range(0, MARKS + 1):
        rgba = (.15, .15, .15, 1) if k == 0 else (.55, .58, .62, 1)
        _add(scn, mj.mjtGeom.mjGEOM_BOX, (.012 if k == 0 else .005, .002, top / 2), (k, .35, top / 2), rgba)
        _add(scn, mj.mjtGeom.mjGEOM_LABEL, (.1, .1, .1), (k, -.4, -.25), (0, 0, 0, 1), 'START' if k == 0 else f'{k} m')


def add_robot(scn, model, data, opt, pert, z, rgba, torso):
    first = scn.ngeom
    mj.mjv_addGeoms(model, data, opt, pert, mj.mjtCatBit.mjCAT_DYNAMIC, scn)
    for g in range(first, scn.ngeom):
        geom = scn.geoms[g]
        geom.pos[2] += z
        if rgba is not None and geom.objtype == mj.mjtObj.mjOBJ_GEOM and geom.objid == torso:
            geom.rgba[:] = rgba


def build_scene(scn, model, datas, runs, t, opt, pert, torso):
    scn.ngeom = 0
    add_track(scn, len(runs))
    for i in range(1, len(runs)):
        add_robot(scn, model, datas[i], opt, pert, lane_z(i), runs[i]['rgba'], torso)
    for i, run in enumerate(runs):
        x = frame_at(run, t)[0]
        text = f"{run['name']}  {speed_now(run, t):.2f} m/s"
        if run['fell'] is not None and t >= run['fell']:
            text = f"{run['name']}  FELL"
        _add(scn, mj.mjtGeom.mjGEOM_LABEL, (.1, .1, .1), (x + .3, -.3, lane_z(i) + 1.2), (0, 0, 0, 1), text)


def set_poses(model, datas, runs, t):
    for d, run in zip(datas, runs):
        d.qpos[:] = frame_at(run, t)
        mj.mj_forward(model, d)


def hud(runs, t, finished):
    left = ['FINISH  (replays soon)' if finished else 'time']
    right = [f'{t:5.1f} s']
    for run in runs:
        left.append(f"{run['name']}:  target {run['speed']:.2f} m/s  (step {run['step']:.2f} m, {run['period']:.2f} s)")
        right.append(f"fell at {run['fell']:.2f} s" if run['fell'] is not None and t >= run['fell']
                     else f'walked {walked(run, t):5.2f} m')
    return '\n'.join(left), '\n'.join(right)


def show(runs, view):
    import mujoco.viewer
    model = mj.MjModel.from_xml_string(pw.MODEL_XML)
    datas = [mj.MjData(model) for _ in runs]
    torso = model.geom('torso_geom').id
    flags = {'paused': False, 'restart': False, 'toggle': False, 'quit': False}
    lock = threading.Lock()

    def key_callback(key):
        with lock:
            if key == 32:
                flags['paused'] = not flags['paused']
            elif key in (ord('R'), ord('r')):
                flags['restart'] = True
                flags['paused'] = False
            elif key in (ord('S'), ord('s')):
                flags['toggle'] = True
            elif key == 256:
                flags['quit'] = True

    def view_box():
        top = lane_z(len(runs) - 1) + 1.9
        height = (top - VIEW_BOTTOM) / (1 - HUD_SHARE)
        return VIEW_BOTTOM + height / 2, height

    def set_camera(mode):
        with viewer.lock():
            viewer.cam.type = mj.mjtCamera.mjCAMERA_FREE
            viewer.cam.azimuth = 90 if mode == 'side' else 112
            viewer.cam.elevation = -5 if mode == 'side' else -12
            viewer.cam.distance = max(4., (view_box()[1] + .3) / (2 * np.tan(np.deg2rad(model.vis.global_.fovy) / 2)))

    set_poses(model, datas, runs, 0.)
    try:
        try:
            viewer = mujoco.viewer.launch_passive(model, datas[0], key_callback=key_callback,
                                                  show_left_ui=False, show_right_ui=False)
        except TypeError:
            viewer = mujoco.viewer.launch_passive(model, datas[0], key_callback=key_callback)
    except RuntimeError as exc:
        if sys.platform == 'darwin':
            raise SystemExit('macOS 请使用 mjpython fast_walk.py 打开窗口。') from exc
        raise
    with viewer.lock():
        viewer.opt.sitegroup[:] = 0
        viewer.user_scn.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
    print('窗口已打开：Space 暂停/继续，R 从头播放，S 切换视角，Esc 关闭。', flush=True)
    mode = view
    set_camera(mode)
    t = 0.
    previous = time.perf_counter()
    try:
        while viewer.is_running():
            frame_start = time.perf_counter()
            elapsed = min(.1, frame_start - previous)
            previous = frame_start
            with lock:
                request = flags.copy()
                flags['restart'] = flags['toggle'] = False
            if request['quit']:
                break
            if request['toggle']:
                mode = 'oblique' if mode == 'side' else 'side'
                set_camera(mode)
            if request['restart']:
                t = 0.
            if not request['paused']:
                t += elapsed
            if t > RACE_S + HOLD_S:
                t = 0.
            shown = min(t, RACE_S)
            with viewer.lock():
                set_poses(model, datas, runs, shown)
                build_scene(viewer.user_scn, model, datas, runs, shown, viewer.opt, viewer.perturb, torso)
                moving = [frame_at(r, shown)[0] for r in runs if r['fell'] is None] or [0.]
                viewer.cam.lookat[:] = [float(np.mean(moving)) + .3, 0, view_box()[0]]
            if hasattr(viewer, 'set_texts'):
                left, right = hud(runs, shown, t >= RACE_S)
                viewer.set_texts((mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPRIGHT, left, right))
            viewer.sync()
            time.sleep(max(0., 1 / 60 - (time.perf_counter() - frame_start)))
    finally:
        viewer.close()


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description='提速版二维行走：四条跑道对比 / 单台观看 / 无界面核验。')
    parser.add_argument('--preset', choices=list(PRESETS), help='只看这一种走法（单台窗口，同原脚本）')
    parser.add_argument('--headless', action='store_true', help='不开窗口，打印每种走法的核验指标')
    parser.add_argument('--steps', type=int, default=120, help='无界面核验：加速完成后再走多少步，默认 120')
    parser.add_argument('--view', choices=['side', 'oblique'], default='side', help='初始视角')
    args = parser.parse_args()
    if args.headless:
        names = [args.preset] if args.preset else LANES
        print(f'核验：加速完成后再走 {args.steps} 步（髋/膝上限 100 N*m，踝 60 N*m）', flush=True)
        for name in names:
            r = verify(name, args.steps)
            if r['fell'] is not None:
                print(f"  {PRESETS[name]['label']:13s} {r['fell']:.2f} 秒时摔倒", flush=True)
                continue
            print(f"  {PRESETS[name]['label']:13s} 速度 {r['speed']:.3f} m/s（步长 {r['step']:.3f} m，每步 {r['period']:.3f} s）"
                  f"  力矩超上限 {r['torque_over_limit_timesteps']} 步  关节超限 {r['joint_limit_penetration_deg']:.2f}°"
                  f"  躯干俯仰误差 {r['pitch_error_deg']:.2f}°  摆动脚误差 {r['swing_foot_error_mm']:.1f} mm"
                  f"  峰值力矩 {[round(x) for x in r['peak_torque_Nm']]}", flush=True)
        return
    if args.preset:
        sim = FastSim(args.preset)
        print(f"{PRESETS[args.preset]['label']}：目标 {sim.plan.step / sim.plan.period:.2f} m/s，先按原步态起步再逐步加速", flush=True)
        pw.live(sim, 'side' if args.view == 'side' else 'oblique')
        return
    print(f'正在计算 {len(LANES)} 条走法，每条 {RACE_S:.0f} 秒……', flush=True)
    runs = []
    for name in LANES:
        started = time.perf_counter()
        runs.append(record(name))
        print(f"  {PRESETS[name]['label']} 算完（{time.perf_counter() - started:.1f} s）", flush=True)
    for run in runs:
        result = f"{run['fell']:.2f} 秒时摔倒" if run['fell'] is not None else f"{RACE_S:.0f} 秒走了 {walked(run, RACE_S):.2f} m"
        print(f"  {run['name']:13s} 目标 {run['speed']:.2f} m/s：{result}", flush=True)
    show(runs, args.view)


if __name__ == '__main__':
    main()
