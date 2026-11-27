#!/usr/bin/env python3
"""Common group task on our actuated-ankle biped (does not modify the other scripts).

Task (same as the blade-model slides): start at rest with both feet side by side,
six alternating swings to a 1 m foot-placement target, stop at rest, 8 s total.

Gait plan
  swing 1 (left 0 -> 0.2 m)    quasi-static: pelvis held over the right foot
  double support               quintic launch from rest into the LIPM arc
  swings 2-5 (0.2 m each)      LIPM single-support arcs + quintic transfers (as planar_walk_live)
  double support               quintic stop: pelvis comes to rest over the 1.0 m foot
  swing 6 (right 0.8 -> 1.0 m) quasi-static: feet end side by side at 1.0 m
Controller: TorqueQPController from fast_walk.py (+ 50/50 load split when feet are side by side) (inverse dynamics + PD, CoP/friction
and torque-limit QP in single support). Same model, limits and contact as before.

    python goal_walk.py            run headless, write log CSV + metrics JSON
"""
import json, sys
from pathlib import Path
import numpy as np
import mujoco as mj

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / 'walker'))   # shared walking model + controller
import fast_walk as fw
pw = fw.pw
small_qp = fw.small_qp


class GoalPlanner(pw.DynamicPlanner):
    def __init__(self, target=1.0, swings=6, Ts=0.70, Td=0.20, static_swing=0.80,
                 launch=0.80, stop=0.90, total=8.0, height=.899):
        super().__init__(swing=Ts, shift=Td, height=height)
        self.n = swings
        self.F = np.linspace(0, target, swings)              # 0, .2, .4, .6, .8, 1.0: stance foot x of swing j is F[j]
        s = self.F[1] - self.F[0]
        self.Ts, self.Td, self.Tst, self.Tl, self.Tstop = Ts, Td, static_swing, launch, stop
        self.kap = self.omega / np.tanh(self.omega * Ts / 2)
        self.A = s / (2 + self.kap * Td)
        self.v = self.kap * self.A; self.a = self.omega ** 2 * self.A
        # time table
        t = self.stand
        self.seg = []
        def add(kind, dur, **k):
            nonlocal t; self.seg.append(dict(kind=kind, t0=t, dur=dur, **k)); t += dur
        add('swing0', static_swing)
        add('launch', launch)
        for k in range(1, swings - 1):                     # dynamic swings 2..5, stance foot F[k-1]... see below
            add('arc', Ts, k=k)
            if k < swings - 2: add('transfer', Td, k=k)
        add('stop', stop)
        add('swing_last', static_swing)
        self.t_end = t; self.total = max(total, t + .3)
        # fields used by Simulation.step/report
        self.launch = self.seg[0]['dur'] + self.seg[1]['dur']
        self.step, self.swing, self.shift, self.period = s, Ts, Td, Ts + Td

    def feet_at(self, k_done):
        """Foot x after k_done swings: left = 0, right = 1. Left swings on even swings."""
        x = np.zeros(2)
        for j in range(k_done):
            x[j % 2] = min((j + 1) * self.step, self.F[-1])
        return x

    def swing_ref(self, xfeet, z, angle, move, x0, x1, u):
        xfeet[move] = x0 + (x1 - x0) * fw.min_jerk(u)
        z[move] += self.lift * np.sin(np.pi * u) ** 2
        relax_u = np.clip((u - .35) / .65, 0., 1.)
        relax = 1 - .6 * (10 * relax_u ** 3 - 15 * relax_u ** 4 + 6 * relax_u ** 5)
        angle[move] = self.pitch * np.sin(np.pi * u) ** 2 * relax * min(1., abs(x1 - x0) / .3)

    def reference(self, t):
        c = self.center; F = self.F
        z = np.full(2, .075); angle = np.zeros(2); weights = np.array([.5, .5]); support = [0, 1]
        xfeet = np.zeros(2); px = c; phase = 'stand'; count = 0
        if t >= self.stand:
            sg = next((g for g in self.seg if g['t0'] <= t < g['t0'] + g['dur']), None)
            if sg is None:                               # finished: stand at the target
                xfeet = self.feet_at(self.n); px = F[-1] + c; phase = 'stand'; count = self.n
            else:
                u = (t - sg['t0']) / sg['dur']; local = t - sg['t0']; kind = sg['kind']
                if kind == 'swing0':                     # left 0 -> 0.2, pelvis held still over the right foot
                    xfeet = self.feet_at(0); px = c
                    self.swing_ref(xfeet, z, angle, 0, 0., self.step, u)
                    support = [1]; weights = np.array([0., 1.]); phase = 'left swing'; count = 0
                elif kind == 'launch':
                    xfeet = self.feet_at(1)
                    px = pw.quintic(c, 0, 0, F[1] + c - self.A, self.v, -self.a, sg['dur'], u)
                    phase = 'transfer'; count = 1
                elif kind == 'arc':                      # swing k (0-based), stance foot F[k]
                    k = sg['k']; move = k % 2; stance = 1 - move
                    xfeet = self.feet_at(k)
                    px = F[k] + c + self.A * np.sinh(self.omega * (local - self.Ts / 2)) / np.sinh(self.omega * self.Ts / 2)
                    self.swing_ref(xfeet, z, angle, move, xfeet[move], F[k + 1], u)
                    support = [stance]; weights = np.zeros(2); weights[stance] = 1
                    phase = 'left swing' if move == 0 else 'right swing'; count = k
                elif kind == 'transfer':
                    k = sg['k']; xfeet = self.feet_at(k + 1)
                    px = pw.quintic(F[k] + c + self.A, self.v, self.a, F[k + 1] + c - self.A, self.v, -self.a, sg['dur'], u)
                    phase = 'transfer'; count = k + 1
                elif kind == 'stop':                     # pelvis comes to rest over the front (1.0 m) foot
                    k = self.n - 2; xfeet = self.feet_at(k + 1)
                    px = pw.quintic(F[k] + c + self.A, self.v, self.a, F[-1] + c, 0, 0, sg['dur'], u)
                    phase = 'stop'; count = k
                elif kind == 'swing_last':               # trailing foot closes to the 1.0 m foot
                    k = self.n - 1; move = k % 2; stance = 1 - move
                    xfeet = self.feet_at(k); px = F[-1] + c
                    self.swing_ref(xfeet, z, angle, move, xfeet[move], F[-1], u)
                    support = [stance]; weights = np.zeros(2); weights[stance] = 1
                    phase = 'left swing' if move == 0 else 'right swing'; count = k
        ref = np.array([px, self.height, 0., xfeet[0], z[0], angle[0], xfeet[1], z[1], angle[1]])
        return ref, support, phase, count, weights


class GoalController(fw.TorqueQPController):
    """fast_walk's TorqueQPController; only change: 50/50 load split when the feet are side by side."""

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
            if foot_x[front] - foot_x[back] < .02:   # feet side by side: share the weight equally
                frac = .5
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


class GoalSim(pw.Simulation):
    def __init__(self, **kw):
        self.model = mj.MjModel.from_xml_string(pw.MODEL_XML)
        self.data = mj.MjData(self.model)
        self.plan = GoalPlanner(**kw)
        self.reset()

    def reset(self):
        super().reset()
        self.controller = GoalController(self.model, self.data, self.plan)


JOINTS = ['L_hip', 'L_knee', 'L_ankle', 'R_hip', 'R_knee', 'R_ankle']


def run(out=HERE.parent / 'data', **kw):
    out.mkdir(parents=True, exist_ok=True)
    sim = GoalSim(**kw); m, d, p = sim.model, sim.data, sim.plan
    rows = []
    n = int(round(p.total / m.opt.timestep))
    com0 = None
    for _ in range(n):
        sim.step()                                   # control + mj_step; ctrl holds the torque just applied
        mj.mj_forward(m, d)
        com = d.subtree_com[1].copy()                # whole-robot CoM (body 1 = pelvis subtree = all)
        if com0 is None: com0 = com.copy()
        ref = p.reference(d.time)[0]
        rows.append([d.time, com[0], com[2], d.qpos[0], ref[0], d.qpos[2],
                     *d.qpos[3:9], *d.qvel[3:9], *d.ctrl[:6],
                     d.xpos[sim.controller.feet[0], 0], d.xpos[sim.controller.feet[1], 0]])
    cols = (['t', 'com_x', 'com_z', 'pelvis_x', 'pelvis_x_ref', 'pitch'] + [f'q_{j}' for j in JOINTS] +
            [f'dq_{j}' for j in JOINTS] + [f'tau_{j}' for j in JOINTS] + ['L_foot_x', 'R_foot_x'])
    A = np.array(rows)
    np.savetxt(out / 'goal_walk_log.csv', A, delimiter=',', header=','.join(cols), comments='', fmt='%.6g')
    rep = sim.report()
    tau = A[:, 18:24]; dq = A[:, 12:18]
    metrics = dict(
        total_time_s=float(A[-1, 0]), plan_end_s=p.t_end,
        com_displacement_m=float(A[-1, 1] - A[0, 1]),
        final_com_speed_m_s=float(np.abs(np.gradient(A[-200:, 1], A[-200:, 0])).max()),
        final_feet_x_m=[float(A[-1, -2]), float(A[-1, -1])],
        peak_pitch_deg=rep['peak_pelvis_pitch_deg'], touchdowns=rep['measured_touchdowns'],
        saturated_timesteps=rep['saturated_timesteps'], joint_limit_pen_deg=rep['maximum_joint_limit_penetration_deg'],
        non_foot_contact=rep['non_foot_ground_contact'],
        peak_torque=dict(zip(JOINTS, np.abs(tau).max(0).round(2).tolist())),
        rms_torque=dict(zip(JOINTS, np.sqrt((tau ** 2).mean(0)).round(2).tolist())),
        peak_speed_rad_s=dict(zip(JOINTS, np.abs(dq).max(0).round(3).tolist())),
        peak_power_W=dict(zip(JOINTS, np.abs(tau * dq).max(0).round(1).tolist())),
        limits=rep['torque_limits_Nm'])
    (out / 'goal_walk_metrics.json').write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
