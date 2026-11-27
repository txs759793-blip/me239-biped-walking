#!/usr/bin/env python3
"""Record, plot and check the joint torques of our 2D walking model.

Runs the unchanged walking code (planar_walk_live.py + fast_walk.py, same folder)
and, at every 2 ms control step, records what MuJoCo actually applies:

    actuator torque  data.actuator_force  (= data.qfrc_actuator at the joint, gear = 1)
    passive torque   data.qfrc_passive    (joint damping 1.5 N*m*s/rad, no springs)
    limit torque     joint-limit constraint force (part of data.qfrc_constraint)
    ground wrench    [Fx, Fz, M_y about the ankle] of each foot, from mj_contactForce

It also evaluates the Step 11 equation of Planar_Biped_Derivation_English_3
(derivation_model.py, no MuJoCo inside) with the simulated q, qd, qdd and the
measured ground wrench, which gives the "math model" joint torque.

    python joint_torque_log.py                    # 0.652 m/s gait ("smooth"), default
    python joint_torque_log.py --preset default   # original 0.395 m/s gait
    python joint_torque_log.py --steady-steps 30  # analyse more steady steps

Nothing in the walking code is modified: the recorder only reads mjData just before
each mj_step call.
"""
import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import mujoco as mj
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import derivation_model as dm

WALKER = HERE.parent.parent / 'walker'   # shared walking model + controller
sys.path.insert(0, str(WALKER))
_spec = importlib.util.spec_from_file_location('fast_walk', WALKER / 'fast_walk.py')
fw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fw)
pw = fw.pw

JOINTS = ['left_hip', 'left_knee', 'left_ankle', 'right_hip', 'right_knee', 'right_ankle']
NICE = {'hip': 'Hip', 'knee': 'Knee', 'ankle': 'Ankle'}
BLUE, ORANGE, GRAY = '#2a78d6', '#eb6834', '#52514e'


# ---------------------------------------------------------------- measurement

def foot_wrenches(m, d, feet_geom, feet_body):
    """Ground wrench on each foot, [Fx, Fz, M_y] with M_y about the ankle (world +Y)."""
    w = np.zeros((2, 3))
    ground = m.geom('ground').id
    for ci in range(d.ncon):
        con = d.contact[ci]
        pair = (int(con.geom1), int(con.geom2))
        if ground not in pair:
            continue
        for i, g in enumerate(feet_geom):
            if g not in pair:
                continue
            f6 = np.zeros(6)
            mj.mj_contactForce(m, d, ci, f6)          # in the contact frame
            f = con.frame.reshape(3, 3).T @ f6[:3]    # to world
            if con.geom1 == g:                        # force acts on geom2; flip if foot is geom1
                f = -f
            r = con.pos - d.xpos[feet_body[i]]
            w[i] += [f[0], f[2], r[2] * f[0] - r[0] * f[2]]
    return w


def limit_force(m, d):
    """Generalized force of the joint-limit constraints only."""
    mask = np.array([t == mj.mjtConstraint.mjCNSTR_LIMIT_JOINT for t in d.efc_type[:d.nefc]])
    out = np.zeros(m.nv)
    if d.nefc and mask.any():
        vec = np.where(mask, d.efc_force[:d.nefc], 0.)
        mj.mj_mulJacTVec(m, d, out, vec)
    return out


def run(preset, steady_steps):
    sim = fw.FastSim(preset)
    m, d, p = sim.model, sim.data, sim.plan
    cfg = fw.PRESETS[preset]
    ramp_steps = 2 + cfg['planner']['ramp'] if cfg['planner'] else 0
    first = ramp_steps + 2                      # same start of the steady window as fast_walk.verify
    t_steady = fw.phase_times(p, first)
    t_end = fw.phase_times(p, first + steady_steps)
    feet_geom = [m.geom('left_foot_geom').id, m.geom('right_foot_geom').id]
    feet_body = sim.controller.feet
    rows = []
    original_step = mj.mj_step

    def recording_step(model, data, *args):
        # state, ctrl and all forces here are exactly what this mj_step integrates
        if model is m:
            q, qd, qdd = d.qpos.copy(), d.qvel.copy(), d.qacc.copy()
            w = foot_wrenches(m, d, feet_geom, feet_body)
            lim = limit_force(m, d)
            loaded = {i: w[i] for i in range(2) if abs(w[i, 1]) > 1e-9 or abs(w[i, 0]) > 1e-9}
            tau_math, base_res, terms = dm.inverse_dynamics(q, qd, qdd, loaded, lim)
            ref = p.reference(d.time)[0]
            rows.append(dict(
                t=float(d.time), phase=sim.last_phase_now, q=q, qd=qd, qdd=qdd,
                ctrl=d.ctrl.copy(), act=d.actuator_force.copy(), qfrc_act=d.qfrc_actuator[3:].copy(),
                passive=d.qfrc_passive[3:].copy(), limit=lim[3:].copy(),
                constraint=d.qfrc_constraint.copy(), contact_math=terms['Qc'] - lim,
                wrench=w, tau_math=tau_math, base_res=base_res,
                ref=ref, q_plan=dm.planned_joint_angles(ref)))
        return original_step(model, data, *args)

    # Simulation.step stores the phase only after control(); read it from the planner instead.
    mj.mj_step = recording_step
    fell = None
    try:
        while d.time < t_end - 1e-9:
            sim.last_phase_now = p.reference(d.time)[2]
            sim.step()
    except RuntimeError as e:
        fell = str(e)
    finally:
        mj.mj_step = original_step
    return sim, rows, t_steady, t_end, fell


# ---------------------------------------------------------------- outputs

def write_csv(rows, path, t_steady):
    head = ['time_s', 'phase', 'steady']
    for j in JOINTS:
        head += [f'{j}_angle_deg', f'{j}_angle_planned_deg', f'{j}_vel_rad_s', f'{j}_acc_rad_s2',
                 f'{j}_torque_cmd_Nm', f'{j}_torque_actuator_Nm', f'{j}_torque_passive_Nm',
                 f'{j}_torque_limit_Nm', f'{j}_torque_math_Nm']
    head += ['pelvis_x_m', 'pelvis_z_m', 'pelvis_pitch_deg']
    for s in ['left', 'right']:
        head += [f'{s}_foot_Fx_N', f'{s}_foot_Fz_N', f'{s}_foot_My_ankle_Nm']
    with open(path, 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(head)
        for r in rows:
            line = [f"{r['t']:.4f}", r['phase'], int(r['t'] >= t_steady - 1e-9)]
            for k in range(6):
                line += [f"{np.rad2deg(r['q'][3 + k]):.4f}", f"{np.rad2deg(r['q_plan'][k]):.4f}",
                         f"{r['qd'][3 + k]:.5f}", f"{r['qdd'][3 + k]:.4f}",
                         f"{r['ctrl'][k]:.4f}", f"{r['act'][k]:.4f}", f"{r['passive'][k]:.5f}",
                         f"{r['limit'][k]:.5f}", f"{r['tau_math'][k]:.4f}"]
            line += [f"{r['q'][0]:.5f}", f"{r['q'][1] + dm.Z0:.5f}", f"{np.rad2deg(r['q'][2]):.4f}"]
            for i in range(2):
                line += [f"{v:.3f}" for v in r['wrench'][i]]
            wr.writerow(line)


def gait_cycles(sim, t_steady, t_end):
    """Left-foot touchdown to next left-foot touchdown, inside the steady window."""
    left = [td['time_s'] for td in sim.touchdowns if td['side'] == 'left' and td['time_s'] >= t_steady - 1e-9]
    return [(a, b) for a, b in zip(left[:-1], left[1:]) if b <= t_end + 1e-9]


def cycle_average(t, y, cycles, n=101):
    pct = np.linspace(0, 100, n)
    curves = []
    for a, b in cycles:
        sel = (t >= a) & (t <= b)
        curves.append(np.interp(a + pct / 100 * (b - a), t[sel], y[sel]))
    c = np.array(curves)
    return pct, c.mean(0), c.std(0), c


def style(ax):
    ax.grid(True, color='#e4e3df', lw=.6)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=GRAY, labelsize=8)


def plots(rows, sim, t_steady, t_end, out, label):
    t = np.array([r['t'] for r in rows])
    act = np.array([r['act'] for r in rows])
    math = np.array([r['tau_math'] for r in rows])
    ang = np.rad2deg(np.array([r['q'][3:] for r in rows]))
    plan = np.rad2deg(np.array([r['q_plan'] for r in rows]))
    passive = np.array([r['passive'] for r in rows])
    limit = np.array([r['limit'] for r in rows])
    lim = sim.controller.limit
    steady = t >= t_steady
    win = steady & (t <= t_steady + 4 * sim.plan.period + 1e-9)
    files = []

    # 1. whole run, left vs right, per joint
    fig, axs = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for k, jn in enumerate(['hip', 'knee', 'ankle']):
        ax = axs[k]; style(ax)
        ax.axvspan(t[0], t_steady, color='#f0efec', zorder=0)
        ax.plot(t, act[:, k], color=BLUE, lw=1.1, label='left')
        ax.plot(t, act[:, k + 3], color=ORANGE, lw=1.1, label='right')
        for s in (1, -1):
            ax.axhline(s * lim[k], color=GRAY, lw=.8, ls=':')
        ax.set_ylabel(f'{NICE[jn]} torque [N·m]', fontsize=9)
        ax.legend(loc='upper right', fontsize=8, frameon=False, ncol=2)
    axs[0].text(t[0] + .1, lim[0] * .82, 'start-up + speed ramp', fontsize=8, color=GRAY)
    axs[0].text(t_steady + .1, lim[0] * .82, 'steady walking (analysed)', fontsize=8, color=GRAY)
    axs[-1].set_xlabel('simulation time [s]', fontsize=9)
    fig.suptitle(f'Actuator joint torques, whole run ({label}); dotted = motor limit', fontsize=11)
    fig.tight_layout(); f = out / 'torque_whole_run.png'; fig.savefig(f, dpi=200); plt.close(fig); files.append(f)

    # 1b. left vs right over 3 steady gait cycles (easier to read than the whole run)
    cyc = gait_cycles(sim, t_steady, t_end)[:3]
    a, b = cyc[0][0], cyc[-1][1]
    sel = (t >= a) & (t <= b)
    fig, axs = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for k, jn in enumerate(['hip', 'knee', 'ankle']):
        ax = axs[k]; style(ax)
        ax.plot(t[sel] - a, act[sel, k], color=BLUE, lw=1.6, label='left leg')
        ax.plot(t[sel] - a, act[sel, k + 3], color=ORANGE, lw=1.6, label='right leg')
        for s in (1, -1):
            ax.axhline(s * lim[k], color=GRAY, lw=.8, ls=':')
        for c0, _ in cyc[1:]:
            ax.axvline(c0 - a, color=GRAY, lw=.8, ls='--')
        ax.axhline(0, color=GRAY, lw=.5)
        ax.set_ylabel(f'{NICE[jn]} torque [N·m]', fontsize=9)
        ax.set_xlim(0, b - a)
        ax.legend(loc='upper right', fontsize=8, frameon=False, ncol=2)
    for n, (c0, c1) in enumerate(cyc):
        axs[0].text((c0 + c1) / 2 - a, 1.02, f'gait cycle {n + 1}', transform=axs[0].get_xaxis_transform(),
                    ha='center', va='bottom', fontsize=8.5, color=GRAY)
    axs[-1].set_xlabel('time [s]  (0 = left foot touches down; dashed = next left touchdown)', fontsize=9)
    fig.suptitle(f'Joint torques, left vs right leg, 3 steady gait cycles ({label}); dotted = motor limit', fontsize=11)
    fig.tight_layout(); f = out / 'torque_left_vs_right_3cycles.png'; fig.savefig(f, dpi=200); plt.close(fig); files.append(f)

    # 2. teammate-style: math vs code, six joints, 4 steady steps
    fig, axs = plt.subplots(3, 2, figsize=(12, 9), sharex=True)
    for k, j in enumerate(JOINTS):
        ax = axs[k % 3, k // 3]; style(ax)
        diff = np.max(abs(act[steady, k] - math[steady, k]))
        ax.plot(t[win], act[win, k], color=BLUE, lw=1.6, label='code (MuJoCo actuator_force)')
        ax.plot(t[win], math[win, k], color=ORANGE, lw=1.2, ls='--', label='math (derivation _3, Step 11)')
        ax.set_title(f"{j.replace('_', ' ')}  (max |diff| = {diff:.2e} N·m)", fontsize=10)
        ax.set_ylabel('N·m', fontsize=9)
        if k == 0:
            ax.legend(fontsize=8, frameon=False)
    for ax in axs[-1]:
        ax.set_xlabel('simulation time [s]', fontsize=9)
    fig.suptitle(f'Joint torques: math vs code ({label}, 4 steady steps; |diff| over all steady steps)', fontsize=11)
    fig.tight_layout(); f = out / 'torque_math_vs_code.png'; fig.savefig(f, dpi=200); plt.close(fig); files.append(f)

    # 3. teammate-style angles: planned (IK of the reference) vs simulated
    fig, axs = plt.subplots(3, 2, figsize=(12, 9), sharex=True)
    for k, j in enumerate(JOINTS):
        ax = axs[k % 3, k // 3]; style(ax)
        diff = np.max(abs(ang[steady, k] - plan[steady, k]))
        ax.plot(t[win], ang[win, k], color=BLUE, lw=1.6, label='code (simulated)')
        ax.plot(t[win], plan[win, k], color=ORANGE, lw=1.2, ls='--', label='planned (Step 12 gait + Step 13 IK)')
        ax.set_title(f"{j.replace('_', ' ')}  (max |diff| = {diff:.2f}°)", fontsize=10)
        ax.set_ylabel('deg', fontsize=9)
        if k == 0:
            ax.legend(fontsize=8, frameon=False)
    for ax in axs[-1]:
        ax.set_xlabel('simulation time [s]', fontsize=9)
    fig.suptitle(f'Joint angles: planned vs simulated ({label}, 4 steady steps)', fontsize=11)
    fig.tight_layout(); f = out / 'angle_planned_vs_sim.png'; fig.savefig(f, dpi=200); plt.close(fig); files.append(f)

    # 4. torque components, left leg
    fig, axs = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    for k, jn in enumerate(['hip', 'knee', 'ankle']):
        ax = axs[k]; style(ax)
        ax.plot(t[win], act[win, k], color=BLUE, lw=1.4, label='actuator (motor)')
        ax.plot(t[win], passive[win, k], color=ORANGE, lw=1.2, label='passive (joint damping)')
        ax.plot(t[win], limit[win, k], color='#1baf7a', lw=1.2, label='joint-limit constraint')
        ax.set_ylabel(f'left {jn} [N·m]', fontsize=9)
        if k == 0:
            ax.legend(fontsize=8, frameon=False, ncol=3)
    axs[-1].set_xlabel('simulation time [s]', fontsize=9)
    fig.suptitle(f'Torque components at the left-leg joints ({label})', fontsize=11)
    fig.tight_layout(); f = out / 'torque_components_left.png'; fig.savefig(f, dpi=200); plt.close(fig); files.append(f)

    # 5. per gait cycle (left touchdown = 0 %): angles and torques, mean +- 1 sd
    cycles = gait_cycles(sim, t_steady, t_end)
    phase = np.array([r['phase'] for r in rows])
    # where the phases change inside the cycle, averaged over cycles (in %)
    marks = []
    for a, b in cycles:
        sel = (t >= a) & (t < b)
        ph, tt = phase[sel], t[sel]
        cuts = [100 * (tt[i] - a) / (b - a) for i in range(1, len(ph)) if ph[i] != ph[i - 1]]
        marks.append(cuts[:3])
    ds1, ss_end, swing0 = np.mean([m for m in marks if len(m) == 3], axis=0)
    bands = [(0, ds1, 'double\nsupport'), (ds1, ss_end, 'left foot on ground\n(single support)'),
             (ss_end, swing0, 'double\nsupport'), (swing0, 100, 'left leg swinging\n(foot in the air)')]
    fig, axs = plt.subplots(3, 2, figsize=(12, 9.5), sharex=True)
    avg = {}
    for k, jn in enumerate(['hip', 'knee', 'ankle']):
        for col, (data, unit, name) in enumerate([(ang, 'deg', 'angle'), (act, 'N·m', 'torque')]):
            ax = axs[k, col]; style(ax)
            for lo, hi, txt in bands:
                if 'double' in txt:
                    ax.axvspan(lo, hi, color='#f0efec', zorder=0, lw=0)
                elif 'swinging' in txt:
                    ax.axvspan(lo, hi, color='#eaf2fc', zorder=0, lw=0)
            pct, mu, sd, _ = cycle_average(t, data[:, k], cycles)
            avg[f'left_{jn}_{name}'] = (mu, sd)
            fine, fmu, fsd, _ = cycle_average(t, data[:, k], cycles, n=1001)
            ax.fill_between(fine, fmu - fsd, fmu + fsd, color=BLUE, alpha=.18, lw=0)
            ax.plot(fine, fmu, color=BLUE, lw=1.6)
            if name == 'torque':
                ax.axhline(0, color=GRAY, lw=.6)
            ax.set_ylabel(f'left {jn} {name} [{unit}]', fontsize=9)
            ax.set_xlim(0, 100)
    for col in range(2):
        ax = axs[0, col]
        for lo, hi, txt in bands:
            ax.text((lo + hi) / 2, 1.02, txt, transform=ax.get_xaxis_transform(), ha='center', va='bottom',
                    fontsize=7.5, color=GRAY)
    axs[0, 0].set_title('joint angle (+ = bend hip/knee, toe up at ankle)', fontsize=9.5, pad=30)
    axs[0, 1].set_title('motor torque (+ pushes toward + angle)', fontsize=9.5, pad=30)
    for ax in axs[-1]:
        ax.set_xlabel('gait cycle [%]  (0 = left foot touches down, 100 = it touches down again)', fontsize=9)
    fig.suptitle(f'Left leg over one gait cycle, mean of {len(cycles)} cycles ({label}); '
                 'grey = both feet down, blue = left leg in the air', fontsize=10.5)
    fig.tight_layout(); f = out / 'gait_cycle_left.png'; fig.savefig(f, dpi=200); plt.close(fig); files.append(f)
    return files, cycles, avg, pct


def summary(rows, sim, t_steady, cycles, fell, preset):
    t = np.array([r['t'] for r in rows])
    s = t >= t_steady
    act = np.array([r['act'] for r in rows])[s]
    ctrl = np.array([r['ctrl'] for r in rows])[s]
    qfa = np.array([r['qfrc_act'] for r in rows])[s]
    math = np.array([r['tau_math'] for r in rows])[s]
    base = np.array([r['base_res'] for r in rows])[s]
    passive = np.array([r['passive'] for r in rows])[s]
    limit = np.array([r['limit'] for r in rows])[s]
    cons = np.array([r['constraint'] for r in rows])[s]
    cm = np.array([r['contact_math'] for r in rows])[s]
    plan = np.array([r['q_plan'] for r in rows])[s]
    ang = np.array([r['q'][3:] for r in rows])[s]
    w = np.array([r['wrench'] for r in rows])[s]
    x = np.array([r['q'][0] for r in rows])[s]
    err = act - math
    out = dict(
        preset=preset, label=fw.PRESETS[preset]['label'], mujoco_version=mj.__version__,
        fell=fell, steady_start_s=float(t_steady), end_s=float(t[-1]),
        steady_samples=int(s.sum()), gait_cycles=len(cycles),
        steady_speed_m_s=float((x[-1] - x[0]) / (t[s][-1] - t[s][0])),
        joints=JOINTS,
        peak_abs_actuator_torque_Nm=np.max(abs(act), 0).round(2).tolist(),
        rms_actuator_torque_Nm=np.sqrt(np.mean(act ** 2, 0)).round(2).tolist(),
        min_actuator_torque_Nm=act.min(0).round(2).tolist(),
        max_actuator_torque_Nm=act.max(0).round(2).tolist(),
        torque_limit_Nm=sim.controller.limit.tolist(),
        samples_at_limit=int(np.sum(np.any(abs(act) >= sim.controller.limit - 1e-6, axis=1))),
        max_abs_ctrl_minus_actuator_force_Nm=float(np.max(abs(ctrl - act))),
        max_abs_actuator_force_minus_qfrc_actuator_Nm=float(np.max(abs(act - qfa))),
        peak_abs_passive_torque_Nm=np.max(abs(passive), 0).round(3).tolist(),
        peak_abs_limit_torque_Nm=np.max(abs(limit), 0).round(3).tolist(),
        math_vs_code_rmse_Nm=np.sqrt(np.mean(err ** 2, 0)).tolist(),
        math_vs_code_max_abs_Nm=np.max(abs(err), 0).tolist(),
        floating_base_residual_max=np.max(abs(base), 0).tolist(),
        contact_force_check_max_abs=float(np.max(abs(cons - cm - np.hstack([np.zeros((len(cons), 3)), limit])))),
        planned_vs_sim_angle_rmse_deg=np.rad2deg(np.sqrt(np.mean((ang - plan) ** 2, 0))).round(3).tolist(),
        planned_vs_sim_angle_max_deg=np.rad2deg(np.max(abs(ang - plan), 0)).round(3).tolist(),
        sim_angle_range_deg=[np.rad2deg(ang.min(0)).round(2).tolist(), np.rad2deg(ang.max(0)).round(2).tolist()],
        peak_vertical_ground_force_N=float(w[:, :, 1].sum(1).max()),
        body_weight_N=float(sum(m for m, *_ in dm.bodies(np.zeros(9))) * dm.G0),
        report=sim.report())
    out['report'].pop('touchdowns', None)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--preset', choices=list(fw.PRESETS), default='smooth',
                    help='which gait from fast_walk.py (smooth = 0.652 m/s, default = original 0.395 m/s)')
    ap.add_argument('--steady-steps', type=int, default=20, help='steps recorded after the speed ramp')
    ap.add_argument('--out', default=str(HERE.parent / 'output'))
    a = ap.parse_args()
    out = Path(a.out) / a.preset; out.mkdir(parents=True, exist_ok=True)
    sim, rows, t_steady, t_end, fell = run(a.preset, a.steady_steps)
    label = f"{fw.PRESETS[a.preset]['label']}, {sim.plan.step / sim.plan.period:.3f} m/s"
    write_csv(rows, out / 'joint_data_timeseries.csv', t_steady)
    files, cycles, avg, pct = plots(rows, sim, t_steady, t_end, out, label)
    with open(out / 'gait_cycle_left_mean.csv', 'w', newline='') as f:
        wr = csv.writer(f)
        keys = list(avg)
        wr.writerow(['gait_cycle_pct'] + [f'{k}_mean' for k in keys] + [f'{k}_sd' for k in keys])
        for n, pc in enumerate(pct):
            wr.writerow([f'{pc:.0f}'] + [f'{avg[k][0][n]:.4f}' for k in keys] + [f'{avg[k][1][n]:.4f}' for k in keys])
    s = summary(rows, sim, t_steady, cycles, fell, a.preset)
    (out / 'summary.json').write_text(json.dumps(s, indent=2))
    print(json.dumps({k: v for k, v in s.items() if k != 'report'}, indent=1))
    print('files:', *[str(f) for f in files], sep='\n  ')


if __name__ == '__main__':
    main()
