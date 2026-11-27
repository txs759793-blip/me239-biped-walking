"""Figures for the Assignment 4 report."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a4_compute as m

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
C1, C2, C3 = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2 = '#0b0b0b', '#52514e'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': '#e4e3df', 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 2})

lc3 = m.lc3_from_com()
t, th, w, a = m.trajectory()
TH, TO = m.torques(th, w, a, lc3)
pct = 100 * t / t[-1]

# 1. model sketch at start / mid / end of stance
fig, ax = plt.subplots(figsize=(6.2, 3.6))
for k, (idx, lab) in enumerate([(0, 'heel strike\n$\\theta_1$=110°, $\\theta_3$=−20°'),
                                (len(t) // 2, 'mid-stance\n$\\theta_1$=90°, $\\theta_3$=0°'),
                                (-1, 'toe off\n$\\theta_1$=70°, $\\theta_3$=+20°')]):
    x0 = 1.1 * k
    q = th[idx]
    hip = np.array([x0 + m.L * np.cos(q), m.L * np.sin(q)])
    knee = np.array([x0 + m.l1 * np.cos(q), m.l1 * np.sin(q)])
    top = hip + np.array([0, 0.45])
    ax.plot([x0, hip[0]], [0, hip[1]], color=INK2, lw=3, solid_capstyle='round')
    ax.plot([hip[0], top[0]], [hip[1], top[1]], color=INK2, lw=3, solid_capstyle='round')
    ax.plot(*knee, 'o', color='white', mec=INK2, ms=5)
    for p, mm, c in [((x0 + m.le * np.cos(q), m.le * np.sin(q)), 'M$_e$', C1), (hip + [0, lc3], 'M$_3$', C2)]:
        ax.plot(*p, 'o', color=c, ms=9, mec='white', mew=1.5)
        ax.annotate(mm, p, xytext=(7, -3), textcoords='offset points', color=INK, fontsize=9)
    ax.plot(*hip, 'o', color=INK, ms=6)
    ax.plot(x0, 0, '^', color=INK, ms=9)
    ax.text(x0, -0.2, lab, ha='center', va='top', fontsize=8.5, color=INK)
ax.axhline(0, color=INK2, lw=1)
ax.text(-0.25, 0.04, 'O', fontsize=9)
ax.annotate('', xy=(2.55, 1.45), xytext=(2.15, 1.45), arrowprops=dict(arrowstyle='->', color=INK2))
ax.text(2.35, 1.5, 'walking direction (+x$_0$)', ha='center', fontsize=8, color=INK2)
ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-0.5, 2.75); ax.set_ylim(-0.65, 1.6)
fig.tight_layout(); fig.savefig(f'{OUT}/1_model_stance_poses.png', dpi=200); plt.close(fig)

# 2. trajectory from the A1 inverted pendulum
fig, axs = plt.subplots(1, 3, figsize=(9, 2.8))
for ax, y, lab, c in zip(axs, [np.degrees(th), w, a],
                         ['$\\theta_1$ [deg]', '$\\dot\\theta_1$ [rad/s]', '$\\ddot\\theta_1$ [rad/s$^2$]'], [C1, C1, C1]):
    ax.plot(t, y, color=c); ax.set_xlabel('time [s]'); ax.set_title(lab, fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(f'{OUT}/2_theta1_trajectory.png', dpi=200); plt.close(fig)

# 3. hip torque
TH_w, _ = m.torques(th, w, a, 0.306)
fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.plot(pct, TH / m.M_tot, color=C1, label=f'$l_{{c3}}$ = {lc3:.3f} m (estimated from course data)')
ax.plot(pct, TH_w / m.M_tot, color=C2, ls='--', label='$l_{c3}$ = 0.306 m (Dempster/Winter HAT)')
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xlabel('% of stance (heel strike → toe off)'); ax.set_ylabel('$T_H$ / body mass [N·m/kg]')
sec = ax.secondary_yaxis('right', functions=(lambda v: v * m.M_tot, lambda v: v / m.M_tot)); sec.set_ylabel('$T_H$ [N·m]')
ax.text(3, 0.05, 'extensor (+)', color=INK2, fontsize=8); ax.text(80, -0.08, 'flexor (−)', color=INK2, fontsize=8, va='top')
ax.legend(frameon=False, fontsize=8, loc='upper right'); ax.set_xlim(0, 100)
fig.tight_layout(); fig.savefig(f'{OUT}/3_hip_torque.png', dpi=200); plt.close(fig)

# 4. torque at O
t2, th2, w2, a2 = m.trajectory(ell=0.952)
_, TO2 = m.torques(th2, w2, a2, lc3)
fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.plot(pct, TO, color=C1, label='A1 pendulum length 0.85 m (A1 data)')
ax.plot(100 * t2 / t2[-1], TO2, color=C3, ls='--', label='pendulum length 0.952 m (= this robot\'s COM distance)')
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xlabel('% of stance (heel strike → toe off)'); ax.set_ylabel('$T_O$ [N·m]')
sec = ax.secondary_yaxis('right', functions=(lambda v: v / m.M_tot, lambda v: v * m.M_tot)); sec.set_ylabel('[N·m/kg]')
ax.legend(frameon=False, fontsize=8, loc='upper right'); ax.set_xlim(0, 100)
fig.tight_layout(); fig.savefig(f'{OUT}/4_torque_at_O.png', dpi=200); plt.close(fig)

# 5. torque breakdown at O (gravity vs inertia)
grav = m.g * (m.Me * m.le + m.M3 * m.L) * np.cos(th)
fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.plot(pct, grav, color=C2, label='gravity term')
ax.plot(pct, TO - grav, color=C3, label='inertial terms ($\\ddot\\theta_1$, $\\dot\\theta_1^2$)')
ax.plot(pct, TO, color=C1, label='total $T_O$')
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xlabel('% of stance'); ax.set_ylabel('[N·m]'); ax.legend(frameon=False, fontsize=8); ax.set_xlim(0, 100)
fig.tight_layout(); fig.savefig(f'{OUT}/5_torque_at_O_terms.png', dpi=200); plt.close(fig)
print('ok')
