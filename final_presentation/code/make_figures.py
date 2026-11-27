"""Slide figures for the 1 m task (reads ../data/goal_walk_log.csv and ../figures/pose_*.png)."""
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import imageio.v2 as iio

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / 'figures'
A = np.genfromtxt(ROOT / 'data' / 'goal_walk_log.csv', delimiter=',', names=True)
t = A['t']
BLUE, ORANGE, TEAL = '#257de0', '#f47230', '#00a888'
INK, GREY, GRID = '#1b2a41', '#666666', '#e3e6ea'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': '#9aa3ad',
                     'axes.labelcolor': INK, 'xtick.color': GREY, 'ytick.color': GREY,
                     'axes.spines.top': False, 'axes.spines.right': False})
# swing intervals from the plan
SW = [(0.5, 1.3, 'L'), (2.1, 2.8, 'R'), (3.0, 3.7, 'L'), (3.9, 4.6, 'R'), (4.8, 5.5, 'L'), (6.4, 7.2, 'R')]

def shade(ax):
    for a, b, s in SW:
        ax.axvspan(a, b, color=BLUE if s == 'L' else ORANGE, alpha=.07, lw=0)

# ---------- 1. poses + CoM
fig = plt.figure(figsize=(5.6, 3.6), dpi=250)
caps = ['0.45 s · at rest\nfeet at 0 m', '0.9 s · first swing\nleft foot to 0.2 m', '3.6 s · walking\nCoM at 0.5 m', '7.8 s · at rest\nfeet at 1.0 m']
for k in range(4):
    ax = fig.add_axes([0.01 + k * 0.2475, 0.47, 0.24, 0.52])
    im = iio.imread(FIG / f'pose_{k}.png')
    h, w = im.shape[:2]; ax.imshow(im[int(.04 * h):int(.84 * h), int(.18 * w):int(.82 * w)])
    ax.set_axis_off(); ax.text(.5, -.03, caps[k], transform=ax.transAxes, ha='center', va='top', fontsize=7.5, color=INK, linespacing=1.2)
ax = fig.add_axes([0.10, 0.12, 0.87, 0.22])
shade(ax)
ax.plot(t, A['com_x'] - A['com_x'][0], color=INK, lw=2)
ax.set_xlim(0, 8); ax.set_ylim(-0.05, 1.1); ax.set_yticks([0, .5, 1])
ax.grid(axis='y', color=GRID, lw=.6); ax.set_xlabel('Time (s)', fontsize=8.5, labelpad=1)
ax.set_ylabel('CoM x (m)', fontsize=8.5)
ax.text(7.95, 1.02, '1.000 m', ha='right', va='bottom', fontsize=8.5, color=INK, fontweight='bold')
ax.text(0.55, 0.62, 'shaded = swing  (blue left, orange right)', fontsize=7.5, color=GREY)
fig.savefig(FIG / 'slide1_task.png', facecolor='white'); plt.close(fig)

# ---------- 2. joint torques
fig, axs = plt.subplots(3, 1, figsize=(5.6, 3.6), dpi=250, sharex=True)
names = [('hip', 100), ('knee', 100), ('ankle', 60)]
for ax, (j, lim) in zip(axs, names):
    shade(ax)
    ax.plot(t, A[f'tau_L_{j}'], color=BLUE, lw=1.3, label='left')
    ax.plot(t, A[f'tau_R_{j}'], color=ORANGE, lw=1.3, label='right')
    pk = max(abs(A[f'tau_L_{j}']).max(), abs(A[f'tau_R_{j}']).max())
    ax.set_ylim(-60, 60); ax.set_yticks([-50, 0, 50])
    ax.axhline(0, color='#c5cbd2', lw=.6)
    ax.grid(axis='y', color=GRID, lw=.5)
    ax.set_ylabel(f'{j}\n(N·m)', fontsize=8.5, rotation=0, ha='right', va='center', labelpad=4)
    ax.text(8.0, 52, f'peak {pk:.0f} N·m  ·  limit {lim}', ha='right', va='top', fontsize=7.5, color=GREY)
axs[0].legend(loc='upper left', ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0, 1.32))
axs[-1].set_xlim(0, 8); axs[-1].set_xlabel('Time (s)', fontsize=8.5)
fig.subplots_adjust(left=0.14, right=0.98, top=0.93, bottom=0.11, hspace=0.18)
fig.savefig(FIG / 'slide2_torques.png', facecolor='white'); plt.close(fig)

# ---------- 3. motor demand per joint, 10:1 gear at 90 % (same as the blade-model slide)
N, eta = 10, .9
PEAK, CONT = 20.6, 3.0
rows = []
for j in ['hip', 'knee', 'ankle']:
    tq = [A[f'tau_{s}_{j}'] for s in 'LR']; dq = [A[f'dq_{s}_{j}'] for s in 'LR']
    rows.append((j, max(abs(x).max() for x in tq) / (N * eta), max(np.sqrt((x ** 2).mean()) for x in tq) / (N * eta),
                 max(abs(x).max() for x in dq) * N * 60 / (2 * np.pi)))
rows.append(('blade hip*', 9.2, 3.5, 465.))
fig, axs = plt.subplots(1, 3, figsize=(5.6, 2.7), dpi=250, sharey=True)
labels = [r[0] for r in rows]; y = np.arange(len(rows))[::-1]
cols = [BLUE, BLUE, BLUE, '#a7b0ba']
for ax, k, title, lim, limlab, fmt in [(axs[0], 2, 'RMS torque (N·m)', CONT, 'continuous\n3.0', '{:.2f}'),
                                       (axs[1], 1, 'Peak torque (N·m)', PEAK, 'peak\n20.6', '{:.1f}'),
                                       (axs[2], 3, 'Peak speed (rpm)', None, None, '{:.0f}')]:
    v = [r[k] for r in rows]
    ax.barh(y, v, color=cols, height=.62)
    for yy, vv in zip(y, v):
        ax.text(vv + (max(v) if lim is None else lim) * .03, yy, fmt.format(vv), va='center', fontsize=7.5, color=INK, bbox=dict(fc='white', ec='none', pad=.6))
    if lim is not None:
        ax.axvline(lim, color=INK, lw=1.3, ls=(0, (3, 2)))
        ax.text(lim, len(rows) - .45, limlab, ha='center', va='bottom', fontsize=7, color=INK, linespacing=1)
        ax.set_xlim(0, lim * 1.3)
    else:
        ax.set_xlim(0, max(v) * 1.35)
    ax.set_title(title, fontsize=8.5, color=INK, pad=24, loc='left')
    ax.grid(axis='x', color=GRID, lw=.5); ax.tick_params(axis='x', labelsize=7)
axs[0].set_yticks(y); axs[0].set_yticklabels(labels, fontsize=8.5, color=INK)
axs[0].tick_params(axis='y', length=0)
fig.subplots_adjust(left=0.15, right=0.98, top=0.78, bottom=0.10, wspace=0.25)
fig.savefig(FIG / 'slide3_motor.png', facecolor='white'); plt.close(fig)
for r in rows: print(r)
print('done')
