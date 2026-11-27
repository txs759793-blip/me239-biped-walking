"""Render the 1 m task: a side-view filmstrip PNG and an mp4 (needs a GL context, e.g. xvfb-run + MUJOCO_GL=glfw)."""
import sys
from pathlib import Path
import numpy as np, mujoco as mj
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import goal_walk as g

out = HERE.parent / 'figures'
sim = g.GoalSim(); m, d = sim.model, sim.data
W, H = 1280, 720
m.vis.global_.offwidth, m.vis.global_.offheight = W, H
r = mj.Renderer(m, H, W)
cam = mj.MjvCamera(); cam.type = mj.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = [0.5, 0, 0.55]; cam.distance = 2.6; cam.azimuth = 90; cam.elevation = -5
snap_t = [0.5, 1.0, 1.3, 2.45, 3.35, 4.25, 5.15, 6.0, 6.8, 7.5]
snaps, frames = [], []
fps = 30; next_frame = 0.
steps = int(round(8.0 / m.opt.timestep))
for i in range(steps):
    sim.step()
    if d.time + 1e-9 >= next_frame:
        c2 = mj.MjvCamera(); c2.type = cam.type; c2.lookat[:] = [d.qpos[0] if False else 0.5, 0, 0.55]
        c2.distance, c2.azimuth, c2.elevation = cam.distance, cam.azimuth, cam.elevation
        r.update_scene(d, c2); frames.append(r.render().copy()); next_frame += 1 / fps
    if snaps.__len__() < len(snap_t) and d.time + 1e-9 >= snap_t[len(snaps)]:
        snaps.append(d.qpos.copy())
import imageio.v2 as iio
iio.mimwrite(out / 'goal_walk_1m.mp4', frames, fps=fps, quality=8, macro_block_size=8)
np.save(out / 'snap_qpos.npy', np.array(snaps))
print(len(frames), 'frames;', len(snaps), 'snapshots')
