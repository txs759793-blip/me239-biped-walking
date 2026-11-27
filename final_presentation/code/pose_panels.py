"""Render 4 side-view poses of the 1 m task (xvfb-run + MUJOCO_GL=glfw)."""
import sys
from pathlib import Path
import numpy as np, mujoco as mj
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import goal_walk as g
import imageio.v2 as iio
out = HERE.parent / 'figures'
T = [0.45, 0.90, 3.62, 7.80]
sim = g.GoalSim(); m, d = sim.model, sim.data
W, H = 700, 900
m.vis.global_.offwidth, m.vis.global_.offheight = W, H
r = mj.Renderer(m, H, W)
k = 0
while k < len(T):
    sim.step()
    if d.time + 1e-9 >= T[k]:
        cam = mj.MjvCamera(); cam.type = mj.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [d.qpos[0], 0, 0.55]; cam.distance = 2.1; cam.azimuth = 90; cam.elevation = -4
        r.update_scene(d, cam); iio.imwrite(out / f'pose_{k}.png', r.render())
        print(k, round(d.time, 3), 'pelvis x', round(d.qpos[0], 3), 'feet', np.round(d.xpos[sim.controller.feet, 0], 3))
        k += 1
