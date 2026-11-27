"""Overlay snapshot poses of the 1 m task into one side-view image (xvfb-run + MUJOCO_GL=glfw)."""
import sys
from pathlib import Path
import numpy as np, mujoco as mj
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import goal_walk as g
out = HERE.parent / 'figures'
m = mj.MjModel.from_xml_string(g.pw.MODEL_XML); d = mj.MjData(m)
W, H = 1600, 900
m.vis.global_.offwidth, m.vis.global_.offheight = W, H
r = mj.Renderer(m, H, W)
cam = mj.MjvCamera(); cam.type = mj.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = [0.52, 0, 0.58]; cam.distance = 2.55; cam.azimuth = 90; cam.elevation = 0
snaps = np.load(out / 'snap_qpos.npy')
pick = [0, 1, 3, 4, 5, 6, 8, 9]
def render(q):
    d.qpos[:] = q; mj.mj_forward(m, d); r.update_scene(d, cam); return r.render().astype(float)
far = snaps[0].copy(); far[1] += 50
bg = render(far)
img = bg.copy()
for k, i in enumerate(pick):
    f = render(snaps[i])
    mask = (np.abs(f - bg).sum(2) > 25)[..., None]
    alpha = .35 + .65 * k / (len(pick) - 1)
    img = np.where(mask, alpha * f + (1 - alpha) * img, img)
import imageio.v2 as iio
iio.imwrite(out / 'filmstrip_raw.png', img.clip(0, 255).astype(np.uint8))
# pixel x of world x = 0 and 1 m at ground, for annotation
def px(x, z):
    d.qpos[:] = snaps[0]; mj.mj_forward(m, d)
    return None
print('ok')
