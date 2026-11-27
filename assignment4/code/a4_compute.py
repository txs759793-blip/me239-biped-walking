"""Assignment 4: theta1(t) from the Assignment 1 inverted pendulum, then hip torque T_H and
point-O torque T_O from the 2-DOF Lagrange equations (a4_derive.py) with the vertical-torso constraint."""
import numpy as np
from scipy.integrate import solve_ivp
import json, sys

g = 9.81
LB = 0.45359237
M_tot = 140 * LB
Me, M3 = 28 * LB, 112 * LB
M1, M2 = Me / 3, 2 * Me / 3
l1 = l2 = 0.425
lc1 = lc2 = 0.5 * l1
L = l1 + l2
le = (M1 * lc1 + M2 * (l1 + lc2)) / Me
I_O = M1 * l1**2 / 12 + M1 * lc1**2 + M2 * l2**2 / 12 + M2 * (l1 + lc2)**2   # leg about O

def lc3_from_com(H=1.70, frac=0.56):
    return (M_tot * frac * H - Me * le) / M3 - L

def trajectory(ell=0.85, w0=1.5, n=2001):
    """A1 inverted pendulum: theta1 from +x, starts at 110 deg (trunk-leg angle -20 deg), speed 1.5 rad/s
    toward vertical; stops at 70 deg (trunk-leg angle +20 deg)."""
    f = lambda t, y: [y[1], -(g / ell) * np.cos(y[0])]
    end = lambda t, y: y[0] - np.radians(70); end.terminal = True; end.direction = -1
    s = solve_ivp(f, [0, 5], [np.radians(110), -w0], events=end, rtol=1e-10, atol=1e-12, dense_output=True)
    T = s.t_events[0][0]
    t = np.linspace(0, T, n)
    th, w = s.sol(t)
    a = -(g / ell) * np.cos(th)
    return t, th, w, a

def torques(th, w, a, lc3):
    T_H = M3 * L * lc3 * (np.sin(th) * a + np.cos(th) * w**2)
    T_O = ((I_O + M3 * L**2 + M3 * L * lc3 * np.sin(th)) * a
           + M3 * L * lc3 * np.cos(th) * w**2
           + g * (Me * le + M3 * L) * np.cos(th))
    return T_H, T_O

def check_general(lc3):
    """Cross-check: general 2-DOF equations (before the constraint) give the same numbers."""
    rng = np.random.default_rng(0)
    q1 = rng.uniform(1.2, 1.9, 5); d1 = rng.uniform(-2, 2, 5); a1 = rng.uniform(-5, 5, 5)
    q3, d3, a3 = np.pi / 2 - q1, -d1, -a1
    tO = ((I_O + M3 * (L**2 + 2 * L * lc3 * np.cos(q3) + lc3**2)) * a1 + M3 * (L * lc3 * np.cos(q3) + lc3**2) * a3
          - M3 * L * lc3 * np.sin(q3) * (2 * d1 * d3 + d3**2)
          + g * ((Me * le + M3 * L) * np.cos(q1) + M3 * lc3 * np.cos(q1 + q3)))
    tH = (M3 * (L * lc3 * np.cos(q3) + lc3**2) * a1 + M3 * lc3**2 * a3 + M3 * L * lc3 * np.sin(q3) * d1**2
          + g * M3 * lc3 * np.cos(q1 + q3))
    TH, TO = torques(q1, d1, a1, lc3)
    return float(np.max(np.abs(tO - TO))), float(np.max(np.abs(tH - TH)))

if __name__ == '__main__':
    lc3 = lc3_from_com()
    t, th, w, a = trajectory()
    TH, TO = torques(th, w, a, lc3)
    out = dict(M_tot=M_tot, Me=Me, M1=M1, M2=M2, M3=M3, le=le, I_O=I_O, lc3=lc3,
               stance_time=t[-1], w_min=float(w.min()), w_end=float(w[-1]), a_range=[float(a.min()), float(a.max())],
               TH_range=[float(TH.min()), float(TH.max())], TO_range=[float(TO.min()), float(TO.max())],
               TH_perkg=[float(TH.min() / M_tot), float(TH.max() / M_tot)], TO_perkg=[float(TO.min() / M_tot), float(TO.max() / M_tot)],
               check=check_general(lc3))
    # sensitivity
    t2, th2, w2, a2 = trajectory(ell=0.952)
    TH2, TO2 = torques(th2, w2, a2, lc3)
    out['ell0952'] = dict(T=t2[-1], TH=[float(TH2.min()), float(TH2.max())], TO=[float(TO2.min()), float(TO2.max())])
    THw, TOw = torques(th, w, a, 0.306)
    out['lc3_0306'] = dict(TH=[float(THw.min()), float(THw.max())], TO=[float(TOw.min()), float(TOw.max())])
    print(json.dumps(out, indent=1))
