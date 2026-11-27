"""Assignment 4: symbolic Lagrange derivation of the 2-DOF stance model (theta1, theta3).
Leg (tibia+femur locked, theta2 = 0) pinned at O; torso point mass M3 at l_c3 above the hip.
theta1: leg angle from +x0 (horizontal); theta3: torso angle relative to the leg axis,
so the torso's absolute angle from +x0 is theta1 + theta3 (vertical torso: theta1+theta3 = 90 deg).
"""
import sympy as sp

t = sp.symbols('t')
M1, M2, M3, l1, l2, lc1, lc2, lc3, g, I3 = sp.symbols('M1 M2 M3 l1 l2 l_c1 l_c2 l_c3 g I3', positive=True)
th1, th3 = sp.Function('theta1')(t), sp.Function('theta3')(t)
L = l1 + l2

u = sp.Matrix([sp.cos(th1), sp.sin(th1)])
p1 = lc1 * u                     # tibia COM
p2 = (l1 + lc2) * u              # femur COM
ph = L * u                       # hip
p3 = ph + lc3 * sp.Matrix([sp.cos(th1 + th3), sp.sin(th1 + th3)])  # torso COM

I1, I2 = M1 * l1**2 / 12, M2 * l2**2 / 12   # uniform slender rods about their own COM
v = lambda p: p.diff(t)
T = (sp.Rational(1, 2) * (M1 * v(p1).dot(v(p1)) + M2 * v(p2).dot(v(p2)) + M3 * v(p3).dot(v(p3)))
     + sp.Rational(1, 2) * (I1 + I2) * th1.diff(t)**2
     + sp.Rational(1, 2) * I3 * (th1.diff(t) + th3.diff(t))**2)
V = g * (M1 * p1[1] + M2 * p2[1] + M3 * p3[1])
Lag = T - V

eqs = []
for q in (th1, th3):
    eqs.append(sp.simplify(sp.diff(Lag.diff(q.diff(t)), t) - Lag.diff(q)))
tau_O, tau_H = eqs   # generalized forces: torque at O (ground on leg), torque at hip (leg on torso)

if __name__ == '__main__':
    q1, q3, d1, d3, a1, a3 = sp.symbols('q1 q3 dq1 dq3 ddq1 ddq3')
    rep = {th1.diff(t, 2): a1, th3.diff(t, 2): a3, th1.diff(t): d1, th3.diff(t): d3}
    rep2 = {th1: q1, th3: q3}
    for name, e in (('tau_O', tau_O), ('tau_H', tau_H)):
        e = sp.expand(e.subs(rep).subs(rep2))
        print(name, '=', sp.collect(e, [a1, a3, d1**2, d3**2, d1 * d3, g]))
        print()
    # vertical-torso constraint: q3 = pi/2 - q1
    con = {q3: sp.pi / 2 - q1, d3: -d1, a3: -a1}
    for name, e in (('T_O(vertical torso)', tau_O), ('T_H(vertical torso)', tau_H)):
        e = sp.simplify(sp.expand_trig(sp.expand(e.subs(rep).subs(rep2)).subs(con)))
        print(name, '=', sp.collect(sp.expand(e), [a1, d1**2, g]))
        print()
