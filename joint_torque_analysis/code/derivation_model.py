"""Steps 1-11 of Planar_Biped_Derivation_English_3 (group derivation document, revised 2026-10-10) in numpy.

This file does NOT use MuJoCo. Every quantity is written from the closed-form
expressions in the derivation document, so it can be compared with the MuJoCo
simulation as an independent "math model".

Coordinates (Step 1):
    q = [xP, zP_rel, theta, qhL, qkL, qaL, qhR, qkR, qaR]
    zP = 0.937 + zP_rel   (zP_rel is MuJoCo's root_z, so q matches data.qpos directly)

Equation of motion (Step 11):
    M(q) qdd + C(q, qd) qd + G(q) + D qd = S^T tau + sum_c J_A,c^T w_A,c
"""
import numpy as np

# ---- parameters (Steps 1, 4, 7, 11)
L1 = L2 = 0.40
H0 = 0.06
D_TO = 0.35
Z0 = 0.937
C1, C2 = L1 / 2, L2 / 2
DX, DZ = 0.055, -0.050            # foot COM offset from the ankle (foot frame)
G0 = 9.81
M_P, M_TO, M_T, M_U, M_F = 8., 20., 4., 3., 1.
I_P, I_TO, I_T, I_U, I_F = 0.0273, 0.4833, 0.0730, 0.0510, 0.0058
ARM = 0.01                         # leg-joint armature
DAMP = 1.5                         # leg-joint damping
M_ARM = np.diag([0, 0, 0] + [ARM] * 6)
D_MAT = np.diag([0, 0, 0] + [DAMP] * 6)
S = np.hstack([np.zeros((6, 3)), np.eye(6)])     # selects the six actuated joints


def E(i):
    """6x9 selection matrix E_i: q_i = [xP, zP, theta, qh_i, qk_i, qa_i] = E_i q."""
    e = np.zeros((6, 9))
    e[:3, :3] = np.eye(3)
    e[3:, 3 + 3 * i:6 + 3 * i] = np.eye(3)
    return e


def leg_terms(q, i):
    th = q[2]
    qh, qk, qa = q[3 + 3 * i:6 + 3 * i]
    a = qh - th                       # Step 3
    b = qh - th - qk
    phi = th - qh + qk - qa
    return th, a, b, phi


def joint_positions(q, i):
    """Step 3: hip, knee, ankle positions (x, z) of leg i (0 = left, 1 = right)."""
    xP, zP = q[0], Z0 + q[1]
    th, a, b, phi = leg_terms(q, i)
    H = np.array([xP - H0 * np.sin(th), zP - H0 * np.cos(th)])
    K = H + L1 * np.array([np.sin(a), -np.cos(a)])
    A = K + L2 * np.array([np.sin(b), -np.cos(b)])
    return H, K, A, phi


def ankle_jacobian(q, i):
    """Step 6: J_A,full (3x9), rows = [xA, zA, phi]."""
    th, a, b, phi = leg_terms(q, i)
    A1 = L1 * np.cos(a) + L2 * np.cos(b); A2 = -L2 * np.cos(b)
    B1 = L1 * np.sin(a) + L2 * np.sin(b); B2 = -L2 * np.sin(b)
    Px = -H0 * np.cos(th) - A1
    Pz = H0 * np.sin(th) - B1
    Ji = np.array([[1, 0, Px, A1, A2, 0],
                   [0, 1, Pz, B1, B2, 0],
                   [0, 0, 1, -1, 1, -1]])
    return Ji @ E(i)


def bodies(q):
    """(mass, I_y, Jv 2x9, Jw 1x9, z_com) for the 8 bodies, Steps 4-6."""
    th = q[2]
    zP = Z0 + q[1]
    out = []
    Jw = lambda row: np.array(row, float)
    # pelvis and torso
    Jv = np.zeros((2, 9)); Jv[0, 0] = Jv[1, 1] = 1
    out.append((M_P, I_P, Jv, Jw([0, 0, 1] + [0] * 6), zP))
    Jv = np.zeros((2, 9)); Jv[0, 0] = Jv[1, 1] = 1
    Jv[0, 2] = D_TO * np.cos(th); Jv[1, 2] = -D_TO * np.sin(th)
    out.append((M_TO, I_TO, Jv, Jw([0, 0, 1] + [0] * 6), zP + D_TO * np.cos(th)))
    for i in range(2):
        Ei = E(i)
        _, a, b, phi = leg_terms(q, i)
        H, K, A, _ = joint_positions(q, i)
        # thigh
        Jt = np.array([[1, 0, -H0 * np.cos(th) - C1 * np.cos(a), C1 * np.cos(a), 0, 0],
                       [0, 1, H0 * np.sin(th) - C1 * np.sin(a), C1 * np.sin(a), 0, 0]]) @ Ei
        out.append((M_T, I_T, Jt, np.array([0, 0, 1, -1, 0, 0.]) @ Ei, H[1] - C1 * np.cos(a)))
        # shank
        Ju = np.array([[1, 0, -H0 * np.cos(th) - L1 * np.cos(a) - C2 * np.cos(b), L1 * np.cos(a) + C2 * np.cos(b), -C2 * np.cos(b), 0],
                       [0, 1, H0 * np.sin(th) - L1 * np.sin(a) - C2 * np.sin(b), L1 * np.sin(a) + C2 * np.sin(b), -C2 * np.sin(b), 0]]) @ Ei
        out.append((M_U, I_U, Ju, np.array([0, 0, 1, -1, 1, 0.]) @ Ei, K[1] - C2 * np.cos(b)))
        # foot: COM offset rotates with phi
        ex = DX * np.cos(phi) + DZ * np.sin(phi)
        ez = -DX * np.sin(phi) + DZ * np.cos(phi)
        Jf = np.array([[1, 0, ez], [0, 1, -ex]]) @ ankle_jacobian(q, i)
        out.append((M_F, I_F, Jf, np.array([0, 0, 1, -1, 1, -1.]) @ Ei, A[1] + ez))
    return out


def mass_matrix(q):
    """Step 11: M = sum(m Jv^T Jv + I Jw^T Jw) + M_arm."""
    M = M_ARM.copy()
    for m, I, Jv, Jw, _ in bodies(q):
        M += m * Jv.T @ Jv + I * np.outer(Jw, Jw)
    return M


def gravity(q):
    """Step 8/11: G = dVg/dq = sum m g (d z_com / dq)."""
    return sum(m * G0 * Jv[1] for m, I, Jv, Jw, z in bodies(q))


def coriolis(q, qd, h=1e-6):
    """Step 11: C(q, qd) qd from Christoffel symbols; dM/dq by central differences."""
    dM = np.zeros((9, 9, 9))           # dM[l] = dM/dq_l
    for l in range(9):
        e = np.zeros(9); e[l] = h
        dM[l] = (mass_matrix(q + e) - mass_matrix(q - e)) / (2 * h)
    # (C qd)_r = sum_kl (dM_rk/dq_l - 1/2 dM_kl/dq_r) qd_k qd_l
    term1 = np.einsum('lrk,k,l->r', dM, qd, qd)
    term2 = 0.5 * np.einsum('rkl,k,l->r', dM, qd, qd)
    return term1 - term2


def inverse_dynamics(q, qd, qdd, contact_wrenches, limit_force=None):
    """Joint torques required by the Step 11 equation.

    contact_wrenches: {leg index: [Fx, Fz, M_A,y]} ground wrench about the ankle.
    limit_force: generalized force from joint-limit constraints (9,), if any.
    Returns (tau 6, residual of the 3 unactuated rows, generalized force terms dict).
    """
    M = mass_matrix(q)
    Cqd = coriolis(q, qd)
    Gq = gravity(q)
    Dqd = D_MAT @ qd
    Qc = np.zeros(9)
    for i, w in contact_wrenches.items():
        Qc += ankle_jacobian(q, i).T @ np.asarray(w)
    if limit_force is not None:
        Qc = Qc + limit_force
    lhs = M @ qdd + Cqd + Gq + Dqd - Qc       # = S^T tau
    return lhs[3:], lhs[:3], dict(M=M, Cqd=Cqd, G=Gq, Dqd=Dqd, Qc=Qc)


def planned_joint_angles(ref):
    """Step 13 IK with pelvis pitch, applied to the planned task reference y_ref.

    ref = [xP, zP, theta, xAL, zAL, phiL, xAR, zAR, phiR]  (zP absolute height)
    Returns [qhL, qkL, qaL, qhR, qkR, qaR] in rad.
    """
    xP, zP, th = ref[:3]
    H = np.array([xP - H0 * np.sin(th), zP - H0 * np.cos(th)])
    out = []
    for i in range(2):
        xA, zA, phi = ref[3 + 3 * i:6 + 3 * i]
        dx, dz = xA - H[0], zA - H[1]
        qk = np.arccos(np.clip((dx * dx + dz * dz - 2 * L1 ** 2) / (2 * L1 ** 2), -1, 1))
        a = np.arctan2(dx, -dz) + qk / 2         # absolute thigh angle term a = qh - theta
        qh = a + th
        qa = th - qh + qk - phi                  # from phi = theta - qh + qk - qa
        out += [qh, qk, qa]
    return np.array(out)
