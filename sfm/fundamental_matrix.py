#####################################################################################
#
# MRGCV Unizar - Computer vision - Laboratory 5
#
# Title: Two-view geometry (from lab 2)
#
# Date: 30 November 2026
#
#####################################################################################
#
# Authors: Pablo Hormigo Jiménez, Sergio Hernández Redondo
#
# Version: 1.0
#
#####################################################################################

import numpy as np
import scipy.linalg

def skew_symmetric(t):
    tx, ty, tz = t
    return np.array([
        [0, -tz,  ty],
        [tz,   0, -tx],
        [-ty, tx,   0]
    ])

def crossMatrixInv(M):
    x = [M[2, 1], M[0, 2], M[1, 0]]
    return x


def crossMatrix(x):
    M = np.array([[0, -x[2], x[1]],
                  [x[2], 0, -x[0]],
                  [-x[1], x[0], 0]], dtype="object")
    return M

def vectorToRotation(theta):
    R = scipy.linalg.expm(crossMatrix(theta))
    return R

def to_homogeneous(x):
    if x.shape[0] == 3:
        return x
    return np.vstack((x, np.ones((1, x.shape[1]))))


def to_pixels(x_h):
    return x_h[:2, :] / x_h[2:3, :]


def normalization_matrix(x_h):
    # T @ x_h has identity second moment matrix (same normalization as in the homography)
    n = x_h.shape[1]
    N = np.linalg.cholesky(x_h @ x_h.T / n)
    return np.linalg.inv(N)


def projection_matrix(K, R, t):
    return K @ np.hstack((R, t.reshape(3, 1)))


def projection_matrix_from_pose(K, T_w_c):
    T_c_w = np.linalg.inv(T_w_c)
    return projection_matrix(K, T_c_w[:3, :3], T_c_w[:3, 3])


def compute_fundamental_matrix(T_w_c1, T_w_c2, K):
    T_c2_c1 = np.linalg.inv(T_w_c2) @ T_w_c1

    R21 = T_c2_c1[:3, :3]
    t21 = T_c2_c1[:3, 3]

    E21 = skew_symmetric(t21) @ R21

    K_inv = np.linalg.inv(K)
    F21 = K_inv.T @ E21 @ K_inv

    F21 /= np.linalg.norm(F21)

    return F21


def compute_epipolar_line(F21, point):
    x1 = np.array([point[0], point[1], 1.0])
    l2 = F21 @ x1
    return l2


def compute_epipole(F):
    # F e = 0
    _, _, Vt = np.linalg.svd(F)
    e = Vt[-1]

    if abs(e[2]) > 1e-10:
        e = e / e[2]

    return e


def compute_epipoles(F21):
    e1 = compute_epipole(F21)
    e2 = compute_epipole(F21.T)
    return e1, e2


def _epipolar_system(x1, x2):
    """Normalized eight-point linear system (Lab 2); points are 3xN."""
    if x1.shape != x2.shape or x1.shape[0] != 3 or x1.shape[1] < 8:
        raise ValueError('Expected at least eight pairs of homogeneous points')
    T1 = normalization_matrix(x1)
    T2 = normalization_matrix(x2)
    u1, v1, w1 = T1 @ x1
    u2, v2, w2 = T2 @ x2

    A = np.column_stack([
        u2 * u1, u2 * v1, u2 * w1,
        v2 * u1, v2 * v1, v2 * w1,
        w2 * u1, w2 * v1, w2 * w1
    ])

    # With exactly 8 rows we need the full Vt to obtain the null vector.
    _, S, Vt = np.linalg.svd(A, full_matrices=A.shape[0] < 9)
    if S[7] <= S[0] * 1e-10:
        raise np.linalg.LinAlgError('Degenerate epipolar configuration')
    return Vt[-1].reshape(3, 3), T1, T2


def estimate_fundamental_matrix(x1, x2):
    F_n, T1, T2 = _epipolar_system(to_homogeneous(x1), to_homogeneous(x2))

    # Enforce rank 2 in normalized coordinates (as in Lab 2).
    U, S, Vt = np.linalg.svd(F_n)
    S[-1] = 0
    F_n = U @ np.diag(S) @ Vt
    F = T2.T @ F_n @ T1
    return F / np.linalg.norm(F)


def estimate_essential_matrix(v1, v2):
    """Eight-point algorithm on calibrated unit rays (3xN): v2.T E v1 = 0."""
    E_n, T1, T2 = _epipolar_system(v1, v2)
    E = T2.T @ E_n @ T1

    # Impose the essential matrix constraint AFTER undoing normalization.
    U, S, Vt = np.linalg.svd(E)
    sigma = (S[0] + S[1]) / 2
    E = U @ np.diag([sigma, sigma, 0.]) @ Vt
    return E / np.linalg.norm(E)


def essential_distance(E, v1, v2):
    """Symmetric angular distance (radians) to the epipolar planes; 3xN rays."""
    n2, n1 = E @ v1, E.T @ v2
    num = np.abs(np.sum(v2 * n2, axis=0))
    d1, d2 = np.linalg.norm(n1, axis=0), np.linalg.norm(n2, axis=0)
    den = np.minimum(d1, d2)
    # Near an epipole the plane is undefined: do not count it as an inlier.
    valid = den > 1e-12
    error = np.full(v1.shape[1], np.inf)
    error[valid] = np.arcsin(np.clip(num[valid] / den[valid], 0., 1.))
    return error


def decompose_essential_matrix(E21):
    U, S, Vt = np.linalg.svd(E21)

    # U and Vt must be rotations (det = +1), the last singular value is 0 so E does not change
    if np.linalg.det(U) < 0:
        U[:, 2] *= -1
    if np.linalg.det(Vt) < 0:
        Vt[2, :] *= -1

    W = np.array([
        [0, -1, 0],
        [1,  0, 0],
        [0,  0, 1]
    ])

    R1 = U @ W @ Vt
    R2 = U @ W.T @ Vt
    t = U[:, 2]

    # Only one of the four solutions puts the 3D points in front of both cameras
    return [
        (R1,  t),
        (R1, -t),
        (R2,  t),
        (R2, -t)
    ]


def triangulate_point(P1, P2, x1, x2):
    u1, v1 = x1
    u2, v2 = x2

    A = np.array([
        u1 * P1[2] - P1[0],
        v1 * P1[2] - P1[1],
        u2 * P2[2] - P2[0],
        v2 * P2[2] - P2[1]
    ])

    _, _, Vt = np.linalg.svd(A)
    X_h = Vt[-1]

    if abs(X_h[3]) < 1e-12:
        return np.full(3, np.nan)

    return X_h[:3] / X_h[3]


def triangulate_points(P1, P2, x1, x2):
    N = x1.shape[1]
    X = np.zeros((3, N))

    for i in range(N):
        X[:, i] = triangulate_point(P1, P2, x1[:, i], x2[:, i])

    return X


def choose_pose(K, solutions, x1, x2):
    # camera 1 is the reference: rotation = identity, translation = 0
    P1 = projection_matrix(K, np.eye(3), np.zeros(3))

    max_valid = -1
    for i, (R, t) in enumerate(solutions):
        P2 = projection_matrix(K, R, t)
        X = triangulate_points(P1, P2, x1, x2)

        X2 = R @ X + t.reshape(3, 1)
        valid = (X[2] > 0) & (X2[2] > 0)
        num_valid = np.count_nonzero(valid)
        
        if num_valid > max_valid:
            max_valid = num_valid
            best = (R, t, X)

    return best


def compute_plane_homography(K, T_w_c1, T_w_c2, Pi_1):
    T_c2_c1 = np.linalg.inv(T_w_c2) @ T_w_c1
    R_21 = T_c2_c1[:3, :3]
    t_21 = T_c2_c1[:3, 3]

    n_1 = Pi_1[:3]
    d_1 = Pi_1[3]

    H_21 = K @ (R_21 - np.outer(t_21, n_1) / d_1) @ np.linalg.inv(K)
    return H_21 / np.linalg.norm(H_21)


def estimate_homography(x1, x2):
    x1_h = to_homogeneous(x1)
    x2_h = to_homogeneous(x2)
    n = x1_h.shape[1]

    T1 = normalization_matrix(x1_h)
    T2 = normalization_matrix(x2_h)
    x1_n = T1 @ x1_h
    x2_n = T2 @ x2_h

    # two rows per match (x2 cross H x1 = 0)
    A = np.zeros((2 * n, 9))
    zeros = np.zeros(3)
    for i in range(n):
        p1 = x1_n[:, i]
        u2, v2, w2 = x2_n[:, i]

        A[2 * i]     = np.concatenate((zeros, -w2 * p1, v2 * p1))
        A[2 * i + 1] = np.concatenate((w2 * p1, zeros, -u2 * p1))

    _, _, Vt = np.linalg.svd(A)
    H_n = Vt[-1].reshape(3, 3)

    H = np.linalg.inv(T2) @ H_n @ T1
    return H / np.linalg.norm(H)


def transfer_points_homography(H, points):
    points_h = to_homogeneous(points)
    return to_pixels(H @ points_h)


# errors

def matrix_difference(A, B):
    # F and H are defined up to scale and sign
    A = A / np.linalg.norm(A)
    B = B / np.linalg.norm(B)
    return min(np.linalg.norm(A - B), np.linalg.norm(A + B))


def epipolar_distance(F21, x1, x2):
    # distance in pixels from each point of image 2 to the epipolar line of its match
    x1_h = to_homogeneous(x1)
    x2_h = to_homogeneous(x2)

    lines = F21 @ x1_h
    num = np.abs(np.sum(x2_h * lines, axis=0))
    den = np.sqrt(lines[0] ** 2 + lines[1] ** 2)
    return num / den


def point_distances(X_est, X_gt):
    return np.linalg.norm(X_est - X_gt, axis=0)


def transfer_error(x_transferred, x_true):
    return np.linalg.norm(x_transferred - x_true[:2], axis=0)

# Lab 4

def pose_matrix(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def pose_from_fundamental(K, F21, x1, x2):
    """
    Two view reconstruction from F (lab 2): E -> 4 solutions -> the one with the points in front of both cameras.
    -output:
        T_21: (4x4) pose of camera 1 seen from camera 2 (takes points from camera 1 to camera 2), |t| = 1
        X1: (3xN) triangulated points in camera 1
    """
    E21 = K.T @ F21 @ K
    R, t, X1 = choose_pose(K, decompose_essential_matrix(E21), x1, x2)
    return pose_matrix(R, t), X1


def project_points(K, T_c_c1, X1):
    # Project 3D points in camera 1 into the camera c, whose pose w.r.t. camera 1 is T_c_c1 -> (2xN) pixels
    x = K @ np.eye(3, 4) @ T_c_c1 @ np.vstack((X1, np.ones((1, X1.shape[1]))))
    return to_pixels(x)
