"""BA monocular inspirado en los labs 4/5 de Pablo Hormigo Jiménez y Sergio Hernández Redondo:
proyección KB y observaciones parciales.
Todas las matrices T_cw transforman puntos del mundo a la cámara.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from camera import project
from fundamental_matrix import pose_matrix


def pose_to_params6(T):
    # Equivalente a logm + crossMatrixInv del lab 4, más estable numéricamente.
    return np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


def params6_to_pose(p):
    return pose_matrix(Rotation.from_rotvec(p[:3]).as_matrix(), p[3:6])


def rms_error(residuals):
    return float(np.sqrt(np.mean(np.sum(residuals**2, axis=1)))) if len(residuals) else None


def residuals_projection(kb, T, X, xy):
    pred, z = project(kb, T, X)
    # Penalización de profundidad negativa; en una solución válida es cero.
    return np.column_stack((pred - xy, 1000 * np.minimum(z - 1e-6, 0)))


def refine_pose(kb, T, X, xy, loss, scale, max_nfev=100):
    def residual(p):
        return residuals_projection(kb, params6_to_pose(p), X, xy).ravel()
    result = least_squares(residual, pose_to_params6(T), method='trf', loss=loss, f_scale=scale, max_nfev=max_nfev, x_scale='jac')
    return params6_to_pose(result.x)


def bundle_adjustment(poses, points, observations, pixels, kb, seed, loss='linear', scale=2.0, max_nfev=50):
    """BA esparso. observations: {point_id: {image_id: keypoint_id}}.
    Fijamos la primera cámara y la norma de la traslación de la segunda (lab 4).
    """
    camera_ids = list(seed) + [i for i in poses if i not in seed]
    point_ids = sorted(points)
    if len(point_ids) < 8:
        return poses, points, {'before': None, 'after': None, 'nfev': 0}
    X = np.array([points[i] for i in point_ids])

    t0 = poses[seed[1]][:3, 3]
    baseline = np.linalg.norm(t0)
    direction = t0 / baseline
    axis = np.eye(3)[np.argmin(np.abs(direction))]

    u = np.cross(direction, axis); u /= np.linalg.norm(u)
    v = np.cross(direction, u)

    tangent = np.column_stack((u, v))
    camera_slices, blocks = {}, []
    offset = 0
    for i in camera_ids[1:]:
        p = pose_to_params6(poses[i])
        if i == seed[1]:
            p = np.r_[p[:3], 0., 0.]
        camera_slices[i] = slice(offset, offset + len(p))
        offset += len(p)
        blocks.append(p)
    n_camera_params = offset
    initial = np.r_[np.concatenate(blocks), X.ravel()]

    def unpack(p):
        Ts = {seed[0]: poses[seed[0]]}
        for i in camera_ids[1:]:
            a = p[camera_slices[i]]
            if i == seed[1]:
                d = direction + tangent @ a[3:]
                a = np.r_[a[:3], baseline * d / np.linalg.norm(d)]
            Ts[i] = params6_to_pose(a)
        return Ts, p[n_camera_params:].reshape(-1, 3)

    obs = [(i, j, pixels[i][k]) for j, pid in enumerate(point_ids) for i, k in observations[pid].items() if i in poses]
    if not obs:
        return poses, points, {'before': None, 'after': None, 'nfev': 0}
    cams = np.array([i for i, _, _ in obs]); ids = np.array([j for _, j, _ in obs]); xy = np.array([p for _, _, p in obs])
    groups = {i: np.flatnonzero(cams == i) for i in camera_ids}
    pattern = lil_matrix((3 * len(obs), len(initial)), dtype=np.int8)
    for r, (i, j, _) in enumerate(obs):
        if i != seed[0]:
            pattern[3*r:3*r+3, camera_slices[i]] = 1
        pattern[3*r:3*r+3, n_camera_params+3*j:n_camera_params+3*j+3] = 1

    def residual(p):
        Ts, xyz = unpack(p)
        res = np.empty((len(obs), 3))
        for i, rows in groups.items():
            res[rows] = residuals_projection(kb, Ts[i], xyz[ids[rows]], xy[rows])
        return res.ravel()

    before = rms_error(residual(initial).reshape(-1, 3)[:, :2])
    result = least_squares(residual, initial, jac_sparsity=pattern.tocsr(), method='trf', loss=loss, f_scale=scale, x_scale='jac', max_nfev=max_nfev)
    Ts, xyz = unpack(result.x)
    after = rms_error(residual(result.x).reshape(-1, 3)[:, :2])
    print(f'BA ({loss}): RMSE {before:.3f} -> {after:.3f} px ({result.nfev} eval.)', flush=True)
    return Ts, dict(zip(point_ids, xyz)), {'before': before, 'after': after, 'nfev': int(result.nfev), 'converged': bool(result.success), 'observations': len(obs)}


def deformable_bundle_adjustment(kb, T, X, xy, loss_scale=2., elastic=20., viscous=10., anchor=10., neighbors=6, max_nfev=80):
    """Localización deformable simplificada, inspirada en NR-SLAM.
    Mapa nuevo fijo; una deformación delta por landmark observado en la imagen antigua.
    Regularizadores elástico, de suavidad espacial (tipo viscoso) y de anclaje.
    Las distancias se normalizan por una distancia local del mapa (escala arbitraria).
    """
    n = len(X)
    if n < 6:
        raise ValueError('Muy pocas correspondencias 2D–3D')
    k = min(neighbors + 1, n)
    distances, neighbors_idx = cKDTree(X).query(X, k=k)
    edges = np.array(sorted({tuple(sorted((i, int(j)))) for i, row in enumerate(neighbors_idx) for j in row if i != j}), dtype=int).reshape(-1, 2)
    a, b = edges.T
    d0 = np.linalg.norm(X[a] - X[b], axis=1)
    valid = d0 > 1e-8
    a, b, d0 = a[valid], b[valid], d0[valid]
    if not len(d0):
        raise ValueError('Grafo de deformación degenerado')
    unit = max(float(np.median(d0)), 1e-6)
    initial = np.r_[pose_to_params6(T), np.zeros(3*n)]
    # delta se expresa en unidades de la distancia local. Los pesos están en escala de píxeles.
    def residual(p):
        delta = p[6:].reshape(n, 3)
        Y = X + unit * delta
        rep = residuals_projection(kb, params6_to_pose(p[:6]), Y, xy)
        # Huber vectorial solo sobre reproyección 2D. No robustificar los priors.
        norm = np.linalg.norm(rep[:, :2], axis=1)
        weight = np.ones(n)
        big = norm > loss_scale
        weight[big] = np.sqrt((2 * loss_scale * norm[big] - loss_scale**2) / norm[big]**2)
        rep[:, :2] *= weight[:, None]
        elas = np.sqrt(elastic) * (np.linalg.norm(Y[a] - Y[b], axis=1) - d0) / np.sqrt(d0 * unit)
        visc = np.sqrt(viscous) * (delta[a] - delta[b])
        prior = np.sqrt(anchor) * delta
        return np.r_[rep.ravel(), elas, visc.ravel(), prior.ravel()]

    m = len(a)
    pattern = lil_matrix((6*n + 4*m, len(initial)), dtype=np.int8)
    for i in range(n):
        pattern[3*i:3*i+3, :6] = 1
        pattern[3*i:3*i+3, 6+3*i:6+3*i+3] = 1
        pattern[3*n+4*m+3*i:3*n+4*m+3*i+3, 6+3*i:6+3*i+3] = 1
    for i, (j, k) in enumerate(zip(a, b)):
        for q in (j, k):
            pattern[3*n+i, 6+3*q:6+3*q+3] = 1
            pattern[3*n+m+3*i:3*n+m+3*i+3, 6+3*q:6+3*q+3] = 1
    result = least_squares(residual, initial, jac_sparsity=pattern.tocsr(), method='trf', x_scale='jac', max_nfev=max_nfev)
    T_new = params6_to_pose(result.x[:6])
    delta = unit * result.x[6:].reshape(n, 3)
    return T_new, delta, {'nfev': int(result.nfev), 'converged': bool(result.success), 'edges': m, 'graph_scale': unit, 'median_displacement': float(np.median(np.linalg.norm(delta, axis=1))), 'median_displacement_in_graph_units': float(np.median(np.linalg.norm(delta, axis=1)) / unit)}
