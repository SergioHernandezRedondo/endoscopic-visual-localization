from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from sfm.align_colmap import load_sfm, load_colmap, umeyama

dust = load_sfm(Path("results/learned_geometry/dust3r"))
colmap = load_colmap(Path("colmap/results/txt"))

names = sorted(n for n in dust.keys() & colmap.keys() if n.startswith("new/"))

X = np.array([dust[n][:3, 3] for n in names])
Y = np.array([colmap[n][:3, 3] for n in names])

# Alineamiento mediante posiciones (Umeyama)
s, R_pos, t = umeyama(X, Y)

# Alineamiento mediante orientaciones
rotations = np.array([colmap[n][:3, :3] @ dust[n][:3, :3].T for n in names])
R_ori = Rotation.from_matrix(rotations).mean().as_matrix()

difference = Rotation.from_matrix(R_pos.T @ R_ori).magnitude()

print("Diferencia entre rotaciones globales:", np.rad2deg(difference))

for group in ["new/", "old/"]:
    errors = []

    for n in sorted(dust.keys() & colmap.keys()):
        if not n.startswith(group):
            continue

        R = R_ori @ dust[n][:3, :3]
        error = Rotation.from_matrix(colmap[n][:3, :3].T @ R).magnitude()
        errors.append(np.rad2deg(error))

    print(group, "Mean rotation error:", np.mean(errors))

# Diagnóstico de escala con la rotación obtenida
# mediante las orientaciones
Xc = X - X.mean(axis=0)
Yc = Y - Y.mean(axis=0)

scale = np.sum((Xc @ R_ori.T) * Yc) / np.sum(Xc**2)

print("Escala Umeyama:", s)
print("Escala mediante orientaciones:", scale)

for name, A in [('DUSt3R', X), ('COLMAP', Y)]:
    singular = np.linalg.svd(A - A.mean(axis=0), compute_uv=False)

    print(f'\n{name}')
    print('Singular values:', singular)
    print('s2/s1:', singular[1] / singular[0])
    print('s3/s1:', singular[2] / singular[0])

# Error de posición utilizando el alineamiento por orientaciones
t_ori = Y.mean(axis=0) - scale * R_ori @ X.mean(axis=0)
X_aligned = scale * X @ R_ori.T + t_ori

rmse = np.sqrt(np.mean(np.sum((X_aligned - Y)**2, axis=1)))

print('\nRMSE position (orientation alignment):', rmse)

cov = Yc.T @ Xc / len(X)
U, S, Vt = np.linalg.svd(cov)

print("Cross-covariance singular values:", S)
print("s2/s1:", S[1] / S[0])
print("s3/s1:", S[2] / S[0])
print("det(U @ Vt):", np.linalg.det(U @ Vt))
