import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
from main import plot_scene

path = Path("colmap/results/txt")

names = {}
poses = {}
old_poses = {}

# Cargar los puntos 3D triangulados
X = []

with open(path / "points3D.txt") as f:
    for line in f:
        if line.startswith("#") or not line.strip():
            continue

        values = line.split()
        X.append([float(v) for v in values[1:4]])

X = np.asarray(X).reshape(-1, 3)

# Cargar las poses de las cámaras
with open(path / "images.txt") as f:
    for line in f:
        if line.startswith("#") or not line.strip():
            continue

        values = line.split()

        i = int(values[0])
        qw, qx, qy, qz = map(float, values[1:5])
        t = np.array(values[5:8], dtype=float)
        name = " ".join(values[9:])

        R = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()

        T_cw = np.eye(4)
        T_cw[:3, :3] = R
        T_cw[:3, 3] = t

        names[i] = name

        if name.startswith("old/"):
            old_poses[i] = T_cw
        else:
            poses[i] = T_cw

        # Saltar la línea de observaciones 2D
        next(f, None)

print(f"Puntos 3D: {len(X)}")
print(f"Cámaras nuevas: {len(poses)}")
print(f"Cámaras antiguas: {len(old_poses)}")

plot_scene(path / "scene.png", names, poses, old_poses, X, show=True)
