import sys
import numpy as np
from pathlib import Path
from main import plot_scene

path = Path(sys.argv[1])
data = np.load(path / 'reconstruction.npz')

names = data['image_names']
X = data['points3D']

poses = {}
old_poses = {}

for i, T in zip(data['registered_ids'], data['T_cw']):
    if names[i].startswith('new/'):
        poses[i] = T
    else:
        old_poses[i] = T

plot_scene(path / 'scene.png', names, poses, old_poses, X, show=True)