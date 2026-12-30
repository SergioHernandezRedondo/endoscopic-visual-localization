import sys
import numpy as np

sys.path.insert(0, 'sfm')

from fundamental_matrix import essential_distance

cache = 'results/sfm/cache'

lg = np.load(f'{cache}/features_d4cdb31654a22b2db484.npz')
nn = np.load(f'{cache}/features_0b84ca249c1d3d8763b9.npz')

threshold = 3 / ((727.1851 + 728.5954) / 2)

# Verificar que ambas extracciones son idénticas
for i in range(34):
    assert np.allclose(lg[f'p{i}'], nn[f'p{i}'])
    assert np.allclose(lg[f'v{i}'], nn[f'v{i}'])

print('Keypoints y rayos idénticos')

# Seleccionar pares New-New con suficiente soporte en LightGlue
pairs = []

for i in range(29):
    for j in range(i + 1, 29):
        count = len(lg[f'g{i}_{j}'])

        if count >= 30:
            pairs.append((count, i, j))

pairs.sort(reverse=True)

for _, i, j in pairs[:15]:
    E = lg[f'e{i}_{j}']

    matches = nn[f'm{i}_{j}']

    v1 = nn[f'v{i}'][matches[:, 0]].T
    v2 = nn[f'v{j}'][matches[:, 1]].T

    errors = essential_distance(E, v1, v2)

    original = len(nn[f'g{i}_{j}'])
    corrected = np.count_nonzero(errors < threshold)

    print(f'\nPar {i}, {j}')
    print(f'Raw matches NNDR: {len(matches)}')
    print(f'Inliers LightGlue: {len(lg[f"g{i}_{j}"])}')
    print(f'Inliers NNDR con E propia: {original}')
    print(f'Inliers NNDR con E de LightGlue: {corrected}')
