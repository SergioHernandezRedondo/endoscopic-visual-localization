"""Diagnóstico de localización old: lee mapa y frontend sin reconstruir ni guardar poses."""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from camera import load_calibration, normalized_pixels, project
from fundamental_matrix import pose_matrix
from bundleAdjustment import refine_pose
from reconstruction import old_correspondences


def evaluate(kb, X, xy, rays, threshold, loss):
    if len(X) < 6:
        return '-'
    cv2.setRNGSeed(42)
    x = normalized_pixels(rays).reshape(-1, 1, 2)
    X = np.ascontiguousarray(X, dtype=np.float64)
    f = np.mean([kb.K[0, 0], kb.K[1, 1]])
    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(X, x, np.eye(3), None, iterationsCount=2000, reprojectionError=threshold / f, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
        n = 0 if inliers is None else len(inliers)
        if not ok or n < 6:
            return f'{n}/-'
        idx = inliers.ravel()
        T = pose_matrix(cv2.Rodrigues(rvec)[0], tvec.ravel())
        T = refine_pose(kb, T, X[idx], xy[idx], loss, 2.)
        pred, z = project(kb, T, X)
        good = (z > 0) & (np.linalg.norm(pred - xy, axis=1) <= threshold)
        return f'{n}/{int(good.sum())}'
    except (cv2.error, ValueError, np.linalg.LinAlgError) as exc:
        print(f'  Error numérico en PnP/refinamiento: {str(exc).splitlines()[0]}')
        return 'error'


def main():
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--map', type=Path, default=root / 'results/sfm/sift/conventional/reconstruction.npz')
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--calib', type=Path, default=root / 'calib.yaml')
    p.add_argument('--thresholds', type=float, nargs='+', default=[5., 10., 20.])
    p.add_argument('--loss', choices=['linear', 'huber'], default='linear')
    args = p.parse_args()
    if any(t <= 0 for t in args.thresholds):
        p.error('Los umbrales deben ser positivos')
    kb = load_calibration(args.calib)
    with np.load(args.map, allow_pickle=False) as m:
        names = m['image_names'].tolist()
        poses = {int(i): T for i, T in zip(m['registered_ids'], m['T_cw']) if names[int(i)].startswith('new/')}
        points = dict(zip(m['point_ids'].tolist(), m['points3D']))
        observations = defaultdict(dict)
        for pid, i, k, _, _ in m['observations']:
            if int(i) in poses:
                observations[int(pid)][int(i)] = int(k)
        records = m['observations'].copy()
    old_ids = [i for i, name in enumerate(names) if name.startswith('old/')]
    with np.load(args.cache, allow_pickle=False) as cache:
        pixels = [cache[f'p{i}'] for i in range(len(names))]
        rays = [cache[f'v{i}'] for i in range(len(names))]
        raw = {(i, j): cache[f'm{i}_{j}'] for i in poses for j in old_ids}
        verified = {(i, j): cache[f'g{i}_{j}'] for i in poses for j in old_ids}
    # Comprobar que los keypoints del mapa coinciden con la caché seleccionada.
    for _, i, k, u, v in records:
        if not np.allclose(pixels[int(i)][int(k)], [u, v], rtol=0, atol=1e-5):
            raise ValueError('La caché no corresponde al mapa seleccionado')
    print(f'Mapa: {args.map}\nCache: {args.cache}')
    print('Cada celda: inliers PnP normalizado / inliers KB tras primer refinamiento.')
    print('No se aplica el mínimo de 12 ni se guardan las poses. - = no evaluable.')
    for j in old_ids:
        print(f'\n{names[j]}')
        groups = [('raw global', old_correspondences(j, poses, observations, raw, verified)),
                  ('verified global', old_correspondences(j, poses, observations, verified, verified))]
        per_image = [(i, old_correspondences(j, {i: poses[i]}, observations, verified, verified)) for i in poses]
        per_image.sort(key=lambda entry: -len(entry[1]))
        groups += [(names[i], pairs) for i, pairs in per_image[:3] if len(pairs)]
        print(f'{"Origen":32s} {"N":>5s}' + ''.join(f'{t:>10g}px' for t in args.thresholds))
        for label, pairs in groups:
            keys, ids = pairs.T
            X = np.array([points[pid] for pid in ids]).reshape(-1, 3)
            result = [evaluate(kb, X, pixels[j][keys], rays[j][keys], t, args.loss) for t in args.thresholds]
            print(f'{label:32s} {len(pairs):5d}' + ''.join(f'{v:>12s}' for v in result), flush=True)


if __name__ == '__main__':
    main()
