"""Prueba reproducible de geometría, tracks, PnP y las tres optimizaciones.
No requiere imágenes reales ni COLMAP. Ejecutar python sfm/test_synthetic.py.
"""
from types import SimpleNamespace
from itertools import combinations

import cv2
import numpy as np

from camera import KannalaBrandt, pixel_rays, project
from features import verify_pair, guide_pair
from guidedMatching import guidedMatching
from fundamental_matrix import pose_matrix, skew_symmetric, matrix_difference, estimate_essential_matrix, essential_distance
from ransac import essentialRANSAC
from reconstruction import reconstruct_new, localize_old


def test_essential(kb):
    rng = np.random.default_rng(7)
    X = rng.uniform([-2., -1.5, 3.], [2., 1.5, 8.], (100, 3))
    R = cv2.Rodrigues(np.array([.03, .12, -.04]))[0]
    t = np.array([-.8, .15, .1])
    Y = X @ R.T + t
    v1 = X / np.linalg.norm(X, axis=1, keepdims=True)
    v2 = Y / np.linalg.norm(Y, axis=1, keepdims=True)
    E_gt = skew_symmetric(t) @ R

    # Eight-point solution, including the minimal (8x9) SVD case.
    for n in (8, len(X)):
        E = estimate_essential_matrix(v1[:n].T, v2[:n].T)
        assert matrix_difference(E, E_gt) < 1e-8
        assert np.max(essential_distance(E, v1[:n].T, v2[:n].T)) < 1e-8
        S = np.linalg.svd(E, compute_uv=False)
        assert np.isclose(S[0], S[1]) and S[2] < 1e-10

    # Noisy rays from the actual fisheye model + 30% false matches.
    p1 = kb.project(X.T)[:2].T + rng.normal(0, .2, (len(X), 2))
    p2 = kb.project(Y.T)[:2].T + rng.normal(0, .2, (len(X), 2))
    v1, v2 = pixel_rays(kb, p1), pixel_rays(kb, p2)
    matches = np.column_stack((np.arange(len(X)), np.arange(len(X)))).astype(np.int32)
    bad = rng.choice(len(X), 30, replace=False)
    matches[bad, 1] = np.roll(bad, 1)
    good = np.ones(len(X), dtype=bool)
    good[bad] = False
    verified, E = verify_pair(v1, v2, matches, kb, 3.)
    assert E.shape == (3, 3) and np.isfinite(E).all()
    assert good[verified[:, 0]].sum() >= 60
    assert (~good[verified[:, 0]]).sum() <= 3
    assert matrix_difference(E, E_gt) < .1
    repeat, E_repeat = verify_pair(v1, v2, matches, kb, 3.)
    assert np.array_equal(repeat, verified) and np.allclose(E_repeat, E)

    # A non-finite ray should not break the verification or leak into inliers.
    v1[0] = np.nan
    filtered, _ = verify_pair(v1, v2, matches, kb, 3.)
    assert len(filtered) >= 55 and not np.any(filtered[:, 0] == 0)

    # Too few matches and geometrically degenerate configurations.
    empty, no_E = verify_pair(v1, v2, matches[:7], kb, 3.)
    assert empty.shape == (0, 2) and no_E.shape == (0, 3)
    duplicate = np.tile([[0.], [0.], [1.]], (1, 10))
    model, mask = essentialRANSAC(duplicate, duplicate, .004, maxIterations=30)
    assert model is None and not mask.any()
    identical = (X[:10] / np.linalg.norm(X[:10], axis=1, keepdims=True)).T
    model, mask = essentialRANSAC(identical, identical, .004, maxIterations=30)
    assert model is None and not mask.any()
    print(f'Essential RANSAC: OK ({good[verified[:, 0]].sum()}/70 true inliers, {(~good[verified[:, 0]]).sum()} false inliers)')



def test_guided(kb):
    rng = np.random.default_rng(71)
    X = rng.uniform([-2., -1.5, 3.], [2., 1.5, 8.], (100, 3))
    R = cv2.Rodrigues(np.array([.03, .12, -.04]))[0]
    t = np.array([-.8, .15, .1])
    Y = X @ R.T + t
    v1 = pixel_rays(kb, kb.project(X.T)[:2].T)
    v2 = pixel_rays(kb, kb.project(Y.T)[:2].T)
    E = skew_symmetric(t) @ R
    # Descriptores sintéticos: mismo descriptor para la correspondencia real.
    d1 = rng.uniform(0., 80., (100, 128)).astype(np.float32)
    d2 = d1 + rng.normal(0., 1., d1.shape).astype(np.float32)
    # Permutar índices en la segunda imagen: no depender de índices iguales.
    perm = rng.permutation(len(v2))
    v2, d2 = v2[perm], d2[perm]
    target = np.argsort(perm)
    seed = np.column_stack((np.arange(20), target[:20])).astype(np.int32)
    combined, added = guidedMatching(v1, d1, v2, d2, E, seed, .012)
    assert len(added) >= 50 and np.all(added[:, 1] == target[added[:, 0]])
    assert len(np.unique(combined[:, 0])) == len(combined)
    assert len(np.unique(combined[:, 1])) == len(combined)
    assert np.array_equal(combined[:len(seed)], seed)
    _, empty = guidedMatching(v1, d1, v2, d2, np.empty((0, 3)), seed, .012)
    assert empty.shape == (0, 2)
    args = SimpleNamespace(guided_min_inliers=12, guided_epipolar=8., guided_ratio=.8, old_epipolar=8., old_ransac_iters=3000)
    # Raw contains a wrong correspondence sharing an endpoint with a guided match.
    raw = np.vstack((seed, [[20, target[21]]])).astype(np.int32)
    augmented, verified, E_refined = guide_pair(v1, d1, v2, d2, raw, seed, E, kb, args)
    assert len(verified) > len(seed) and np.all(verified[:, 1] == target[verified[:, 0]])
    assert set(map(tuple, seed)).issubset(set(map(tuple, verified)))
    assert set(map(tuple, verified)).issubset(set(map(tuple, augmented)))
    assert len(np.unique(augmented[:, 0])) == len(augmented)
    assert len(np.unique(augmented[:, 1])) == len(augmented)
    assert matrix_difference(E_refined, E) < 1e-4
    unchanged = guide_pair(v1, d1, v2, d2, raw, seed[:8], E, kb, args)
    assert np.array_equal(unchanged[1], seed[:8])
    print(f'Guided Matching: OK ({len(seed)} -> {len(verified)} correspondencias correctas)')


def main():
    rng = np.random.default_rng(42)
    cv2.setRNGSeed(42)
    K = np.array([[727.1851, 0, 668.1817], [0, 728.5954, 503.4003], [0, 0, 1]])
    kb = KannalaBrandt(np.array([-.1311029, -.005149247, .001512357, -6.998448e-5]), K)
    test_essential(kb)
    test_guided(kb)
    X = rng.uniform([-1.5, -1.2, 4], [1.5, 1.2, 8], (100, 3))
    cameras = [pose_matrix(cv2.Rodrigues(np.array([0., .02*i, 0.]))[0], np.array([-.55*i, .04*i, .02*i])) for i in range(4)]
    cameras += [pose_matrix(np.eye(3), np.array([-.7, -.1, .2]))]
    names = [f'new/{i}.png' for i in range(4)] + ['old/0.png']
    pixels = []
    for i, T in enumerate(cameras):
        Y = X.copy()
        if i == 4:
            Y[:, 1] += .04 * np.sin(Y[:, 0]*2)
        xy, _ = project(kb, T, Y)
        pixels.append(xy + rng.normal(0, .2, xy.shape))
    rays = [pixel_rays(kb, xy) for xy in pixels]
    # Observaciones parciales: no todos los puntos están en todas las cámaras.
    raw, verified, essential = {}, {}, {}
    for i, j in combinations(range(5), 2):
        indices = np.flatnonzero(rng.random(len(X)) > .2)
        matches = np.column_stack((indices, indices)).astype(np.int32)
        raw[i, j] = matches
        verified[i, j], essential[i, j] = verify_pair(rays[i], rays[j], matches, kb, 3.)
    args = SimpleNamespace(min_seed=20, seed_candidates=20, min_angle=1., reproj=5., max_points=1000, min_pnp=12, loss_scale=2., ba_iters=25, ba_every=2, elastic=20., viscous=10., anchor=10., neighbors=6, deform_iters=40, old_reproj=5., old_min_pnp=12, old_pnp_iters=2000)
    for mode in ('conventional', 'robust', 'deformable'):
        cv2.setRNGSeed(42)
        seed, poses, points, obs, _ = reconstruct_new(names, pixels, rays, verified, essential, kb, args, 'linear' if mode == 'conventional' else 'huber')
        old, info, deformations, _ = localize_old(names, pixels, rays, raw, verified, poses, points, obs, kb, args, mode)
        assert len(poses) == 4 and len(old) == 1 and len(points) > 40, (mode, len(poses), len(old), len(points))
        assert np.allclose(poses[seed[0]], np.eye(4))
        assert np.isclose(np.linalg.norm(poses[seed[1]][:3, 3]), 1.)
        assert info[names[-1]]['rmse_px'] < 5.
        if mode == 'deformable':
            assert deformations and np.isfinite(deformations[4][1]).all()
        print(f'{mode}: OK')


if __name__ == '__main__':
    main()
