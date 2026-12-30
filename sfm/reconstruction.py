"""SfM incremental: inicialización de dos vistas, tracks, PnP y BA.
Las poses de trabajo son T_cw (mundo -> cámara), igual que en el lab 4.
"""
from collections import Counter, defaultdict
from itertools import combinations
from copy import copy
import cv2
import numpy as np

from camera import normalized_pixels, project, triangulate
from fundamental_matrix import decompose_essential_matrix, pose_matrix
from bundleAdjustment import bundle_adjustment, refine_pose, deformable_bundle_adjustment, rms_error


def build_tracks(verified, n_new, seed=None):
    """Fusionar matches new-new; prohibir dos keypoints de una imagen en un track."""
    parent, groups = {}, {}

    def root(x):
        if x not in parent:
            parent[x] = x
            groups[x] = {x[0]: x[1]}
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # Procesar primero pares con mayor soporte geométrico.
    for (i, j), matches in sorted(verified.items(), key=lambda item: (item[0] != seed, -len(item[1]))):
        if i >= n_new or j >= n_new:
            continue
        for a, b in matches:
            u, v = root((i, int(a))), root((j, int(b)))
            if u == v or groups[u].keys() & groups[v].keys():
                continue
            if len(groups[u]) < len(groups[v]):
                u, v = v, u
            groups[u].update(groups.pop(v))
            parent[v] = u
    return [g for g in groups.values() if len(g) >= 2]


def triangulate_world(v1, v2, T1, T2):
    # Triangulación por planos del lab 5: T_c1c2 = T_c1w @ T_wc2.
    T_w2 = np.linalg.inv(T2)
    X2 = triangulate(v1, v2, T1 @ T_w2)
    return T_w2[:3, :3] @ X2 + T_w2[:3, 3]


def ray_angle(v1, v2, T1, T2):
    a, b = T1[:3, :3].T @ v1, T2[:3, :3].T @ v2
    return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


def point_error(kb, T, X, xy):
    pred, z = project(kb, T, np.asarray(X).reshape(1, 3))
    if z[0] <= 0 or not np.isfinite(pred).all():
        return np.inf
    return float(np.linalg.norm(pred[0] - xy))


def initialize(pixels, rays, verified, essential, n_new, kb, args):
    """Elegir par con triangulación consistente y paralaje; no solo nº de matches."""
    candidates = [(ij, m) for ij, m in verified.items() if ij[1] < n_new and len(m) >= args.min_seed]
    candidates.sort(key=lambda item: -len(item[1]))
    best = None
    # Se evalúan pares con más inliers primero; límite configurable.
    for (i, j), matches in candidates[:args.seed_candidates]:
        E = essential[i, j]
        if E.shape != (3, 3):
            continue
        # Muestra distribuida de correspondencias para puntuar la hipótesis.
        sample = matches[np.linspace(0, len(matches)-1, min(160, len(matches)), dtype=int)]
        for R, t in decompose_essential_matrix(E):
            T = pose_matrix(R, t)
            valid, angles = 0, []
            for a, b in sample:
                v1, v2 = rays[i][a], rays[j][b]
                angle = ray_angle(v1, v2, np.eye(4), T)
                if angle < args.min_angle or angle > 85:
                    continue
                X = triangulate_world(v1, v2, np.eye(4), T)
                if not np.isfinite(X).all():
                    continue
                if max(point_error(kb, np.eye(4), X, pixels[i][a]), point_error(kb, T, X, pixels[j][b])) <= args.reproj:
                    valid += 1
                    angles.append(angle)
            fraction = valid / len(sample)
            if valid < min(args.min_seed, len(sample)) * 0.5 or fraction < 0.4:
                continue
            score = len(matches) * fraction * min(float(np.median(angles)) / 5., 1.)
            if best is None or score > best[0]:
                best = (score, i, j, T, len(matches), float(np.median(angles)))
    if best is None:
        raise RuntimeError('No se encontró par inicial new-new fiable. Revisar matches, paralaje, --min-seed y --seed-candidates.')
    _, i, j, T, count, angle = best
    print(f'Par inicial: {i}, {j}; {count} inliers 2D–2D, paralaje mediano {angle:.2f}°', flush=True)
    return (i, j), {i: np.eye(4), j: T}


def triangulate_tracks(tracks, poses, points, observations, pixels, rays, kb, args):
    """Triangular tracks no reconstruidos y añadir observaciones compatibles."""
    for pid, X in points.items():
        for i, k in tracks[pid].items():
            if i in poses and point_error(kb, poses[i], X, pixels[i][k]) <= args.reproj:
                observations[pid][i] = k
    eligible = [(pid, [(i, k) for i, k in track.items() if i in poses]) for pid, track in enumerate(tracks) if pid not in points]
    eligible.sort(key=lambda item: -len(item[1]))
    added = 0
    for pid, obs in eligible:
        if len(points) >= args.max_points:
            break
        if len(obs) < 2:
            break
        pairs = [(ray_angle(rays[i][a], rays[j][b], poses[i], poses[j]), i, a, j, b) for (i, a), (j, b) in combinations(obs, 2)]
        pairs.sort(reverse=True)
        best = None
        for angle, i, a, j, b in pairs[:5]:
            if angle < args.min_angle or angle > 85:
                continue
            X = triangulate_world(rays[i][a], rays[j][b], poses[i], poses[j])
            if not np.isfinite(X).all():
                continue
            errors = [(c, k, point_error(kb, poses[c], X, pixels[c][k])) for c, k in obs]
            good = [(c, k, e) for c, k, e in errors if e <= args.reproj]
            if len(good) < 2 or not {i, j}.issubset({c for c, _, _ in good}):
                continue
            score = (len(good), -np.median([e for _, _, e in good]))
            if best is None or score > best[0]:
                best = (score, X, {c: k for c, k, _ in good})
        if best is not None:
            _, points[pid], observations[pid] = best
            added += 1
    return added


def pnp(kb, X, xy, rays, args, loss, iterations=2000):
    """PnP RANSAC en coordenadas normalizadas, refinamiento en píxeles KB."""
    if len(X) < args.min_pnp:
        return None, np.empty(0, dtype=int)
    X = np.ascontiguousarray(X, dtype=np.float64)
    x = normalized_pixels(rays).reshape(-1, 1, 2)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(X, x, np.eye(3), None, reprojectionError=args.reproj / np.mean([kb.K[0, 0], kb.K[1, 1]]), confidence=0.999, flags=cv2.SOLVEPNP_EPNP, iterationsCount=iterations)
    if not ok or inliers is None or len(inliers) < args.min_pnp:
        return None, np.empty(0, dtype=int)
    T = pose_matrix(cv2.Rodrigues(rvec)[0], tvec.ravel())
    idx = inliers.ravel()
    T = refine_pose(kb, T, X[idx], xy[idx], loss, args.loss_scale)
    pred, z = project(kb, T, X)
    idx = np.flatnonzero((z > 0) & (np.linalg.norm(pred-xy, axis=1) <= args.reproj))
    if len(idx) < args.min_pnp:
        return None, idx
    T = refine_pose(kb, T, X[idx], xy[idx], loss, args.loss_scale)
    pred, z = project(kb, T, X)
    idx = np.flatnonzero((z > 0) & (np.linalg.norm(pred-xy, axis=1) <= args.reproj))
    return (T if len(idx) >= args.min_pnp else None), idx


def prune_points(poses, points, observations, pixels, kb, threshold):
    for pid in list(points):
        obs = observations[pid]
        for i, k in list(obs.items()):
            if point_error(kb, poses[i], points[pid], pixels[i][k]) > threshold:
                del obs[i]
        if len(obs) < 2:
            del points[pid], observations[pid]


def reconstruct_new(names, pixels, rays, verified, essential, kb, args, loss):
    n_new = sum(n.startswith('new/') for n in names)
    seed, poses = initialize(pixels, rays, verified, essential, n_new, kb, args)
    tracks = build_tracks(verified, n_new, seed)
    print(f'World frame: {names[seed[0]]}; scale: baseline {names[seed[1]]} = 1', flush=True)
    points, observations = {}, {}
    triangulate_tracks(tracks, poses, points, observations, pixels, rays, kb, args)
    if len(points) < args.min_pnp:
        raise RuntimeError(f'Inicialización insuficiente: {len(points)} puntos triangulados.')
    history = []

    def optimize():
        nonlocal poses, points
        poses, points, stats = bundle_adjustment(poses, points, observations, pixels, kb, seed, loss, args.loss_scale, args.ba_iters)
        history.append(stats)
        prune_points(poses, points, observations, pixels, kb, args.reproj)

    optimize()
    while True:
        # Cámara con más landmarks conocidos. Si falla PnP, se prueba la siguiente.
        candidates = []
        for i in range(n_new):
            if i in poses:
                continue
            pairs = [(pid, tracks[pid][i]) for pid in points if i in tracks[pid]]
            if len(pairs) >= args.min_pnp:
                candidates.append((i, pairs))
        candidates.sort(key=lambda item: -len(item[1]))
        registered = False
        for i, pairs in candidates:
            X = np.array([points[pid] for pid, _ in pairs])
            keys = np.array([k for _, k in pairs])
            T, idx = pnp(kb, X, pixels[i][keys], rays[i][keys], args, loss)
            if T is None:
                continue
            poses[i] = T
            for j in idx:
                pid, key = pairs[j]
                observations[pid][i] = key
            n_added = triangulate_tracks(tracks, poses, points, observations, pixels, rays, kb, args)
            print(f'Registrada {names[i]}: {len(idx)}/{len(pairs)} inliers PnP, +{n_added} puntos ({len(poses)}/{n_new})', flush=True)
            registered = True
            if (len(poses) - 2) % args.ba_every == 0:
                optimize()
            break
        if not registered:
            break
    if len(poses) > 2 and (len(poses)-2) % args.ba_every != 0:
        optimize()
    if not points:
        raise RuntimeError('No quedan puntos fiables después del BA.')
    return seed, poses, points, observations, history


def old_correspondences(old_id, poses, observations, raw, verified):
    """Votos 2D–3D mediante keypoints de las nuevas ya trianguladas.
    No exige E rígida old-new: PnP realiza la verificación posterior.
    """
    lookup = {(i, k): pid for pid, obs in observations.items() for i, k in obs.items()}
    votes, geometric = Counter(), Counter()
    for i in poses:  # todas las nuevas tienen ID menor que las antiguas
        pair = (i, old_id)
        for a, b in raw.get(pair, []):
            pid = lookup.get((i, int(a)))
            if pid is not None:
                votes[int(b), pid] += 1
        for a, b in verified.get(pair, []):
            pid = lookup.get((i, int(a)))
            if pid is not None:
                geometric[int(b), pid] += 1
    # Un landmark por keypoint y un keypoint por landmark.
    ordered = sorted(votes, key=lambda x: (-votes[x], -geometric[x], x))
    used_k, used_p, result = set(), set(), []
    for k, pid in ordered:
        if k not in used_k and pid not in used_p:
            result.append((k, pid)); used_k.add(k); used_p.add(pid)
    return np.array(result, dtype=int).reshape(-1, 2)


def localize_old(names, pixels, rays, raw, verified, poses, points, observations, kb, args, mode):
    old_args = copy(args)
    old_args.reproj = args.old_reproj
    old_args.min_pnp = args.old_min_pnp
    old_poses, info, deformations, old_observations = {}, {}, {}, {}
    loss = 'linear' if mode == 'conventional' else 'huber'
    for i, name in enumerate(names):
        if not name.startswith('old/'):
            continue
        matches = old_correspondences(i, poses, observations, verified, verified)
        keys, ids = matches.T
        X = np.array([points[pid] for pid in ids]).reshape(-1, 3)
        T, idx = pnp(kb, X, pixels[i][keys], rays[i][keys], old_args, loss, iterations=args.old_pnp_iters)
        stats = {'candidates_2d3d': len(X), 'pnp_inliers': len(idx), 'registered': T is not None}
        info[name] = stats
        if T is None:
            print(f'No localizada: {name} ({len(X)} candidatos, {len(idx)} inliers PnP)', flush=True)
            continue
        X, xy, ids, keys = X[idx], pixels[i][keys[idx]], ids[idx], keys[idx]
        pred, _ = project(kb, T, X)
        stats['rigid_rmse_px'] = rms_error(pred - xy)
        old_observations[i] = np.column_stack((ids, keys))
        if mode == 'deformable':
            try:
                T, delta, d_stats = deformable_bundle_adjustment(kb, T, X, xy, args.loss_scale, args.elastic, args.viscous, args.anchor, args.neighbors, args.deform_iters)
                deformations[i] = (ids, delta)
                stats['deformation'] = d_stats
            except ValueError as exc:
                print(f'DBA omitido en {name}: {exc}', flush=True)
                delta = np.zeros_like(X)
                stats['deformation_skipped'] = str(exc)
        else:
            delta = np.zeros_like(X)
        pred, z = project(kb, T, X + delta)
        stats['rmse_px'] = rms_error(pred - xy)
        stats['positive_depth'] = int(np.sum(z > 0))
        rigid_pred, _ = project(kb, T, X)
        stats['rmse_without_deformation_px'] = rms_error(rigid_pred - xy)
        old_poses[i] = T
        print(f'Localizada {name}: {len(idx)} inliers, RMSE {stats["rmse_px"]:.3f} px', flush=True)
    return old_poses, info, deformations, old_observations
