import hashlib
import json
from itertools import combinations

import cv2
import numpy as np

from camera import pixel_rays
from ransac import essentialRANSAC
from guidedMatching import guidedMatching
from scipy.spatial import cKDTree

def load_images(root):
    extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
    paths = [p for group in ('new', 'old') for p in sorted((root / group).rglob('*')) if p.is_file() and p.suffix.lower() in extensions]
    names = [p.relative_to(root).as_posix() for p in paths]
    if sum(n.startswith('new/') for n in names) < 2 or not any(n.startswith('old/') for n in names):
        raise ValueError('Se necesitan al menos dos imágenes en data/images/new y una en old')
    return paths, names


def image_mask(image):
    mask = ((image > 10) & (image < 245)).astype(np.uint8) * 255
    return cv2.erode(mask, np.ones((5, 5), np.uint8))


def extract_features(paths, kb, max_features, contrast):
    sift = cv2.SIFT_create(nfeatures=max_features, contrastThreshold=contrast)
    pixels, rays, descriptors = [], [], []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape[::-1] != kb.size:
            raise ValueError(f'Imagen ilegible o resolución distinta de calib.yaml: {path}')

        # Excluir borde negro y reflejos saturados. No modificar la geometría.
        mask = image_mask(image)
        kps, desc = sift.detectAndCompute(image, mask)
        xy = np.array([kp.pt for kp in kps], dtype=float).reshape(-1, 2)
        v = pixel_rays(kb, xy)

        valid = np.isfinite(v).all(axis=1)

        pixels.append(xy[valid])
        rays.append(v[valid])
        descriptors.append(desc[valid] if desc is not None else np.empty((0, 128), np.float32))

        print(f'{path.name}: {valid.sum()} keypoints', flush=True)
    return pixels, rays, descriptors


def match_descriptors(desc1, desc2, ratio, minDist=300):
    if len(desc1) == 0 or len(desc2) < 2:
        return np.empty((0, 2), dtype=np.int32)

    tree = cKDTree(desc2)
    distances, indices = tree.query(desc1, k=2)

    candidates = []
    for i in range(len(desc1)):
        d1, d2 = distances[i]

        if d1 < minDist and d1 < ratio * d2:
            candidates.append((i, indices[i, 0], d1))

    # Garantizar correspondencias uno a uno
    candidates.sort(key=lambda m: m[2])
    used, matches = set(), []

    for i, j, _ in candidates:
        if j not in used:
            matches.append((i, j))
            used.add(j)

    return np.asarray(matches, dtype=np.int32).reshape(-1, 2)


def match_superpoint_nndr(desc1, desc2, ratio, minDist=2.):
    """2NNDR exacto con distancia L2 y asignación uno a uno."""
    # Conservar los índices originales, incluso si hay descriptores inválidos.
    idx1 = np.flatnonzero(np.isfinite(desc1).all(axis=1))
    idx2 = np.flatnonzero(np.isfinite(desc2).all(axis=1))
    if len(idx1) == 0 or len(idx2) < 2:
        return np.empty((0, 2), dtype=np.int32)

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    neighbors = matcher.knnMatch(desc1[idx1], desc2[idx2], k=2)
    candidates = [(idx1[m.queryIdx], idx2[m.trainIdx], m.distance)
                  for m, n in neighbors if m.distance < minDist and m.distance < ratio * n.distance]

    # Si dos puntos eligen el mismo destino, conservar el más cercano.
    used, matches = set(), []
    for i, j, _ in sorted(candidates, key=lambda m: m[2]):
        if j not in used:
            matches.append((i, j))
            used.add(j)
    return np.asarray(matches, dtype=np.int32).reshape(-1, 2)


def verify_pair(v1, v2, matches, kb, threshold, maxIterations=3000):
    """Verificación geométrica con RANSAC propio sobre rayos Kannala-Brandt."""
    empty = (np.empty((0, 2), dtype=np.int32), np.empty((0, 3)))
    if len(matches) < 8:
        return empty
    x1, x2 = v1[matches[:, 0]], v2[matches[:, 1]]
    valid = np.isfinite(x1).all(axis=1) & np.isfinite(x2).all(axis=1)
    x1, x2, matches = x1[valid], x2[valid], matches[valid]

    # Convertir el umbral en píxeles a un ángulo aproximado (radianes).
    threshold_rad = threshold / np.mean([kb.K[0, 0], kb.K[1, 1]])
    E, mask = essentialRANSAC(x1.T, x2.T, threshold_rad, P=0.999, maxIterations=maxIterations)
    if E is None:
        return empty
    return matches[mask], E



def guide_pair(v1, d1, v2, d2, raw, verified, E, kb, args, minDist=300):
    """Ampliar únicamente un par con geometría inicial suficiente."""
    if len(verified) < args.guided_min_inliers:
        return raw, verified, E
    threshold_rad = args.guided_epipolar / np.mean([kb.K[0, 0], kb.K[1, 1]])
    combined, added = guidedMatching(v1, d1, v2, d2, E, verified, threshold_rad, args.guided_ratio, minDist)
    if not len(added):
        return raw, verified, E

    # Reestimar E y no sustituir una geometría válida por otra que pierda
    # sus correspondencias originales. Las nuevas propuestas no son ground truth.
    refined, E_refined = verify_pair(v1, v2, combined, kb, args.old_epipolar, args.old_ransac_iters)
    original = set(map(tuple, verified))
    if len(refined) <= len(verified) or not original.issubset(set(map(tuple, refined))):
        return raw, verified, E

    # Mantener raw como conjunto uno-a-uno que contiene los matches verificados.
    # Los matches guiados válidos tienen prioridad sobre raw no verificados.
    used1, used2 = set(refined[:, 0]), set(refined[:, 1])
    remaining = [(a, b) for a, b in raw if a not in used1 and b not in used2]
    augmented = np.vstack((refined, np.asarray(remaining, dtype=np.int32).reshape(-1, 2)))
    return augmented, refined, E_refined


def frontend(paths, names, kb, args, cache_dir):
    signature = dict(version=3, matcher=args.matcher, files=[(n, p.stat().st_size, p.stat().st_mtime_ns) for p, n in zip(paths, names)], K=kb.K.tolist(), D=kb.D.tolist(), max_features=args.max_features, contrast=args.contrast, ratio=args.ratio, epipolar=args.epipolar)
    if args.matcher == 'superpoint':
        signature.update(device=args.device, filter_threshold=args.glue_threshold)
    elif args.matcher == 'superpoint_nndr':
        signature.update(device=args.device, sp_max_dist=args.sp_max_dist)

    signature.update(old_epipolar=args.old_epipolar, old_ransac_iters=args.old_ransac_iters)

    if args.guided_matching:
        signature.update(guided_version=1, guided_epipolar=args.guided_epipolar, guided_ratio=args.guided_ratio, guided_min_inliers=args.guided_min_inliers)

        if args.matcher != 'sift':
            signature.update(guided_sp_version=1, guided_sp_max_dist=args.guided_sp_max_dist)

    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:20]
    cache = cache_dir / f'features_{key}.npz'
    pairs = [(i, j) for i, j in combinations(range(len(names)), 2) if names[i].startswith('new/') or names[j].startswith('new/')]

    if cache.exists() and not args.no_cache:
        with np.load(cache, allow_pickle=False) as data:
            pixels = [data[f'p{i}'] for i in range(len(names))]
            rays = [data[f'v{i}'] for i in range(len(names))]
            raw = {(i, j): data[f'm{i}_{j}'] for i, j in pairs}
            verified = {(i, j): data[f'g{i}_{j}'] for i, j in pairs}
            essential = {(i, j): data[f'e{i}_{j}'] for i, j in pairs}
        print(f'Frontend cargado: {cache.name}', flush=True)
        return pixels, rays, raw, verified, essential

    if args.matcher == 'sift':
        pixels, rays, descriptors = extract_features(paths, kb, args.max_features, args.contrast)
        match = lambda i, j: match_descriptors(descriptors[i], descriptors[j], args.ratio)
        minDist = 300
    else:
        from learned_features import SuperPointLightGlue
        use_lightglue = args.matcher == 'superpoint'
        backend = SuperPointLightGlue(args.max_features, args.device, args.glue_threshold, use_lightglue=use_lightglue)
        pixels, rays, features = backend.extract(paths, kb)
        if args.guided_matching or not use_lightglue:
            # Reutilizar los descriptores filtrados de SuperPoint, sin modificar
            # los tensores originales que consume LightGlue.
            descriptors = [f['descriptors'][0].cpu().numpy().astype(np.float32, copy=True) for f in features]
            for i, d in enumerate(descriptors):
                norms = np.linalg.norm(d, axis=1, keepdims=True)
                valid = np.isfinite(d).all(axis=1) & np.isfinite(norms[:, 0]) & (norms[:, 0] > 1e-12)
                d[valid] /= norms[valid]
                d[~valid] = np.nan
                assert len(d) == len(rays[i]), 'Descriptores y rayos desalineados'
            minDist = args.guided_sp_max_dist
        if use_lightglue:
            match = lambda i, j: backend.match(features[i], features[j])
        else:
            match = lambda i, j: match_superpoint_nndr(descriptors[i], descriptors[j], args.ratio, args.sp_max_dist)

    raw, verified, essential = {}, {}, {}
    guided_pairs, guided_added = 0, 0
    for k, (i, j) in enumerate(pairs):
        raw[i, j] = match(i, j)
        is_old = names[j].startswith('old/')
        threshold = args.old_epipolar if is_old else args.epipolar
        iterations = args.old_ransac_iters if is_old else 3000

        verified[i, j], essential[i, j] = verify_pair(rays[i], rays[j], raw[i, j], kb, threshold, iterations)

        if args.guided_matching and is_old:
            before = len(verified[i, j])
            raw[i, j], verified[i, j], essential[i, j] = guide_pair(rays[i], descriptors[i], rays[j], descriptors[j], raw[i, j], verified[i, j], essential[i, j], kb, args, minDist)
            gain = len(verified[i, j]) - before
            if gain > 0:
                guided_pairs += 1
                guided_added += gain
                print(f'Guided {names[i]} / {names[j]}: {before} -> {len(verified[i, j])} inliers E (+{gain})', flush=True)

        if (k + 1) % 25 == 0 or k + 1 == len(pairs):
            print(f'Matching: {k+1}/{len(pairs)} pares', flush=True)

    if args.guided_matching:
        print(f'Guided Matching: {guided_pairs} pares mejorados, +{guided_added} inliers E', flush=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    arrays = {f'p{i}': p for i, p in enumerate(pixels)} | {f'v{i}': v for i, v in enumerate(rays)}
    for i, j in pairs:
        arrays.update({f'm{i}_{j}': raw[i, j], f'g{i}_{j}': verified[i, j], f'e{i}_{j}': essential[i, j]})
    np.savez_compressed(cache, **arrays)
    return pixels, rays, raw, verified, essential
