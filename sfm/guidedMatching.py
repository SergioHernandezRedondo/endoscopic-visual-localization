"""Guided Matching del laboratorio 3, adaptado a rayos Kannala-Brandt."""
import numpy as np


def guidedMatching(rays1, descriptors1, rays2, descriptors2, E, existing_matches, epipolar_threshold, distRatio=0.8, minDist=300):
    """Rayos Nx3 unitarios, umbral en radianes y matches Nx2 (índices).
    Devuelve los matches originales más las propuestas, y solo las propuestas.
    """
    existing_matches = np.asarray(existing_matches, dtype=np.int32).reshape(-1, 2)
    empty = np.empty((0, 2), dtype=np.int32)
    if E.shape != (3, 3) or not np.isfinite(E).all():
        return existing_matches, empty

    used1, used2 = np.zeros(len(rays1), dtype=bool), np.zeros(len(rays2), dtype=bool)
    used1[existing_matches[:, 0]] = True
    used2[existing_matches[:, 1]] = True
    unmatched1 = np.flatnonzero(~used1 & np.isfinite(rays1).all(axis=1))
    unmatched2 = np.flatnonzero(~used2 & np.isfinite(rays2).all(axis=1))
    if len(unmatched1) == 0 or len(unmatched2) < 2:
        return existing_matches, empty

    v2 = rays2[unmatched2]
    # Normales de los planos epipolares en ambas cámaras.
    n2 = rays1[unmatched1] @ E.T
    n1_norm = np.linalg.norm(v2 @ E, axis=1)
    proposals = []
    sin_threshold = np.sin(epipolar_threshold)
    for idx1, normal in zip(unmatched1, n2):
        # Distancia angular simétrica, igual que essential_distance().
        den = np.minimum(np.linalg.norm(normal), n1_norm)
        num = np.abs(np.sum(v2 * normal, axis=1))
        valid = (den > 1e-12) & (num < den * sin_threshold)
        candidates = unmatched2[valid]
        if len(candidates) < 2:
            continue
        distances = np.linalg.norm(descriptors2[candidates] - descriptors1[idx1], axis=1)
        order = np.argsort(distances)[:2]
        d1, d2 = distances[order]
        if d1 < minDist and d1 < distRatio * d2:
            proposals.append((idx1, candidates[order[0]], d1))

    proposals.sort(key=lambda m: m[2])
    new_matches = []
    for i, j, _ in proposals:
        if not used1[i] and not used2[j]:
            new_matches.append((i, j))
            used1[i] = used2[j] = True
    new_matches = np.asarray(new_matches, dtype=np.int32).reshape(-1, 2)
    return np.vstack((existing_matches, new_matches)), new_matches
