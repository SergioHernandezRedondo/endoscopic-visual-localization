"""RANSAC del laboratorio 3 (Pablo Hormigo Jiménez y Sergio Hernández),
adaptado a la geometría esencial de cámaras calibradas.
"""
import numpy as np

from fundamental_matrix import estimate_essential_matrix, essential_distance


def iterationsRANSAC(n, P, epsilon, pMinSet, maxIterations=3000):
    p_good_sample = epsilon ** pMinSet
    if p_good_sample >= 1:
        return 1
    if p_good_sample <= 0:
        return maxIterations
    t = np.log(1 - P) / np.log1p(-p_good_sample)
    return max(1, int(min(np.ceil(t), maxIterations)))


def genericRANSAC(x, threshold, P, pMinSet, computeModel, distance, maxIterations=3000, seed=42):
    """Lab 3: sample, estimate, count inliers, update iterations and refit.
    Returns (model, boolean inlier mask); no history is stored.
    """
    n = x.shape[1]
    best_model, best_inliers = None, np.zeros(n, dtype=bool)
    if n < pMinSet:
        return best_model, best_inliers

    rng = np.random.default_rng(seed)
    t = 1 if n == pMinSet else iterationsRANSAC(n, P, 0.1, pMinSet, maxIterations)
    best_score = (pMinSet - 1, -np.inf)
    iterations = 0

    def evaluate(sample):
        try:
            model = computeModel(sample)
            if model is not None and np.isfinite(model).all():
                errors = distance(x, model)
                inliers = np.isfinite(errors) & (errors < threshold)
                score = (int(inliers.sum()), -np.sum(errors[inliers] ** 2))
                return model, inliers, score
        except np.linalg.LinAlgError:
            pass  # Degenerate sample: continue with another one.
        return None, None, None

    while iterations < t:
        sample = rng.choice(n, size=pMinSet, replace=False)
        model, inliers, score = evaluate(x[:, sample])
        iterations += 1
        if model is not None and score > best_score:
            best_model, best_inliers, best_score = model, inliers, score
            t = min(t, iterationsRANSAC(n, P, score[0] / n, pMinSet, maxIterations))

    if best_model is None or best_inliers.sum() < pMinSet:
        return None, np.zeros(n, dtype=bool)

    # Refit with all inliers, retaining only an improved, consistent model.
    for _ in range(2):
        model, inliers, score = evaluate(x[:, best_inliers])
        if model is None or score <= best_score:
            break
        best_model, best_inliers, best_score = model, inliers, score
    return best_model, best_inliers


def essentialRANSAC(v1, v2, threshold, P=0.999, maxIterations=3000, seed=42):
    """Like fundamentalRANSAC from Lab 3, but with 3xN unit rays."""
    matches = np.vstack((v1, v2))

    def computeEssentialMatrix(p):
        return estimate_essential_matrix(p[:3], p[3:])

    def transferError(x, E):
        return essential_distance(E, x[:3], x[3:])

    return genericRANSAC(matches, threshold, P, 8, computeEssentialMatrix, transferError, maxIterations, seed)
