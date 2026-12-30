import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import Delaunay, QhullError


def load_observations(path):
    with np.load(path, allow_pickle=False) as data:
        names = data['image_names'].tolist()
        registered = set(data['registered_ids'].tolist())
        observations = {i: {} for i in range(len(names))}
        for pid, i, _, u, v in data['observations']:
            observations[int(i)][int(pid)] = [u, v]
    return names, registered, observations


def valid_mask(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = ((gray > 10) & (gray < 245)).astype(np.uint8) * 255
    return cv2.erode(mask, np.ones((5, 5), np.uint8))


def triangle_geometry(p):
    edges = np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1)
    a, b = p[1] - p[0], p[2] - p[0]
    area = a[0] * b[1] - a[1] * b[0]  # Doble del área con signo
    return edges.max(), area


def common_masks(p1, p2, valid1, valid2, max_edge, radius):
    m1, m2 = np.zeros_like(valid1), np.zeros_like(valid2)

    # Soporte local, también cuando hay menos de tres puntos.
    for mask, points in ((m1, p1), (m2, p2)):
        for p in points:
            cv2.circle(mask, tuple(np.rint(p).astype(int)), radius, 255, -1)

    triangles = 0
    if len(p1) >= 3:
        try:
            simplices = Delaunay(p1).simplices
        except QhullError:
            simplices = []  # Puntos colineales o degenerados.

        for indices in simplices:
            t1, t2 = p1[indices], p2[indices]
            edge1, area1 = triangle_geometry(t1)
            edge2, area2 = triangle_geometry(t2)
            if max(edge1, edge2) > max_edge:
                continue
            if min(abs(area1), abs(area2)) < 4 or area1 * area2 <= 0:
                continue
            cv2.fillConvexPoly(m1, np.rint(t1).astype(np.int32), 255)
            cv2.fillConvexPoly(m2, np.rint(t2).astype(np.int32), 255)
            triangles += 1

    return cv2.bitwise_and(m1, valid1), cv2.bitwise_and(m2, valid2), triangles


def coverage(mask, valid):
    total = np.count_nonzero(valid)
    return 100 * np.count_nonzero(mask) / total if total else None


def overlay(image, mask):
    green = np.zeros_like(image)
    green[:, :, 1] = 255
    result = image.copy()
    selected = mask > 0
    result[selected] = cv2.addWeighted(image, 0.6, green, 0.4, 0)[selected]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('experiment', type=Path)
    parser.add_argument('--max-edge', type=float, default=160)
    parser.add_argument('--radius', type=int, default=12)
    args = parser.parse_args()
    if args.max_edge <= 0 or args.radius < 1:
        parser.error('max-edge y radius deben ser positivos')

    root = Path(__file__).resolve().parent.parent
    experiment = args.experiment.resolve()
    out = root / 'results' / 'common_regions' / 'sparse' / experiment.parent.name / experiment.name
    out.mkdir(parents=True, exist_ok=True)
    names, registered, obs = load_observations(experiment / 'reconstruction.npz')
    old = [i for i, name in enumerate(names) if name.startswith('old/')]
    new = [i for i, name in enumerate(names) if name.startswith('new/')]
    images = [cv2.imread(str(root / 'data' / 'images' / name)) for name in names]
    if any(im is None for im in images):
        raise ValueError('No se pudieron cargar todas las imágenes')
    valid = [valid_mask(im) for im in images]
    unions = [np.zeros_like(mask) for mask in valid]

    with open(out / 'pairs.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['old', 'new', 'status', 'shared_points', 'triangles', 'old_coverage_pct', 'new_coverage_pct'])
        for i in old:
            for j in new:
                if i not in registered or j not in registered:
                    writer.writerow([names[i], names[j], 'unregistered', '', '', '', ''])
                    continue

                shared = sorted(obs[i].keys() & obs[j].keys())
                p1 = np.array([obs[i][pid] for pid in shared], dtype=float).reshape(-1, 2)
                p2 = np.array([obs[j][pid] for pid in shared], dtype=float).reshape(-1, 2)
                m1, m2, n = common_masks(p1, p2, valid[i], valid[j], args.max_edge, args.radius)
                status = 'supported' if shared else 'no_support'
                writer.writerow([names[i], names[j], status, len(shared), n, coverage(m1, valid[i]), coverage(m2, valid[j])])
                unions[i] = cv2.bitwise_or(unions[i], m1)
                unions[j] = cv2.bitwise_or(unions[j], m2)

                pair = out / 'pairs' / f'{Path(names[i]).stem}__{Path(names[j]).stem}'
                pair.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(pair / 'old_mask.png'), m1)
                cv2.imwrite(str(pair / 'new_mask.png'), m2)
                cv2.imwrite(str(pair / 'old_overlay.jpg'), overlay(images[i], m1))
                cv2.imwrite(str(pair / 'new_overlay.jpg'), overlay(images[j], m2))

    with open(out / 'union.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image', 'coverage_pct'])
        for i, name in enumerate(names):
            value = coverage(unions[i], valid[i]) if i in registered else None
            writer.writerow([name, value])
            if i not in registered:
                continue
            folder = out / 'union' / Path(name).parent
            folder.mkdir(parents=True, exist_ok=True)
            stem = Path(name).stem
            cv2.imwrite(str(folder / f'{stem}_mask.png'), unions[i])
            cv2.imwrite(str(folder / f'{stem}_overlay.jpg'), overlay(images[i], unions[i]))
    print(f'Resultados: {out}')


if __name__ == '__main__':
    main()
