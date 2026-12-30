"""Alinear SfM con COLMAP mediante Umeyama sobre cámaras nuevas comunes.
Ejecutar desde proyecto_final: python sfm/align_colmap.py [directorio_sfm] [--show]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]


def load_colmap(path):
    poses = {}
    with (path / 'images.txt').open() as f:
        for line in f:
            if not line.strip() or line.lstrip().startswith('#'):
                continue
            fields = line.strip().split(maxsplit=9)
            if len(fields) != 10:
                raise ValueError('Cabecera inválida en images.txt')
            qw, qx, qy, qz, tx, ty, tz = map(float, fields[1:8])
            T_cw = np.eye(4)
            T_cw[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            T_cw[:3, 3] = [tx, ty, tz]
            poses[fields[9]] = np.linalg.inv(T_cw)
            next(f, None)  # observaciones 2D (incluso si la línea está vacía)
    return poses


def load_sfm(path):
    data = json.loads((path / 'poses.json').read_text())
    return {name: np.asarray(p['T_wc'], dtype=float) for name, p in data['poses'].items()}


def group(poses, prefix):
    return {name for name in poses if name.startswith(prefix + '/')}


def centers(poses, names):
    return np.array([poses[n][:3, 3] for n in names], dtype=float).reshape(-1, 3)


def umeyama(X, Y):
    """Y ≈ s R X + t. X e Y: N x 3, mismo orden de imágenes."""
    if X.shape != Y.shape or X.ndim != 2 or X.shape[1] != 3 or len(X) < 3:
        raise ValueError('Se necesitan al menos tres centros nuevos comunes.')
    if not (np.isfinite(X).all() and np.isfinite(Y).all()):
        raise ValueError('Centros de cámara no finitos.')
    mx, my = X.mean(axis=0), Y.mean(axis=0)
    Xc, Yc = X - mx, Y - my
    if min(np.linalg.matrix_rank(Xc), np.linalg.matrix_rank(Yc)) < 2:
        raise ValueError('Centros colineales: la rotación no está determinada.')
    cov = Yc.T @ Xc / len(X)
    if np.linalg.matrix_rank(cov) < 2:
        raise ValueError('Covarianza cruzada degenerada.')
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    S[-1, -1] = -1 if np.linalg.det(U @ Vt) < 0 else 1
    R = U @ S @ Vt
    s = np.sum(D * np.diag(S)) / np.mean(np.sum(Xc**2, axis=1))
    if not np.isfinite(s) or s <= 0:
        raise ValueError('Escala Sim(3) inválida.')
    t = my - s * R @ mx
    return s, R, t


def align_poses(poses, s, R, t):
    aligned = {}
    for name, T in poses.items():
        Q = np.eye(4)
        Q[:3, :3] = R @ T[:3, :3]
        Q[:3, 3] = s * R @ T[:3, 3] + t
        aligned[name] = Q
    return aligned


def rms(values):
    return float(np.sqrt(np.mean(np.square(values)))) if len(values) else None


def compare(sfm, colmap):
    # Solo intersección NEW: las OLD nunca intervienen en el ajuste.
    new = sorted(group(sfm, 'new') & group(colmap, 'new'))
    X, Y = centers(sfm, new), centers(colmap, new)
    s, R, t = umeyama(X, Y)
    aligned = align_poses(sfm, s, R, t)
    # Radio de TODAS las cámaras nuevas COLMAP, fijo entre experimentos.
    ref = centers(colmap, sorted(group(colmap, 'new')))
    radius = rms(np.linalg.norm(ref - ref.mean(axis=0), axis=1))
    rows = []
    for name in sorted(sfm.keys() | colmap.keys()):
        both = name in sfm and name in colmap
        row = dict(image=name, group=name.split('/')[0], status='common' if both else ('sfm_only' if name in sfm else 'colmap_only'), used_for_alignment=name in new, position_error=None, position_error_pct=None, rotation_error_deg=None)
        if both:
            P, Q = aligned[name], colmap[name]
            error = float(np.linalg.norm(P[:3, 3] - Q[:3, 3]))
            row.update(position_error=error, position_error_pct=100 * error / radius, rotation_error_deg=float(Rotation.from_matrix(Q[:3, :3].T @ P[:3, :3]).magnitude() * 180 / np.pi))
        rows.append(row)
    stats = dict(scale=float(s), rotation=R.tolist(), translation=t.tolist(), colmap_new_radius=radius)
    warnings = []
    for label, A in [('SfM', X), ('COLMAP', Y)]:
        d = np.linalg.svd(A - A.mean(axis=0), compute_uv=False)
        if d[1] / d[0] < .01:
            warnings.append(f'Trayectoria {label} casi colineal: alineamiento potencialmente inestable.')
    stats['warnings'] = warnings
    for g in ('new', 'old'):
        subset = [r for r in rows if r['group'] == g and r['status'] == 'common']
        stats[g] = dict(sfm_registered=len(group(sfm, g)), colmap_registered=len(group(colmap, g)), common=len(subset), rmse_position=rms([r['position_error'] for r in subset]), rmse_position_pct=rms([r['position_error_pct'] for r in subset]), mean_rotation_deg=float(np.mean([r['rotation_error_deg'] for r in subset])) if subset else None,
                        sfm_only=sorted(group(sfm, g) - group(colmap, g)), colmap_only=sorted(group(colmap, g) - group(sfm, g)))
    return aligned, rows, stats


def load_points(path, colmap=False):
    if colmap:
        with (path / 'points3D.txt').open() as f:
            return np.array([list(map(float, line.split()[1:4])) for line in f if line.strip() and not line.lstrip().startswith('#')]).reshape(-1, 3)
    with np.load(path / 'reconstruction.npz', allow_pickle=False) as data:
        return data['points3D']


def plot_comparison(path, sfm, colmap, stats, clouds, show):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    if clouds:
        for X, color, label in clouds:
            X = X[np.isfinite(X).all(axis=1)]
            ax.scatter(*X.T, s=1, c=color, alpha=.12, label=label)
    all_centers = np.vstack((centers(sfm, sorted(sfm)), centers(colmap, sorted(colmap))))
    length = max(stats['colmap_new_radius'] * .12, 1e-10)
    for method, poses, marker in [('COLMAP', colmap, 'o'), ('SfM', sfm, '^')]:
        for g, color in [('new', 'tab:blue'), ('old', 'tab:orange')]:
            names = sorted(group(poses, g))
            if not names:
                continue
            C = centers(poses, names)
            V = np.array([poses[n][:3, 2] for n in names])
            ax.scatter(*C.T, color=color, marker=marker, s=32, label=f'{method} / {g}')
            ax.quiver(*C.T, *V.T, length=length, color=color, normalize=True, alpha=.65)
            if g == 'old' and method == 'COLMAP':
                for name, c in zip(names, C):
                    ax.text(*c, Path(name).stem, fontsize=8)
    for name in sorted(group(sfm, 'old') & group(colmap, 'old')):
        C = np.vstack((sfm[name][:3, 3], colmap[name][:3, 3]))
        ax.plot(*C.T, color='tab:red', linestyle='--', linewidth=1)
    # Encuadrar las cámaras, no los landmarks lejanos. Todos los datos siguen intactos.
    low, high = all_centers.min(axis=0), all_centers.max(axis=0)
    mid = (low + high) / 2
    span = max((high - low).max() * .65, length * 2)
    ax.set_xlim(mid[0]-span, mid[0]+span)
    ax.set_ylim(mid[1]-span, mid[1]+span)
    ax.set_zlim(mid[2]-span, mid[2]+span)
    ax.set_box_aspect((1, 1, 1))
    ax.set(xlabel='X', ylabel='Y', zlabel='Z', title=f"SfM vs COLMAP — Sim(3) con {stats['new']['common']} cámaras nuevas comunes")
    ax.legend(loc='best', fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    if show:
        plt.show(block=True)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('sfm', type=Path, nargs='?', help='Directorio de un experimento; por defecto, todos los disponibles')
    p.add_argument('--colmap', type=Path, default=ROOT / 'colmap/results/txt', help='Directorio del modelo TXT de COLMAP')
    p.add_argument('--show', action='store_true', help='Abrir ventana interactiva (una por experimento)')
    p.add_argument('--points', action='store_true', help='Superponer también las dos nubes de puntos')
    args = p.parse_args()
    if not args.show:
        import matplotlib
        matplotlib.use('Agg')
    colmap = load_colmap(args.colmap)
    paths = [args.sfm] if args.sfm else sorted(p.parent for p in (ROOT / 'results/sfm').glob('*/*/poses.json'))
    if not paths:
        p.error('No se encontraron experimentos con poses.json.')
    for path in paths:
        try:
            sfm = load_sfm(path)
            aligned, rows, stats = compare(sfm, colmap)
        except (ValueError, KeyError, OSError) as exc:
            print(f'{path}: {exc}')
            continue
        out = path / 'comparison_colmap'
        out.mkdir(exist_ok=True)
        (out / 'alignment.json').write_text(json.dumps(stats, indent=2, allow_nan=False))
        with (out / 'pose_errors.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f'\n{path}')
        for g in ('new', 'old'):
            a = stats[g]
            print(f"{g}: SfM {a['sfm_registered']}, COLMAP {a['colmap_registered']}, comunes {a['common']}")
            if a['common']:
                print(f"  RMSE posición: {a['rmse_position']:.4f} ({a['rmse_position_pct']:.2f} % del radio COLMAP); rotación media: {a['mean_rotation_deg']:.2f}°")
        for r in rows:
            if r['group'] == 'old':
                print(f"  {r['image']}: " + (f"{r['position_error']:.4f} ({r['position_error_pct']:.2f} %), {r['rotation_error_deg']:.2f}°" if r['status'] == 'common' else r['status']))
        for warning in stats['warnings']:
            print('AVISO:', warning)
        clouds = []
        if args.points:
            try:
                s, R, t = stats['scale'], np.array(stats['rotation']), np.array(stats['translation'])
                X = load_points(path)
                clouds = [(load_points(args.colmap, colmap=True), 'gray', 'Landmarks COLMAP'), (s * X @ R.T + t, 'tab:green', 'Landmarks SfM')]
            except (OSError, KeyError, ValueError) as exc:
                print(f'AVISO: no se pudieron cargar las nubes: {exc}')
        plot_comparison(out / 'overlay.png', aligned, colmap, stats, clouds, args.show)
        print(f'Resultados: {out}')


if __name__ == '__main__':
    main()
