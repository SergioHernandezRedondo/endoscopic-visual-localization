"""Visualize a saved VGGT reconstruction and optionally align it to SfM or COLMAP."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from compare_poses import load_colmap, load_json, sim3

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--path', type=Path, default=ROOT / 'results/learned_geometry/vggt')
    p.add_argument('--reference', choices=['colmap', 'sfm'])
    p.add_argument('--sfm', type=Path, default=ROOT / 'results/sfm/sift_guided/robust')
    p.add_argument('--new-only', action='store_true', help='Show only points from new images (all cameras are shown).')
    p.add_argument('--max-points', type=int, default=150000)
    p.add_argument('--no-show', action='store_true')
    a = p.parse_args()
    if a.max_points < 1:
        p.error('--max-points must be positive')

    with np.load(a.path / 'reconstruction.npz') as data:
        names = data['image_names'].astype(str)
        X, rgb = data['points3D'], data['colors']
        poses = dict(zip(names, data['T_wc']))
        if a.new_only:
            keep = np.char.startswith(names, 'new/')[data['point_image_ids']]
            X, rgb = X[keep], rgb[keep]

    valid = np.isfinite(X).all(axis=1)
    X, rgb = X[valid], rgb[valid]
    if len(X) > a.max_points:
        ids = np.random.default_rng(42).choice(len(X), a.max_points, replace=False)
        X, rgb = X[ids], rgb[ids]

    ref = {}
    if a.reference:
        ref = load_colmap(ROOT / 'colmap/results/txt/images.txt') if a.reference == 'colmap' else load_json(a.sfm / 'poses.json')
        ref = {n: ref[n] for n in poses if n in ref}
        new = [n for n in ref if n.startswith('new/')]
        s, R, t = sim3(np.array([poses[n][:3, 3] for n in new]), np.array([ref[n][:3, 3] for n in new]))
        X = s * X @ R.T + t
        for T in poses.values():
            T[:3, 3] = s * R @ T[:3, 3] + t
            T[:3, :3] = R @ T[:3, :3]

    centers = np.array([T[:3, 3] for T in poses.values()])
    all_centers = np.vstack([centers, np.array([T[:3, 3] for T in ref.values()])]) if ref else centers
    length = max(np.linalg.norm(np.ptp(centers, axis=0)) * .055, 1e-6)
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection='3d')
    if len(X):
        ax.scatter(*X.T, c=np.clip(rgb.astype(float) / 255, 0, 1), s=1, alpha=.35, depthshade=False)

    colors = {'new': 'tab:blue', 'old': 'tab:orange'}
    for n, T in poses.items():
        c, v = T[:3, 3], T[:3, 2]
        color = colors[n.split('/')[0]]
        ax.scatter(*c, c=color, s=30, depthshade=False)
        ax.quiver(*c, *v, length=length, color=color, normalize=True)
        if n.startswith('old/'):
            ax.text(*c, Path(n).stem, color=color, fontsize=8)
        if n in ref:
            q, w = ref[n][:3, 3], ref[n][:3, 2]
            ax.scatter(*q, facecolors='none', edgecolors=color, s=48, marker='s', depthshade=False)
            ax.quiver(*q, *w, length=length, color=color, normalize=True, alpha=.4)
            if n.startswith('old/'):
                ax.plot(*np.stack([c, q]).T, color=color, linestyle='--', alpha=.7)

    lower, upper = all_centers.min(0), all_centers.max(0)
    if len(X):
        lower = np.minimum(lower, np.percentile(X, 2, axis=0))
        upper = np.maximum(upper, np.percentile(X, 98, axis=0))
    mid = (lower + upper) / 2
    span = max(np.max(upper - lower) * .55, 1e-6)
    ax.set_xlim(mid[0]-span, mid[0]+span)
    ax.set_ylim(mid[1]-span, mid[1]+span)
    ax.set_zlim(mid[2]-span, mid[2]+span)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    labels = [Line2D([], [], marker='o', color=color, linestyle='none', label=f'VGGT {group}') for group, color in colors.items()]
    if ref:
        labels.append(Line2D([], [], marker='s', markerfacecolor='none', color='gray', linestyle='none', label=f'Reference: {a.reference.upper()}'))
    ax.legend(handles=labels)
    ax.set_title('VGGT — arbitrary scale' + (f' — aligned to {a.reference.upper()}' if ref else ''))
    fig.tight_layout()
    output = a.path / ('scene' + ('_new_points' if a.new_only else '') + (f'_vs_{a.reference}' if ref else '') + '.png')
    fig.savefig(output, dpi=160)
    print(f'Saved {output}')
    if not a.no_show:
        plt.show()
    plt.close(fig)


if __name__ == '__main__':
    main()
