"""Compare saved common-region masks on exactly the same image pairs (CPU)."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_pairs(folder):
    df = pd.read_csv(folder / 'pairs.csv').rename(columns={'old_image': 'old', 'new_image': 'new'})
    df = df.set_index(['old', 'new'], verify_integrity=True)
    return df


def read_mask(folder, row, pair, side, valid):
    tag = '__'.join(Path(n).stem for n in pair)
    pair_dir = folder / row['folder'] if 'folder' in row and pd.notna(row['folder']) else folder / 'pairs' / tag
    path = pair_dir / f'{side}_mask.png'
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != valid.shape:
        raise ValueError(f'Missing or invalid mask: {path}')
    return (mask > 0) & valid


def coverage(mask, valid):
    return 100 * mask.sum() / valid.sum() if valid.any() else np.nan


def overlay(image, mask):
    result = image.copy()
    result[mask] = (0.6 * image[mask] + 0.4 * np.array([0, 255, 0])).astype(np.uint8)
    return result


def iou(a, b):
    union = (a | b).sum()
    return (a & b).sum() / union if union else np.nan


def main(root, out):
    base = root / 'results/common_regions'
    folders = {'Sparse': base / 'sparse/sift_guided/robust', 'RoMa confidence': base / 'roma/confidence',
               'RoMa FB': base / 'roma/forward_backward', 'RoMa FB SfM': base / 'roma/geometric',
               'RoMa FB COLMAP': base / 'roma_colmap/geometric'}
    dfs = {method: load_pairs(folder) for method, folder in folders.items()}
    image_root = root / 'data/images'
    names = sorted(p.relative_to(image_root).as_posix() for group in ('old', 'new') for p in (image_root / group).glob('*.png'))
    expected = {(a, b) for a in names if a.startswith('old/') for b in names if b.startswith('new/')}
    evaluated = {m: set(df.dropna(subset=['old_coverage_pct', 'new_coverage_pct']).index) & expected for m, df in dfs.items()}
    common = sorted(set.intersection(*evaluated.values()))
    if not common:
        raise ValueError('No pairs evaluated by every method.')
    print(f'Common evaluated pairs: {len(common)}/{len(expected)}')
    images, valid = {}, {}
    for name in names:
        image = cv2.imread(str(image_root / name))
        if image is None:
            raise ValueError(f'Cannot read {name}')
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        valid[name] = cv2.erode(((gray > 10) & (gray < 245)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        images[name] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    unions = {m: {n: np.zeros_like(valid[n]) for n in names} for m in folders}
    counts = dict.fromkeys(names, 0)
    pair_rows = []
    for pair in common:
        for n in pair:
            counts[n] += 1
        for m, folder in folders.items():
            row = dfs[m].loc[pair]
            for side, n in zip(('old', 'new'), pair):
                mask = read_mask(folder, row, pair, side, valid[n])
                unions[m][n] |= mask
                pair_rows.append(dict(method=m, old=pair[0], new=pair[1], side=side, coverage_pct=coverage(mask, valid[n])))
    out.mkdir(parents=True, exist_ok=True)
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(out / 'pairs_common.csv', index=False)
    rows = []
    for n in names:
        for m in folders:
            rows.append(dict(image=n, group=n.split('/')[0], method=m, common_pairs=counts[n], coverage_pct=coverage(unions[m][n], valid[n]) if counts[n] else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(out / 'union_common.csv', index=False)
    summary = df.groupby(['method', 'group']).coverage_pct.mean().unstack().reindex(folders)
    summary.columns = [f'mean_union_{c}_pct' for c in summary.columns]
    summary['evaluated_pairs_original'] = [len(evaluated[m]) for m in summary.index]
    summary['evaluated_pairs_common'] = len(common)
    summary['pairs_with_support_common'] = [int((pair_df[pair_df.method == m].groupby(['old','new']).coverage_pct.max() > 0).sum()) for m in summary.index]
    summary.to_csv(out / 'summary.csv')
    print(summary.round(2).to_string())
    agreement = [{'image': n, 'iou_sfm_colmap': iou(unions['RoMa FB SfM'][n], unions['RoMa FB COLMAP'][n]) if counts[n] else np.nan} for n in names]
    pd.DataFrame(agreement).to_csv(out / 'agreement.csv', index=False)
    # One figure per original image, including images with unavailable comparisons.
    for n in names:
        fig, axes = plt.subplots(1, len(folders) + 1, figsize=(18, 3.4))
        axes[0].imshow(images[n]); axes[0].set_title('Original')
        for ax, m in zip(axes[1:], folders):
            ax.imshow(overlay(images[n], unions[m][n]) if counts[n] else images[n])
            value = coverage(unions[m][n], valid[n]) if counts[n] else np.nan
            ax.set_title(f'{m}\n{value:.2f}%' if np.isfinite(value) else f'{m}\nN/A')
        for ax in axes:
            ax.axis('off')
        fig.suptitle(f'{n} | {counts[n]} common evaluated pairs')
        fig.tight_layout()
        dest = out / 'visual' / Path(n).with_suffix('.jpg')
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest, dpi=140, bbox_inches='tight'); plt.close(fig)
    print(f'Results: {out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    main(a.root.resolve(), a.out or a.root / 'results/common_regions/comparison')
