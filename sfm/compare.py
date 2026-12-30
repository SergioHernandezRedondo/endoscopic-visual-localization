"""Resumen de las seis combinaciones; no implica alineación de poses."""
import argparse
import csv
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent.parent)
    args = p.parse_args()
    root = args.root / 'results' / 'sfm'
    root.mkdir(parents=True, exist_ok=True)
    fields = ['new_total', 'old_total', 'registered_new', 'registered_old', 'keypoints', 'raw_matches', 'geometric_inliers', 'points3D', 'map_rmse_px']
    old_fields = ['registered', 'candidates_2d3d', 'pnp_inliers', 'rigid_rmse_px', 'rmse_px', 'rmse_without_deformation_px']
    with open(root / 'comparison.csv', 'w', newline='') as f, open(root / 'comparison_old.csv', 'w', newline='') as g:
        writer, old_writer = csv.writer(f), csv.writer(g)
        writer.writerow(['matcher', 'mode', 'status', *fields, 'mapping_s', 'localization_s', 'max_features'])
        old_writer.writerow(['matcher', 'mode', 'image', *old_fields])
        for matcher in ('sift', 'superpoint'):
            for mode in ('conventional', 'robust', 'deformable'):
                path = root / matcher / mode
                if not (path / 'metrics.json').exists():
                    status = 'failed' if (path / 'failure.json').exists() else 'pending_or_incomplete'
                    writer.writerow([matcher, mode, status, *([''] * (len(fields) + 3))])
                    print(f'{matcher:10} {mode:14} {status}')
                    continue
                m = json.loads((path / 'metrics.json').read_text())
                times = m.get('times_s', {})
                writer.writerow([matcher, mode, 'completed', *[m.get(k, '') for k in fields], times.get('mapping', ''), times.get('localization', ''), m.get('parameters', {}).get('max_features', '')])
                for name, old in m.get('old', {}).items():
                    old_writer.writerow([matcher, mode, name, *[old.get(k, '') for k in old_fields]])
                print(f'{matcher:10} {mode:14} new {m["registered_new"]}/{m["new_total"]} | old {m["registered_old"]}/{m["old_total"]} | RMSE mapa {m["map_rmse_px"]:.3f} px')
    print(f'CSV: {root / "comparison.csv"} y {root / "comparison_old.csv"}')


if __name__ == '__main__':
    main()
