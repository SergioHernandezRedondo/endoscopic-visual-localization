"""Compare VGGT poses with SfM/COLMAP after Sim(3) alignment on new cameras only."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]


def load_json(path):
    return {n: np.array(p['T_wc'], dtype=float) for n, p in json.loads(path.read_text())['poses'].items()}


def load_colmap(path):
    poses = {}
    with path.open() as f:
        for line in f:
            if not line.strip() or line.startswith('#'):
                continue
            fields = line.strip().split(maxsplit=9)
            if len(fields) != 10:
                raise ValueError('images.txt no válido')
            qw, qx, qy, qz, tx, ty, tz = map(float, fields[1:8])
            T = np.eye(4)
            T[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            T[:3, 3] = [tx, ty, tz]
            poses[fields[9]] = np.linalg.inv(T)
            next(f, None)  # second line contains 2D observations (possibly empty)
    return poses


def sim3(A, B):
    """Find B ~ s R A + t for Nx3 corresponding camera centers (Umeyama)."""
    a, b = A-A.mean(0), B-B.mean(0)
    if len(A)<3 or min(np.linalg.matrix_rank(a), np.linalg.matrix_rank(b))<2:
        raise ValueError('Se requieren al menos 3 centros nuevos comunes no colineales.')
    U, d, Vt = np.linalg.svd(b.T @ a / len(A))
    S = np.eye(3); S[-1,-1] = np.sign(np.linalg.det(U @ Vt))
    R = U @ S @ Vt
    s = np.sum(d*np.diag(S))/np.mean(np.sum(a*a, axis=1))
    if s <= 0 or not np.isfinite(s):
        raise ValueError('Escala Sim(3) no válida.')
    t = B.mean(0)-s*R@A.mean(0)
    return s, R, t


def compare(pred, ref):
    common = sorted(pred.keys() & ref.keys())
    new = [n for n in common if n.startswith('new/')]
    A = np.array([pred[n][:3,3] for n in new]); B = np.array([ref[n][:3,3] for n in new])
    s,R,t = sim3(A,B)
    # Reference scale: RMS radius of shared new camera centers.
    radius = np.sqrt(np.mean(np.sum((B-B.mean(0))**2, axis=1)))
    rows = []
    for n in common:
        P, Q = pred[n], ref[n]
        pos = np.linalg.norm(s*R@P[:3,3]+t-Q[:3,3])
        angle = Rotation.from_matrix(Q[:3,:3].T @ R @ P[:3,:3]).magnitude()*180/np.pi
        rows.append(dict(image=n, group=n.split('/')[0], position=float(pos), position_normalized=float(pos/radius), rotation_deg=float(angle)))
    return rows, {'scale':float(s), 'reference_radius':float(radius), 'new_common':len(new), 'old_common':sum(r['group']=='old' for r in rows), 'new_alignment_rmse':float(np.sqrt(np.mean([r['position']**2 for r in rows if r['group']=='new'])))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--vggt', type=Path, help='poses.json de VGGT')
    p.add_argument('--colmap', type=Path, help='images.txt del modelo COLMAP elegido')
    a = p.parse_args()
    source = a.vggt or a.root/'results/learned_geometry/vggt/poses.json'
    pred = load_json(source)
    references = [(str(f.parent.relative_to(a.root/'results/sfm')), f, load_json) for f in sorted((a.root/'results/sfm').glob('**/poses.json'))]
    col = a.colmap or a.root/'colmap/results/txt/images.txt'
    if col.exists(): references.append(('COLMAP', col, load_colmap))
    rows, summary = [], {}
    for label, path, loader in references:
        try:
            result, stats = compare(pred, loader(path))
            rows.extend({'reference':label, **r} for r in result)
            summary[label] = stats
        except (ValueError, KeyError) as e:
            summary[label] = {'error':str(e)}
    if not references: print('No hay referencias SfM/COLMAP disponibles.')
    out = source.parent
    with (out/'pose_comparison.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['reference','image','group','position','position_normalized','rotation_deg']); writer.writeheader(); writer.writerows(rows)
    (out/'alignment.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
