"""Entrada común para los tres experimentos SfM."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from camera import load_calibration, project
from features import load_images, frontend
from reconstruction import reconstruct_new, localize_old
from bundleAdjustment import rms_error


def parse_args(mode):
    p = argparse.ArgumentParser(description=f'SfM monocular Kannala-Brandt: {mode}')
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent.parent, help='Raíz de proyecto_final')
    p.add_argument('--calib', type=Path, default=None, help='Por defecto ROOT/calib.yaml')
    p.add_argument('--matcher', choices=('sift', 'superpoint', 'superpoint_nndr'), default='sift', help='SIFT + 2NNDR, SuperPoint + LightGlue o SuperPoint + 2NNDR')
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='cpu', help='Dispositivo para SuperPoint y LightGlue')
    p.add_argument('--glue-threshold', type=float, default=0.1, help='Confianza mínima LightGlue')
    p.add_argument('--max-features', type=int, default=4096)
    p.add_argument('--contrast', type=float, default=0.01, help='Umbral OpenCV SIFT')
    p.add_argument('--ratio', type=float, default=0.85, help='Lowe ratio test')
    p.add_argument('--sp-max-dist', type=float, default=2., help='Distancia L2 máxima para SuperPoint + 2NNDR (2 = sin filtro adicional)')
    p.add_argument('--epipolar', type=float, default=3., help='Umbral RANSAC, px aproximados')
    p.add_argument('--reproj', type=float, default=5., help='Umbral reproyección fisheye, px')
    p.add_argument('--min-seed', type=int, default=30)
    p.add_argument('--min-pnp', type=int, default=12)
    p.add_argument('--min-angle', type=float, default=1.5, help='Paralaje mínimo, grados')
    p.add_argument('--seed-candidates', type=int, default=30)
    p.add_argument('--max-points', type=int, default=8000)
    p.add_argument('--ba-every', type=int, default=4, help='BA cada N cámaras nuevas')
    p.add_argument('--ba-iters', type=int, default=50, help='Evaluaciones máximas de cada BA')
    p.add_argument('--loss-scale', type=float, default=2., help='Escala Huber en px')
    p.add_argument('--elastic', type=float, default=20.)
    p.add_argument('--viscous', type=float, default=10.)
    p.add_argument('--anchor', type=float, default=10.)
    p.add_argument('--neighbors', type=int, default=6)
    p.add_argument('--deform-iters', type=int, default=80)
    p.add_argument('--no-cache', action='store_true', help='Recalcular extracción y matching')
    p.add_argument('--no-plot', action='store_true')
    p.add_argument('--old-epipolar', type=float, default=8.)
    p.add_argument('--old-ransac-iters', type=int, default=10000)
    p.add_argument('--old-reproj', type=float, default=20.)
    p.add_argument('--old-min-pnp', type=int, default=6)
    p.add_argument('--old-pnp-iters', type=int, default=10000)
    p.add_argument('--guided-matching', action='store_true', help='Guided Matching SIFT o SuperPoint solo new-old')
    p.add_argument('--guided-epipolar', type=float, default=8., help='Umbral angular equivalente en px')
    p.add_argument('--guided-ratio', type=float, default=0.8)
    p.add_argument('--guided-sp-max-dist', type=float, default=0.8, help='Distancia L2 máxima entre descriptores SuperPoint unitarios')
    p.add_argument('--guided-min-inliers', type=int, default=12, help='Soporte mínimo de E para iniciar Guided Matching')
    args = p.parse_args()
    if not (0 < args.guided_sp_max_dist <= 2 and 0 < args.guided_ratio < 1 and args.guided_epipolar > 0 and args.guided_min_inliers >= 8 and min(args.old_epipolar, args.old_reproj) > 0 and min(args.old_ransac_iters, args.old_pnp_iters) > 0 and args.old_min_pnp >= 6):
        p.error('Parámetros guided/old fuera de rango')
    if not (0 < args.sp_max_dist <= 2 and 0 <= args.glue_threshold <= 1 and 0 < args.ratio < 1 and args.min_pnp >= 6 and args.min_seed >= 8 and args.max_points >= args.min_pnp and min(args.max_features, args.ba_every, args.ba_iters, args.seed_candidates, args.deform_iters, args.neighbors) > 0 and min(args.contrast, args.epipolar, args.reproj, args.loss_scale, args.anchor) > 0 and args.elastic >= 0 and args.viscous >= 0 and 0 < args.min_angle < 85):
        p.error('Parámetros fuera de rango (min-pnp >= 6, min-seed >= 8, pesos no negativos, anchor > 0).')
    return args


def write_ply(path, X):
    with open(path, 'w') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {len(X)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n')
        np.savetxt(f, X, fmt='%.8g')


def plot_scene(path, names, poses, old_poses, X, show=False):
    import matplotlib

    if not show:
        matplotlib.use('Agg')

    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(*X.T, s=1, c='gray', alpha=.4, label='New landmarks')
    centers = np.array([np.linalg.inv(T)[:3, 3] for T in (poses | old_poses).values()])
    length = max(np.median(np.linalg.norm(centers - centers[0], axis=1)) * .12, .05)
    for group, color, label in [(poses, 'tab:blue', 'New cameras'), (old_poses, 'tab:orange', 'Old cameras')]:
        for k, (i, T) in enumerate(group.items()):
            Tw = np.linalg.inv(T); c, v = Tw[:3, 3], Tw[:3, 2]
            ax.scatter(*c, color=color, s=22, label=label if k == 0 else None)
            ax.quiver(*c, *v, length=length, color=color, normalize=True)
            if i in old_poses:
                ax.text(*c, Path(names[i]).stem, fontsize=7)
    # Evitar que puntos de gran profundidad oculten las cámaras. No modifica los datos exportados.
    lower, upper = np.percentile(X, [2, 98], axis=0)
    lower = np.minimum(lower, centers.min(axis=0)); upper = np.maximum(upper, centers.max(axis=0))
    mid = (lower + upper) / 2; span = max(float(np.max(upper-lower)) * .55, .1)
    ax.set_xlim(mid[0]-span, mid[0]+span); ax.set_ylim(mid[1]-span, mid[1]+span); ax.set_zlim(mid[2]-span, mid[2]+span)
    ax.set_box_aspect((1, 1, 1)); ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z'); ax.legend()
    ax.set_title('SfM — arbitrary scale (initial baseline = 1)')
    fig.tight_layout()
    fig.savefig(path, dpi=160)

    if show:
        plt.show(block=True)

    plt.close(fig)


def save_results(out, names, pixels, seed, poses, points, observations, old_poses, old_observations, deformations, metrics, args):
    out.mkdir(parents=True, exist_ok=True)
    pids = sorted(points)
    X = np.array([points[pid] for pid in pids])
    all_poses = poses | old_poses
    ids = sorted(all_poses)
    pose_data = {names[i]: {'T_cw': all_poses[i].tolist(), 'T_wc': np.linalg.inv(all_poses[i]).tolist()} for i in ids}
    with open(out / 'poses.json', 'w') as f:
        json.dump({'world_frame': names[seed[0]], 'scale_reference': names[seed[1]], 'baseline': 1.0, 'units': 'arbitrary', 'poses': pose_data}, f, indent=2, allow_nan=False)
    # Observaciones por track, incluidos los inliers de localización (no modifican el mapa).
    records = [(pid, i, k, *pixels[i][k]) for pid, obs in observations.items() for i, k in obs.items()]
    records += [(pid, i, k, *pixels[i][k]) for i, obs in old_observations.items() for pid, k in obs]
    np.savez_compressed(out / 'reconstruction.npz', points3D=X, point_ids=np.array(pids), image_names=np.array(names), registered_ids=np.array(ids), T_cw=np.array([all_poses[i] for i in ids]), T_wc=np.array([np.linalg.inv(all_poses[i]) for i in ids]), observations=np.array(records).reshape(-1, 5), seed=np.array(seed))
    write_ply(out / 'points3D.ply', X)
    if deformations:
        arrays = {}
        for i, (p, delta) in deformations.items():
            arrays[f'point_ids_{i}'] = p; arrays[f'delta_{i}'] = delta
            write_ply(out / f'deformed_{Path(names[i]).stem}.ply', np.array([points[pid] for pid in p]) + delta)
        np.savez_compressed(out / 'deformations.npz', **arrays)
    with open(out / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2, allow_nan=False)
    if not args.no_plot:
        plot_scene(out / 'scene.png', names, poses, old_poses, X)


def run(mode):
    args = parse_args(mode)
    cv2.setRNGSeed(42)
    cv2.setNumThreads(4)
    root = args.root.resolve()
    kb = load_calibration(args.calib or root / 'calib.yaml')
    paths, names = load_images(root / 'data' / 'images')
    out = root / 'results' / 'sfm' / (args.matcher + '_guided' if args.guided_matching else args.matcher) / mode
    out.mkdir(parents=True, exist_ok=True)
    # Eliminar únicamente archivos de resultados propios de ejecuciones anteriores.
    for filename in ('poses.json', 'reconstruction.npz', 'points3D.ply', 'metrics.json', 'scene.png', 'deformations.npz', 'matches.csv', 'failure.json'):
        (out / filename).unlink(missing_ok=True)
    for path in out.glob('deformed_*.ply'):
        path.unlink()
    print(f'SfM {mode} / {args.matcher}: {sum(n.startswith("new/") for n in names)} new, {sum(n.startswith("old/") for n in names)} old', flush=True)
    start = perf_counter()
    pixels, rays, raw, verified, essential = frontend(paths, names, kb, args, root / 'results' / 'sfm' / 'cache')
    frontend_time = perf_counter() - start
    with open(out / 'matches.csv', 'w', newline='') as f:
        writer = csv.writer(f); writer.writerow(['image1', 'image2', 'matches', 'inliers_E'])
        writer.writerows((names[i], names[j], len(raw[i, j]), len(m)) for (i, j), m in verified.items())
    loss = 'linear' if mode == 'conventional' else 'huber'
    # Repetir RNG antes de reconstruir para no depender de si se leyó la caché.
    cv2.setRNGSeed(42)
    start = perf_counter()
    try:
        seed, poses, points, observations, history = reconstruct_new(names, pixels, rays, verified, essential, kb, args, loss)
    except RuntimeError as exc:
        (out / 'failure.json').write_text(json.dumps({'mode': mode, 'error': str(exc)}, indent=2))
        raise SystemExit(f'SfM fallido: {exc}. Consulte {out / "matches.csv"}')
    mapping_time = perf_counter() - start
    start = perf_counter()
    old_poses, old_info, deformations, old_obs = localize_old(names, pixels, rays, raw, verified, poses, points, observations, kb, args, mode)
    localization_time = perf_counter() - start
    errors = []
    for pid, obs in observations.items():
        for i, k in obs.items():
            pred, _ = project(kb, poses[i], points[pid][None, :]); errors.append(pred[0] - pixels[i][k])
    metrics = dict(mode=mode, matcher=args.matcher, new_total=sum(n.startswith('new/') for n in names), old_total=sum(n.startswith('old/') for n in names), registered_new=len(poses), registered_old=len(old_poses), unregistered=[n for i, n in enumerate(names) if i not in poses and i not in old_poses], keypoints=sum(map(len, pixels)), raw_matches=sum(map(len, raw.values())), geometric_inliers=sum(map(len, verified.values())), points3D=len(points), map_observations=len(errors), map_rmse_px=rms_error(np.array(errors)), mean_track_length=len(errors)/len(points), old=old_info, ba_history=history, times_s=dict(frontend_including_cache_read=frontend_time, mapping=mapping_time, localization=localization_time), parameters={k: v for k, v in vars(args).items() if k not in ('root', 'calib')})
    save_results(out, names, pixels, seed, poses, points, observations, old_poses, old_obs, deformations, metrics, args)
    print(f'New: {len(poses)}/{metrics["new_total"]} | Old: {len(old_poses)}/{metrics["old_total"]} | {len(points)} puntos | RMSE mapa {metrics["map_rmse_px"]:.3f} px\nResultados: {out}', flush=True)
    if not old_poses:
        print('AVISO: ninguna cámara antigua localizada. No se ha alcanzado el objetivo de localización.', flush=True)
    return metrics
