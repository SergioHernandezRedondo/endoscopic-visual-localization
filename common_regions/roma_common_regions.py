"""RoMa: regiones comunes old/new. Ejecutar desde la raíz del proyecto.

Dos inferencias unidireccionales por par, filtros en CPU y máscaras a resolución
original. --sfm permite añadir una ablación con geometría Kannala-Brandt.
"""
import argparse
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


def valid_mask(image):
    # Mismo criterio que sparse_covisibility.py.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = ((gray > 10) & (gray < 245)).astype(np.uint8) * 255
    return cv2.erode(mask, np.ones((5, 5), np.uint8))


def coverage(mask, valid):
    total = np.count_nonzero(valid)
    return 100 * np.count_nonzero(mask) / total if total else None


def overlay(image, mask):
    green = np.zeros_like(image)
    green[:, :, 1] = 255
    result = image.copy()
    result[mask > 0] = cv2.addWeighted(image, 0.6, green, 0.4, 0)[mask > 0]
    return result


def pixel_grid(shape):
    h, w = shape[:2]
    y, x = np.indices((h, w), dtype=np.float32)
    return np.stack((x, y), axis=-1)


def to_pixels(coords, shape):
    # RoMa: [-1,1], align_corners=False. OpenCV: centros en índices enteros.
    h, w = shape[:2]
    return ((coords + 1) * np.array([w / 2, h / 2], dtype=np.float32) - .5).astype(np.float32)


def resize(array, shape, interpolation=cv2.INTER_LINEAR):
    return cv2.resize(array, (shape[1], shape[0]), interpolation=interpolation)


def sample(array, coords, interpolation=cv2.INTER_LINEAR, border=0):
    """Evaluar un mapa de OpenCV en coordenadas (x,y) continuas."""
    coords = np.ascontiguousarray(np.where(np.isfinite(coords), coords, -1), dtype=np.float32)
    return cv2.remap(array, coords[..., 0], coords[..., 1], interpolation,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def inside(coords, shape):
    h, w = shape[:2]
    x, y = coords[..., 0], coords[..., 1]
    eps = 1e-4  # Tolerancia para redondeos float32 en los bordes.
    return np.isfinite(coords).all(axis=-1) & (x >= -eps) & (x <= w - 1 + eps) & (y >= -eps) & (y <= h - 1 + eps)


def dense_match(model, path_a, path_b, device):
    """Devuelve exclusivamente el warp A->B y su certeza, en RAM."""
    import torch

    with torch.inference_mode():
        warp, certainty = model.match(str(path_a), str(path_b), device=device)
        # La API puede conservar una dimensión de batch de tamaño 1.
        if warp.ndim == 4:
            if warp.shape[0] != 1:
                raise ValueError(f'Batch inesperado: {warp.shape}')
            warp, certainty = warp[0], certainty[0]
        if warp.ndim != 3 or warp.shape[-1] != 4 or certainty.shape != warp.shape[:2]:
            raise ValueError(f'Formato RoMa inesperado: {warp.shape}, {certainty.shape}')
        flow = warp[..., 2:].float().cpu().numpy().copy()
        confidence = certainty.float().cpu().numpy().copy()
    return flow, confidence


def filter_direction(flow, confidence, reverse_flow, reverse_confidence, valid_a, valid_b, threshold, fb_threshold):
    """Filtra A->B en la rejilla de salida de RoMa, no en la imagen original.

    La consistencia de ciclo se mide en píxeles de la imagen A original.
    """
    h, w = flow.shape[:2]
    # Coordenadas de origen y destino, en las imágenes fisheye originales.
    grid = pixel_grid((h, w))
    source = (grid + .5) * np.array([valid_a.shape[1] / w, valid_a.shape[0] / h], np.float32) - .5
    destination = to_pixels(flow, valid_b.shape)
    source_ok = sample(valid_a, source, cv2.INTER_NEAREST) > 0
    target_ok = sample(valid_b, destination, cv2.INTER_NEAREST) > 0
    accepted = source_ok & target_ok & inside(destination, valid_b.shape)
    accepted &= np.isfinite(confidence) & (confidence >= threshold)

    # B->A está definido sobre su propia rejilla. Interpolar en W_AB(p).
    q = to_pixels(flow, reverse_flow.shape)
    returned_norm = sample(reverse_flow, q)
    returned = to_pixels(returned_norm, valid_a.shape)
    back_conf = sample(reverse_confidence, q)
    error = np.linalg.norm(returned - source, axis=-1)
    cycle = accepted & inside(q, reverse_flow.shape) & inside(returned, valid_a.shape)
    cycle &= np.isfinite(error) & np.isfinite(back_conf) & (back_conf >= threshold) & (error <= fb_threshold)
    return accepted, cycle, error, source, destination


def original_mask(mask, valid):
    # No dilatamos ni rellenamos huecos sin evidencia de RoMa.
    full = resize(mask.astype(np.uint8) * 255, valid.shape, cv2.INTER_NEAREST_EXACT)
    return cv2.bitwise_and(full, valid)


def load_geometry(root, experiment):
    sys.path.insert(0, str(root / 'sfm'))
    from camera import load_calibration, pixel_rays

    kb = load_calibration(root / 'calib.yaml')
    with open(experiment / 'poses.json') as f:
        poses = {name: np.asarray(p['T_cw'], dtype=float) for name, p in json.load(f)['poses'].items()}
    return kb, poses, pixel_rays


def relative_essential(T_a, T_b):
    # T_a y T_b transforman mundo -> cámara. T_ba transforma A -> B.
    T_ba = T_b @ np.linalg.inv(T_a)
    t = T_ba[:3, 3]
    norm = np.linalg.norm(t)
    if norm < 1e-10:
        return None  # Traslación casi nula: E no es informativa.
    x, y, z = t / norm
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return cross @ T_ba[:3, :3]


def geometric_mask(mask, source, destination, E, kb, pixel_rays, threshold_px):
    """Mismo error angular simétrico que nuestro Essential RANSAC."""
    result = np.zeros_like(mask)
    if not mask.any():
        return result
    v1 = pixel_rays(kb, source[mask])
    v2 = pixel_rays(kb, destination[mask])
    n2, n1 = v1 @ E.T, v2 @ E
    numerator = np.abs(np.sum(v2 * n2, axis=1))
    denominator = np.minimum(np.linalg.norm(n2, axis=1), np.linalg.norm(n1, axis=1))
    threshold = threshold_px / np.mean([kb.K[0, 0], kb.K[1, 1]])
    valid = np.isfinite(numerator) & np.isfinite(denominator) & (denominator > 1e-12)
    result[mask] = valid & (numerator <= denominator * np.sin(threshold))
    return result


def save_mask(folder, name, image, mask):
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / f'{name}_mask.png'), mask)
    cv2.imwrite(str(folder / f'{name}_overlay.jpg'), overlay(image, mask))


def write_csv(path, rows, columns):
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    import torch
    from romatch import roma_outdoor

    root = args.root.resolve()
    image_root = root / 'data' / 'images'
    old = sorted((image_root / 'old').glob('*.png'))
    new = sorted((image_root / 'new').glob('*.png'))
    if not old or not new:
        raise ValueError('Se necesitan PNG en data/images/old y data/images/new')
    paths = old + new
    images = {p: cv2.imread(str(p)) for p in paths}
    if any(im is None for im in images.values()):
        raise ValueError('Hay imágenes ilegibles')
    valid = {p: valid_mask(im) for p, im in images.items()}
    names = {p: p.relative_to(image_root).as_posix() for p in paths}
    geometry = load_geometry(root, args.sfm.resolve()) if args.sfm else None
    if geometry:
        kb, poses, rays = geometry
        if any(im.shape[:2][::-1] != kb.size for im in images.values()):
            raise ValueError('Las imágenes no coinciden con la resolución de calib.yaml')
    modes = ['confidence', 'forward_backward'] + (['geometric'] if geometry else [])
    out = args.out or root / 'results' / 'common_regions' / 'roma'
    out = out.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'{out} ya contiene resultados. Usa otro --out para no mezclarlos.')
    out.mkdir(parents=True, exist_ok=True)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA no disponible. Comprueba la instalación de PyTorch.')
    device = torch.device(args.device)
    torch.set_float32_matmul_precision('highest')
    dtype = torch.float16 if device.type == 'cuda' else torch.float32
    # symmetric=False: calcular A->B y B->A por separado reduce el pico de VRAM.
    model = roma_outdoor(device=device, coarse_res=tuple(args.coarse), upsample_res=tuple(args.upsample),
                         amp_dtype=dtype, symmetric=False, use_custom_corr=False,
                         upsample_preds=not args.no_upsample).eval()
    unions = {mode: {p: np.zeros_like(valid[p]) for p in paths} for mode in modes}
    counts = {mode: {p: 0 for p in paths} for mode in modes}
    rows = {mode: [] for mode in modes}
    pairs = [(a, b) for a in old for b in new]
    if args.limit:
        pairs = pairs[:args.limit]
    start = perf_counter()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    for index, (a, b) in enumerate(pairs, 1):
        t0 = perf_counter()
        ab, ca = dense_match(model, a, b, device)
        ba, cb = dense_match(model, b, a, device)
        # Ambos warps están ya en RAM; nunca se acumulan tensores CUDA por par.
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        inference_time = perf_counter() - t0
        ma, fa, ea, pa, qa = filter_direction(ab, ca, ba, cb, valid[a], valid[b], args.confidence, args.fb_threshold)
        mb, fb, eb, pb, qb = filter_direction(ba, cb, ab, ca, valid[b], valid[a], args.confidence, args.fb_threshold)
        masks = {'confidence': (ma, mb), 'forward_backward': (fa, fb)}
        if geometry and names[a] in poses and names[b] in poses:
            E = relative_essential(poses[names[a]], poses[names[b]])
            if E is not None:
                ga = geometric_mask(fa, pa, qa, E, kb, rays, args.epipolar)
                gb = geometric_mask(fb, pb, qb, E.T, kb, rays, args.epipolar)
                masks['geometric'] = (ga, gb)
        pair_name = f'{a.stem}__{b.stem}'
        # Guardar confianza de RoMa una sola vez (0..255), a resolución original.
        conf_dir = out / 'certainty' / pair_name
        conf_dir.mkdir(parents=True, exist_ok=True)
        for p, confidence, label in ((a, ca, 'old'), (b, cb, 'new')):
            score = np.clip(np.nan_to_num(confidence), 0, 1)
            cv2.imwrite(str(conf_dir / f'{label}_certainty.png'), resize(np.rint(score * 255).astype(np.uint8), valid[p].shape))
        for mode in modes:
            row = dict(old=names[a], new=names[b], status='unregistered_or_degenerate',
                       old_coverage_pct=None, new_coverage_pct=None, old_fb_mean_px=None,
                       new_fb_mean_px=None, inference_s=inference_time)
            if mode in masks:
                mask_a, mask_b = masks[mode]
                m1, m2 = original_mask(mask_a, valid[a]), original_mask(mask_b, valid[b])
                row.update(status='supported' if m1.any() or m2.any() else 'no_support',
                           old_coverage_pct=coverage(m1, valid[a]), new_coverage_pct=coverage(m2, valid[b]))
                for selected, error, key in ((mask_a, ea, 'old_fb_mean_px'), (mask_b, eb, 'new_fb_mean_px')):
                    finite = selected & np.isfinite(error)
                    if finite.any():
                        row[key] = float(error[finite].mean())
                for p, m, label in ((a, m1, 'old'), (b, m2, 'new')):
                    unions[mode][p] |= m
                    counts[mode][p] += 1
                    save_mask(out / mode / 'pairs' / pair_name, label, images[p], m)
            rows[mode].append(row)
        # CSV actualizado tras cada par; los datos parciales sobreviven a una interrupción.
        for mode in modes:
            (out / mode).mkdir(exist_ok=True)
            write_csv(out / mode / 'pairs.csv', rows[mode], list(rows[mode][0]))
        print(f'[{index}/{len(pairs)}] {a.name} / {b.name}: '
              f'FB {coverage(original_mask(fa, valid[a]), valid[a]) or 0:.2f}% old, '
              f'{coverage(original_mask(fb, valid[b]), valid[b]) or 0:.2f}% new | {inference_time:.2f}s', flush=True)
    for mode in modes:
        union_rows = []
        for p in paths:
            n = counts[mode][p]
            union_rows.append(dict(image=names[p], coverage_pct=coverage(unions[mode][p], valid[p]) if n else None, evaluated_pairs=n))
            if n:
                save_mask(out / mode / 'union' / p.parent.name, p.stem, images[p], unions[mode][p])
        write_csv(out / mode / 'union.csv', union_rows, ['image', 'coverage_pct', 'evaluated_pairs'])
    summary = dict(pairs=len(pairs), seconds=perf_counter() - start, device=str(device),
                   coarse=args.coarse, upsample=None if args.no_upsample else args.upsample,
                   confidence=args.confidence, fb_threshold_px=args.fb_threshold,
                   epipolar_threshold_px=args.epipolar, sfm=str(args.sfm) if args.sfm else None,
                   peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30 if device.type == 'cuda' else None,
                   peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30 if device.type == 'cuda' else None)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f'Resultados: {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--coarse', type=int, nargs=2, default=[420, 560], metavar=('H', 'W'))
    parser.add_argument('--upsample', type=int, nargs=2, default=[480, 640], metavar=('H', 'W'))
    parser.add_argument('--no-upsample', action='store_true')
    parser.add_argument('--confidence', type=float, default=.5)
    parser.add_argument('--fb-threshold', type=float, default=10.)
    parser.add_argument('--epipolar', type=float, default=8.)
    parser.add_argument('--sfm', type=Path, help='Directorio SfM con poses.json; activa el filtro geométrico')
    parser.add_argument('--limit', type=int, default=0, help='0 = todos los pares')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if min(args.coarse + args.upsample) <= 0 or any(x % 14 for x in args.coarse):
        parser.error('La resolución coarse debe ser positiva y múltiplo de 14')
    if not 0 < args.confidence <= 1 or min(args.fb_threshold, args.epipolar) <= 0 or args.limit < 0:
        parser.error('Umbrales o límite inválidos')
    try:
        run(args)
    except RuntimeError as exc:
        if 'out of memory' in str(exc).lower():
            raise SystemExit('VRAM insuficiente. Prueba --coarse 336 448 --upsample 384 512 o --no-upsample. Usa otro --out para no mezclar resultados.') from exc
        raise


if __name__ == '__main__':
    main()
