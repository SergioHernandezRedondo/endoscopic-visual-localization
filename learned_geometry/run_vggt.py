import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_calibration(path):
    values = {}
    for line in path.read_text().splitlines():
        if line.startswith('Camera.') and ':' in line:
            key, value = line.split(':', 1)
            values[key] = value.split('#')[0].strip()
    get = lambda key: float(values['Camera.' + key])
    K = np.array([[get('fx'), 0, get('cx')], [0, get('fy'), get('cy')], [0, 0, 1]])
    D = np.array([get(f'k{i}') for i in range(1, 5)])
    return K, D, (int(get('width')), int(get('height')))


def rectify_images(paths, K, D, size, width, height, fov):
    # Pure change of projection, not of camera orientation or position.
    f = width / (2 * np.tan(np.deg2rad(fov / 2)))
    K_virtual = np.array([[f, 0, width/2], [0, f, height/2], [0, 0, 1]])
    mx, my = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), K_virtual, (width, height), cv2.CV_32FC1)
    valid = (mx >= 0) & (my >= 0) & (mx < size[0]-1) & (my < size[1]-1)
    images, masks = [], []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != size[::-1]:
            raise ValueError(f'Imagen ilegible o tamaño distinto de la calibración: {path}')
        rgb = cv2.cvtColor(cv2.remap(image, mx, my, cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        images.append(rgb)
        masks.append(valid & (rgb.max(axis=-1) > 10))
    return np.stack(images), np.stack(masks), K_virtual


def select_images(root, count, start, old_names, new_names=None):
    base = root / 'data/images'
    def group(name):
        return sorted(p for p in (base / name).iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg'))
    new, old = group('new'), group('old')
    def select(group_paths, requested):
        table = {p.name: p for p in group_paths}
        return [table[n] for n in dict.fromkeys(requested)] if requested else group_paths
    new = select(new, new_names) if new_names else (new[start:] if count == 0 else new[start:start+count])
    old = select(old, old_names)
    if len(new) < 3 or not old:
        raise ValueError('Se necesitan al menos tres imágenes nuevas y una antigua.')
    paths = new + old
    return paths, [p.relative_to(base).as_posix() for p in paths]


def predict(images, device, model_id):
    import torch
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA no disponible en este entorno PyTorch.')
    dtype = torch.bfloat16 if device == 'cuda' and torch.cuda.is_bf16_supported() else torch.float16
    print(f'Cargando {model_id} en {device}', flush=True)
    model = VGGT.from_pretrained(model_id).eval().to(device)
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float().div(255).to(device)[None]
    if device == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t = perf_counter()
    with torch.inference_mode():
        with torch.autocast('cuda', dtype=dtype) if device == 'cuda' else nullcontext():
            tokens, idx = model.aggregator(x)
            enc = model.camera_head(tokens)[-1]
            extrinsic, intrinsic = pose_encoding_to_extri_intri(enc, x.shape[-2:])
            depth, confidence = model.depth_head(tokens, x, idx)
        E, K, D, C = [v[0].float().cpu().numpy() for v in (extrinsic, intrinsic, depth, confidence)]
    elapsed = perf_counter() - t
    peak = torch.cuda.max_memory_allocated()/2**30 if device == 'cuda' else None
    return E, K, D[..., 0], C, elapsed, peak, device


def point_cloud(depth, confidence, masks, images, T_cw, K, percentile, stride):
    # Use the network's predicted intrinsics, consistent with its predicted depth.
    valid = masks & np.isfinite(depth) & (depth > 0) & np.isfinite(confidence)
    if not valid.any():
        raise RuntimeError('No hay profundidad válida.')
    threshold = float(np.percentile(confidence[valid], percentile))
    X, RGB, ids = [], [], []
    for i, d in enumerate(depth):
        mask = valid[i] & (confidence[i] >= threshold)
        y, x = np.where(mask[::stride, ::stride]); y, x = y*stride, x*stride
        uv = np.stack((x, y, np.ones_like(x)), axis=0)
        cam = (np.linalg.inv(K[i]) @ uv * d[y, x]).T
        R, t = T_cw[i, :3, :3], T_cw[i, :3, 3]
        X.append((cam-t) @ R); RGB.append(images[i, y, x]); ids.append(np.full(len(x), i))
    return np.concatenate(X), np.concatenate(RGB), np.concatenate(ids), threshold


def write_ply(path, points, colors):
    with path.open('w') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        np.savetxt(f, np.column_stack((points, colors)), fmt=['%.7g']*3+['%d']*3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--model', default='facebook/VGGT-1B')
    p.add_argument('--new-count', type=int, default=10, help='0 = todas')
    p.add_argument('--new-start', type=int, default=0)
    p.add_argument('--new', nargs='+', help='Nombres exactos de imágenes nuevas; sustituye count/start')
    p.add_argument('--old', nargs='+', help='Nombres exactos de imágenes antiguas; por defecto todas')
    p.add_argument('--width', type=int, default=518)
    p.add_argument('--height', type=int, default=392)
    p.add_argument('--fov', type=float, default=100, help='FOV horizontal de la cámara virtual')
    p.add_argument('--confidence-percentile', type=float, default=50)
    p.add_argument('--stride', type=int, default=3)
    p.add_argument('--output', type=Path, help='Directorio de salida alternativo')
    p.add_argument('--prepare-only', action='store_true', help='Solo rectificar; no descargar ni ejecutar VGGT')
    a = p.parse_args()
    if min(a.width, a.height) <= 0 or a.width%14 or a.height%14 or not 0 < a.fov < 180 or a.stride < 1 or not 0 <= a.confidence_percentile <= 100 or min(a.new_start, a.new_count) < 0:
        p.error('Resolución positiva múltiplo de 14, FOV entre 0 y 180, stride positivo y percentil 0–100.')
    root = a.root.resolve()
    out = a.output or root / 'results/learned_geometry/vggt'
    out.mkdir(parents=True, exist_ok=True)
    paths, names = select_images(root, a.new_count, a.new_start, a.old, a.new)
    K, D, size = load_calibration(root / 'calib.yaml')
    start = perf_counter()
    images, masks, K_virtual = rectify_images(paths, K, D, size, a.width, a.height, a.fov)
    preprocess = perf_counter()-start
    for name, image in zip(names, images):
        path = out / 'rectified' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    (out/'input.json').write_text(json.dumps({'images': names, 'K_virtual': K_virtual.tolist(), 'size': [a.width, a.height], 'fov': a.fov}, indent=2))
    print(f'{len(names)} imágenes: {names}', flush=True)
    if a.prepare_only:
        return
    E, K_pred, depth, conf, elapsed, peak, device = predict(images, a.device, a.model)
    T_cw = np.repeat(np.eye(4)[None], len(names), axis=0)
    T_cw[:, :3] = E
    if not np.isfinite(T_cw).all() or not np.isfinite(K_pred).all():
        raise RuntimeError('VGGT ha devuelto cámaras no finitas.')
    T_wc = np.linalg.inv(T_cw)
    X, rgb, ids, threshold = point_cloud(depth, conf, masks, images, T_cw, K_pred, a.confidence_percentile, a.stride)
    new = np.array([n.startswith('new/') for n in names])
    # Save the new-only cloud separately from the joint prediction.
    write_ply(out/'points3D.ply', X, rgb)
    write_ply(out/'points3D_new.ply', X[new[ids]], rgb[new[ids]])
    poses = {n: {'T_cw': t.tolist(), 'T_wc': w.tolist()} for n, t, w in zip(names, T_cw, T_wc)}
    (out/'poses.json').write_text(json.dumps({'world_frame': names[0], 'units': 'arbitrary', 'poses': poses}, indent=2, allow_nan=False))
    np.savez_compressed(out/'reconstruction.npz', image_names=np.array(names), T_cw=T_cw, T_wc=T_wc, K_pred=K_pred, K_virtual=K_virtual, depth=depth, confidence=conf, valid_mask=masks, points3D=X, colors=rgb, point_image_ids=ids)
    metrics = dict(method='VGGT', model=a.model, device=device, input_new=int(new.sum()), input_old=int((~new).sum()), predicted_poses=len(names), points3D=len(X), points3D_new=int(new[ids].sum()), confidence_threshold=threshold, inference_s=elapsed, preprocessing_s=preprocess, peak_gpu_GiB=peak, image_names=names)
    (out/'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
