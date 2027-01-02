"""DUSt3R / MASt3R: full-graph reconstruction of EndoMapper, with CPU or hybrid CPU/GPU global alignment."""
import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from run_vggt import load_calibration, rectify_images, select_images, write_ply

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    'dust3r': 'naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt',
    'mast3r': 'naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric',
}


def release_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def as_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def prepare(args, out, model_id):
    from dust3r.utils.image import load_images
    paths, names = select_images(args.root, 0, 0, None)
    K, D, size = load_calibration(args.root / 'calib.yaml')
    images, masks, K_virtual = rectify_images(paths, K, D, size, args.width, args.height, args.fov)
    files = []
    for name, image in zip(names, images):
        path = out / 'rectified' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
            raise OSError(f'Cannot write {path}')
        files.append(str(path.resolve()))
    imgs = load_images(files, size=args.width, square_ok=True)
    if len(imgs) != len(names) or any(tuple(im['img'].shape[-2:]) != (args.height, args.width) for im in imgs):
        raise ValueError('Unexpected resizing/cropping: use landscape dimensions divisible by 16.')
    # Cache depends on the exact image pixels, order, model and checkpoint ID.
    digest = hashlib.sha256()
    digest.update(json.dumps([names, model_id, args.width, args.height, args.fov]).encode())
    digest.update(images.tobytes())
    cache = out / 'cache' / digest.hexdigest()[:16]
    cache.mkdir(parents=True, exist_ok=True)
    (out / 'input.json').write_text(json.dumps({'images': names, 'K_virtual': K_virtual.tolist(), 'size': [args.width, args.height], 'fov': args.fov, 'cache': str(cache)}, indent=2))
    return names, files, imgs, images, masks, K_virtual, cache


def dust_predictions(pairs, model_id, device, cache):
    from dust3r.inference import inference
    from dust3r.model import AsymmetricCroCo3DStereo
    from tqdm import tqdm
    pred1, pred2 = {'pts3d': [], 'conf': []}, {'pts3d_in_other_view': [], 'conf': []}
    model = None
    inferred = 0
    for a, b in tqdm(pairs, desc='DUSt3R pairs'):
        path = cache / f'{a["idx"]}_{b["idx"]}.pt'
        if path.exists():
            p, q = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        else:
            if model is None:
                model = AsymmetricCroCo3DStereo.from_pretrained(model_id).eval().to(device)
            result = inference([(a, b)], model, device, batch_size=1, verbose=False)
            # Keep only the geometry used by the official global optimizer.
            p = {k: result['pred1'][k][0].detach().cpu().float().contiguous() for k in pred1}
            q = {k: result['pred2'][k][0].detach().cpu().float().contiguous() for k in pred2}
            tmp = path.with_suffix('.tmp')
            torch.save((p, q), tmp)
            tmp.replace(path)
            del result
            inferred += 1
        for k in pred1:
            pred1[k].append(p[k])
        for k in pred2:
            pred2[k].append(q[k])
    del model
    release_cuda()
    # Lists avoid copying the dense predictions or storing a new RGB image for every edge.
    return {'view1': {'idx': [a['idx'] for a, b in pairs]},
            'view2': {'idx': [b['idx'] for a, b in pairs]},
            'pred1': pred1, 'pred2': pred2}, inferred


def optimize_dust(scene, niter, chunk, lr, device='cpu'):
    """Same modular dense loss, accumulating exact gradients over edge chunks."""
    from dust3r.cloud_opt.init_im_poses import init_minimum_spanning_tree
    from dust3r.utils.geometry import geotrf
    from tqdm import trange
    # Do not evaluate the complete dense loss in the MST initialization.
    scene.verbose = False
    print('Initializing DUSt3R with MST (all edges available)', flush=True)
    init_minimum_spanning_tree(scene, niter_PnP=10)
    opt = torch.optim.Adam([p for p in scene.parameters() if p.requires_grad], lr=lr, betas=(0.9, 0.9))
    device = torch.device(device)
    n = len(scene.edges)
    bar = trange(niter, desc=f'DUSt3R global alignment ({device.type})')
    last = None
    for step in bar:
        opt.param_groups[0]['lr'] = 1e-6 + (lr - 1e-6) * (1 + np.cos(np.pi * step/niter)) / 2
        opt.zero_grad(set_to_none=True)
        # Compute the camera/point geometry once. The detached leaves collect
        # all chunk gradients before a single chain-rule backward pass.
        original = (torch.stack(scene.get_pts3d()), scene.get_pw_poses(), scene.get_adaptors())
        # Keep the scene/Adam on CPU. Only derived geometry and the current
        # edge block are on the selected compute device.
        xyz, poses, adapt = [x.detach().to(device).requires_grad_(x.requires_grad) for x in original]
        loss_total = torch.zeros((), device=device)
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            edges = scene.edges[start:stop]
            keys = scene.str_edges[start:stop]
            ii, jj = zip(*edges)
            pi = torch.stack([scene.pred_i[k] for k in keys]).flatten(1, 2).to(device)
            pj = torch.stack([scene.pred_j[k] for k in keys]).flatten(1, 2).to(device)
            wi = scene.conf_trf(torch.stack([scene.conf_i[k] for k in keys]).flatten(1, 2).to(device))
            wj = scene.conf_trf(torch.stack([scene.conf_j[k] for k in keys]).flatten(1, 2).to(device))
            scale = adapt[start:stop, None, :]
            ai = geotrf(poses[start:stop], scale * pi)
            aj = geotrf(poses[start:stop], scale * pj)
            li = scene.dist(xyz[list(ii)].flatten(1, 2), ai, weight=wi)
            lj = scene.dist(xyz[list(jj)].flatten(1, 2), aj, weight=wj)
            loss = (li.mean(dim=1).sum() + lj.mean(dim=1).sum()) / n
            loss.backward()
            loss_total += loss.detach()
        # Synchronize once per iteration, not once per chunk.
        last = float(loss_total)
        if not np.isfinite(last):
            raise RuntimeError(f'Non-finite DUSt3R loss at iteration {step}')
        leaves = (xyz, poses, adapt)
        active = [(o, x.grad.to(o.device)) for o, x in zip(original, leaves) if o.requires_grad and x.grad is not None]
        torch.autograd.backward([o for o, g in active], [g for o, g in active])
        opt.step()
        bar.set_postfix(loss=f'{last:.5g}')
    return last


def run_dust(args, imgs, cache, model_id):
    from dust3r.image_pairs import make_pairs
    from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
    pairs = make_pairs(imgs, scene_graph='complete', prefilter=None, symmetrize=True)
    t = perf_counter()
    output, inferred = dust_predictions(pairs, model_id, args.device, cache)
    inference_s = perf_counter() - t
    peak = torch.cuda.max_memory_allocated()/2**30 if args.device == 'cuda' else None
    t = perf_counter()
    scene = global_aligner(output, device='cpu', mode=GlobalAlignerMode.ModularPointCloudOptimizer, verbose=False)
    del output
    if args.align_device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    loss = optimize_dust(scene, args.niter, args.chunk, args.lr, args.align_device)
    alignment_peak = torch.cuda.max_memory_allocated()/2**30 if args.align_device == 'cuda' else None
    if alignment_peak is not None:
        peak = max(peak or 0, alignment_peak)
    with torch.no_grad():
        result = (as_numpy(scene.get_im_poses()), as_numpy(scene.get_intrinsics()),
                  np.stack([as_numpy(p) for p in scene.get_pts3d()]),
                  np.stack([as_numpy(p) for p in scene.get_depthmaps()]),
                  np.stack([as_numpy(p) for p in scene.im_conf]))
    return result, dict(inference_s=inference_s, global_alignment_s=perf_counter()-t,
                        peak_gpu_GiB=peak, alignment_peak_gpu_GiB=alignment_peak, directed_pairs=len(pairs), newly_inferred=inferred, final_loss=loss)


def run_mast(args, imgs, files, cache, model_id):
    from dust3r.image_pairs import make_pairs
    from mast3r.model import AsymmetricMASt3R
    from mast3r.cloud_opt.sparse_ga import forward_mast3r, convert_dust3r_pairs_naming, sparse_global_alignment
    # MASt3R's symmetric_inference already evaluates both directions.
    pairs = make_pairs(imgs, scene_graph='complete', prefilter=None, symmetrize=False)
    pairs = convert_dust3r_pairs_naming(files, pairs)
    t = perf_counter()
    model = AsymmetricMASt3R.from_pretrained(model_id).eval().to(args.device)
    cached, _ = forward_mast3r(pairs, model, str(cache), device=args.device, subsample=8)
    if len(cached) != len(pairs):
        raise RuntimeError('Incomplete MASt3R pair cache')
    del model, cached
    release_cuda()
    inference_s = perf_counter() - t
    peak = torch.cuda.max_memory_allocated()/2**30 if args.device == 'cuda' else None
    # The official sparse aligner can reuse the complete cache with model=None.
    t = perf_counter()
    scene = sparse_global_alignment(files, pairs, str(cache), None, device='cpu', subsample=8,
                                    niter1=args.niter, niter2=args.niter, opt_depth=True, shared_intrinsics=False)
    with torch.no_grad():
        pts, depth, conf = scene.get_dense_pts3d(clean_depth=False, subsample=8)
        h, w = args.height, args.width
        result = (as_numpy(scene.get_im_poses()), np.stack([as_numpy(k) for k in scene.intrinsics]),
                  np.stack([as_numpy(p).reshape(h, w, 3) for p in pts]),
                  np.stack([as_numpy(p).reshape(h, w) for p in depth]),
                  np.stack([as_numpy(p).reshape(h, w) for p in conf]))
    return result, dict(inference_s=inference_s, global_alignment_s=perf_counter()-t,
                        peak_gpu_GiB=peak, directed_pairs=2*len(pairs))


def export(out, args, model_id, names, images, masks, K_virtual, result, stats):
    T_wc, K_pred, pointmaps, depth, conf = result
    if T_wc.shape != (len(names), 4, 4) or not np.isfinite(T_wc).all() or not np.isfinite(K_pred).all():
        raise RuntimeError('Invalid estimated cameras')
    T_cw = np.linalg.inv(T_wc)
    valid = masks & np.isfinite(pointmaps).all(axis=-1) & np.isfinite(conf) & np.isfinite(depth) & (depth > 0)
    if not valid.any():
        raise RuntimeError('No valid points')
    threshold = float(np.percentile(conf[valid], args.confidence_percentile))
    selected = valid & (conf >= threshold)
    sampled = np.zeros_like(selected)
    sampled[:, ::args.stride, ::args.stride] = selected[:, ::args.stride, ::args.stride]
    ids, y, x = np.where(sampled)
    X, RGB = pointmaps[ids, y, x], images[ids, y, x]
    new = np.array([n.startswith('new/') for n in names])
    write_ply(out / 'points3D.ply', X, RGB)
    write_ply(out / 'points3D_new.ply', X[new[ids]], RGB[new[ids]])
    poses = {n: {'T_wc': w.tolist(), 'T_cw': c.tolist()} for n, w, c in zip(names, T_wc, T_cw)}
    (out / 'poses.json').write_text(json.dumps({'world_frame': 'network_global', 'units': 'not_assumed_metric', 'poses': poses}, indent=2, allow_nan=False))
    np.savez_compressed(out / 'reconstruction.npz', points3D=X, colors=RGB, point_image_ids=ids,
                        image_names=np.array(names), T_wc=T_wc, T_cw=T_cw, K_pred=K_pred,
                        K_virtual=K_virtual, depth=depth, confidence=conf, valid_mask=masks)
    metrics = dict(method=args.method, model=model_id, device=args.device, alignment_device=('hybrid_cpu_cuda' if args.method == 'dust3r' and args.align_device == 'cuda' else 'cpu'),
                   input_new=int(new.sum()), input_old=int((~new).sum()), predicted_poses=len(names),
                   unique_pairs=len(names)*(len(names)-1)//2, points3D=len(X), points3D_new=int(new[ids].sum()),
                   confidence_threshold=threshold, image_names=names, **stats)
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print(json.dumps(metrics, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', required=True, choices=MODELS)
    p.add_argument('--repo', type=Path, default=Path.home() / 'third_party/mast3r')
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--align-device', choices=['cpu', 'cuda'], default='cpu', help='DUSt3R only: CUDA computes loss and gradients by blocks; scene remains on CPU')
    p.add_argument('--model')
    p.add_argument('--output', type=Path)
    p.add_argument('--width', type=int, default=512)
    p.add_argument('--height', type=int, default=384)
    p.add_argument('--fov', type=float, default=100)
    p.add_argument('--niter', type=int, default=300)
    p.add_argument('--chunk', type=int, default=8, help='DUSt3R edges per gradient accumulation chunk, not graph pruning')
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--lr', type=float, default=.01)
    p.add_argument('--confidence-percentile', type=float, default=50)
    p.add_argument('--stride', type=int, default=3)
    a = p.parse_args()
    if a.width <= a.height or min(a.width, a.height) < 16 or a.width % 16 or a.height % 16 or a.width == 224 or min(a.niter, a.chunk, a.threads, a.stride) < 1 or not 0 < a.fov < 180 or not 0 <= a.confidence_percentile <= 100:
        p.error('Use landscape dimensions divisible by 16 (width != 224), positive iterations/chunk/threads/stride, valid FOV and percentile.')
    if a.method == 'mast3r' and a.align_device != 'cpu':
        p.error('--align-device cuda is implemented only for DUSt3R')
    if (a.device == 'cuda' or a.align_device == 'cuda') and not torch.cuda.is_available():
        p.error('CUDA is unavailable')
    repo = a.repo.expanduser().resolve()
    if not (repo / 'mast3r/model.py').is_file() or not (repo / 'dust3r/dust3r/model.py').is_file():
        p.error('Clone the MASt3R repository recursively; --repo must point to it.')
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / 'dust3r'))
    torch.manual_seed(42)
    np.random.seed(42)
    cv2.setRNGSeed(42)
    torch.set_num_threads(a.threads)
    if a.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    model_id = a.model or MODELS[a.method]
    out = a.output or a.root / 'results/learned_geometry' / a.method
    out.mkdir(parents=True, exist_ok=True)
    t = perf_counter()
    names, files, imgs, images, masks, K_virtual, cache = prepare(a, out, model_id)
    preprocess = perf_counter() - t
    print(f'{len(names)} images; {len(names)*(len(names)-1)//2} unique pairs; complete graph', flush=True)
    result, stats = run_dust(a, imgs, cache, model_id) if a.method == 'dust3r' else run_mast(a, imgs, files, cache, model_id)
    stats['preprocessing_s'] = preprocess
    export(out, a, model_id, names, images, masks, K_virtual, result, stats)


if __name__ == '__main__':
    main()
