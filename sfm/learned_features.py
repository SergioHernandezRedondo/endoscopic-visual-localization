"""Frontend aprendido: SuperPoint + LightGlue (modelos preentrenados oficiales).
Las coordenadas se conservan en píxeles de la imagen fisheye original.
"""
import cv2
import numpy as np

from camera import pixel_rays
from features import image_mask


class SuperPointLightGlue:
    def __init__(self, max_features, device='cpu', threshold=0.1, use_lightglue=True):
        try:
            import torch
            from lightglue import SuperPoint, LightGlue
        except ImportError as exc:
            raise RuntimeError('Instala PyTorch y LightGlue: consulta sfm/README.md') from exc
        self.torch = torch
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA no disponible para PyTorch. Usa --device cpu')
        self.device = torch.device(device)
        torch.manual_seed(42)
        if device == 'cpu':
            torch.set_num_threads(4)
        self.extractor = SuperPoint(max_num_keypoints=max_features).eval().to(self.device)
        self.matcher = LightGlue(features='superpoint', filter_threshold=threshold).eval().to(self.device) if use_lightglue else None
        method = 'LightGlue' if use_lightglue else '2NNDR'
        print(f'SuperPoint + {method}: {device}', flush=True)

    def extract(self, paths, kb):
        pixels, rays, features = [], [], []
        torch = self.torch
        with torch.inference_mode():
            for path in paths:
                image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if image is None or image.shape[::-1] != kb.size:
                    raise ValueError(f'Imagen ilegible o resolución distinta de calib.yaml: {path}')
                tensor = torch.from_numpy(image).float()[None] / 255.0
                # Sin redimensionamiento: mantener la calibración y las coordenadas originales.
                feat = self.extractor.extract(tensor.to(self.device), resize=None)
                xy = feat['keypoints'][0].cpu().numpy().astype(float)
                v = pixel_rays(kb, xy)
                valid = np.isfinite(v).all(axis=1)
                if len(xy):
                    ij = np.rint(xy).astype(int)
                    x, y = ij[:, 0], ij[:, 1]
                    inside = (x >= 0) & (x < image.shape[1]) & (y >= 0) & (y < image.shape[0])
                    allowed = np.zeros(len(xy), dtype=bool)
                    allowed[inside] = image_mask(image)[y[inside], x[inside]] > 0
                    valid &= allowed
                # Aplicar exactamente la misma selección a puntos y descriptores.
                idx = torch.from_numpy(np.flatnonzero(valid)).to(self.device)
                features.append({'keypoints': feat['keypoints'].index_select(1, idx).cpu(), 'descriptors': feat['descriptors'].index_select(1, idx).cpu(), 'image_size': feat['image_size'].cpu()})
                pixels.append(xy[valid])
                rays.append(v[valid])
                print(f'{path.name}: {valid.sum()} keypoints', flush=True)
        return pixels, rays, features

    def match(self, feat1, feat2):
        if min(feat1['keypoints'].shape[1], feat2['keypoints'].shape[1]) == 0:
            return np.empty((0, 2), dtype=np.int32)
        # Guardamos las features en RAM y solo trasladamos el par actual al dispositivo.
        with self.torch.inference_mode():
            f1 = {k: v.to(self.device) for k, v in feat1.items()}
            f2 = {k: v.to(self.device) for k, v in feat2.items()}
            result = self.matcher({'image0': f1, 'image1': f2})
            matches = result['matches'][0].cpu().numpy().astype(np.int32)
        return matches.reshape(-1, 2)
