import sys
import json
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sfm.align_colmap import load_colmap

path = Path("colmap/results/txt")
poses = load_colmap(path)

data = {
    "poses": {
        name: {
            "T_wc": T.tolist(),
            "T_cw": np.linalg.inv(T).tolist()
        }
        for name, T in poses.items()
    }
}

(path / "poses.json").write_text(json.dumps(data, indent=2))

print(f"Exportadas {len(poses)} poses")
