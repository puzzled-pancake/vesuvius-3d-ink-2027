"""Zero-C++ (`vc_reader`-free) blind holdout validator bundle for Colab H100/A100 training.

Contains ONLY the untouched holdout evaluation regions (`PHerc0841 w00` 113keV human GT +
`PHerc0343` 116keV Greek text). NEVER used for training.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


class BundledBlindValidator:
    """Drop-in replacement for BlindPHerc0841Validator / BlindPHerc0343Validator with ZERO C++ deps."""

    def __init__(self, bundle_path: str | Path, key: str) -> None:
        d = np.load(bundle_path)
        self.enabled = True
        self.bbox = tuple(int(x) for x in d[f"{key}_bbox"])
        self.raw_vol = d[f"{key}_raw_vol"]
        self.pts_xyz = d[f"{key}_pts_xyz"].astype(np.float32)
        self.normals_xyz = d[f"{key}_normals_xyz"].astype(np.float32)
        self.eval_mask = d[f"{key}_eval_mask"].astype(bool)
        if f"{key}_gt" in d.files:
            self.gt = d[f"{key}_gt"].astype(bool)
        if f"{key}_ref" in d.files:
            self.ref = d[f"{key}_ref"].astype(np.float32)

    def _sample(self, vol_DHW: np.ndarray, offsets: tuple[float, ...]) -> np.ndarray:
        z0, y0, x0 = self.bbox[:3]
        D, H, W = vol_DHW.shape
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        vt = torch.from_numpy(vol_DHW.astype(np.float32))[None, None].to(dev)
        acc = None
        for d in offsets:
            q = self.pts_xyz + d * self.normals_xyz
            qx = 2.0 * (q[..., 0] - x0) / (W - 1.0) - 1.0
            qy = 2.0 * (q[..., 1] - y0) / (H - 1.0) - 1.0
            qz = 2.0 * (q[..., 2] - z0) / (D - 1.0) - 1.0
            grid = torch.from_numpy(np.stack([qx, qy, qz], axis=-1).astype(np.float32))[None, None].to(dev)
            s = F.grid_sample(vt, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0, 0].cpu().numpy()
            acc = s if acc is None else np.maximum(acc, s)
        return acc


def build_bundle(out_path: str | Path) -> Path:
    """Export eval-only PHerc0841 + PHerc0343 holdout bundle from local cached validators."""
    from pillar2.train_dinovol_ink3d import BlindPHerc0343Validator, BlindPHerc0841Validator

    v8 = BlindPHerc0841Validator()
    v3 = BlindPHerc0343Validator()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        v841_bbox=np.asarray(v8.bbox, dtype=np.int32),
        v841_raw_vol=v8.raw_vol.astype(np.uint8),
        v841_pts_xyz=v8.pts_xyz.astype(np.float32),
        v841_normals_xyz=v8.normals_xyz.astype(np.float32),
        v841_eval_mask=v8.eval_mask.astype(np.uint8),
        v841_gt=v8.gt.astype(np.uint8),
        v343_bbox=np.asarray(v3.bbox, dtype=np.int32),
        v343_raw_vol=v3.raw_vol.astype(np.uint8),
        v343_pts_xyz=v3.pts_xyz.astype(np.float32),
        v343_normals_xyz=v3.normals_xyz.astype(np.float32),
        v343_eval_mask=v3.eval_mask.astype(np.uint8),
        v343_ref=v3.ref.astype(np.float32),
    )
    print(f"Saved zero-C++ holdout eval bundle -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "/home/davidb/.gemini/antigravity/scratch/vesuvius")
    build_bundle("/home/davidb/.gemini/antigravity/scratch/vesuvius/eval_data/holdout_val_bundle_0841_0343.npz")
