"""Verify strictly crop-local RectoLift-3D v0.6 + DinoVolDirect-3D + 1D Normal-Ray Fusion.

Tests BOTH:
  1. 113 keV / 9.366 um PHerc0841 w00 (human GT inklabels, tight >117 deg inner-wrap curvature!)
  2. 116 keV / 8.640 um PHerc0343 (Greek text reference)
Strictly crop-local <= 2.500 mm (predict_crop_ensemble + Exception 2 Hann tiling ONLY).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from vesuvius.ink_detection.volume_io import open_volume, read_bbox_with_padding

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pillar2.train_dinovol_direct import DinoVolDirect3D
from pillar2.train_dinovol_ink3d import BlindPHerc0343Validator, BlindPHerc0841Validator
from rectolift3d.engine import RectoLift3DEngine, RectoLiftConfig


def _starts(a: int, b: int, S: int, step: int) -> list[int]:
    if b - a <= S:
        return [(a + b) // 2 - S // 2]
    st = list(range(a, b - S + 1, step))
    if st[-1] < b - S:
        st.append(b - S)
    return st


@torch.no_grad()
def run_validator_croplocal(
    engine: RectoLift3DEngine,
    p2_model: DinoVolDirect3D,
    vol,
    val_obj,
    *,
    step: int = 128,
    p2_tta_flips: bool = False,
    base_w1: float = 0.58,
    hole_w1: float = 0.06,
    valley_w1: float = 0.85,
    valley_damp: float = 0.12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run strictly crop-local ensemble on crops overlapping the validator mesh (for fast eval)."""
    z0, y0, x0, z1, y1, x1 = val_obj.bbox
    S = engine.cfg.crop_size
    shape = (z1 - z0, y1 - y0, x1 - x0)

    w1 = np.hanning(S).astype(np.float32) * 0.95 + 0.05
    win = w1[:, None, None] * w1[None, :, None] * w1[None, None, :]

    acc_ens = np.zeros(shape, dtype=np.float32)
    acc_p1 = np.zeros(shape, dtype=np.float32)
    acc_p2 = np.zeros(shape, dtype=np.float32)
    wacc = np.zeros(shape, dtype=np.float32)
    wacc_p2 = np.zeros(shape, dtype=np.float32)

    pv = val_obj.pts_xyz[val_obj.valid_mask]
    sz_pts, sy_pts, sx_pts = pv[:, 2], pv[:, 1], pv[:, 0]

    szs, sys_, sxs = _starts(z0, z1, S, step), _starts(y0, y1, S, step), _starts(x0, x1, S, step)
    n_run = 0
    for sz in szs:
        mz = (sz_pts >= sz - 12) & (sz_pts <= sz + S + 12)
        if not mz.any():
            continue
        for sy in sys_:
            mzy = mz & (sy_pts >= sy - 12) & (sy_pts <= sy + S + 12)
            if not mzy.any():
                continue
            for sx in sxs:
                if not (mzy & (sx_pts >= sx - 12) & (sx_pts <= sx + S + 12)).any():
                    continue
                raw, _ = read_bbox_with_padding(vol, (sz, sy, sx, sz + S, sy + S, sx + S), fill_value=0)
                if (raw > 25).mean() < 0.03:
                    continue
                n_run += 1
                ens_np, dbg = engine.predict_crop_ensemble(
                    raw,
                    p2_model,
                    origin_zyx=(sz, sy, sx),
                    p2_tta_flips=p2_tta_flips,
                    base_w1=base_w1,
                    hole_w1=hole_w1,
                    valley_w1=valley_w1,
                    valley_damp=valley_damp,
                    return_debug=True,
                )
                valid_np = dbg.pop("valid_zyx")
                p1_np = dbg.pop("p1_zyx")
                p2_np = dbg.pop("p2_zyx")
                if n_run == 1 or n_run % 6 == 0:
                    print(f"    crop #{n_run} @ ({sz},{sy},{sx}) {dbg}", flush=True)

                oz0, oz1 = max(z0, sz), min(z1, sz + S)
                oy0, oy1 = max(y0, sy), min(y1, sy + S)
                ox0, ox1 = max(x0, sx), min(x1, sx + S)
                lz0, lz1 = oz0 - sz, oz1 - sz
                ly0, ly1 = oy0 - sy, oy1 - sy
                lx0, lx1 = ox0 - sx, ox1 - sx

                wb = win[lz0:lz1, ly0:ly1, lx0:lx1]
                w = wb * (valid_np[lz0:lz1, ly0:ly1, lx0:lx1] > 0.85).astype(np.float32)
                sl = (slice(oz0 - z0, oz1 - z0), slice(oy0 - y0, oy1 - y0), slice(ox0 - x0, ox1 - x0))
                acc_ens[sl] += w * ens_np[lz0:lz1, ly0:ly1, lx0:lx1]
                acc_p1[sl] += w * p1_np[lz0:lz1, ly0:ly1, lx0:lx1]
                wacc[sl] += w
                acc_p2[sl] += wb * p2_np[lz0:lz1, ly0:ly1, lx0:lx1]
                wacc_p2[sl] += wb

    print(f"  Completed {n_run} active crops (step={step})", flush=True)
    ens = np.where(wacc > 0, acc_ens / np.maximum(wacc, 1e-6), 0.0)
    p1 = np.where(wacc > 0, acc_p1 / np.maximum(wacc, 1e-6), 0.0)
    p2 = np.where(wacc_p2 > 0, acc_p2 / np.maximum(wacc_p2, 1e-6), 0.0)
    return ens, p1, p2


def score_pair(tag: str, v841, p841: np.ndarray, v343, p343: np.ndarray) -> dict[str, float]:
    em8 = v841.eval_mask
    r8 = v841._sample(p841, (0.0,))
    r8s = v841._sample(p841, (-1.0, 0.0, 1.0))
    b8 = v841._sample(p841, (6.0,))
    y8 = v841.gt[em8].astype(int)

    em3 = v343.eval_mask
    r3 = v343._sample(p343, (0.0,))
    r3s = v343._sample(p343, (-1.0, 0.0, 1.0))
    b3 = v343._sample(p343, (6.0,))
    hi3 = em3 & ((v343.ref >= 0.55) | (v343.ref <= 0.18))
    y3 = (v343.ref[hi3] >= 0.55).astype(int)

    m = {
        "auc113": round(float(roc_auc_score(y8, r8[em8])), 4),
        "ap113": round(float(average_precision_score(y8, r8[em8])), 4),
        "auc113_s3": round(float(roc_auc_score(y8, r8s[em8])), 4),
        "bl113": round(float(b8[em8].mean()), 4),
        "auc116": round(float(roc_auc_score(y3, r3[hi3])), 4),
        "corr116": round(float(np.corrcoef(v343.ref[em3], r3[em3])[0, 1]), 4),
        "auc116_s3": round(float(roc_auc_score(y3, r3s[hi3])), 4),
        "bl116": round(float(b3[em3].mean()), 4),
    }
    print(
        f"  {tag:36s} | 113: AUC={m['auc113']:.4f} (s3={m['auc113_s3']:.4f}) AP={m['ap113']:.4f} bl6={m['bl113']:.4f} | "
        f"116: AUC={m['auc116']:.4f} (s3={m['auc116_s3']:.4f}) corr={m['corr116']:.3f} bl6={m['bl116']:.4f}",
        flush=True,
    )
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=Path("runs/dinovol_direct_v51_29scrolls96d/soup_v51_champion.pt"))
    ap.add_argument("--out-png", type=Path, default=Path("eval_outputs/eval_croplocal_v6_champion.png"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    v841 = BlindPHerc0841Validator()
    v343 = BlindPHerc0343Validator()
    cache = "cache"
    vol841 = open_volume("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/", 0, cache_dir=cache, cache_max_gb=120)
    vol343 = open_volume("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343/volumes/20250521140437-8.640um-1.2m-116keV-masked.zarr/", 0, cache_dir=cache, cache_max_gb=120)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ck.get("ema", ck["model"])
    p2_model = DinoVolDirect3D(
        unfreeze_last_blocks=0,
        unfreeze_dense_head=False,
        use_dense_res=any(k.startswith("dense_res.") for k in sd),
        device=device,
    ).to(device)
    p2_model.load_state_dict(sd, strict=True)
    p2_model.eval()

    eng = RectoLift3DEngine(
        RectoLiftConfig(
            crop_size=256,
            poisson_flatten=True,
            poisson_passes=3,
            poisson_r_bands=3,
            poisson_max_shift=48.0,
            depth_shift_eval=(-1, 1),
            gate_mode="soft_tol",
            tta_flips=False,
            compile_models=True,
        )
    )

    print("\n=== Running strictly crop-local v0.6 + Self-Peak-Locked 1D Fusion on PHerc0841 (113 keV) ===", flush=True)
    ens8, p1_8, p2_8 = run_validator_croplocal(eng, p2_model, vol841, v841, step=128, p2_tta_flips=False, base_w1=0.50, hole_w1=0.05)
    print("\n=== Running strictly crop-local v0.6 + Self-Peak-Locked 1D Fusion on PHerc0343 (116 keV) ===", flush=True)
    ens3, p1_3, p2_3 = run_validator_croplocal(eng, p2_model, vol343, v343, step=128, p2_tta_flips=False, base_w1=0.50, hole_w1=0.05)

    print("\n=== FINAL STRICTLY CROP-LOCAL DUAL-ENERGY RESULTS ===", flush=True)
    res = {
        "p1_v06": score_pair("Pillar 1 RectoLift-3D v0.6 (3-band)", v841, p1_8, v343, p1_3),
        "p2_croplocal": score_pair("Pillar 2 DinoVolDirect-3D (in-crop)", v841, p2_8, v343, p2_3),
        "ens_v06_1d_ray": score_pair("Crop-Local 1D Normal-Ray Ensemble", v841, ens8, v343, ens3),
    }

    out_png = args.out_png
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), dpi=135)
    axes[0, 0].imshow(v841.gt.astype(float), cmap="gray"); axes[0, 0].set_title("GT Ink 113keV PHerc0841")
    axes[0, 1].imshow(v841._sample(p1_8, (0.0,)), cmap="inferno", vmin=0, vmax=1); axes[0, 1].set_title(f"P1 v0.6 (3-band flat)\nAUC={res['p1_v06']['auc113']} AP={res['p1_v06']['ap113']}")
    axes[0, 2].imshow(v841._sample(ens8, (0.0,)), cmap="inferno", vmin=0, vmax=1); axes[0, 2].set_title(f"Crop-Local 1D-Ray Ens\nAUC={res['ens_v06_1d_ray']['auc113']} AP={res['ens_v06_1d_ray']['ap113']}")
    axes[0, 3].imshow(v841._sample(ens8, (6.0,)), cmap="inferno", vmin=0, vmax=1); axes[0, 3].set_title(f"113keV Bleed +6 vox\nmean={res['ens_v06_1d_ray']['bl113']:.4f}")

    axes[1, 0].imshow(v343.ref, cmap="inferno"); axes[1, 0].set_title("Oracle 2.5D argus-v3 116keV")
    axes[1, 1].imshow(v343._sample(p1_3, (0.0,)), cmap="inferno", vmin=0, vmax=1); axes[1, 1].set_title(f"P1 v0.6 (3-band flat)\nAUC={res['p1_v06']['auc116']} corr={res['p1_v06']['corr116']}")
    axes[1, 2].imshow(v343._sample(ens3, (0.0,)), cmap="inferno", vmin=0, vmax=1); axes[1, 2].set_title(f"Crop-Local 1D-Ray Ens\nAUC={res['ens_v06_1d_ray']['auc116']} corr={res['ens_v06_1d_ray']['corr116']}")
    axes[1, 3].imshow(v343._sample(ens3, (6.0,)), cmap="inferno", vmin=0, vmax=1); axes[1, 3].set_title(f"116keV Bleed +6 vox\nmean={res['ens_v06_1d_ray']['bl116']:.4f}")
    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight"); plt.close(fig)
    out_json = out_png.with_suffix(".json")
    out_json.write_text(json.dumps(res, indent=2))
    print(f"\nSaved {out_png} & {out_json} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
