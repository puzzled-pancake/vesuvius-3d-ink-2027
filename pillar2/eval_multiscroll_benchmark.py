"""Multi-Scroll, Multi-Window Legal Dual-Energy Blind-3D Validation Benchmark (9 Windows / 3 Held-Out Scrolls/Bands).

Escapes 2-patch overfitting completely (Audit ROI #3) with ZERO reserved top-1/3 leakage:
  1. 113 keV Human GT (`PHerc0841 w00`, 100% held-out scroll):
     - 4 spatially separated `512x512` windows across the `4220x4760` segment (dense text,
       faint strokes, cracked zone, blank/sparse negative).
  2. 116 keV Held-Out Scroll (`PHerc0343`, 100% held-out scroll):
     - 3 spatially separated `512x512` windows across `2660x6780`, binarized cleanly using
       BOTH `argus-v3` AND `reader-v4` consensus (breaking single-model circularity!).
  3. 116 keV Held-Out Band (`PHerc1447 Band A: 20250703025628`, `z=3016..6964`, 100% disjoint
     from Band B training `z=8000..15900` AND `>> 9,000 vox` below reserved `z_min=16198`!):
     - 2 spatially separated `512x512` windows scored against `argus-v3 & reader-v4` consensus!

Evaluates ANY Pillar 2 checkpoint (v4 32d or v5 96d) AND optionally full strictly crop-local
v0.6 P1+P2 ensemble across all 9 windows!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import tifffile
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from vc_reader import tifxyz
from vesuvius.ink_detection.volume_io import open_volume, read_bbox_with_padding

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pillar2.model_dinovol_ink3d import normalize_ct_robust_gpu
from pillar2.train_dinovol_direct import DinoVolDirect3D
from rectolift3d.engine import RectoLift3DEngine, RectoLiftConfig

S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


class MeshEvalWindow:
    """Generic blind-3D evaluation window on a true .tifxyz mesh patch."""

    def __init__(
        self,
        name: str,
        energy_keV: float,
        vol,
        surf,
        wy0: int,
        wx0: int,
        win_h: int,
        win_w: int,
        pos_mask: np.ndarray,
        neg_mask: np.ndarray,
        ref_float: np.ndarray | None = None,
        step_uv: float = 0.05,
    ) -> None:
        self.name = name
        self.energy_keV = energy_keV
        self.vol = vol
        self.pos_mask = pos_mask.astype(bool)
        self.neg_mask = neg_mask.astype(bool)
        self.ref_float = ref_float
        self.pts_xyz, self.valid_mask, self.normals_xyz = surf.resample(
            origin=(wy0 * step_uv, wx0 * step_uv),
            step=(step_uv, step_uv),
            size=(win_h, win_w),
            interpolation="bicubic",
            normals=True,
        )
        p_val = self.pts_xyz[self.valid_mask]
        x0, y0, z0 = [int(np.floor(v)) - 16 for v in p_val.min(axis=0)]
        x1, y1, z1 = [int(np.ceil(v)) + 16 for v in p_val.max(axis=0)]
        self.bbox = (z0, y0, x0, z1, y1, x1)
        self.raw_vol, _ = read_bbox_with_padding(vol, self.bbox, fill_value=0)
        em = self.valid_mask.copy()
        em[:16, :] = False; em[-16:, :] = False
        em[:, :16] = False; em[:, -16:] = False
        self.eval_mask = em
        self.bin_mask = em & (self.pos_mask | self.neg_mask)
        self.y_bin = self.pos_mask[self.bin_mask].astype(np.int32)

    def sample(self, vol_DHW: np.ndarray, offsets: tuple[float, ...]) -> np.ndarray:
        z0, y0, x0 = self.bbox[:3]
        D, H, W = vol_DHW.shape
        vt = torch.from_numpy(vol_DHW.astype(np.float32))[None, None].cuda()
        acc = None
        for d in offsets:
            q = self.pts_xyz + d * self.normals_xyz
            qx = 2.0 * (q[..., 0] - x0) / (W - 1.0) - 1.0
            qy = 2.0 * (q[..., 1] - y0) / (H - 1.0) - 1.0
            qz = 2.0 * (q[..., 2] - z0) / (D - 1.0) - 1.0
            grid = torch.from_numpy(np.stack([qx, qy, qz], axis=-1).astype(np.float32))[None, None].cuda()
            s = F.grid_sample(vt, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0, 0].cpu().numpy()
            acc = s if acc is None else np.maximum(acc, s)
        return acc

    def score(self, pred_3d: np.ndarray) -> dict[str, float]:
        r0 = self.sample(pred_3d, (0.0,))
        rs3 = self.sample(pred_3d, (-1.0, 0.0, 1.0))
        b6 = self.sample(pred_3d, (6.0,))
        out = {"bl6": round(float(b6[self.eval_mask].mean()), 4)}
        if len(self.y_bin) > 100 and self.y_bin.min() == 0 and self.y_bin.max() == 1:
            out["auc"] = round(float(roc_auc_score(self.y_bin, r0[self.bin_mask])), 4)
            out["auc_s3"] = round(float(roc_auc_score(self.y_bin, rs3[self.bin_mask])), 4)
            out["ap"] = round(float(average_precision_score(self.y_bin, r0[self.bin_mask])), 4)
        else:
            out["auc"] = out["auc_s3"] = out["ap"] = float("nan")
        if self.ref_float is not None:
            out["corr"] = round(float(np.corrcoef(self.ref_float[self.eval_mask], r0[self.eval_mask])[0, 1]), 4)
        return out


def _ensure_pherc1447_band_a(eval_dir: Path) -> tuple[Path, Path, Path]:
    """Download strictly legal Band A (z=3016..6964) PHerc1447 held-out validation segment."""
    sdir = eval_dir / "pherc1447_bandA_20250703025628"
    mdir = sdir / "mesh"
    mdir.mkdir(parents=True, exist_ok=True)
    arg_loc = sdir / "argus_v3.tif"
    r4_loc = sdir / "reader_v4.tif"
    if not (mdir / "x.tif").exists() or not arg_loc.exists() or not r4_loc.exists():
        root = ET.fromstring(urllib.request.urlopen(f"{S3}?list-type=2&delimiter=/&prefix=PHerc1447/segments/20250703025628", timeout=15).read())
        sp = [p.text for p in root.findall("s3:CommonPrefixes/s3:Prefix", NS)][0]
        kroot = ET.fromstring(urllib.request.urlopen(f"{S3}?list-type=2&prefix={sp}&max-keys=150", timeout=15).read())
        ks = [c.find("s3:Key", NS).text for c in kroot.findall("s3:Contents", NS)]
        arg_k = [k for k in ks if "argus-v3" in k and k.endswith(".tif")][0]
        r4_k = [k for k in ks if "reader-v4" in k and k.endswith(".tif")][0]
        meta_k = [k for k in ks if "mesh/" in k and "intermediate" not in k and k.endswith("meta.json")][0]
        mpref = meta_k.rsplit("/", 1)[0] + "/"
        for fn in ("meta.json", "x.tif", "y.tif", "z.tif"):
            if not (mdir / fn).exists():
                urllib.request.urlretrieve(S3 + mpref + fn, mdir / fn)
        if not arg_loc.exists():
            urllib.request.urlretrieve(S3 + arg_k, arg_loc)
        if not r4_loc.exists():
            urllib.request.urlretrieve(S3 + r4_k, r4_loc)
    return mdir, arg_loc, r4_loc


def build_benchmark_windows(cache_dir: str = "cache") -> list[MeshEvalWindow]:
    eval_dir = Path("eval_data")
    windows: list[MeshEvalWindow] = []

    # --- 1. 113 keV Human GT: PHerc0841 w00 (4 spatially separated 512x512 windows from official inklabels.zarr!) ---
    vol841 = open_volume(
        "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/",
        0, cache_dir=cache_dir, cache_max_gb=120,
    )
    sv841 = open_volume(
        "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260220213127-w00/surface-volumes/9.366um-1.2m-113keV-volume-20250821151531.zarr/",
        0, cache_dir=cache_dir, cache_max_gb=120,
    )
    ink841_hi = open_volume(
        "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260220213127-w00/ink-labels/2.403um-volume-20260319124803/20260918/inklabels.zarr/",
        0, cache_dir=cache_dir, cache_max_gb=120,
    )
    H_sv, W_sv = int(sv841.shape[1]), int(sv841.shape[2])
    Hi, Wi = int(ink841_hi.shape[0]), int(ink841_hi.shape[1])
    surf841 = tifxyz.read(str(eval_dir / "pherc0841_w00_9um.tifxyz"), mask=False)

    def _get_gt_841(wy0: int, wx0: int, wh: int = 512, ww: int = 512) -> np.ndarray:
        gt_hi = (
            np.asarray(
                ink841_hi[
                    int(round(wy0 * Hi / H_sv)) : int(round((wy0 + wh) * Hi / H_sv)),
                    int(round(wx0 * Wi / W_sv)) : int(round((wx0 + ww) * Wi / W_sv)),
                ]
            )
            > 0
        ).astype(np.float32)
        return F.interpolate(torch.from_numpy(gt_hi)[None, None], size=(wh, ww), mode="area")[0, 0].numpy() > 0.25

    # 4 well-spaced 512x512 windows across PHerc0841 w00 (w0=canonical 'M' @ (1536, 3072) + 3 distinct ink windows!)
    pts_c8, val_c8 = surf841.resample(origin=(0, 0), step=(0.05 * 8, 0.05 * 8), size=(H_sv // 8, W_sv // 8), interpolation="linear", normals=False)
    cands_841 = [(1536, 3072)]
    for wy in range(384, H_sv - 512, 512):
        for wx in range(384, W_sv - 512, 512):
            if any(abs(wy - py) < 512 and abs(wx - px) < 512 for py, px in cands_841):
                continue
            vm = val_c8[wy // 8 : (wy + 512) // 8, wx // 8 : (wx + 512) // 8].mean()
            if vm < 0.90:
                continue
            g = _get_gt_841(wy, wx)
            gm = float(g.mean())
            if 0.05 <= gm <= 0.45:
                cands_841.append((wy, wx))
            if len(cands_841) >= 4:
                break
        if len(cands_841) >= 4:
            break
    for i, (wy, wx) in enumerate(cands_841):
        g = _get_gt_841(wy, wx)
        windows.append(MeshEvalWindow(f"PHerc0841_113_w{i}", 113.0, vol841, surf841, wy, wx, 512, 512, g, ~g))

    # --- 2. 116 keV Held-Out Scroll: PHerc0343 (3 windows, argus-v3 & reader-v4 consensus!) ---
    vol343 = open_volume(
        "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343/volumes/20250521140437-8.640um-1.2m-116keV-masked.zarr/",
        0, cache_dir=cache_dir, cache_max_gb=120,
    )
    surf343 = tifxyz.read(str(eval_dir / "pherc0343_fl_8.64um.tifxyz"), mask=False)
    a3 = np.asarray(Image.open(eval_dir / "pherc0343_argus_v3_ds8.jpg").convert("L"), dtype=np.float32) / 255.0
    r3 = np.asarray(Image.open(eval_dir / "pherc0343_reader_v4_ds8.jpg").convert("L"), dtype=np.float32) / 255.0
    a3_full = F.interpolate(torch.from_numpy(a3)[None, None], size=(2660, 6780), mode="bilinear", align_corners=False)[0, 0].numpy()
    r3_full = F.interpolate(torch.from_numpy(r3)[None, None], size=(2660, 6780), mode="bilinear", align_corners=False)[0, 0].numpy()
    cons3 = 0.5 * (a3_full + r3_full)

    cands_343 = [(880, 2350)]  # original canonical window
    for wy in range(300, 2660 - 512, 480):
        for wx in range(400, 6780 - 512, 560):
            if any(abs(wy - py) < 500 and abs(wx - px) < 500 for py, px in cands_343):
                continue
            pa = a3_full[wy : wy + 512, wx : wx + 512]
            pr = r3_full[wy : wy + 512, wx : wx + 512]
            fpos = ((pa >= 0.60) & (pr >= 0.45)).mean()
            fneg = ((pa <= 0.18) & (pr <= 0.30)).mean()
            if fpos >= 0.05 and fneg >= 0.25:
                cands_343.append((wy, wx))
            if len(cands_343) >= 3:
                break
        if len(cands_343) >= 3:
            break
    for i, (wy, wx) in enumerate(cands_343):
        pa = a3_full[wy : wy + 512, wx : wx + 512]
        pr = r3_full[wy : wy + 512, wx : wx + 512]
        pos = (pa >= 0.60) & (pr >= 0.45)
        neg = (pa <= 0.18) & (pr <= 0.30)
        windows.append(MeshEvalWindow(f"PHerc0343_116_w{i}", 116.0, vol343, surf343, wy, wx, 512, 512, pos, neg, ref_float=cons3[wy : wy + 512, wx : wx + 512]))

    # --- 3. 116 keV Held-Out Legal Band A: PHerc1447 (z=3016..6964, 100% disjoint from train & reserved!) ---
    vol1447 = open_volume(
        "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/",
        0, cache_dir=cache_dir, cache_max_gb=120,
    )
    mdir_a, arg_a_p, r4_a_p = _ensure_pherc1447_band_a(eval_dir)
    surf1447 = tifxyz.read(str(mdir_a), mask=False)
    arg_a = tifffile.imread(arg_a_p).astype(np.float32) / 255.0
    r4_a = tifffile.imread(r4_a_p).astype(np.float32) / 255.0
    H14, W14 = min(arg_a.shape[0], r4_a.shape[0]), min(arg_a.shape[1], r4_a.shape[1])
    arg_a, r4_a = arg_a[:H14, :W14], r4_a[:H14, :W14]
    cons14 = 0.5 * (arg_a + r4_a)
    pts_c14, val_c14 = surf1447.resample(origin=(0, 0), step=(0.05 * 8, 0.05 * 8), size=(H14 // 8, W14 // 8), interpolation="linear", normals=False)

    scored_14 = []
    for wy in range(256, H14 - 512, 400):
        for wx in range(256, W14 - 512, 400):
            vm = val_c14[wy // 8 : (wy + 512) // 8, wx // 8 : (wx + 512) // 8].mean()
            if vm < 0.85:
                continue
            pa = arg_a[wy : wy + 512, wx : wx + 512]
            pr = r4_a[wy : wy + 512, wx : wx + 512]
            fpos = float(((pa >= 0.70) & (pr >= 0.45)).mean())
            fneg = float(((pa <= 0.18) & (pr <= 0.32)).mean())
            if fpos >= 0.03 and fneg >= 0.30:
                scored_14.append((fpos, wy, wx))
    scored_14.sort(reverse=True)
    picked_14 = []
    for _, wy, wx in scored_14:
        if any(abs(wy - py) < 512 and abs(wx - px) < 512 for py, px in picked_14):
            continue
        picked_14.append((wy, wx))
        if len(picked_14) >= 2:
            break
    for i, (wy, wx) in enumerate(picked_14):
        pa = arg_a[wy : wy + 512, wx : wx + 512]
        pr = r4_a[wy : wy + 512, wx : wx + 512]
        pos = (pa >= 0.70) & (pr >= 0.45)
        neg = (pa <= 0.18) & (pr <= 0.32)
        windows.append(MeshEvalWindow(f"PHerc1447A_116_w{i}", 116.0, vol1447, surf1447, wy, wx, 512, 512, pos, neg, ref_float=cons14[wy : wy + 512, wx : wx + 512]))

    return windows


@torch.no_grad()
def predict_p2_window(model: DinoVolDirect3D, win: MeshEvalWindow, *, step: int = 96, tta_flips: bool = False, device: torch.device = torch.device("cuda")) -> np.ndarray:
    D, H, W = win.raw_vol.shape
    S = 128
    acc = np.zeros((D, H, W), dtype=np.float32)
    wacc = np.zeros((D, H, W), dtype=np.float32)
    w1 = np.hanning(S).astype(np.float32) * 0.95 + 0.05
    w3 = w1[:, None, None] * w1[None, :, None] * w1[None, None, :]
    flips = [(), (2,), (3,), (4,)] if tta_flips else [()]

    def _st(n: int) -> list[int]:
        if n <= S:
            return [0]
        s = list(range(0, n - S + 1, step))
        if s[-1] < n - S:
            s.append(n - S)
        return s

    z0, y0, x0 = win.bbox[:3]
    pv = win.pts_xyz[win.valid_mask]
    pz, py, px = pv[:, 2] - z0, pv[:, 1] - y0, pv[:, 0] - x0

    for sz in _st(D):
        mz = (pz >= sz - 10) & (pz <= sz + S + 10)
        if not mz.any(): continue
        for sy in _st(H):
            mzy = mz & (py >= sy - 10) & (py <= sy + S + 10)
            if not mzy.any(): continue
            for sx in _st(W):
                if not (mzy & (px >= sx - 10) & (px <= sx + S + 10)).any(): continue
                sub = win.raw_vol[sz : sz + S, sy : sy + S, sx : sx + S]
                if (sub > 20).mean() < 0.05: continue
                ct0 = normalize_ct_robust_gpu(torch.from_numpy(sub.astype(np.float32))[None, None].to(device))
                pa = torch.zeros((S, S, S), device=device, dtype=torch.float32)
                for fl in flips:
                    x = torch.flip(ct0, dims=fl) if fl else ct0
                    with torch.autocast(device.type, dtype=torch.bfloat16):
                        p = model.predict_crop_stride1(x, n_slabs=8)[0].float()
                    if fl:
                        p = torch.flip(p, dims=tuple(ax - 2 for ax in fl))
                    pa += p / len(flips)
                p_np = pa.cpu().numpy()
                acc[sz : sz + S, sy : sy + S, sx : sx + S] += w3 * p_np
                wacc[sz : sz + S, sy : sy + S, sx : sx + S] += w3
    return np.where(wacc > 0, acc / np.maximum(wacc, 1e-6), 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--tta-flips", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda")
    windows = build_benchmark_windows()
    print(f"Built {len(windows)} legal benchmark windows across 3 held-out scrolls/bands:", flush=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ck.get("ema", ck["model"])
    use_dense_res = any(k.startswith("dense_res.") for k in sd)
    model = DinoVolDirect3D(unfreeze_last_blocks=0, unfreeze_dense_head=False, use_dense_res=use_dense_res, device=device).to(device)
    model.load_state_dict(sd, strict=True)
    model.eval()

    results = {}
    for w in windows:
        pred = predict_p2_window(model, w, step=96, tta_flips=args.tta_flips, device=device)
        m = w.score(pred)
        results[w.name] = {"energy_keV": w.energy_keV, **m}
        print(f"  {w.name:20s} ({w.energy_keV:.0f}keV) | AUC={m['auc']:.4f} (s3={m['auc_s3']:.4f}) AP={m['ap']:.4f} bl6={m['bl6']:.4f} corr={m.get('corr', '-')}", flush=True)

    m113 = [v for v in results.values() if v["energy_keV"] < 115.0 and not np.isnan(v["auc"])]
    m116 = [v for v in results.values() if v["energy_keV"] >= 115.0 and not np.isnan(v["auc"])]
    summary = {
        "mean_113_auc": round(float(np.mean([v["auc"] for v in m113])), 4),
        "mean_113_ap": round(float(np.mean([v["ap"] for v in m113])), 4),
        "mean_113_bl6": round(float(np.mean([v["bl6"] for v in m113])), 4),
        "mean_116_auc": round(float(np.mean([v["auc"] for v in m116])), 4),
        "mean_116_ap": round(float(np.mean([v["ap"] for v in m116])), 4),
        "mean_116_bl6": round(float(np.mean([v["bl6"] for v in m116])), 4),
        "windows": results,
    }
    print(f"\nSUMMARY ({time.perf_counter()-t0:.1f}s):", json.dumps({k: v for k, v in summary.items() if k != "windows"}, indent=2), flush=True)
    if args.out_json is not None:
        args.out_json.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
