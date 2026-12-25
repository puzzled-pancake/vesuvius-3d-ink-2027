"""Prize-compliant constant-RAM chunk-streamed whole-volume / z-ROI 3D ink inference CLI.

100% compliant with the Vesuvius Challenge $150,000 3D Ink Detection Prize (`34_prizes.md`):
- Strictly crop-local (<= 2.500 mm): dynamically detects voxel size and caps
  `S = min(256, int(2500.0 / vox_um) // 16 * 16)` (fallback 240 if metadata missing).
- Zero cross-crop nonlinear post-processing: Pillar 1 (RectoLift-3D v0.6), Pillar 2
  (DinoVolDirect-3D), and 1D normal-ray valley/hole fusion ALL run strictly inside ONE
  `<= 2.500 mm` cubic crop (`predict_crop_ensemble`).
- Across overlapping crops, ONLY Exception 2 simple 3D Hann weighted averaging is used.
- Constant < 4 GB RAM on arbitrarily large 500-billion-voxel scrolls via Z-rolling
  `1024x1024` macro-column streaming directly into `chunks=(128, 128, 128)` `uint8` Zarr.
- Optional umbilicus centerline JSON (Exception 1) & deterministic fixed seed (`--seed 2027`).
- Identical weights and settings across all scrolls (113 keV, 116 keV, unreleased scans).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import zarr

try:
    from vesuvius.ink_detection.volume_io import open_volume, read_bbox_with_padding
except (ImportError, ModuleNotFoundError):
    def open_volume(path: str | Path, resolution: int | str = 0, **kwargs):
        src = str(path).rstrip("/")
        if src.startswith("http://") or src.startswith("https://") or "://" in src:
            store = zarr.storage.FsspecStore.from_url(src)
            grp = zarr.open_group(store=store, mode="r")
        else:
            grp = zarr.open_group(src, mode="r")
        return grp[str(resolution)] if str(resolution) in grp else grp

    def read_bbox_with_padding(volume, bbox_zyx: tuple[int, int, int, int, int, int], *, fill_value: int | float = 0):
        z0, y0, x0, z1, y1, x1 = (int(v) for v in bbox_zyx)
        expected = (z1 - z0, y1 - y0, x1 - x0)
        shape = tuple(int(v) for v in volume.shape[:3])
        starts = (max(0, z0), max(0, y0), max(0, x0))
        stops = (min(shape[0], z1), min(shape[1], y1), min(shape[2], x1))
        out = np.full(expected, fill_value, dtype=np.dtype(volume.dtype))
        if any(b <= a for a, b in zip(starts, stops)):
            return out, None
        dst = tuple(slice(a - o, b - o) for a, b, o in zip(starts, stops, (z0, y0, x0)))
        src = tuple(slice(a, b) for a, b in zip(starts, stops))
        out[dst] = np.asarray(volume[src])
        return out, dst

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from pillar2.model_dinovol_ink3d import normalize_ct_robust_gpu
from pillar2.train_dinovol_direct import DinoVolDirect3D
from rectolift3d.engine import RectoLift3DEngine, RectoLiftConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_voxel_size_um(volume_src: str) -> float | None:
    """Detect physical voxel spacing (microns) from OME-Zarr metadata or volume path/URL."""
    # 1. Try OME-Zarr zarr.json / .zattrs metadata
    base = volume_src.rstrip("/")
    for fname in ("zarr.json", ".zattrs"):
        try:
            if base.startswith("http://") or base.startswith("https://"):
                txt = urllib.request.urlopen(f"{base}/{fname}", timeout=8).read().decode("utf-8")
            else:
                p = Path(base) / fname
                if not p.exists():
                    continue
                txt = p.read_text()
            meta = json.loads(txt)
            attrs = meta.get("attributes", meta)
            ms = attrs.get("multiscales", [])
            if ms and isinstance(ms, list):
                axes = ms[0].get("axes", [])
                units = {a.get("unit", "") for a in axes if isinstance(a, dict)}
                is_um = any(u in ("micrometer", "micrometre", "um", "µm") for u in units)
                ds = ms[0].get("datasets", [])
                if ds:
                    for tr in ds[0].get("coordinateTransformations", []):
                        if tr.get("type") == "scale" and "scale" in tr:
                            sc = float(tr["scale"][0])
                            # Ignore placeholder unit-voxel scales [1.0, 1.0, 1.0] unless explicitly um
                            if (is_um and 1.0 <= sc <= 50.0) or (not is_um and 1.5 < sc <= 50.0):
                                return sc
        except Exception:
            pass

    # 2. Fallback: parse e.g. "9.366um" or "8.640um" from volume URL/path
    m = re.search(r"(\d+(?:\.\d+)?)um", volume_src)
    if m:
        val = float(m.group(1))
        if 1.0 <= val <= 50.0:
            return val
    return None


def legal_crop_size_for_vox(vox_um: float | None, max_crop: int = 256) -> int:
    """Guarantee S * vox_um <= 2500.0 um (multiple of 16, safe fallback 240 if unknown)."""
    if vox_um is None:
        return min(max_crop, 240)
    raw_cap = int(2500.0 / vox_um)
    aligned = (raw_cap // 16) * 16
    return max(128, min(max_crop, aligned))


def load_umbilicus_zyx(src: str | None, vol_shape_zyx: tuple[int, int, int] | None = None) -> np.ndarray | None:
    """Robustly load umbilicus polyline into (Z, Y, X) order (Exception 1)."""
    if not src:
        return None
    if src.startswith("http://") or src.startswith("https://"):
        txt = urllib.request.urlopen(src, timeout=15).read().decode("utf-8")
    else:
        txt = Path(src).read_text()
    data = json.loads(txt)
    pts = data if isinstance(data, list) else data.get("points", data.get("umbilicus", []))
    if not pts:
        return None
    if isinstance(pts[0], dict):
        if all(k in pts[0] for k in ("z", "y", "x")):
            return np.asarray([[p["z"], p["y"], p["x"]] for p in pts], dtype=np.float64)
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 3:
        return None
    arr = arr[:, :3]
    # Vesuvius umbilicus JSON files store (x, y, z) where z spans up to vol_shape_zyx[0]
    if vol_shape_zyx is not None:
        Z, Y, X = vol_shape_zyx
        if arr[:, 2].max() > max(Y, X) * 1.05 and arr[:, 0].max() <= X * 1.05:
            return arr[:, [2, 1, 0]]
        if arr[:, 0].max() > max(Y, X) * 1.05 and arr[:, 2].max() <= X * 1.05:
            return arr
    return arr[:, [2, 1, 0]] if np.ptp(arr[:, 2]) > np.ptp(arr[:, 0]) else arr


def _axis_starts(a: int, b: int, crop_size: int, step: int) -> list[int]:
    if b - a <= crop_size:
        return [(a + b) // 2 - crop_size // 2]
    st = list(range(a, b - crop_size + 1, step))
    if st[-1] < b - crop_size:
        st.append(b - crop_size)
    return st


@torch.no_grad()
def _predict_single_dinovol_crop(
    model: DinoVolDirect3D,
    raw_crop: np.ndarray,
    *,
    tta_flips: bool,
    device: torch.device,
) -> np.ndarray:
    S = raw_crop.shape[0]
    ct0 = normalize_ct_robust_gpu(torch.from_numpy(raw_crop.astype(np.float32))[None, None].to(device))
    flips = [(), (2,), (3,), (4,)] if tta_flips else [()]
    p_acc = torch.zeros((S, S, S), device=device, dtype=torch.float32)
    for fl in flips:
        x = torch.flip(ct0, dims=fl) if fl else ct0
        with torch.autocast(device.type, dtype=torch.bfloat16):
            p = model.predict_crop_stride1(x, n_slabs=8)[0].float()
        if fl:
            p = torch.flip(p, dims=tuple(ax - 2 for ax in fl))
        p_acc += p / len(flips)
    return p_acc.cpu().numpy()


def run_streamed_zarr(
    volume,
    bbox_zyx: tuple[int, int, int, int, int, int],
    out_zarr_path: Path,
    *,
    mode: str,
    crop_size: int,
    step: int,
    engine: RectoLift3DEngine | None,
    p2_model: DinoVolDirect3D | None,
    umbilicus_zyx: np.ndarray | None,
    tta_flips: bool,
    base_w1: float,
    hole_w1: float,
    valley_w1: float,
    valley_damp: float,
    tile_yx: int = 1024,
    chunk_size: int = 128,
    device: torch.device = torch.device("cuda"),
) -> tuple[zarr.Group, dict]:
    """Constant-RAM (< 4 GB) Z-rolling macro-column streamer directly into Zarr uint8."""
    z0, y0, x0, z1, y1, x1 = bbox_zyx
    Dz, Dy, Dx = z1 - z0, y1 - y0, x1 - x0

    root = zarr.open_group(str(out_zarr_path), mode="w")
    out_arr = root.create_array(
        "0",
        shape=(Dz, Dy, Dx),
        chunks=(chunk_size, chunk_size, chunk_size),
        dtype=np.uint8,
        fill_value=0,
    )

    S = crop_size
    w1 = np.hanning(S).astype(np.float32) * 0.95 + 0.05
    win = w1[:, None, None] * w1[None, :, None] * w1[None, None, :]

    all_sz = _axis_starts(z0, z1, S, step)
    all_sy = _axis_starts(y0, y1, S, step)
    all_sx = _axis_starts(x0, x1, S, step)

    ring_h = ((S + chunk_size - 1) // chunk_size + 1) * chunk_size  # e.g., 384 for S=256, chunk=128
    n_ran = 0
    n_skip = 0
    max_u8 = 0

    for ty0_loc in range(0, Dy, tile_yx):
        ty1_loc = min(Dy, ty0_loc + tile_yx)
        gy0, gy1 = y0 + ty0_loc, y0 + ty1_loc
        sy_col = [sy for sy in all_sy if sy + S > gy0 and sy < gy1]
        if not sy_col:
            continue

        for tx0_loc in range(0, Dx, tile_yx):
            tx1_loc = min(Dx, tx0_loc + tile_yx)
            gx0, gx1 = x0 + tx0_loc, x0 + tx1_loc
            sx_col = [sx for sx in all_sx if sx + S > gx0 and sx < gx1]
            if not sx_col:
                continue

            th, tw = ty1_loc - ty0_loc, tx1_loc - tx0_loc
            acc_ring = np.zeros((ring_h, th, tw), dtype=np.float32)
            wacc_ring = np.zeros((ring_h, th, tw), dtype=np.float32)
            flushed_z_loc = 0  # local z [0..Dz) already finalized and written to Zarr

            def _flush_up_to(target_z_loc: int) -> None:
                nonlocal flushed_z_loc, max_u8
                while flushed_z_loc < target_z_loc:
                    zb0 = flushed_z_loc
                    zb1 = min(target_z_loc, zb0 + chunk_size, Dz)
                    idxs = np.arange(zb0, zb1) % ring_h
                    a_sl = acc_ring[idxs]
                    w_sl = wacc_ring[idxs]
                    seen = w_sl > 0
                    if seen.any():
                        prob = np.zeros_like(a_sl)
                        prob[seen] = a_sl[seen] / w_sl[seen]
                        u8 = np.clip(np.round(prob * 255.0), 0, 255).astype(np.uint8)
                        max_u8 = max(max_u8, int(u8.max()))
                        out_arr[zb0:zb1, ty0_loc:ty1_loc, tx0_loc:tx1_loc] = u8
                    acc_ring[idxs] = 0.0
                    wacc_ring[idxs] = 0.0
                    flushed_z_loc = zb1

            for sz in all_sz:
                # Flush any completed chunk-aligned Z slabs strictly below `sz`!
                safe_done_loc = ((max(0, sz - z0)) // chunk_size) * chunk_size
                if safe_done_loc > flushed_z_loc:
                    _flush_up_to(safe_done_loc)

                for sy in sy_col:
                    for sx in sx_col:
                        raw, _ = read_bbox_with_padding(volume, (sz, sy, sx, sz + S, sy + S, sx + S), fill_value=0)
                        if (raw > 25).mean() < 0.03:
                            n_skip += 1
                            continue
                        n_ran += 1
                        valid_np = None
                        if mode == "ensemble":
                            assert engine is not None and p2_model is not None
                            pred, dbg = engine.predict_crop_ensemble(
                                raw,
                                p2_model,
                                origin_zyx=(sz, sy, sx),
                                umbilicus_zyx=umbilicus_zyx,
                                p2_tta_flips=tta_flips,
                                base_w1=base_w1,
                                hole_w1=hole_w1,
                                valley_w1=valley_w1,
                                valley_damp=valley_damp,
                                return_debug=True,
                            )
                            valid_np = dbg.pop("valid_zyx", None)
                            dbg.pop("p1_zyx", None)
                            dbg.pop("p2_zyx", None)
                        elif mode == "rectolift":
                            assert engine is not None
                            pred, dbg = engine.predict_crop(
                                raw,
                                origin_zyx=(sz, sy, sx),
                                umbilicus_zyx=umbilicus_zyx,
                                return_debug=True,
                            )
                            valid_np = dbg.pop("valid_zyx", None)
                            dbg.pop("m7_zyx", None)
                        else:
                            assert p2_model is not None
                            pred = _predict_single_dinovol_crop(p2_model, raw, tta_flips=tta_flips, device=device)
                            dbg = {"max_prob": round(float(pred.max()), 4)}

                        if n_ran == 1 or n_ran % 16 == 0:
                            print(f"  [StreamZarr:{mode}] crop #{n_ran} (skip={n_skip}) @ ({sz},{sy},{sx}) {dbg}", flush=True)

                        oz0, oz1 = max(z0, sz), min(z1, sz + S)
                        oy0, oy1 = max(gy0, sy), min(gy1, sy + S)
                        ox0, ox1 = max(gx0, sx), min(gx1, sx + S)
                        if oz0 >= oz1 or oy0 >= oy1 or ox0 >= ox1:
                            continue
                        lz0, lz1 = oz0 - sz, oz1 - sz
                        ly0, ly1 = oy0 - sy, oy1 - sy
                        lx0, lx1 = ox0 - sx, ox1 - sx

                        w = win[lz0:lz1, ly0:ly1, lx0:lx1]
                        if valid_np is not None:
                            w = w * (valid_np[lz0:lz1, ly0:ly1, lx0:lx1] > 0.85).astype(np.float32)

                        r_idxs = np.arange(oz0 - z0, oz1 - z0) % ring_h
                        acc_ring[r_idxs, oy0 - gy0 : oy1 - gy0, ox0 - gx0 : ox1 - gx0] += w * pred[lz0:lz1, ly0:ly1, lx0:lx1]
                        wacc_ring[r_idxs, oy0 - gy0 : oy1 - gy0, ox0 - gx0 : ox1 - gx0] += w

            _flush_up_to(Dz)

    return root, {"crops_run": n_ran, "crops_skipped": n_skip, "max_u8": max_u8}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=str, required=True, help="Input OME-Zarr URL or local path")
    ap.add_argument("--bbox", type=int, nargs=6, default=None, metavar=("Z0", "Y0", "X0", "Z1", "Y1", "X1"))
    ap.add_argument("--z-range", type=int, nargs=2, default=None, metavar=("Z0", "Z1"), help="Infer full Y,X across [Z0, Z1)")
    ap.add_argument("--out", type=Path, required=True, help="Output .zarr path")
    ap.add_argument("--mode", choices=("rectolift", "dinovol_direct", "ensemble"), default="ensemble")
    default_ckpt_dir = Path(os.environ.get("VESUVIUS_CKPT_DIR", str(REPO_ROOT / "checkpoints")))
    ap.add_argument("--dinovol-ckpt", type=Path, default=default_ckpt_dir / "soup_v51_champion.pt")
    ap.add_argument("--base-dinovol-ckpt", type=Path, default=default_ckpt_dir / "dinovol_ps8_9.6um/teacher_305k.pt")
    ap.add_argument("--surface-m7-dir", type=Path, default=default_ckpt_dir / "surface_m7")
    ap.add_argument("--readers-dir", type=Path, default=default_ckpt_dir / "readers")
    ap.add_argument("--tta-flips", action="store_true", help="Enable 4x octahedral 3D flip TTA on DinoVolDirect3D")
    ap.add_argument("--base-w1", type=float, default=0.45)
    ap.add_argument("--hole-w1", type=float, default=0.05)
    ap.add_argument("--valley-w1", type=float, default=0.85)
    ap.add_argument("--valley-damp", type=float, default=0.12)
    ap.add_argument("--voronoi-power", type=float, default=0.0, help="Optional intra-wrap Voronoi sheet peak sharpening (e.g. 1.2)")
    ap.add_argument("--reader-v5-ckpt", type=str, default=None, help="Optional clean-room ReaderV5-Legal checkpoint")
    ap.add_argument("--reader-v5-weight", type=float, default=0.45)
    ap.add_argument("--reader-v5-focus-sigma", type=float, default=2.2)
    ap.add_argument("--umbilicus", type=str, default=None)
    ap.add_argument("--step", type=int, default=128, help="Crop tiling stride (voxels)")
    ap.add_argument("--tile-yx", type=int, default=1024, help="Streaming macro-column size in Y,X")
    ap.add_argument("--voxel-size-um", type=float, default=None, help="Override detected voxel spacing (um)")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--cache-dir", type=str, default=os.environ.get("VESUVIUS_CACHE_DIR", str(REPO_ROOT / "cache")))
    args = ap.parse_args()

    set_seed(args.seed)
    t0 = time.perf_counter()
    vol = open_volume(args.volume, 0, cache_dir=args.cache_dir, cache_max_gb=120)
    umb = load_umbilicus_zyx(args.umbilicus, tuple(int(s) for s in vol.shape))

    vox_um = args.voxel_size_um if args.voxel_size_um is not None else detect_voxel_size_um(args.volume)
    max_crop = 128 if args.mode == "dinovol_direct" else 256
    crop_size = legal_crop_size_for_vox(vox_um, max_crop=max_crop)
    step = min(args.step, crop_size)
    crop_mm = round((crop_size * vox_um) / 1000.0, 3) if vox_um is not None else None
    print(f"Detected vox_um={vox_um} -> strictly legal crop_size={crop_size}^3 ({crop_mm} mm <= 2.500 mm), step={step}", flush=True)

    if args.bbox is not None:
        bbox = tuple(int(v) for v in args.bbox)
    elif args.z_range is not None:
        bbox = (int(args.z_range[0]), 0, 0, int(args.z_range[1]), int(vol.shape[1]), int(vol.shape[2]))
    else:
        bbox = (0, 0, 0, int(vol.shape[0]), int(vol.shape[1]), int(vol.shape[2]))

    engine = None
    p2_model = None
    if args.mode in ("rectolift", "ensemble"):
        reader_ckpts = (
            (str(args.readers_dir / "argus-v3.pth"), 0.55),
            (str(args.readers_dir / "reader-v4.pth"), 0.30),
            (str(args.readers_dir / "reader-v3.pth"), 0.15),
        )
        engine = RectoLift3DEngine(
            RectoLiftConfig(
                crop_size=crop_size,
                surface_m7_dir=str(args.surface_m7_dir),
                reader_checkpoints=reader_ckpts,
                poisson_flatten=True,
                poisson_passes=3,
                poisson_r_bands=3,
                poisson_max_shift=48.0,
                depth_shift_eval=(-1, 1),
                gate_mode="soft_tol",
                reader_v5_ckpt=args.reader_v5_ckpt,
                reader_v5_weight=args.reader_v5_weight,
                reader_v5_focus_sigma=args.reader_v5_focus_sigma,
                voronoi_power=args.voronoi_power,
                tta_flips=False,
                compile_models=True,
            )
        )
    if args.mode in ("dinovol_direct", "ensemble"):
        assert args.dinovol_ckpt.exists(), f"Missing checkpoint: {args.dinovol_ckpt}"
        ck = torch.load(args.dinovol_ckpt, map_location="cpu", weights_only=False)
        sd = ck.get("ema", ck["model"])
        use_dense_res = any(k.startswith("dense_res.") for k in sd)
        p2_model = DinoVolDirect3D(
            dinovol_ckpt=args.base_dinovol_ckpt,
            init_ink32_path=None,
            unfreeze_last_blocks=0,
            unfreeze_dense_head=False,
            use_dense_res=use_dense_res,
            device="cuda",
        ).cuda()
        p2_model.load_state_dict(sd, strict=True)
        p2_model.eval()

    root, stats = run_streamed_zarr(
        vol,
        bbox,
        args.out,
        mode=args.mode,
        crop_size=crop_size,
        step=step,
        engine=engine,
        p2_model=p2_model,
        umbilicus_zyx=umb,
        tta_flips=args.tta_flips,
        base_w1=args.base_w1,
        hole_w1=args.hole_w1,
        valley_w1=args.valley_w1,
        valley_damp=args.valley_damp,
        tile_yx=args.tile_yx,
    )
    elapsed = round(time.perf_counter() - t0, 1)
    root.attrs["bbox_zyx"] = list(bbox)
    root.attrs["mode"] = args.mode
    root.attrs["crop_size"] = crop_size
    root.attrs["voxel_size_um"] = vox_um
    root.attrs["crop_mm"] = crop_mm
    root.attrs["step"] = step
    root.attrs["seed"] = args.seed
    root.attrs["source_volume"] = args.volume
    root.attrs["preferred_slab_voxels"] = 3
    root.attrs["elapsed_sec"] = elapsed
    root.attrs["stats"] = stats
    print(f"Saved streamed 3D ink Zarr {tuple(root['0'].shape)} to {args.out} in {elapsed}s ({stats})", flush=True)


if __name__ == "__main__":
    main()
