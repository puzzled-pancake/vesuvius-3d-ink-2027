"""Build 100% Legal Clean-Room 21-Slice Surface-Volume Dataset for `ReaderV5-Legal` (Track A $150k Prize).

ZERO RESERVED TOP-1/3 GP OVERLAP, ZERO HOLDOUT SCROLL OVERLAP:
  - PHerc0139 (9.362um / 113keV, NON-RESERVED): native 9.362um S3 surface volumes + 2.399um super-res oracle!
  - PHerc0814 (9.362um / 113keV, NON-RESERVED): native 9.362um S3 surface volumes + 2.399um super-res oracle!
  - PHerc1447 (8.640um / 116keV, STRICTLY legal bottom-2/3 z1 <= 15700 << 16198): native 8.64um SVs + argus-v3/reader-v4!
  - PHercParis4 (7.91um / 54keV, NON-RESERVED): native 7.91um SVs + 2.4um super-res oracle!
  - UNTOUCHED HOLDOUTS: PHerc0343, PHerc0841, PHerc0211.

Saves `25`-slice (d=-12..+12) 384x384 uint8 patches + float16/uint8 soft ink maps (`~1.2 GB` total)
so `train_readerv5_legal.py` can inject smooth synthetic +-3.5 voxel peel warps on the fly and supervise
`AutoFocus(dz)` + `pol_head(side)` + `VolumetricReader(ink)` from scratch on Colab A100/H100!
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import tifffile
import torch
import torch.nn.functional as F

try:
    from vesuvius.ink_detection.volume_io import open_volume
except Exception:
    import zarr

    def open_volume(path: str | Path, resolution: int | str = 0, **kwargs):
        src = str(path).rstrip("/")
        if "://" in src:
            store = zarr.storage.FsspecStore.from_url(src, read_only=True)
        else:
            store = src
        root = zarr.open(store=store, mode="r")
        if hasattr(root, "keys") and str(resolution) in root:
            return root[str(resolution)]
        return root

S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def _urlopen_retry(url: str, timeout: int = 20, retries: int = 5) -> bytes:
    for attempt in range(retries):
        try:
            return urllib.request.urlopen(url, timeout=timeout).read()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(3.0 * (attempt + 1))
    raise RuntimeError(url)


def _urlretrieve_retry(url: str, dest: Path, retries: int = 5) -> None:
    for attempt in range(retries):
        try:
            urllib.request.urlretrieve(url, dest)
            return
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(3.0 * (attempt + 1))


def ls_p(prefix: str) -> list[str]:
    root = ET.fromstring(_urlopen_retry(f"{S3}?list-type=2&delimiter=/&prefix={prefix}"))
    return [p.text for p in root.findall("s3:CommonPrefixes/s3:Prefix", NS)]


def ls_k(prefix: str) -> list[str]:
    root = ET.fromstring(_urlopen_retry(f"{S3}?list-type=2&prefix={prefix}&max-keys=250"))
    return [c.find("s3:Key", NS).text for c in root.findall("s3:Contents", NS)]


def area_resize_2d(arr: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    if arr.shape == out_hw:
        return arr.astype(np.float32)
    t = torch.from_numpy(arr.astype(np.float32))[None, None]
    return F.interpolate(t, size=out_hw, mode="area")[0, 0].numpy()


def extract_sv_patches(
    scroll: str,
    sv_suffix: str,
    oracle_mode: str,
    mesh_suffix: str | None,
    *,
    is_gp_reserved: bool,
    reserved_z_min: int | None,
    z_max_allow: int | None,
    max_segs: int,
    patches_per_seg: int,
    target_total: int,
    out_dir: Path,
    dl_root: Path,
    cache_dir: str,
    rng: np.random.Generator,
    manifest: list[dict],
) -> None:
    segs = [sp for sp in ls_p(f"{scroll}/segments/") if not sp.endswith("/raw/")]
    got = sum(1 for r in manifest if r["scroll"] == scroll)
    print(f"\n=== [ReaderV5-Legal Data] {scroll} ({oracle_mode}) | {len(segs)} segs ===", flush=True)

    for sp in segs[:max_segs]:
        if got >= target_total:
            break
        seg_name = sp.rstrip("/").split("/")[-1]
        sv_dirs = ls_p(sp + "surface-volumes/")
        sv_match = next((x for x in sv_dirs if x.rstrip("/").endswith(sv_suffix)), None)
        if not sv_match:
            continue
        ks = ls_k(sp + "ink-detection/")
        if oracle_mode == "superres_2p4":
            ora_k = next((k for k in ks if "new_canon_autoresearch_recipe" in k and k.endswith(".tif")), None)
            if not ora_k:
                continue
        else:
            arg_k = next((k for k in ks if "argus-v3" in k and k.endswith(".tif")), None)
            r4_k = next((k for k in ks if "reader-v4" in k and k.endswith(".tif")), None)
            if not (arg_k and r4_k):
                continue

        # If GP scroll (PHerc1447), load mesh to enforce strict z1 <= z_max_allow << reserved_z_min per patch!
        surf_z_coarse = None
        if is_gp_reserved:
            assert reserved_z_min is not None and z_max_allow is not None and mesh_suffix is not None
            m_dirs = ls_p(sp + "mesh/")
            m_match = next((x for x in m_dirs if x.rstrip("/").endswith(mesh_suffix)), None)
            if not m_match:
                continue
            mdir = dl_root / f"{scroll}_{seg_name[:20]}" / "mesh"
            mdir.mkdir(parents=True, exist_ok=True)
            for fn in ("meta.json", "x.tif", "y.tif", "z.tif"):
                loc = mdir / fn
                if not loc.exists():
                    _urlretrieve_retry(S3 + m_match + fn, loc)
            z_lo = tifffile.imread(mdir / "z.tif").astype(np.float32)
            surf_z_coarse = z_lo

        try:
            sv = open_volume(S3 + sv_match, 0, cache_dir=cache_dir, cache_max_gb=160)
            D, H, W = sv.shape
        except Exception as e:
            print(f"  skip {seg_name[:20]}: SV open err {e}", flush=True)
            continue
        if D < 25 or H < 420 or W < 420:
            continue

        sdir = dl_root / f"{scroll}_{seg_name[:20]}"
        sdir.mkdir(parents=True, exist_ok=True)
        if oracle_mode == "superres_2p4":
            loc = sdir / "oracle_2p4.tif"
            if not loc.exists():
                _urlretrieve_retry(S3 + ora_k, loc)
            raw = tifffile.imread(loc)
            if raw.ndim == 3:
                raw = raw[..., 0]
            p_ink = area_resize_2d(raw, (H, W)) / 255.0
            # Map label-smoothed 2.4um floor (~0.13) cleanly to [0, 1] soft ink target
            ink_soft = np.clip((p_ink - 0.14) / 0.78, 0.0, 1.0)
            pos_th, neg_th = 0.52, 0.12
            ora_tag = ora_k.split("/")[-1]
        else:
            la, lb = sdir / "argus_v3.tif", sdir / "reader_v4.tif"
            if not la.exists():
                _urlretrieve_retry(S3 + arg_k, la)
            if not lb.exists():
                _urlretrieve_retry(S3 + r4_k, lb)
            a, b = tifffile.imread(la), tifffile.imread(lb)
            if a.ndim == 3:
                a = a[..., 0]
            if b.ndim == 3:
                b = b[..., 0]
            raw_blend = 0.60 * area_resize_2d(a, (H, W)) / 255.0 + 0.40 * area_resize_2d(b, (H, W)) / 255.0
            # reader-v4 has a label-smoothed blank floor around ~0.20-0.25 -> rescale cleanly to [0, 1]
            ink_soft = np.clip((raw_blend - 0.22) / 0.62, 0.0, 1.0)
            pos_th, neg_th = 0.52, 0.18
            ora_tag = "argus-v3+reader-v4"

        # Find ink-rich + blank 384x384 tiles
        tile = 384
        ink_cands, blank_cands = [], []
        for y0 in range(0, H - tile + 1, 256):
            for x0 in range(0, W - tile + 1, 256):
                if surf_z_coarse is not None:
                    zh, zw = surf_z_coarse.shape
                    ry0, ry1 = int(y0 * zh / H), max(int(y0 * zh / H) + 1, int((y0 + tile) * zh / H))
                    rx0, rx1 = int(x0 * zw / W), max(int(x0 * zw / W) + 1, int((x0 + tile) * zw / W))
                    zsub = surf_z_coarse[ry0:ry1, rx0:rx1]
                    zv = zsub[zsub > 0]
                    if len(zv) == 0 or float(zv.max()) > float(z_max_allow):
                        continue
                sub_p = ink_soft[y0 : y0 + tile, x0 : x0 + tile]
                fp_ = float((sub_p >= pos_th).mean())
                fn_ = float((sub_p <= neg_th).mean())
                if fp_ >= 0.025 and fn_ >= 0.25:
                    ink_cands.append((fp_, y0, x0))
                elif fp_ < 0.002 and fn_ >= 0.85:
                    blank_cands.append((float(rng.random()), y0, x0))

        ink_cands.sort(reverse=True)
        blank_cands.sort(reverse=True)
        n_ink = max(1, int(round(patches_per_seg * 0.82)))
        n_blk = max(1, patches_per_seg - n_ink)
        picks = [("ink", y, x) for _, y, x in ink_cands[: n_ink * 2]] + [("blank", y, x) for _, y, x in blank_cands[: n_blk * 2]]

        mid = D // 2
        d0, d1 = mid - 12, mid + 13  # 25 layers (-12..+12) so synthetic +-3.5 warp stays inside!
        saved_seg = 0
        chosen_yx: list[tuple[int, int]] = []
        for kind, y0, x0 in picks:
            if saved_seg >= patches_per_seg or got >= target_total:
                break
            if any(abs(y0 - py) < 280 and abs(x0 - px) < 280 for py, px in chosen_yx):
                continue
            fname = f"rv5_{scroll}_{seg_name[:14]}_{kind}_y{y0}_x{x0}.npz"
            fp = out_dir / fname
            if fp.exists():
                chosen_yx.append((y0, x0))
                saved_seg += 1
                continue
            slab = np.asarray(sv[d0:d1, y0 : y0 + tile, x0 : x0 + tile])
            if slab.shape != (25, tile, tile):
                continue
            valid = slab[12] > 10
            if float(valid.mean()) < 0.65:
                continue
            tgt = (ink_soft[y0 : y0 + tile, x0 : x0 + tile] * 255.0).round().clip(0, 255).astype(np.uint8)
            np.savez_compressed(fp, slab=slab.astype(np.uint8), ink=tgt, valid=valid.astype(np.uint8))
            chosen_yx.append((y0, x0))
            saved_seg += 1
            got += 1
            manifest.append(
                {
                    "file": str(fp),
                    "scroll": scroll,
                    "segment": seg_name,
                    "oracle": ora_tag,
                    "kind": kind,
                    "y0": int(y0),
                    "x0": int(x0),
                    "is_gp_reserved": is_gp_reserved,
                    "reserved_z_min": reserved_z_min,
                    "z_max_allow": z_max_allow,
                }
            )
        if saved_seg > 0:
            (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
            print(f"  [{scroll} {seg_name[:22]}] +{saved_seg} 25x384^2 patches (scroll={got}/{target_total}, total={len(manifest)})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/home/davidb/.gemini/antigravity/scratch/vesuvius/data/readerv5_legal_25x384"))
    ap.add_argument("--dl-root", type=Path, default=Path("/home/davidb/.gemini/antigravity/scratch/vesuvius/data/truemesh_v6/_raw_segments"))
    ap.add_argument("--cache-dir", type=str, default="/home/davidb/.gemini/antigravity/scratch/vesuvius/cache")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = np.random.default_rng(202708)
    out_dir = args.out_dir
    dl_root = args.dl_root
    out_dir.mkdir(parents=True, exist_ok=True)
    dl_root.mkdir(parents=True, exist_ok=True)
    cache = args.cache_dir

    man_path = out_dir / "manifest.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else []

    specs = [
        ("PHerc0139", "9.362um-1.2m-113keV-volume-20250728140407.zarr", "superres_2p4", None, False, None, None, 30, 24, 560),
        ("PHerc0814", "9.362um-1.2m-113keV-volume-20250804134230.zarr", "superres_2p4", None, False, None, None, 19, 18, 320),
        # FIRST-EVER 2.401um super-res on native 8.64um / 116keV (100% NON-RESERVED!)
        ("PHerc0009B", "8.64um-1.2m-116keV-volume-20250521125136.zarr", "superres_2p4", None, False, None, None, 20, 24, 420),
        ("PHerc0306B", "8.64um-1.2m-116keV-volume-20250521133212.zarr", "argus_r4", None, False, None, None, 4, 60, 60),
        ("PHerc1447", "8.64um-1.2m-116keV-volume-20250521151220.zarr", "argus_r4", "20250521151220-8.64um.tifxyz", True, 16198, 15700, 24, 55, 360),
        ("PHerc0800", "8.64um-1.2m-116keV-volume-20250521135224.zarr", "argus_r4", "20250521135224-8.64um.tifxyz", True, 16198, 15700, 6, 32, 160),
    ]
    for sc, sv_suf, om, msuf, is_gp, rz, zmax, msegs, pps, tot in specs:
        extract_sv_patches(
            sc, sv_suf, om, msuf,
            is_gp_reserved=is_gp, reserved_z_min=rz, z_max_allow=zmax,
            max_segs=msegs, patches_per_seg=pps, target_total=tot,
            out_dir=out_dir, dl_root=dl_root, cache_dir=cache, rng=rng, manifest=manifest,
        )
    print(f"\nDONE ReaderV5-Legal dataset: {len(manifest)} 25x384^2 patches in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
