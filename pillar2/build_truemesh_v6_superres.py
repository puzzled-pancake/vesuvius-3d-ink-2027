"""Build Super-Resolution Multi-Scroll True-Mesh 3D Dataset (`truemesh_v6`) for DinoVol192-Skip3D v6.0.

100% PRIZE-COMPLIANT (ZERO RESERVED TOP-1/3 GP OVERLAP, ZERO HOLDOUT SCROLL OVERLAP):
  - PHerc0139 (9.362um / 113keV — exact match to 9/13 GP scrolls, NON-RESERVED):
      2.399um `new_canon_autoresearch_recipe` super-res oracle area-pooled onto native 9.362um .tifxyz!
  - PHerc0814 (9.362um / 113keV — NON-RESERVED):
      2.399um `new_canon_autoresearch_recipe` super-res oracle area-pooled onto native 9.362um .tifxyz!
  - PHercParis4 (7.91um / 54keV — NON-RESERVED, Grand Prize winning readable Greek columns):
      2.4um `new_canon_autoresearch_recipe` super-res oracle area-pooled onto native 7.91um .tifxyz!
  - PHerc1447 (8.640um / 116keV — exact match to 4/13 GP scrolls, STRICTLY legal bottom-2/3 z1 <= 15700 << 16198!):
      argus-v3 + reader-v4 consensus across all legal Band B segments!
  - UNTOUCHED ZERO-OVERLAP HOLDOUTS: PHerc0343 (116keV), PHerc0841 (113keV GT), PHerc0211 (113keV GP).

Each saved `160^3` `.npz` cube stores:
  - `ct`: uint8 [160, 160, 160] raw CT crop
  - `pos_pts`: float16 [Np, 3] local (z, y, x) exact recto ink points
  - `pos_nrm`: float16 [Np, 3] unit surface normals (for paired +-3.5, +-6.0 anti-bleed margin loss!)
  - `pos_prob`: float16 [Np] soft oracle ink confidence
  - `neg_recto`: float16 [Nr, 3] exact on-sheet blank papyrus points
  - `neg_nrm`: float16 [Nr, 3] unit normals on blank recto (enables auxiliary recto-surface head!)
  - `neg_crack`: float16 [Nc, 3] crack/delamination-rim hard negatives (>8 vox from ink)
"""
from __future__ import annotations

import json
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import tifffile
import torch
import torch.nn.functional as F
from scipy.ndimage import maximum_filter, minimum_filter

from vc_reader import tifxyz
from vesuvius.ink_detection.volume_io import open_volume, read_bbox_with_padding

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


def ls_p(prefix: str) -> list[str]:
    root = ET.fromstring(_urlopen_retry(f"{S3}?list-type=2&delimiter=/&prefix={prefix}"))
    return [p.text for p in root.findall("s3:CommonPrefixes/s3:Prefix", NS)]


def ls_k(prefix: str) -> list[str]:
    root = ET.fromstring(_urlopen_retry(f"{S3}?list-type=2&prefix={prefix}&max-keys=250"))
    return [c.find("s3:Key", NS).text for c in root.findall("s3:Contents", NS)]


def area_resize_2d(arr: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    """Exact area-pooled downsampling from high-res 2.4um ink oracle to native 9um/7.9um mesh grid."""
    if arr.shape == out_hw:
        return arr.astype(np.float32)
    t = torch.from_numpy(arr.astype(np.float32))[None, None]
    out = F.interpolate(t, size=out_hw, mode="area")[0, 0].numpy()
    return out


def extract_superres_segment(
    scroll: str,
    energy_keV: float,
    pixel_size_um: float,
    vol,
    seg_prefix: str,
    mesh_suffix: str,
    oracle_mode: str,  # "superres_2p4" or "argus_r4"
    dl_root: Path,
    out_dir: Path,
    *,
    is_gp_reserved: bool,
    reserved_z_min: int | None,
    z_min_allow: int,
    z_max_allow: int,
    max_ink_cubes: int,
    max_blank_cubes: int,
    cube_size: int = 160,
    rng: np.random.Generator,
) -> list[dict]:
    seg_name = seg_prefix.rstrip("/").split("/")[-1]
    ks = ls_k(seg_prefix)
    meta_ks = [
        k for k in ks
        if "mesh/" in k and "intermediate" not in k and k.endswith(f"{mesh_suffix}/meta.json")
    ]
    if not meta_ks:
        return []

    if oracle_mode == "superres_2p4":
        ora_ks = [k for k in ks if "ink-detection/" in k and "new_canon_autoresearch_recipe" in k and k.endswith(".tif")]
        if not ora_ks:
            return []
    else:
        arg_ks = [k for k in ks if "ink-detection/" in k and "argus-v3" in k and k.endswith(".tif")]
        r4_ks = [k for k in ks if "ink-detection/" in k and "reader-v4" in k and k.endswith(".tif")]
        if not (arg_ks and r4_ks):
            return []

    mesh_pref = meta_ks[0].rsplit("/", 1)[0] + "/"
    sdir = dl_root / f"{scroll}_{seg_name[:22]}"
    mdir = sdir / "mesh"
    mdir.mkdir(parents=True, exist_ok=True)
    for fn in ("meta.json", "x.tif", "y.tif", "z.tif"):
        loc = mdir / fn
        if not loc.exists():
            urllib.request.urlretrieve(S3 + mesh_pref + fn, loc)

    meta = json.loads((mdir / "meta.json").read_text())
    sc = meta.get("scale", [0.05, 0.05])
    sy_step, sx_step = (float(sc[0]), float(sc[1])) if isinstance(sc, list) else (float(sc), float(sc))
    x_grid = tifffile.imread(mdir / "x.tif")
    H = int(round((x_grid.shape[0] - 1) / sy_step)) + 1
    W = int(round((x_grid.shape[1] - 1) / sx_step)) + 1

    if oracle_mode == "superres_2p4":
        ora_loc = sdir / "oracle_2p4.tif"
        if not ora_loc.exists():
            urllib.request.urlretrieve(S3 + ora_ks[0], ora_loc)
        raw_ora = tifffile.imread(ora_loc)
        if raw_ora.ndim == 3:
            raw_ora = raw_ora[..., 0]
        p_hi = area_resize_2d(raw_ora, (H, W)) / 255.0
        # new_canon_autoresearch_recipe has label-smoothed blank floor ~0.13-0.17 (p50=33/255, p80=42/255) and crisp ink >=0.62 (p95=189/255)
        pos_hi_fn = lambda p: p >= 0.62
        neg_hi_fn = lambda p: p <= 0.22
        oracle_tag = ora_ks[0].split("/")[-1]
        p_sec = p_hi
    else:
        arg_loc = sdir / "argus_v3.tif"
        r4_loc = sdir / "reader_v4.tif"
        if not arg_loc.exists():
            urllib.request.urlretrieve(S3 + arg_ks[0], arg_loc)
        if not r4_loc.exists():
            urllib.request.urlretrieve(S3 + r4_ks[0], r4_loc)
        a = tifffile.imread(arg_loc)
        b = tifffile.imread(r4_loc)
        if a.ndim == 3:
            a = a[..., 0]
        if b.ndim == 3:
            b = b[..., 0]
        p_hi = area_resize_2d(a, (H, W)) / 255.0
        p_sec = area_resize_2d(b, (H, W)) / 255.0
        oracle_tag = "argus-v3+reader-v4"

    surf = tifxyz.read(str(mdir), mask=False)
    stride_c = 4
    Hc, Wc = H // stride_c, W // stride_c
    pts_c, val_c = surf.resample(
        origin=(0.0, 0.0),
        step=(sy_step * stride_c, sx_step * stride_c),
        size=(Hc, Wc),
        interpolation="linear",
        normals=False,
    )
    p1_c = p_hi[: Hc * stride_c : stride_c, : Wc * stride_c : stride_c]
    p2_c = p_sec[: Hc * stride_c : stride_c, : Wc * stride_c : stride_c]

    ink_cands = []
    blank_cands = []
    half_c = 16
    for uy_c in range(half_c, Hc - half_c, 22):
        for ux_c in range(half_c, Wc - half_c, 22):
            vc = val_c[uy_c - half_c : uy_c + half_c, ux_c - half_c : ux_c + half_c]
            if vc.mean() < 0.72:
                continue
            zc = float(pts_c[uy_c, ux_c, 2])
            if zc - cube_size // 2 < z_min_allow or zc + cube_size // 2 > z_max_allow:
                continue
            q1 = p1_c[uy_c - half_c : uy_c + half_c, ux_c - half_c : ux_c + half_c][vc]
            q2 = p2_c[uy_c - half_c : uy_c + half_c, ux_c - half_c : ux_c + half_c][vc]
            if oracle_mode == "superres_2p4":
                f_pos = float(pos_hi_fn(q1).mean())
                f_neg = float(neg_hi_fn(q1).mean())
            else:
                f_pos = float(((q1 >= 0.72) & (q2 >= 0.45)).mean())
                f_neg = float(((q1 <= 0.20) & (q2 <= 0.34)).mean())
            if f_pos >= 0.025 and f_neg >= 0.18:
                ink_cands.append((f_pos * min(1.0, f_neg / 0.35), uy_c * stride_c, ux_c * stride_c, pts_c[uy_c, ux_c]))
            elif f_pos == 0.0 and f_neg >= 0.78:
                blank_cands.append((float(rng.random()), uy_c * stride_c, ux_c * stride_c, pts_c[uy_c, ux_c]))

    ink_cands.sort(key=lambda t: t[0], reverse=True)
    blank_cands.sort(key=lambda t: t[0], reverse=True)

    picked = []
    chosen_3d = []
    for kind, pool, limit in [("ink", ink_cands, max_ink_cubes), ("blank", blank_cands, max_blank_cubes)]:
        cnt = 0
        for _, uy, ux, p3 in pool:
            if any(np.linalg.norm(p3 - q) < 115.0 for q in chosen_3d):
                continue
            chosen_3d.append(p3.copy())
            picked.append((kind, uy, ux, p3))
            cnt += 1
            if cnt >= limit:
                break

    saved = []
    S = cube_size
    uv_rad = 112
    for idx, (kind, uy, ux, p3) in enumerate(picked):
        if not np.all(np.isfinite(p3)):
            continue
        cz, cy, cx = int(round(float(p3[2]))), int(round(float(p3[1]))), int(round(float(p3[0])))
        z0, y0, x0 = cz - S // 2, cy - S // 2, cx - S // 2
        z1, y1, x1 = z0 + S, y0 + S, x0 + S
        if is_gp_reserved:
            assert reserved_z_min is not None and z1 < reserved_z_min, f"PRIZE VIOLATION: {scroll} z1={z1} >= {reserved_z_min}"
        if z0 < z_min_allow or z1 > z_max_allow:
            continue

        fname = f"v6_{scroll}_{seg_name[:14]}_{kind}_{idx:03d}_z{z0}_y{y0}_x{x0}.npz"
        fp = out_dir / fname
        if fp.exists():
            continue

        raw, _ = read_bbox_with_padding(vol, (z0, y0, x0, z1, y1, x1), fill_value=0)
        max_zero = 0.35 if scroll in ("PHerc0009B", "PHerc0306B", "PHercParis4") else 0.08
        if float((raw == 0).mean()) > max_zero or float((raw > 25).mean()) < 0.30:
            continue

        u0, v0 = max(0, uy - uv_rad), max(0, ux - uv_rad)
        u1, v1 = min(H, uy + uv_rad), min(W, ux + uv_rad)
        pts_uv, val_uv, nrm_uv = surf.resample(
            origin=(u0 * sy_step, v0 * sx_step),
            step=(sy_step, sx_step),
            size=(u1 - u0, v1 - v0),
            interpolation="bicubic",
            normals=True,
        )
        q1_uv = p_hi[u0:u1, v0:v1]
        q2_uv = p_sec[u0:u1, v0:v1]

        lz = pts_uv[..., 2] - z0
        ly = pts_uv[..., 1] - y0
        lx = pts_uv[..., 0] - x0
        nz, ny, nx = nrm_uv[..., 2], nrm_uv[..., 1], nrm_uv[..., 0]
        nn = np.sqrt(nz * nz + ny * ny + nx * nx)
        in_core = (
            val_uv
            & (nn > 0.5)
            & (lz >= 14.0) & (lz <= S - 15.0)
            & (ly >= 14.0) & (ly <= S - 15.0)
            & (lx >= 14.0) & (lx <= S - 15.0)
        )
        if int(in_core.sum()) < 256:
            continue

        iz = np.clip(np.round(lz).astype(np.int32), 0, S - 1)
        iy = np.clip(np.round(ly).astype(np.int32), 0, S - 1)
        ix = np.clip(np.round(lx).astype(np.int32), 0, S - 1)
        ct_at = raw[iz, iy, ix]

        if oracle_mode == "superres_2p4":
            pos_m = in_core & (q1_uv >= 0.62) & (ct_at >= 36)
            neg_m = in_core & (q1_uv <= 0.22)
            prob_at = np.clip((q1_uv - 0.13) / 0.80, 0.0, 1.0)
        else:
            pos_m = in_core & (q1_uv >= 0.72) & (q2_uv >= 0.45) & (ct_at >= 38)
            neg_m = in_core & (q1_uv <= 0.20) & (q2_uv <= 0.34)
            prob_at = 0.6 * q1_uv + 0.4 * q2_uv

        pos_pts = np.stack([lz[pos_m], ly[pos_m], lx[pos_m]], axis=-1).astype(np.float32)
        pos_nrm = np.stack([nz[pos_m], ny[pos_m], nx[pos_m]], axis=-1).astype(np.float32)
        pos_nrm /= np.maximum(np.linalg.norm(pos_nrm, axis=-1, keepdims=True), 1e-6)
        pos_prob = prob_at[pos_m].astype(np.float32)

        neg_recto = np.stack([lz[neg_m], ly[neg_m], lx[neg_m]], axis=-1).astype(np.float32)
        neg_nrm = np.stack([nz[neg_m], ny[neg_m], nx[neg_m]], axis=-1).astype(np.float32)
        neg_nrm /= np.maximum(np.linalg.norm(neg_nrm, axis=-1, keepdims=True), 1e-6)

        if kind == "ink" and (len(pos_pts) < 48 or len(neg_recto) < 64):
            continue
        if kind == "blank" and len(neg_recto) < 256:
            continue

        ct_min5 = minimum_filter(raw, size=5)
        crack_m = (raw >= 44) & (ct_min5 <= 22)
        core_m = np.zeros((S, S, S), dtype=bool)
        core_m[14 : S - 14, 14 : S - 14, 14 : S - 14] = True
        crack_m &= core_m
        if len(pos_pts) > 0:
            pos_grid = np.zeros((S, S, S), dtype=np.uint8)
            p_i = np.clip(np.round(pos_pts).astype(np.int32), 0, S - 1)
            pos_grid[p_i[:, 0], p_i[:, 1], p_i[:, 2]] = 1
            crack_m &= ~(maximum_filter(pos_grid, size=17) > 0)
        neg_crack = np.argwhere(crack_m).astype(np.float32)

        def _cap(arr, cap, extras=()):
            if len(arr) <= cap:
                return (arr, *extras) if extras else arr
            sel = rng.choice(len(arr), cap, replace=False)
            return (arr[sel], *[e[sel] for e in extras]) if extras else arr[sel]

        pos_pts, pos_nrm, pos_prob = _cap(pos_pts, 8192, (pos_nrm, pos_prob))
        neg_recto, neg_nrm = _cap(neg_recto, 12288, (neg_nrm,))
        neg_crack = _cap(neg_crack, 8192)

        np.savez_compressed(
            fp,
            ct=raw.astype(np.uint8),
            pos_pts=pos_pts.astype(np.float16),
            pos_nrm=pos_nrm.astype(np.float16),
            pos_prob=pos_prob.astype(np.float16),
            neg_recto=neg_recto.astype(np.float16),
            neg_nrm=neg_nrm.astype(np.float16),
            neg_crack=neg_crack.astype(np.float16),
        )
        saved.append(
            {
                "file": str(fp),
                "scroll": scroll,
                "segment": seg_name,
                "oracle": oracle_tag,
                "kind": kind,
                "energy_keV": energy_keV,
                "pixel_size_um": pixel_size_um,
                "bbox_zyx": [z0, y0, x0, z1, y1, x1],
                "is_grand_prize_reserved_scroll": is_gp_reserved,
                "reserved_z_min": reserved_z_min,
                "n_pos": int(len(pos_pts)),
                "n_neg_recto": int(len(neg_recto)),
                "n_neg_crack": int(len(neg_crack)),
            }
        )
    return saved


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(202706)
    reg = json.loads(Path("/home/davidb/.gemini/antigravity/scratch/vesuvius/scroll_registry.json").read_text())
    out_dir = Path("/home/davidb/.gemini/antigravity/scratch/vesuvius/data/truemesh_v6")
    dl_root = out_dir / "_raw_segments"
    out_dir.mkdir(parents=True, exist_ok=True)
    dl_root.mkdir(parents=True, exist_ok=True)
    cache = "/home/davidb/.gemini/antigravity/scratch/vesuvius/cache"

    man_path = out_dir / "manifest.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else []

    jobs = [
        # 1. PHerc0009B (8.640um / 116keV — FIRST-EVER 2.401um SUPER-RES on native 116keV! 100% NON-RESERVED!)
        {
            "scroll": "PHerc0009B",
            "vol_id": "20250521125136",
            "vol_url": S3 + "PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr/",
            "energy_keV": 116.0,
            "pixel_size_um": 8.64,
            "mesh_suffix": "20250521125136-8.64um.tifxyz",
            "oracle_mode": "superres_2p4",
            "is_gp_reserved": False,
            "reserved_z_min": None,
            "z_min_allow": 200,
            "z_max_allow": 25000,
            "max_segs": 20,
            "max_ink_per_seg": 24,
            "max_blank_per_seg": 4,
            "target_total": 360,
        },
        # 2. PHerc0306B (8.640um / 116keV — 100% NON-RESERVED First-Letters winner!)
        {
            "scroll": "PHerc0306B",
            "vol_id": "20250521133212",
            "vol_url": S3 + "PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked.zarr/",
            "energy_keV": 116.0,
            "pixel_size_um": 8.64,
            "mesh_suffix": "20250521133212-8.64um.tifxyz",
            "oracle_mode": "argus_r4",
            "is_gp_reserved": False,
            "reserved_z_min": None,
            "z_min_allow": 200,
            "z_max_allow": 25000,
            "max_segs": 4,
            "max_ink_per_seg": 48,
            "max_blank_per_seg": 8,
            "target_total": 60,
        },
        # 3. PHerc0800 (8.640um / 116keV — STRICTLY legal bottom-2/3 z1 <= 15700 << 16198!)
        {
            "scroll": "PHerc0800",
            "vol_id": "20250521135224",
            "mesh_suffix": "20250521135224-8.64um.tifxyz",
            "oracle_mode": "argus_r4",
            "is_gp_reserved": True,
            "reserved_z_min": 16198,
            "z_min_allow": 200,
            "z_max_allow": 15700,
            "max_segs": 6,
            "max_ink_per_seg": 28,
            "max_blank_per_seg": 6,
            "target_total": 140,
        },
        # 4. PHerc0139 (9.362um / 113keV — EXACT match to 9/13 GP scrolls, NON-RESERVED!)
        {
            "scroll": "PHerc0139",
            "vol_id": "20250728140407",
            "mesh_suffix": "20250728140407-9.362um.tifxyz",
            "oracle_mode": "superres_2p4",
            "is_gp_reserved": False,
            "reserved_z_min": None,
            "z_min_allow": 200,
            "z_max_allow": 20700,
            "max_segs": 18,
            "max_ink_per_seg": 24,
            "max_blank_per_seg": 5,
            "target_total": 450,
        },
        # 5. PHerc0814 (9.362um / 113keV — NON-RESERVED!)
        {
            "scroll": "PHerc0814",
            "vol_id": "20250804134230",
            "mesh_suffix": "20250804134230-9.362um.tifxyz",
            "oracle_mode": "superres_2p4",
            "is_gp_reserved": False,
            "reserved_z_min": None,
            "z_min_allow": 200,
            "z_max_allow": 19100,
            "max_segs": 19,
            "max_ink_per_seg": 16,
            "max_blank_per_seg": 3,
            "target_total": 260,
        },
        # 6. PHerc1447 (8.640um / 116keV — STRICTLY legal bottom-2/3 z1 <= 15700 << 16198!)
        {
            "scroll": "PHerc1447",
            "vol_id": "20250521151220",
            "mesh_suffix": "20250521151220-8.64um.tifxyz",
            "oracle_mode": "argus_r4",
            "is_gp_reserved": True,
            "reserved_z_min": 16198,
            "z_min_allow": 8000,
            "z_max_allow": 15700,
            "max_segs": 18,
            "max_ink_per_seg": 22,
            "max_blank_per_seg": 5,
            "target_total": 320,
        },
        # 7. PHercParis4 (7.91um / 54keV — NON-RESERVED, Grand Prize Greek columns!)
        {
            "scroll": "PHercParis4",
            "vol_id": "20230205180739",
            "mesh_suffix": "20230205180739-7.91um.tifxyz",
            "oracle_mode": "superres_2p4",
            "is_gp_reserved": False,
            "reserved_z_min": None,
            "z_min_allow": 200,
            "z_max_allow": 14000,
            "max_segs": 18,
            "max_ink_per_seg": 16,
            "max_blank_per_seg": 3,
            "target_total": 260,
        },
    ]

    for job in jobs:
        sc = job["scroll"]
        if sc in reg:
            tv = next(v for v in reg[sc]["volumes"] if v["id"] == job["vol_id"])
            vol_url = tv["url"]
            e_kev = float(tv["energy_keV"])
            px_um = float(tv["pixel_size_um"])
        else:
            vol_url = job["vol_url"]
            e_kev = float(job["energy_keV"])
            px_um = float(job["pixel_size_um"])
        vol = open_volume(vol_url, 0, cache_dir=cache, cache_max_gb=160)
        segs = [sp for sp in ls_p(f"{sc}/segments/") if not sp.endswith("/raw/")]
        print(f"\n=== [{sc}] {e_kev}keV {px_um}um ({job['oracle_mode']}) | {len(segs)} segs ===", flush=True)
        got_sc = sum(1 for r in manifest if r["scroll"] == sc)
        for sp in segs[: job["max_segs"]]:
            if got_sc >= job["target_total"]:
                break
            try:
                recs = extract_superres_segment(
                    sc,
                    e_kev,
                    px_um,
                    vol,
                    sp,
                    job["mesh_suffix"],
                    job["oracle_mode"],
                    dl_root,
                    out_dir,
                    is_gp_reserved=job["is_gp_reserved"],
                    reserved_z_min=job["reserved_z_min"],
                    z_min_allow=job["z_min_allow"],
                    z_max_allow=job["z_max_allow"],
                    max_ink_cubes=job["max_ink_per_seg"],
                    max_blank_cubes=job["max_blank_per_seg"],
                    rng=rng,
                )
            except Exception as e:
                print(f"  [{sc} {sp.split('/')[-2][:20]}] WARN: {e}", flush=True)
                continue
            if recs:
                manifest.extend(recs)
                got_sc += len(recs)
                man_path.write_text(json.dumps(manifest, indent=2))
                print(
                    f"  [{sc} {sp.split('/')[-2][:22]}] +{len(recs)} cubes (scroll={got_sc}/{job['target_total']}, total={len(manifest)}, {time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )

    print(f"\nALL truemesh_v6 EXTRACTION COMPLETE! Total={len(manifest)} cubes in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
