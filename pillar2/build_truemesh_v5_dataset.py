"""Build true-mesh 113 keV and 116 keV sparse-point cubes for DinoVolDirect-3D v5.1.

Extracts 3D recto coordinates and analytical unit surface normals from pre-traced `.tifxyz`
meshes paired with full-resolution `argus-v3.tif` and `reader-v4.tif` consensus ink maps on:
  - 116 keV / 8.64 um: PHerc1447 legal bottom-2/3 Band B (`8000 <= z0 < z1 <= 15900 < 16198`),
    disjoint from reserved top-1/3 z and from Band A (`z = 3016..7194`, held out for validation).
  - 113 keV / 9.36 um: PHerc0814 (non-reserved scroll, 10 segments), disjoint from PHerc0841.

Each saved `160^3` cube `.npz` contains:
  - `ct`: uint8 [160, 160, 160] raw CT volume
  - `pos_pts`: float16 [Np, 3] local (z, y, x) consensus ink points
  - `pos_nrm`: float16 [Np, 3] analytical unit normal (nz, ny, nx)
  - `neg_recto`: float16 [Nr, 3] on-sheet background papyrus points
  - `neg_crack`: float16 [Nc, 3] delamination/crack-rim hard negatives (>8 vox from ink)
"""
from __future__ import annotations

import json
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import maximum_filter, minimum_filter

from vc_reader import tifxyz
from vesuvius.ink_detection.volume_io import open_volume, read_bbox_with_padding

S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def ls_p(prefix: str) -> list[str]:
    root = ET.fromstring(urllib.request.urlopen(f"{S3}?list-type=2&delimiter=/&prefix={prefix}", timeout=15).read())
    return [p.text for p in root.findall("s3:CommonPrefixes/s3:Prefix", NS)]


def ls_k(prefix: str) -> list[str]:
    root = ET.fromstring(urllib.request.urlopen(f"{S3}?list-type=2&prefix={prefix}&max-keys=150", timeout=15).read())
    return [c.find("s3:Key", NS).text for c in root.findall("s3:Contents", NS)]


def extract_cubes_from_segment(
    scroll: str,
    energy_keV: float,
    pixel_size_um: float,
    vol,
    seg_prefix: str,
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
    arg_ks = [k for k in ks if "argus-v3" in k and k.endswith(".tif")]
    r4_ks = [k for k in ks if "reader-v4" in k and k.endswith(".tif")]
    meta_ks = [k for k in ks if "mesh/" in k and "intermediate" not in k and k.endswith("meta.json")]
    if not (arg_ks and r4_ks and meta_ks):
        return []

    mesh_pref = meta_ks[0].rsplit("/", 1)[0] + "/"
    sdir = dl_root / f"{scroll}_{seg_name[:22]}"
    mdir = sdir / "mesh"
    mdir.mkdir(parents=True, exist_ok=True)
    for fn in ("meta.json", "x.tif", "y.tif", "z.tif"):
        loc = mdir / fn
        if not loc.exists():
            urllib.request.urlretrieve(S3 + mesh_pref + fn, loc)

    arg_loc = sdir / "argus_v3.tif"
    r4_loc = sdir / "reader_v4.tif"
    if not arg_loc.exists():
        urllib.request.urlretrieve(S3 + arg_ks[0], arg_loc)
    if not r4_loc.exists():
        urllib.request.urlretrieve(S3 + r4_ks[0], r4_loc)

    meta = json.loads((mdir / "meta.json").read_text())
    sc = meta.get("scale", [0.05, 0.05])
    sy_step, sx_step = (float(sc[0]), float(sc[1])) if isinstance(sc, list) else (float(sc), float(sc))

    arg = tifffile.imread(arg_loc)
    r4 = tifffile.imread(r4_loc)
    if arg.ndim == 3:
        arg = arg[..., 0]
    if r4.ndim == 3:
        r4 = r4[..., 0]
    H, W = min(arg.shape[0], r4.shape[0]), min(arg.shape[1], r4.shape[1])
    arg = arg[:H, :W]
    r4 = r4[:H, :W]
    p_arg = arg.astype(np.float32) / 255.0
    p_r4 = r4.astype(np.float32) / 255.0

    surf = tifxyz.read(str(mdir), mask=False)
    # Resample at coarse stride 4 first to find candidate ink & blank patch centers quickly!
    stride_c = 4
    Hc, Wc = H // stride_c, W // stride_c
    pts_c, val_c = surf.resample(
        origin=(0.0, 0.0),
        step=(sy_step * stride_c, sx_step * stride_c),
        size=(Hc, Wc),
        interpolation="linear",
        normals=False,
    )
    pa_c = p_arg[: Hc * stride_c : stride_c, : Wc * stride_c : stride_c]
    pr_c = p_r4[: Hc * stride_c : stride_c, : Wc * stride_c : stride_c]

    # Candidate grid of 128x128 UV patches (step=96 UV px)
    ink_cands = []
    blank_cands = []
    half_c = 16  # 64 UV px half-window
    for uy_c in range(half_c, Hc - half_c, 24):
        for ux_c in range(half_c, Wc - half_c, 24):
            vc = val_c[uy_c - half_c : uy_c + half_c, ux_c - half_c : ux_c + half_c]
            if vc.mean() < 0.70:
                continue
            zc = float(pts_c[uy_c, ux_c, 2])
            if zc - cube_size // 2 < z_min_allow or zc + cube_size // 2 > z_max_allow:
                continue
            pac = pa_c[uy_c - half_c : uy_c + half_c, ux_c - half_c : ux_c + half_c][vc]
            prc = pr_c[uy_c - half_c : uy_c + half_c, ux_c - half_c : ux_c + half_c][vc]
            f_pos = float(((pac >= 0.72) & (prc >= 0.45)).mean())
            f_neg = float(((pac <= 0.20) & (prc <= 0.34)).mean())
            if f_pos >= 0.03 and f_neg >= 0.15:
                ink_cands.append((f_pos * min(1.0, f_neg / 0.35), uy_c * stride_c, ux_c * stride_c, pts_c[uy_c, ux_c]))
            elif f_pos == 0.0 and f_neg >= 0.75:
                blank_cands.append((float(rng.random()), uy_c * stride_c, ux_c * stride_c, pts_c[uy_c, ux_c]))

    ink_cands.sort(key=lambda t: t[0], reverse=True)
    blank_cands.sort(key=lambda t: t[0], reverse=True)

    # Spatially deduplicate in 3D (>= 110 vox apart!)
    picked = []
    chosen_3d = []
    for kind, pool, limit in [("ink", ink_cands, max_ink_cubes), ("blank", blank_cands, max_blank_cubes)]:
        cnt = 0
        for _, uy, ux, p3 in pool:
            if any(np.linalg.norm(p3 - q) < 110.0 for q in chosen_3d):
                continue
            chosen_3d.append(p3.copy())
            picked.append((kind, uy, ux, p3))
            cnt += 1
            if cnt >= limit:
                break

    saved = []
    S = cube_size
    uv_rad = 110  # 220x220 UV patch fully covers any 160^3 cube intersection!
    for idx, (kind, uy, ux, p3) in enumerate(picked):
        cz, cy, cx = int(round(float(p3[2]))), int(round(float(p3[1]))), int(round(float(p3[0])))
        z0, y0, x0 = cz - S // 2, cy - S // 2, cx - S // 2
        z1, y1, x1 = z0 + S, y0 + S, x0 + S
        # ABSOLUTE HARD PRIZE-RULE GUARD
        if is_gp_reserved:
            assert reserved_z_min is not None and z1 < reserved_z_min, f"PRIZE VIOLATION: {scroll} z1={z1} >= {reserved_z_min}"
        if z0 < z_min_allow or z1 > z_max_allow:
            continue

        raw, _ = read_bbox_with_padding(vol, (z0, y0, x0, z1, y1, x1), fill_value=0)
        if float((raw == 0).mean()) > 0.02 or float((raw > 25).mean()) < 0.35:
            continue

        # Resample EXACT 1-vox UV patch with analytical normals around (uy, ux)
        u0 = max(0, uy - uv_rad)
        v0 = max(0, ux - uv_rad)
        u1 = min(H, uy + uv_rad)
        v1 = min(W, ux + uv_rad)
        uh, vw = u1 - u0, v1 - v0
        pts_uv, val_uv, nrm_uv = surf.resample(
            origin=(u0 * sy_step, v0 * sx_step),
            step=(sy_step, sx_step),
            size=(uh, vw),
            interpolation="bicubic",
            normals=True,
        )
        pa_uv = p_arg[u0:u1, v0:v1]
        pr_uv = p_r4[u0:u1, v0:v1]

        # Convert xyz -> local zyx inside [14 .. S-14)
        lz = pts_uv[..., 2] - z0
        ly = pts_uv[..., 1] - y0
        lx = pts_uv[..., 0] - x0
        nz = nrm_uv[..., 2]
        ny = nrm_uv[..., 1]
        nx = nrm_uv[..., 0]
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

        pos_m = in_core & (pa_uv >= 0.72) & (pr_uv >= 0.45) & (ct_at >= 38)
        neg_m = in_core & (pa_uv <= 0.20) & (pr_uv <= 0.34)

        pos_pts = np.stack([lz[pos_m], ly[pos_m], lx[pos_m]], axis=-1).astype(np.float32)
        pos_nrm = np.stack([nz[pos_m], ny[pos_m], nx[pos_m]], axis=-1).astype(np.float32)
        pos_nrm /= np.maximum(np.linalg.norm(pos_nrm, axis=-1, keepdims=True), 1e-6)
        neg_recto = np.stack([lz[neg_m], ly[neg_m], lx[neg_m]], axis=-1).astype(np.float32)

        if kind == "ink" and (len(pos_pts) < 48 or len(neg_recto) < 64):
            continue
        if kind == "blank" and len(neg_recto) < 256:
            continue

        # Explicit crack/delamination-rim hard negatives inside core [14..S-14), >8 vox away from positive ink!
        ct_min5 = minimum_filter(raw, size=5)
        crack_m = (raw >= 44) & (ct_min5 <= 22)
        core_m = np.zeros((S, S, S), dtype=bool)
        core_m[14 : S - 14, 14 : S - 14, 14 : S - 14] = True
        crack_m &= core_m
        if len(pos_pts) > 0:
            pos_grid = np.zeros((S, S, S), dtype=np.uint8)
            p_i = np.clip(np.round(pos_pts).astype(np.int32), 0, S - 1)
            pos_grid[p_i[:, 0], p_i[:, 1], p_i[:, 2]] = 1
            near_pos = maximum_filter(pos_grid, size=17) > 0
            crack_m &= ~near_pos
        neg_crack = np.argwhere(crack_m).astype(np.float32)

        # Cap pool sizes cleanly for fast loading
        def _cap(arr, cap, pair=None):
            if len(arr) <= cap:
                return (arr, pair) if pair is not None else arr
            sel = rng.choice(len(arr), cap, replace=False)
            return (arr[sel], pair[sel]) if pair is not None else arr[sel]

        pos_pts, pos_nrm = _cap(pos_pts, 8192, pos_nrm)
        neg_recto = _cap(neg_recto, 12288)
        neg_crack = _cap(neg_crack, 8192)

        fname = f"{scroll}_{seg_name[:14]}_{kind}_{idx:03d}_z{z0}_y{y0}_x{x0}.npz"
        fp = out_dir / fname
        np.savez_compressed(
            fp,
            ct=raw.astype(np.uint8),
            pos_pts=pos_pts.astype(np.float16),
            pos_nrm=pos_nrm.astype(np.float16),
            neg_recto=neg_recto.astype(np.float16),
            neg_crack=neg_crack.astype(np.float16),
        )
        saved.append(
            {
                "file": str(fp),
                "scroll": scroll,
                "segment": seg_name,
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
    rng = np.random.default_rng(2027)
    reg = json.loads(Path("scroll_registry.json").read_text())
    out_dir = Path("data/truemesh_v5")
    dl_root = out_dir / "_raw_segments"
    out_dir.mkdir(parents=True, exist_ok=True)
    dl_root.mkdir(parents=True, exist_ok=True)

    manifest = []

    # 1. PHerc1447 (116 keV / 8.64um) — STRICTLY legal bottom-2/3 Band B (`8000 <= z < 15900 << 16198`)!
    #    Band A (`z=3016..7194`, e.g. 20250703025628) is EXCLUDED and reserved for held-out validation!
    sc = "PHerc1447"
    tv = next(v for v in reg[sc]["volumes"] if v["id"] == reg[sc]["target_volume_id"])
    vol1447 = open_volume(tv["url"], 0, cache_dir="cache", cache_max_gb=120)
    band_b_prefixes = ["20260928183143", "20260928183144", "20260928183145", "20250702235910", "20251105093211"]
    p1447_segs = [sp for sp in ls_p("PHerc1447/segments/") if any(sp.split("/")[-2].startswith(p) for p in band_b_prefixes)]
    print(f"=== Extracting 116 keV True-Mesh cubes from {len(p1447_segs)} legal PHerc1447 Band B segments ===", flush=True)
    for sp in p1447_segs:
        recs = extract_cubes_from_segment(
            sc,
            float(tv["energy_keV"]),
            float(tv["pixel_size_um"]),
            vol1447,
            sp,
            dl_root,
            out_dir,
            is_gp_reserved=True,
            reserved_z_min=int(tv["reserved_z_min"]),
            z_min_allow=8000,
            z_max_allow=15900,
            max_ink_cubes=26,
            max_blank_cubes=6,
            rng=rng,
        )
        manifest.extend(recs)
        print(f"  [PHerc1447 {sp.split('/')[-2][:22]}] extracted {len(recs)} cubes (total={len(manifest)}, {time.perf_counter()-t0:.0f}s)", flush=True)
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # 2. PHerc0814 (113 keV / 9.36um) — NON-RESERVED! Top 10 segments with argus+r4!
    sc = "PHerc0814"
    tv = next((v for v in reg[sc]["volumes"] if v["id"] == reg[sc].get("target_volume_id")), reg[sc]["volumes"][0])
    vol0814 = open_volume(tv["url"], 0, cache_dir="cache", cache_max_gb=120)
    p814_segs = ls_p("PHerc0814/segments/")
    print(f"\n=== Extracting 113 keV True-Mesh cubes from {len(p814_segs)} non-reserved PHerc0814 segments ===", flush=True)
    n814 = 0
    for sp in p814_segs:
        if n814 >= 140:
            break
        recs = extract_cubes_from_segment(
            sc,
            float(tv["energy_keV"]),
            float(tv["pixel_size_um"]),
            vol0814,
            sp,
            dl_root,
            out_dir,
            is_gp_reserved=False,
            reserved_z_min=None,
            z_min_allow=200,
            z_max_allow=int(tv["shape_zyx"][0]) - 200,
            max_ink_cubes=14,
            max_blank_cubes=3,
            rng=rng,
        )
        manifest.extend(recs)
        n814 += len(recs)
        if recs:
            print(f"  [PHerc0814 {sp.split('/')[-2][:22]}] extracted {len(recs)} cubes (n814={n814}, total={len(manifest)}, {time.perf_counter()-t0:.0f}s)", flush=True)
            (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    n116 = sum(1 for r in manifest if r["energy_keV"] >= 115.0)
    n113 = sum(1 for r in manifest if r["energy_keV"] < 115.0)
    print(f"\nDONE! Total True-Mesh v5 cubes: {len(manifest)} (116keV={n116}, 113keV={n113}) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
