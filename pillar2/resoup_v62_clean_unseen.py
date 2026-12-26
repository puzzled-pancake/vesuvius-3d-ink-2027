"""Clean Unseen-Only Trajectory & Blend Souper for DinoVolDirect-3D v6.2 (ZERO PHerc0841 in selection!).

Why this exists:
  Official whitelisted `teacher_305k.pt` included PHerc0841 (9.366 um) and its public 20260918
  S3 ink-labels during pretraining. Using PHerc0841 to choose soup weights biases blends back
  toward raw teacher_305k / v4 instead of maximizing unseen-scroll generalization.

Clean Zero-Ink-Label Selection Suite (7 spatially separated 512x512 windows, 3 unseen scrolls,
equal 1/3 scroll weighting across BOTH 116 keV and 113 keV):
  1. PHerc0343 (116 keV, 8.64 um) — 3 windows, argus-v3 & reader-v4 consensus, 0 S3 ink-labels, 0 training cubes.
  2. PHerc1447 Band A (116 keV, 8.64 um, z=3016..6964) — 2 windows, >4,000 vox disjoint from Band B training, 0 S3 ink-labels.
  3. PHerc0211 lines123 (113 keV, 9.362 um) — 2 windows verified ZERO 3D overlap (pad=64) against all distill_9um training cubes, 0 S3 ink-labels.

Diagnostic-only readout (WEIGHT = 0.0, NEVER used in selection):
  - PHerc0841 w00 (1 window) — logged strictly as [DIAG ONLY - teacher_305k contaminated].
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import tifffile
import torch
import torch.nn.functional as F

from vc_reader import tifxyz
from vesuvius.ink_detection.volume_io import open_volume

REPO_ROOT = Path("/home/davidb/.gemini/antigravity/scratch/vesuvius")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pillar2.eval_multiscroll_benchmark import MeshEvalWindow, build_benchmark_windows
from pillar2.model_dinovol_ink3d import normalize_ct_robust_gpu
from pillar2.train_dinovol_direct import DinoVolDirect3D


def bboxes_overlap(a: tuple[int, ...], b: tuple[int, ...], pad: int = 64) -> bool:
    return not (
        a[3] + pad <= b[0] or b[3] + pad <= a[0]
        or a[4] + pad <= b[1] or b[4] + pad <= a[1]
        or a[5] + pad <= b[2] or b[5] + pad <= a[2]
    )


def build_pherc0211_clean_windows(cache_dir: str) -> list[MeshEvalWindow]:
    """Build 2 spatially separated 512x512 zero-overlap windows on PHerc0211 lines123 (113 keV)."""
    distill = json.loads((REPO_ROOT / "data/distill_9um/training_coordinates_manifest.json").read_text())
    train_bbs = [tuple(e["bbox_zyx"]) for e in distill if e["scroll"] == "PHerc0211"]

    dest = REPO_ROOT / "runs/trackA_cleanroom_e2e/_viewer_only_pherc0211_lines123"
    mdir = dest / "mesh"
    arg_loc = dest / "argus_v3.tif"
    assert (mdir / "x.tif").exists() and arg_loc.exists(), f"Missing cached PHerc0211 lines123 assets in {dest}"

    vol211 = open_volume(
        "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/",
        0,
        cache_dir=cache_dir,
        cache_max_gb=120,
    )
    surf211 = tifxyz.read(str(mdir), mask=False)
    arg211 = tifffile.imread(arg_loc).astype(np.float32) / 255.0
    H211, W211 = arg211.shape

    cands: list[tuple[float, int, int, tuple[int, ...]]] = []
    wh, ww = 512, 512
    for wy in range(128, H211 - wh - 128, 256):
        for wx in range(128, W211 - ww - 128, 384):
            patch = arg211[wy : wy + wh, wx : wx + ww]
            fpos = float((patch >= 0.58).mean())
            fneg = float((patch <= 0.22).mean())
            if fpos < 0.06 or fneg < 0.25:
                continue
            pts_c, val_c = surf211.resample(
                origin=(wy * 0.05, wx * 0.05),
                step=(0.05 * 8, 0.05 * 8),
                size=(wh // 8, ww // 8),
                interpolation="linear",
                normals=False,
            )
            if float(val_c.mean()) < 0.92:
                continue
            pv = pts_c[val_c]
            bb = (
                int(np.floor(pv[:, 2].min())) - 16,
                int(np.floor(pv[:, 1].min())) - 16,
                int(np.floor(pv[:, 0].min())) - 16,
                int(np.ceil(pv[:, 2].max())) + 16,
                int(np.ceil(pv[:, 1].max())) + 16,
                int(np.ceil(pv[:, 0].max())) + 16,
            )
            if any(bboxes_overlap(bb, tb, pad=64) for tb in train_bbs):
                continue
            cands.append((fpos, wy, wx, bb))

    cands.sort(reverse=True)
    picked: list[tuple[int, int]] = []
    for _, wy, wx, _ in cands:
        if any(abs(wy - py) < 512 and abs(wx - px) < 512 for py, px in picked):
            continue
        picked.append((wy, wx))
        if len(picked) >= 2:
            break

    assert len(picked) >= 1, "Failed to find any zero-overlap PHerc0211 lines123 window!"
    out: list[MeshEvalWindow] = []
    for i, (wy, wx) in enumerate(picked):
        patch = arg211[wy : wy + wh, wx : wx + ww]
        pos = patch >= 0.58
        neg = patch <= 0.22
        win = MeshEvalWindow(
            f"PHerc0211_113_w{i}",
            113.0,
            vol211,
            surf211,
            wy,
            wx,
            wh,
            ww,
            pos,
            neg,
            ref_float=patch,
        )
        assert not any(bboxes_overlap(win.bbox, tb, pad=32) for tb in train_bbs), f"Exact overlap on {win.name}!"
        out.append(win)
    return out


class FastCropWindow:
    """Pre-indexes active 128^3 sub-crops for a MeshEvalWindow so many checkpoints score in ~8s each."""

    def __init__(self, win: MeshEvalWindow, step: int = 96) -> None:
        self.win = win
        self.step = step
        S = 128
        D, H, W = win.raw_vol.shape
        w1 = np.hanning(S).astype(np.float32) * 0.95 + 0.05
        self.w3 = w1[:, None, None] * w1[None, :, None] * w1[None, None, :]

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

        self.crops: list[tuple[int, int, int, np.ndarray]] = []
        for sz in _st(D):
            mz = (pz >= sz - 10) & (pz <= sz + S + 10)
            if not mz.any():
                continue
            for sy in _st(H):
                mzy = mz & (py >= sy - 10) & (py <= sy + S + 10)
                if not mzy.any():
                    continue
                for sx in _st(W):
                    if not (mzy & (px >= sx - 10) & (px <= sx + S + 10)).any():
                        continue
                    sub = win.raw_vol[sz : sz + S, sy : sy + S, sx : sx + S]
                    if (sub > 20).mean() < 0.05:
                        continue
                    self.crops.append((sz, sy, sx, np.ascontiguousarray(sub)))

    @torch.no_grad()
    def eval_model(self, model: DinoVolDirect3D, device: torch.device) -> dict[str, float]:
        D, H, W = self.win.raw_vol.shape
        S = 128
        acc = np.zeros((D, H, W), dtype=np.float32)
        wacc = np.zeros((D, H, W), dtype=np.float32)
        for sz, sy, sx, sub in self.crops:
            ct0 = normalize_ct_robust_gpu(torch.from_numpy(sub.astype(np.float32))[None, None].to(device))
            with torch.autocast(device.type, dtype=torch.bfloat16):
                p = model.predict_crop_stride1(ct0, n_slabs=8)[0].float()
            p_np = p.cpu().numpy()
            acc[sz : sz + S, sy : sy + S, sx : sx + S] += self.w3 * p_np
            wacc[sz : sz + S, sy : sy + S, sx : sx + S] += self.w3
        pred = np.where(wacc > 0, acc / np.maximum(wacc, 1e-6), 0.0)
        return self.win.score(pred)


def adapt_to_v62_schema(sd: dict[str, torch.Tensor], template_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Adapt any v4 / v6.0 / base state dict cleanly into the 293-key v6.2 schema (zeroing absent residual heads)."""
    out: dict[str, torch.Tensor] = {}
    for k, tmpl in template_sd.items():
        if k in sd:
            out[k] = sd[k].clone()
        elif k.startswith("dense_res.") or k.startswith("trunk_res."):
            out[k] = torch.zeros_like(tmpl)
        else:
            raise KeyError(f"Missing required backbone/head key {k} in checkpoint!")
    return out


def weighted_soup(items: list[tuple[float, dict[str, torch.Tensor]]], template_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Exact weight-space convex combination across arbitrary v6.2 / v6.0 / v4 / base state dicts."""
    total_w = sum(w for w, _ in items)
    norm_items = [(w / total_w, sd) for w, sd in items if w > 0.0]
    out: dict[str, torch.Tensor] = {}
    for k, tmpl in template_sd.items():
        if not tmpl.is_floating_point():
            out[k] = norm_items[0][1].get(k, tmpl).clone()
            continue
        if k.startswith("dense_res."):
            # Preserve non-zero hidden layer weights from models that HAVE dense_res; scale final linear dense_res.2.* by active weight!
            has_k = [(w, sd[k]) for w, sd in norm_items if k in sd]
            if not has_k:
                out[k] = torch.zeros_like(tmpl)
            elif k.startswith("dense_res.2."):
                acc = torch.zeros_like(tmpl, dtype=torch.float32)
                for w, t in has_k:
                    acc.add_(t.float(), alpha=w)
                out[k] = acc.to(tmpl.dtype)
            else:
                w_sum = sum(w for w, _ in has_k)
                acc = torch.zeros_like(tmpl, dtype=torch.float32)
                for w, t in has_k:
                    acc.add_(t.float(), alpha=w / w_sum)
                out[k] = acc.to(tmpl.dtype)
        elif k.startswith("trunk_res."):
            # Linear 256->1 residual -> exact convex average with 0 for models lacking trunk_res!
            acc = torch.zeros_like(tmpl, dtype=torch.float32)
            for w, sd in norm_items:
                if k in sd:
                    acc.add_(sd[k].float(), alpha=w)
            out[k] = acc.to(tmpl.dtype)
        else:
            acc = torch.zeros_like(tmpl, dtype=torch.float32)
            for w, sd in norm_items:
                acc.add_(sd[k].float(), alpha=w)
            out[k] = acc.to(tmpl.dtype)
    return out


def scroll_clean_score(ms: list[dict[str, float]]) -> float:
    auc = float(np.mean([m["auc"] for m in ms]))
    auc_s3 = float(np.mean([m["auc_s3"] for m in ms]))
    ap = float(np.mean([m["ap"] for m in ms]))
    corr = float(np.mean([m.get("corr", 0.0) for m in ms]))
    bl6 = float(np.mean([m["bl6"] for m in ms]))
    return 0.50 * auc + 0.50 * auc_s3 + 0.40 * ap + 0.55 * corr - 0.70 * bl6


def evaluate_candidate(
    name: str,
    model: DinoVolDirect3D,
    sd: dict[str, torch.Tensor],
    template_sd: dict[str, torch.Tensor],
    clean_groups: dict[str, list[FastCropWindow]],
    diag_0841: FastCropWindow | None,
    device: torch.device,
) -> dict:
    t0 = time.perf_counter()
    model.load_state_dict(adapt_to_v62_schema(sd, template_sd), strict=True)
    per_scroll = {}
    scroll_scores = []
    for sname, wins in clean_groups.items():
        wres = [fw.eval_model(model, device) for fw in wins]
        sc = scroll_clean_score(wres)
        scroll_scores.append(sc)
        per_scroll[sname] = {
            "score": round(sc, 4),
            "auc": round(float(np.mean([m["auc"] for m in wres])), 4),
            "auc_s3": round(float(np.mean([m["auc_s3"] for m in wres])), 4),
            "ap": round(float(np.mean([m["ap"] for m in wres])), 4),
            "corr": round(float(np.mean([m.get("corr", 0.0) for m in wres])), 4),
            "bl6": round(float(np.mean([m["bl6"] for m in wres])), 4),
            "windows": {fw.win.name: m for fw, m in zip(wins, wres)},
        }
    clean_total = float(np.mean(scroll_scores))
    diag_m = diag_0841.eval_model(model, device) if diag_0841 is not None else None
    dt = time.perf_counter() - t0

    s3 = per_scroll["PHerc0343"]
    s14 = per_scroll["PHerc1447A"]
    s21 = per_scroll["PHerc0211"]
    diag_str = (
        f" | [DIAG-ONLY 0841 contam: AUC={diag_m['auc']:.4f} bl={diag_m['bl6']:.4f}]"
        if diag_m is not None
        else ""
    )
    print(
        f"  {name:28s} | CLEAN={clean_total:.4f} | "
        f"0343={s3['auc']:.4f}/{s3['auc_s3']:.4f}/c={s3['corr']:.4f}/bl={s3['bl6']:.4f} | "
        f"1447A={s14['auc']:.4f}/{s14['auc_s3']:.4f}/c={s14['corr']:.4f}/bl={s14['bl6']:.4f} | "
        f"0211={s21['auc']:.4f}/{s21['auc_s3']:.4f}/c={s21['corr']:.4f}/bl={s21['bl6']:.4f}"
        f"{diag_str} ({dt:.1f}s)",
        flush=True,
    )
    return {
        "name": name,
        "clean_score": round(clean_total, 4),
        "per_scroll": per_scroll,
        "diag_0841_contaminated_not_used": diag_m,
        "elapsed_sec": round(dt, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v62-dir", type=Path, default=REPO_ROOT / "runs/v62_h100_s2027")
    ap.add_argument("--dinovol-ckpt", type=Path, default=REPO_ROOT / "checkpoints/dinovol_ps8_9.6um/teacher_305k.pt")
    ap.add_argument("--init-ink32", type=Path, default=REPO_ROOT / "pillar2/init_ink32_human.pt")
    ap.add_argument("--v4-ckpt", type=Path, default=REPO_ROOT / "runs/dinovol_direct_v4_full23/best.pt")
    ap.add_argument("--v60-pure-ckpt", type=Path, default=REPO_ROOT / "runs/dinovol_direct_v60_superres30s/ema_step02500.pt")
    ap.add_argument("--v60-soup-ckpt", type=Path, default=REPO_ROOT / "runs/dinovol_direct_v60_superres30s/soup_v60_champion.pt")
    ap.add_argument("--out-ckpt", type=Path, default=REPO_ROOT / "runs/v62_h100_s2027/soup_v62_clean_unseen.pt")
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "eval_outputs/resoup_v62_clean_unseen.json")
    ap.add_argument("--hf-repo", type=str, default="")
    ap.add_argument("--hf-name", type=str, default="soup_v62_clean_unseen.pt")
    ap.add_argument("--no-hf-push", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda")
    cache_dir = str(REPO_ROOT / "cache")

    print("Building STRICTLY CLEAN zero-ink-label multi-scroll benchmark (PHerc0343 + PHerc1447 Band A + PHerc0211 lines123)...", flush=True)
    base_wins = build_benchmark_windows(cache_dir=cache_dir)
    wins_0343 = [FastCropWindow(w, step=96) for w in base_wins if w.name.startswith("PHerc0343")]
    wins_1447a = [FastCropWindow(w, step=96) for w in base_wins if w.name.startswith("PHerc1447A")]
    wins_0211 = [FastCropWindow(w, step=96) for w in build_pherc0211_clean_windows(cache_dir)]
    diag_0841_list = [w for w in base_wins if w.name == "PHerc0841_113_w0"]
    diag_0841 = FastCropWindow(diag_0841_list[0], step=96) if diag_0841_list else None

    clean_groups = {
        "PHerc0343": wins_0343,
        "PHerc1447A": wins_1447a,
        "PHerc0211": wins_0211,
    }
    for k, v in clean_groups.items():
        print(f"  [CLEAN] {k:12s}: {len(v)} windows, {sum(len(fw.crops) for fw in v)} active 128^3 crops", flush=True)
    if diag_0841 is not None:
        print(f"  [DIAG ONLY — 0.0 weight] PHerc0841_113_w0: 1 window, {len(diag_0841.crops)} active crops", flush=True)

    # Instantiate v6.2 architecture with zero-shot anchor weights
    model = DinoVolDirect3D(
        dinovol_ckpt=args.dinovol_ckpt,
        init_ink32_path=args.init_ink32,
        unfreeze_last_blocks=0,
        unfreeze_dense_head=False,
        use_dense_res=True,
        use_trunk_res=True,
        device=device,
    ).to(device).eval()
    sd_base = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

    def _load_sd(path: Path) -> dict[str, torch.Tensor] | None:
        if not path.exists():
            return None
        ck = torch.load(path, map_location="cpu", weights_only=False)
        return ck.get("ema", ck.get("model", ck))

    ema_specs = [
        ("v62_ema_01000", args.v62_dir / "v62_s2027_ema_step01000.pt"),
        ("v62_ema_01250", args.v62_dir / "v62_s2027_ema_step01250.pt"),
        ("v62_ema_01500", args.v62_dir / "v62_s2027_ema_step01500.pt"),
        ("v62_ema_01750", args.v62_dir / "v62_s2027_ema_step01750.pt"),
    ]
    emas: dict[str, dict[str, torch.Tensor]] = {}
    for ename, ep in ema_specs:
        sd = _load_sd(ep)
        assert sd is not None, f"Missing expected v6.2 EMA checkpoint: {ep}"
        emas[ename] = sd

    sd_v4 = _load_sd(args.v4_ckpt)
    sd_v60_pure = _load_sd(args.v60_pure_ckpt)
    sd_v60_soup = _load_sd(args.v60_soup_ckpt)

    all_records: list[dict] = []

    print("\n=== 1. REFERENCE BASELINES (not eligible for selection) ===", flush=True)
    all_records.append(evaluate_candidate("REF_teacher_305k", model, sd_base, sd_base, clean_groups, diag_0841, device))
    if sd_v60_soup is not None:
        all_records.append(evaluate_candidate("REF_soup_v60_champion", model, sd_v60_soup, sd_base, clean_groups, diag_0841, device))
    if sd_v4 is not None:
        all_records.append(evaluate_candidate("REF_v4_pure_23scrolls", model, sd_v4, sd_base, clean_groups, diag_0841, device))

    print("\n=== 2. INDIVIDUAL v6.2 SEED-2027 EMAs (CLEAN UNSEEN SELECTION) ===", flush=True)
    cand_pool: list[tuple[float, str, dict[str, torch.Tensor], dict]] = []
    indiv_ranked: list[tuple[float, str, dict[str, torch.Tensor]]] = []
    for ename, esd in emas.items():
        rec = evaluate_candidate(ename, model, esd, sd_base, clean_groups, diag_0841, device)
        all_records.append(rec)
        cand_pool.append((rec["clean_score"], ename, esd, rec))
        indiv_ranked.append((rec["clean_score"], ename, esd))

    print("\n=== 3. PURE v6.2 TRAJECTORY SOUPS (ZERO teacher_305k PULL-BACK) ===", flush=True)
    traj_recipes = [
        ("v62_traj_1500_1750", [(0.50, emas["v62_ema_01500"]), (0.50, emas["v62_ema_01750"])]),
        ("v62_traj_1250_1500_1750", [(1.0, emas["v62_ema_01250"]), (1.0, emas["v62_ema_01500"]), (1.0, emas["v62_ema_01750"])]),
        ("v62_traj_all4_equal", [(1.0, emas[k]) for k, _ in ema_specs]),
        ("v62_traj_late_weighted", [
            (0.10, emas["v62_ema_01000"]),
            (0.20, emas["v62_ema_01250"]),
            (0.30, emas["v62_ema_01500"]),
            (0.40, emas["v62_ema_01750"]),
        ]),
        ("v62_traj_35_1500_65_1750", [(0.35, emas["v62_ema_01500"]), (0.65, emas["v62_ema_01750"])]),
    ]
    pure_v62_best = max(cand_pool, key=lambda t: t[0])
    for rname, items in traj_recipes:
        tsd = weighted_soup(items, sd_base)
        rec = evaluate_candidate(rname, model, tsd, sd_base, clean_groups, diag_0841, device)
        all_records.append(rec)
        cand_pool.append((rec["clean_score"], rname, tsd, rec))
        if rec["clean_score"] > pure_v62_best[0]:
            pure_v62_best = (rec["clean_score"], rname, tsd, rec)

    # Greedy forward trajectory selection across ranked individual EMAs
    indiv_ranked.sort(key=lambda t: t[0], reverse=True)
    g_members = [indiv_ranked[0]]
    g_best_sc = indiv_ranked[0][0]
    g_best_sd = indiv_ranked[0][2]
    for cand in indiv_ranked[1:]:
        tsd = weighted_soup([(1.0, x[2]) for x in g_members] + [(1.0, cand[2])], sd_base)
        gname = "v62_greedy+" + cand[1].replace("v62_ema_", "")
        rec = evaluate_candidate(gname, model, tsd, sd_base, clean_groups, diag_0841, device)
        all_records.append(rec)
        if rec["clean_score"] > g_best_sc:
            g_members.append(cand)
            g_best_sc, g_best_sd = rec["clean_score"], tsd
            cand_pool.append((rec["clean_score"], gname, tsd, rec))
            if rec["clean_score"] > pure_v62_best[0]:
                pure_v62_best = (rec["clean_score"], gname, tsd, rec)

    best_pure_name, best_pure_sd = pure_v62_best[1], pure_v62_best[2]
    print(f"\nBest PURE v6.2 trajectory: {best_pure_name} (CLEAN={pure_v62_best[0]:.4f})", flush=True)

    print("\n=== 4. CONTROLLED BLENDS VS BEST PURE v6.2 (STRICTLY CLEAN UNSEEN SELECTION) ===", flush=True)
    blend_recipes: list[tuple[str, list[tuple[float, dict[str, torch.Tensor]]]]] = [
        ("blend_10base_90v62", [(0.10, sd_base), (0.90, best_pure_sd)]),
        ("blend_20base_80v62", [(0.20, sd_base), (0.80, best_pure_sd)]),
    ]
    if sd_v4 is not None:
        blend_recipes += [
            ("blend_15v4_85v62", [(0.15, sd_v4), (0.85, best_pure_sd)]),
            ("blend_25v4_75v62", [(0.25, sd_v4), (0.75, best_pure_sd)]),
            ("blend_10base_15v4_75v62", [(0.10, sd_base), (0.15, sd_v4), (0.75, best_pure_sd)]),
        ]
    if sd_v60_pure is not None:
        blend_recipes += [
            ("blend_25v60pure_75v62", [(0.25, sd_v60_pure), (0.75, best_pure_sd)]),
            ("blend_35v60pure_65v62", [(0.35, sd_v60_pure), (0.65, best_pure_sd)]),
        ]

    for bname, items in blend_recipes:
        tsd = weighted_soup(items, sd_base)
        rec = evaluate_candidate(bname, model, tsd, sd_base, clean_groups, diag_0841, device)
        all_records.append(rec)
        cand_pool.append((rec["clean_score"], bname, tsd, rec))

    # Pick strict winner on clean zero-ink-label scrolls ONLY
    champ_sc, champ_name, champ_sd, champ_rec = max(cand_pool, key=lambda t: t[0])
    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "dinovol_v62_superres33s_clean_unseen_soup",
            "recipe": champ_name,
            "base_pure_v62": best_pure_name,
            "selection_scrolls": ["PHerc0343", "PHerc1447A", "PHerc0211"],
            "excluded_from_selection": ["PHerc0841 (teacher_305k pretraining overlap)"],
            "clean_score": round(champ_sc, 4),
            "metrics": champ_rec,
            "ema": champ_sd,
            "model": champ_sd,
        },
        args.out_ckpt,
    )
    summary = {
        "champion": champ_name,
        "champion_clean_score": round(champ_sc, 4),
        "best_pure_v62": best_pure_name,
        "best_pure_v62_score": round(pure_v62_best[0], 4),
        "champion_metrics": champ_rec,
        "all_candidates": all_records,
        "total_elapsed_sec": round(time.perf_counter() - t_start, 1),
    }
    args.out_json.write_text(json.dumps(summary, indent=2))
    print(
        f"\nCHAMPION CLEAN UNSEEN SOUP: {champ_name} (CLEAN={champ_sc:.4f}, best_pure={best_pure_name}@{pure_v62_best[0]:.4f})\n"
        f"Saved ckpt -> {args.out_ckpt}\nSaved json -> {args.out_json}",
        flush=True,
    )

    if not args.no_hf_push and args.hf_repo:
        tok = os.environ.get("HF_TOKEN")
        if not tok:
            tok_p = Path.home() / ".cache/huggingface/token"
            if tok_p.exists():
                tok = tok_p.read_text().strip()
        if tok:
            from huggingface_hub import HfApi
            HfApi(token=tok).upload_file(
                path_or_fileobj=str(args.out_ckpt),
                path_in_repo=args.hf_name,
                repo_id=args.hf_repo,
                repo_type="model",
                commit_message=f"Upload clean unseen-only {args.hf_name} ({champ_name}, CLEAN={champ_sc:.4f})",
            )
            print(f"[HF] Pushed {args.hf_name} -> {args.hf_repo}", flush=True)
        else:
            print("[HF WARN] No HF_TOKEN found; skipped push.", flush=True)


if __name__ == "__main__":
    main()
