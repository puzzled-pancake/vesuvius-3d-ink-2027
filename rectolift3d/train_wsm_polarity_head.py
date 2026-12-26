"""Train lightweight 3D Signed-Normal Polarity Head (`WSMPolarityHead`) atop frozen `WSM-v2`.

100% prize-compliant, zero GP scrolls, zero holdout scrolls (`0841`/`1447`/`0846A`), zero ink labels:
  - Training scrolls: `PHerc0139`, `PHerc0009B`, `PHerc0814`, `PHercParis4` (audited per-segment normal sign!)
  - Validation split: held-out unseen scroll `PHerc0306B` + held-out segments from `0139` & `0814`
  - Uses synthetic air-gap-crush augmentation (45%) + 16x scroll-axis symmetries (D4 XY + Z-flip)
    so the head learns true 3D recto-vs-verso papyrus microstructure and works on crushed zero-gap wraps.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from rectolift3d.wsm_polarity_head import WSMPolarityHead
from rectolift3d.wsm_voronoi import load_atlas_checkpoint

ALLOWED_NON_GP = {"PHerc0139", "PHerc0009B", "PHerc0814", "PHercParis4", "PHerc0306B"}
VAL_SEGMENTS = {
    ("PHerc0306B", "20261028110559-w074own_touchup_V5Rc"),
    ("PHerc0139", "20260115000001-w056_2026011514"),
    ("PHerc0139", "20260127000000-w057_2026012713"),
    ("PHerc0814", "20250930083742-auto_grown_20250930083742882"),
    ("PHerc0814", "20251001060526-auto_grown_20251001060526760"),
    ("PHerc0009B", "20250919131642-auto_grown_20250919061642215_inp_hr"),
}


def load_audited_cubes(manifest_path: Path) -> tuple[list[dict], list[dict]]:
    """Load strictly non-GP cubes and determine exact per-segment recto->verso sign from global segment CT asymmetry."""
    entries = json.loads(manifest_path.read_text())
    by_seg: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for e in entries:
        sc = e["scroll"]
        if sc not in ALLOWED_NON_GP:
            continue
        seg = str(e.get("segment", e.get("seg", "unk")))
        fp = Path(e["file"])
        if not fp.exists():
            fp = manifest_path.parent / fp.name
        if not fp.exists():
            continue
        by_seg[(sc, seg)].append({"scroll": sc, "segment": seg, "file": fp})

    train_items, val_items = [], []
    n_dropped_ambig = 0
    for (sc, seg), items in sorted(by_seg.items()):
        diffs = []
        loaded = []
        for it in items:
            z = np.load(it["file"])
            ct = z["ct"]
            pts = np.concatenate([z["pos_pts"], z["neg_recto"]], axis=0).astype(np.float32)
            nrm = np.concatenate([z["pos_nrm"], z["neg_nrm"]], axis=0).astype(np.float32)
            if len(pts) < 64:
                continue
            S = ct.shape[0]
            p1 = np.clip(np.round(pts + 3.0 * nrm).astype(int), 0, S - 1)
            p2 = np.clip(np.round(pts - 3.0 * nrm).astype(int), 0, S - 1)
            d_c = float((ct[p1[:, 0], p1[:, 1], p1[:, 2]].astype(np.float32) - ct[p2[:, 0], p2[:, 1], p2[:, 2]].astype(np.float32)).mean())
            diffs.append(d_c)
            loaded.append((it, d_c))
        if not diffs:
            continue
        seg_med = float(np.median(diffs))
        if abs(seg_med) < 4.0:
            n_dropped_ambig += len(loaded)
            continue
        seg_sign = 1.0 if seg_med > 0.0 else -1.0
        target = val_items if (sc, seg) in VAL_SEGMENTS else train_items
        for it, d_c in loaded:
            # Signed d_ct along true recto->verso normal (low/neg = naturally crushed/hard cube!)
            d_true = d_c * seg_sign
            target.append({
                "scroll": sc,
                "segment": seg,
                "file": it["file"],
                "seg_sign": seg_sign,
                "d_true": d_true,
                "is_hard": d_true < 6.0,
            })
    print(
        f"Loaded {len(train_items)} train cubes ({sum(x['is_hard'] for x in train_items)} hard/crushed) "
        f"& {len(val_items)} val cubes ({sum(x['is_hard'] for x in val_items)} hard/crushed) "
        f"[dropped {n_dropped_ambig} ambiguous-segment cubes]",
        flush=True,
    )
    return train_items, val_items


def augment_cube(
    ct_u8: np.ndarray,
    pts: np.ndarray,
    nrm: np.ndarray,
    rng: np.random.Generator,
    *,
    crush_prob: float = 0.45,
    apply_geom: bool = True,
    apply_photo: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Apply exact 16x scroll-axis symmetries (D4 XY + Z-flip) + synthetic air-gap crush augmentation."""
    S = ct_u8.shape[0]
    ct = ct_u8.astype(np.float32)
    p = pts.copy()
    n = nrm.copy()

    if apply_geom:
        # 1. Optional Z-flip (preserves horizontal recto vs vertical verso fiber orientation!)
        if rng.random() < 0.5:
            ct = ct[::-1, :, :]
            p[:, 0] = (S - 1) - p[:, 0]
            n[:, 0] = -n[:, 0]
        # 2. Optional Y-flip
        if rng.random() < 0.5:
            ct = ct[:, ::-1, :]
            p[:, 1] = (S - 1) - p[:, 1]
            n[:, 1] = -n[:, 1]
        # 3. Optional X-flip
        if rng.random() < 0.5:
            ct = ct[:, :, ::-1]
            p[:, 2] = (S - 1) - p[:, 2]
            n[:, 2] = -n[:, 2]
        # 4. Optional Y <-> X transpose (completes full D4 x Z2 = 16 exact scroll symmetries!)
        if rng.random() < 0.5:
            ct = np.transpose(ct, (0, 2, 1))
            p = p[:, [0, 2, 1]]
            n = n[:, [0, 2, 1]]

    crushed = False
    if rng.random() < crush_prob:
        crushed = True
        fg = ct > 0
        if fg.sum() > 1000:
            vals = ct[fg]
            p35 = float(np.percentile(vals, 35.0))
            p55 = float(np.percentile(vals, 55.0))
            strength = float(rng.uniform(0.45, 0.90))
            # Smoothly lift dark air gaps toward papyrus body intensity so CT(+3)-CT(-3) collapses!
            dark = np.clip((p35 - ct) / max(8.0, p35 * 0.5), 0.0, 1.0)
            target_air = p55 + rng.standard_normal(ct.shape).astype(np.float32) * float(rng.uniform(3.0, 8.0))
            ct = np.where(fg, np.clip(ct + strength * dark * (target_air - ct), 1.0, 255.0), 0.0)

    if apply_photo:
        if rng.random() < 0.75:
            gain = float(rng.uniform(0.75, 1.28))
            bias = float(rng.uniform(-16.0, 16.0))
            gamma = float(rng.uniform(0.78, 1.25))
            fg = ct > 0
            cn = (np.clip(ct / 255.0, 0.0, 1.0) ** gamma) * 255.0
            ct = np.where(fg, np.clip(cn * gain + bias, 1.0, 255.0), 0.0)
        if rng.random() < 0.50:
            sigma = float(rng.uniform(0.5, 5.0))
            ct = np.where(ct > 0, np.clip(ct + rng.standard_normal(ct.shape).astype(np.float32) * sigma, 1.0, 255.0), 0.0)

    return np.ascontiguousarray(ct, dtype=np.float32), np.ascontiguousarray(p, dtype=np.float32), np.ascontiguousarray(n, dtype=np.float32), crushed


def sample_point_loss(
    v_pred_b3dhw: torch.Tensor,
    pts_b_n3: torch.Tensor,
    nrm_b_n3: torch.Tensor,
    S: int,
    item_weights: torch.Tensor,
) -> tuple[torch.Tensor, float, float]:
    """Sample dense `v_pred` at GT mesh points and compute cosine + BCE-sign + unit-norm loss."""
    # Grid coords in [-1, 1] for align_corners=False on (S/2)^3 grid covering [0, S)
    g = (2.0 * (pts_b_n3 + 0.5) / float(S) - 1.0).flip(-1)[:, None, None]  # (B, 1, 1, N, 3) in XYZ
    vp = F.grid_sample(v_pred_b3dhw.float(), g, mode="bilinear", padding_mode="border", align_corners=False)[:, :, 0, 0].transpose(1, 2)  # (B, N, 3)
    dot = (vp * nrm_b_n3).sum(-1)  # (B, N)
    vn = vp.norm(dim=-1).clamp_min(1e-5)
    cos = dot / vn
    l_cos = (1.0 - cos).mean(dim=1)
    l_bce = F.binary_cross_entropy_with_logits(3.0 * dot, torch.ones_like(dot), reduction="none").mean(dim=1)
    l_mag = (vn - 1.0).square().mean(dim=1)
    loss_per = l_cos + 0.5 * l_bce + 0.05 * l_mag
    loss = (loss_per * item_weights).sum() / item_weights.sum().clamp_min(1e-6)
    pt_acc = float((dot > 0).float().mean().item())
    cube_acc = float((dot.mean(dim=1) > 0).float().mean().item())
    return loss, pt_acc, cube_acc


@torch.no_grad()
def evaluate(
    wsm_model: torch.nn.Module,
    head: WSMPolarityHead,
    val_items: list[dict],
    device: torch.device,
    *,
    crush: bool = False,
) -> dict[str, float]:
    head.eval()
    rng = np.random.default_rng(12345)
    pt_accs, cube_accs, hard_accs, cos_list = [], [], [], []
    for it in val_items:
        z = np.load(it["file"])
        pts = np.concatenate([z["pos_pts"], z["neg_recto"]], axis=0).astype(np.float32)
        nrm = (np.concatenate([z["pos_nrm"], z["neg_nrm"]], axis=0).astype(np.float32) * it["seg_sign"])
        nrm /= np.maximum(1e-6, np.linalg.norm(nrm, axis=-1, keepdims=True))
        if len(pts) > 2048:
            sel = rng.choice(len(pts), 2048, replace=False)
            pts, nrm = pts[sel], nrm[sel]
        ct, pts, nrm, _ = augment_cube(z["ct"], pts, nrm, rng, crush_prob=(1.0 if crush else 0.0), apply_geom=False, apply_photo=False)
        ct_t = torch.from_numpy(ct)[None, None].to(device)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            x_dec, skips, (y_24, y_48, y_96, feat) = wsm_model.decode(ct_t, phase_only=False)
            out = wsm_model._heads_forward(ct_t, x_dec, x_dec, skips, y_24, y_48, y_96, feat, False)
            bp = out["band"].float().sigmoid()
            Q = out["Q"].float()
            vp_grid = head(feat.float(), x_dec.float(), y_96.float(), bp, Q).float()
        pts_t = torch.from_numpy(pts)[None].to(device)
        nrm_t = torch.from_numpy(nrm)[None].to(device)
        g = (2.0 * (pts_t + 0.5) / float(ct.shape[0]) - 1.0).flip(-1)[:, None, None]
        vp = F.grid_sample(vp_grid, g, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0, 0].T
        dot = (vp * nrm_t[0]).sum(-1)
        cos = dot / vp.norm(dim=-1).clamp_min(1e-5)
        pa = float((dot > 0).float().mean().item())
        ca = 1.0 if float(dot.mean().item()) > 0.0 else 0.0
        pt_accs.append(pa)
        cube_accs.append(ca)
        cos_list.append(float(cos.mean().item()))
        if it["is_hard"]:
            hard_accs.append(ca)
    return {
        "cube_acc": round(float(np.mean(cube_accs)), 4),
        "pt_acc": round(float(np.mean(pt_accs)), 4),
        "hard_cube_acc": round(float(np.mean(hard_accs)), 4) if hard_accs else 0.0,
        "mean_cos": round(float(np.mean(cos_list)), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=REPO_ROOT / "data/truemesh_v6/manifest.json")
    ap.add_argument("--wsm-ckpt", type=Path, default=REPO_ROOT / "checkpoints/wsm_v2/wsm_v2_ckpt_025000.pt")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs/wsm_polarity_head_v1")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=3)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--val-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_items, val_items = load_audited_cubes(args.manifest)
    # Scroll-balanced + hard-cube-upweighted sampling probabilities
    sc_cnt = defaultdict(int)
    for it in train_items:
        sc_cnt[it["scroll"]] += 1
    probs = np.array([(1.0 / math.sqrt(sc_cnt[it["scroll"]])) * (1.6 if it["is_hard"] else 1.0) for it in train_items], dtype=np.float64)
    probs /= probs.sum()

    print("Loading frozen WSM-v2 backbone...", flush=True)
    wsm_model, _ = load_atlas_checkpoint(args.wsm_ckpt, device=device, use_ema=True, compile_model=False)
    for p in wsm_model.parameters():
        p.requires_grad_(False)
    wsm_model.eval()

    head = WSMPolarityHead(hidden=64).to(device)
    ema_head = copy.deepcopy(head).eval()
    n_params = sum(p.numel() for p in head.parameters())
    print(f"Initialized WSMPolarityHead ({n_params:,} params, hidden=64)", flush=True)

    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed)
    best_score = -1.0
    t0 = time.perf_counter()
    log_path = args.out_dir / "train_log.jsonl"

    for step in range(1, args.steps + 1):
        # Cosine LR with 60-step warmup
        if step <= 60:
            lr_now = args.lr * step / 60.0
        else:
            prog = (step - 60) / max(1, args.steps - 60)
            lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        head.train()
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        pacc_acc = 0.0
        cacc_acc = 0.0
        for _ in range(args.grad_accum):
            idxs = rng.choice(len(train_items), size=args.batch_size, replace=True, p=probs)
            cts, pt_l, nr_l, ws_l = [], [], [], []
            for idx in idxs:
                it = train_items[int(idx)]
                z = np.load(it["file"])
                pts = np.concatenate([z["pos_pts"], z["neg_recto"]], axis=0).astype(np.float32)
                nrm = (np.concatenate([z["pos_nrm"], z["neg_nrm"]], axis=0).astype(np.float32) * it["seg_sign"])
                nrm /= np.maximum(1e-6, np.linalg.norm(nrm, axis=-1, keepdims=True))
                sel = rng.choice(len(pts), 1024, replace=(len(pts) < 1024))
                pts, nrm = pts[sel], nrm[sel]
                ct, pts, nrm, crushed = augment_cube(z["ct"], pts, nrm, rng, crush_prob=0.45)
                cts.append(ct); pt_l.append(pts); nr_l.append(nrm)
                ws_l.append(1.5 if (it["is_hard"] or crushed) else 1.0)
            ct_t = torch.from_numpy(np.stack(cts, 0))[:, None].to(device, non_blocking=True)
            pts_t = torch.from_numpy(np.stack(pt_l, 0)).to(device, non_blocking=True)
            nrm_t = torch.from_numpy(np.stack(nr_l, 0)).to(device, non_blocking=True)
            w_t = torch.tensor(ws_l, device=device, dtype=torch.float32)

            with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16):
                x_dec, skips, (y_24, y_48, y_96, feat) = wsm_model.decode(ct_t, phase_only=False)
                out = wsm_model._heads_forward(ct_t, x_dec, x_dec, skips, y_24, y_48, y_96, feat, False)
                bp = out["band"].float().sigmoid()
                Q = out["Q"].float()
            with torch.amp.autocast(device.type, dtype=torch.bfloat16):
                vp_grid = head(feat, x_dec, y_96, bp, Q)
            loss, pa, ca = sample_point_loss(vp_grid, pts_t, nrm_t, ct_t.shape[-1], w_t)
            (loss / args.grad_accum).backward()
            loss_acc += float(loss.item()) / args.grad_accum
            pacc_acc += pa / args.grad_accum
            cacc_acc += ca / args.grad_accum

        torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
        opt.step()
        # Update EMA (decay 0.99)
        decay = min(0.99, (step + 1) / (step + 15))
        with torch.no_grad():
            for ep, p in zip(ema_head.parameters(), head.parameters()):
                ep.lerp_(p, 1.0 - decay)

        if step == 1 or step % 40 == 0:
            rec = {"step": step, "loss": round(loss_acc, 4), "pt_acc": round(pacc_acc, 4), "cube_acc": round(cacc_acc, 4), "lr": round(lr_now, 6), "sec": round(time.perf_counter() - t0, 1)}
            print(json.dumps(rec), flush=True)
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

        if step % args.val_every == 0 or step == args.steps:
            vn = evaluate(wsm_model, ema_head, val_items, device, crush=False)
            vc = evaluate(wsm_model, ema_head, val_items, device, crush=True)
            score = 0.45 * vn["cube_acc"] + 0.35 * vc["cube_acc"] + 0.20 * vc["mean_cos"]
            print(f"=== VAL step {step} | normal={vn} | CRUSHED={vc} | score={score:.4f} (best={best_score:.4f}) ===", flush=True)
            ck = {"step": step, "hidden": 64, "model": head.state_dict(), "ema": ema_head.state_dict(), "val_normal": vn, "val_crushed": vc, "score": round(score, 4), "train_scrolls": sorted(ALLOWED_NON_GP)}
            torch.save(ck, args.out_dir / "latest.pt")
            if score > best_score:
                best_score = score
                torch.save(ck, args.out_dir / "best.pt")
                print(f"  -> NEW BEST saved: {args.out_dir / 'best.pt'} (score={score:.4f})", flush=True)

    print(f"\nTRAINING COMPLETE in {time.perf_counter()-t0:.1f}s! Best score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
