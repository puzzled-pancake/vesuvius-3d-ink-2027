"""Train 100%-Legal Clean-Room `ReaderV5-Legal` (MIT 3D Auto-Focus VolumetricReader) from scratch.

STRICTLY PRIZE-COMPLIANT ($150,000 3D Ink Detection Prize):
  - Initializes `ReaderV5` (MIT network architecture from `DomRusso2/reader-v5`) from RANDOM WEIGHTS.
  - Trains ONLY on 100% non-reserved / legal bottom-2/3 (`z <= 15700 << 16198`) 25x384x384 surface-volume
    patches (`PHerc0139` 113keV + `PHerc0814` 113keV + `PHerc1447` 116keV legal).
  - Segment-disjoint validation split evaluates real ROC-AUC, AP, Dice, AutoFocus `dz` MAE (vox), and
    polarity accuracy every `--val-every` steps and automatically saves `reader_v5_legal_best.pt`
    (with optional auto-push to HuggingFace so progress is never lost on Colab).
  - Injects smooth 2D synthetic depth warps `dz_syn(y, x) in [-3.5, +3.5]` to simulate imperfect crop-local
    `surface_m7` Poisson flattening and explicitly supervises:
      1. `VolumetricReader` + `PlanarReader` ink logits (Soft-BCE + Soft-Dice loss)
      2. `AutoFocus` predicted depth shift `dz_pred` against `-dz_syn` (SmoothL1 loss!)
      3. `AutoFocus.pol_head` recto-up side classifier against random z-flips (BCE loss!)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ext_reader_v5" / "src"))
from reader_v5.network import LAYERS, ReaderV5


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def norm_mad_3d_batch(x_B1DHW: torch.Tensor) -> torch.Tensor:
    """Exact masked robust MAD normalization matching `reader_v5.infer.normalise` on GPU!"""
    B = x_B1DHW.shape[0]
    out = torch.zeros_like(x_B1DHW, dtype=torch.float32)
    for b in range(B):
        a = x_B1DHW[b, 0].float()
        m = a > 0.5
        v = a[m]
        if v.numel() < 128:
            continue
        vs = v[:: max(1, v.numel() // 65_536)] if v.numel() > 65_536 else v
        lo, hi = torch.quantile(vs, 0.01), torch.quantile(vs, 0.99)
        vc = vs.clamp(lo, hi)
        med = torch.median(vc)
        scale = (1.4826 * torch.median((vc - med).abs())).clamp_min(1e-6)
        out[b, 0] = torch.where(m, ((a.clamp(lo, hi) - med) / scale).clamp(-6.0, 6.0), 0.0)
    return out


def split_segment_disjoint(paths: list[Path]) -> tuple[list[Path], list[Path]]:
    """Hold out ~10% of whole segments per scroll (never same segment in train & val!)."""
    by_scroll_seg: dict[str, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
    for p in sorted(paths):
        parts = p.stem.split("_")
        sc = parts[1] if len(parts) > 2 else "UNK"
        seg = parts[2] if len(parts) > 3 else "SEG"
        by_scroll_seg[sc][seg].append(p)

    train_p, val_p = [], []
    for sc in sorted(by_scroll_seg):
        segs = sorted(by_scroll_seg[sc])
        n_val = max(1, len(segs) // 10) if len(segs) >= 4 else 0
        val_segs = set(segs[-n_val:]) if n_val > 0 else set()
        for seg in segs:
            (val_p if seg in val_segs else train_p).extend(by_scroll_seg[sc][seg])
    return train_p, val_p


class ReaderV5LegalDataset(Dataset):
    """RAM-preloaded 25x384x384 legal patches with smooth synthetic peel-warp & domain randomization."""

    def __init__(self, paths: list[Path], *, crop_hw: int = 256, augment: bool = True, preload_ram: bool = True):
        if not paths:
            raise RuntimeError("Empty patch list!")
        self.paths = list(paths)
        self.crop_hw = int(crop_hw)
        self.augment = augment
        scrolls = [p.stem.split("_")[1] for p in self.paths]
        counts: dict[str, int] = {}
        for s in scrolls:
            counts[s] = counts.get(s, 0) + 1
        self.weights = np.array([1.0 / math.sqrt(counts[s]) for s in scrolls], dtype=np.float64)
        self.weights /= self.weights.sum()
        tag = "TRAIN" if augment else "VAL"
        print(f"[ReaderV5-Legal {tag}] {len(self.paths)} patches across {counts}", flush=True)
        self.cache = None
        if preload_ram:
            t0 = time.perf_counter()
            self.cache = []
            for p in self.paths:
                d = np.load(p)
                self.cache.append((d["slab"], d["ink"], d["valid"]))
            mb = sum(a.nbytes + b.nbytes + c.nbytes for a, b, c in self.cache) / 1e6
            print(f"[ReaderV5-Legal {tag}] Preloaded {mb:.0f} MB into RAM in {time.perf_counter()-t0:.1f}s", flush=True)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self.cache is not None:
            slab, ink, valid = self.cache[idx]
        else:
            d = np.load(self.paths[idx])
            slab, ink, valid = d["slab"], d["ink"], d["valid"]
        _, H, W = slab.shape
        C = self.crop_hw
        if self.augment:
            rng = np.random.default_rng()
            y0 = int(rng.integers(0, H - C + 1)) if H > C else 0
            x0 = int(rng.integers(0, W - C + 1)) if W > C else 0
        else:
            y0 = max(0, (H - C) // 2)
            x0 = max(0, (W - C) // 2)
        s = slab[:, y0 : y0 + C, x0 : x0 + C].astype(np.float32)
        y = ink[y0 : y0 + C, x0 : x0 + C].astype(np.float32) / 255.0
        v = valid[y0 : y0 + C, x0 : x0 + C].astype(np.float32)

        if self.augment:
            k = int(rng.integers(0, 4))
            if k:
                s = np.rot90(s, k, axes=(1, 2)).copy()
                y = np.rot90(y, k).copy()
                v = np.rot90(v, k).copy()
            if rng.random() < 0.5:
                s = s[:, :, ::-1].copy()
                y = y[:, :, ::-1].copy() if y.ndim == 3 else y[:, ::-1].copy()
                v = v[:, ::-1].copy()
            nz = s > 0.5
            if rng.random() < 0.78:
                gamma = float(rng.uniform(0.78, 1.28))
                gain = float(rng.uniform(0.82, 1.22))
                bias = float(rng.uniform(-9.0, 9.0))
                s = np.where(nz, np.clip(((np.clip(s / 255.0, 0, 1)) ** gamma) * 255.0 * gain + bias, 1.0, 255.0), 0.0)
            if rng.random() < 0.55:
                s = np.where(nz, np.clip(s + rng.normal(0.0, float(rng.uniform(1.0, 5.5)), s.shape).astype(np.float32), 1.0, 255.0), 0.0)

        return {
            "slab25": torch.from_numpy(s),
            "ink": torch.from_numpy(y),
            "valid": torch.from_numpy(v),
        }


def apply_synthetic_peel_warp(
    slab25: torch.Tensor,
    max_shift: float = 3.5,
    *,
    gen: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Warp 25-slice stack into 21-slice stack with smooth 2D depth offset `dz_syn` simulating Poisson peel drift!"""
    B, D, H, W = slab25.shape
    dev = slab25.device
    g_shift = torch.empty((B, 1, 1, 1), device=dev).uniform_(-2.2, 2.2, generator=gen)
    coarse = torch.empty((B, 1, 5, 5), device=dev).uniform_(-1.6, 1.6, generator=gen)
    dz = (g_shift + F.interpolate(coarse, size=(H, W), mode="bicubic", align_corners=False)).clamp(-max_shift, max_shift)

    z_out = torch.linspace(-10.0, 10.0, LAYERS, device=dev).view(1, LAYERS, 1, 1)
    gz = ((z_out + dz) / 12.0).clamp(-1.0, 1.0)
    gx = torch.linspace(-1.0, 1.0, W, device=dev).view(1, 1, 1, W).expand(B, LAYERS, H, W)
    gy = torch.linspace(-1.0, 1.0, H, device=dev).view(1, 1, H, 1).expand(B, LAYERS, H, W)
    grid = torch.stack([gx, gy, gz], dim=-1)
    warped = F.grid_sample(slab25[:, None], grid, mode="bilinear", padding_mode="border", align_corners=True)
    return warped, (-dz)


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(logits) * valid
    t = target * valid
    inter = (p * t).sum(dim=(1, 2))
    denom = p.sum(dim=(1, 2)) + t.sum(dim=(1, 2)) + 1.0
    return (1.0 - (2.0 * inter + 1.0) / denom).mean()


@torch.no_grad()
def evaluate_val(
    eval_model: ReaderV5,
    val_loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Deterministic segment-disjoint validation with fixed peel-warp generator."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    eval_model.eval()
    gen = torch.Generator(device=device).manual_seed(99991)
    probs_all, tgts_all = [], []
    dz_maes, dices, pol_accs = [], [], []
    for batch in val_loader:
        slab25 = batch["slab25"].to(device, non_blocking=True)
        ink_gt = batch["ink"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)

        warped21, dz_target = apply_synthetic_peel_warp(slab25, max_shift=3.2, gen=gen)
        x_in = norm_mad_3d_batch(warped21)
        flip_mask = torch.rand((x_in.shape[0],), device=device, generator=gen) < 0.5
        x_pol = torch.where(flip_mask[:, None, None, None, None], torch.flip(x_in, dims=(2,)), x_in)
        pol_tgt = (~flip_mask).float()

        with torch.autocast(device.type, dtype=torch.bfloat16):
            ink_lg, dz_pred = eval_model(x_in)
            ink_lg = ink_lg[:, 0].float()
            dz_pred = dz_pred.float()
            pol_lg = eval_model.side(x_pol).float()

        dices.append(float(1.0 - soft_dice_loss(ink_lg, ink_gt, valid).item()))
        dz_mae = float(((dz_pred[:, 0] - dz_target[:, 0]).abs() * valid).sum().item() / max(1.0, float(valid.sum().item())))
        dz_maes.append(dz_mae)
        pol_accs.append(float(((pol_lg > 0).float() == pol_tgt).float().mean().item()))

        # Subsample crisp pos/neg pixels for fast exact AUC & AP
        p = torch.sigmoid(ink_lg).cpu().numpy()
        g = ink_gt.cpu().numpy()
        vm = valid.cpu().numpy() > 0.5
        pos_m = vm & (g >= 0.55)
        neg_m = vm & (g <= 0.15)
        if pos_m.any() and neg_m.any():
            pv = p[pos_m][::4]
            nv = p[neg_m][::8]
            probs_all.append(np.concatenate([pv, nv]))
            tgts_all.append(np.concatenate([np.ones_like(pv), np.zeros_like(nv)]))

    auc = ap = 0.0
    if probs_all:
        y_s = np.concatenate(probs_all)
        y_t = np.concatenate(tgts_all)
        auc = float(roc_auc_score(y_t, y_s))
        ap = float(average_precision_score(y_t, y_s))
    return {
        "val_auc": round(auc, 4),
        "val_ap": round(ap, 4),
        "val_dice": round(float(np.mean(dices)), 4),
        "val_dz_mae": round(float(np.mean(dz_maes)), 3),
        "val_pol_acc": round(float(np.mean(pol_accs)), 4),
    }


def _maybe_push_hf(local_path: Path, hf_repo: str | None, remote_name: str) -> None:
    if not hf_repo:
        return
    token = os.environ.get("HF_TOKEN")
    if not token:
        return
    try:
        from huggingface_hub import HfApi
        HfApi(token=token).upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=remote_name,
            repo_id=hf_repo,
            repo_type="model",
            commit_message=f"Update {remote_name}",
        )
        print(f"  [HF] Pushed {remote_name} -> {hf_repo}", flush=True)
    except Exception as e:
        print(f"  [HF WARN] Push skipped: {e}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--crop-hw", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--hf-repo", type=str, default="")
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_paths = sorted(args.data_dir.glob("*.npz"))
    train_paths, val_paths = split_segment_disjoint(all_paths)
    train_ds = ReaderV5LegalDataset(train_paths, crop_hw=args.crop_hw, augment=True, preload_ram=True)
    val_ds = ReaderV5LegalDataset(val_paths, crop_hw=args.crop_hw, augment=False, preload_ram=True) if val_paths else None

    sampler = torch.utils.data.WeightedRandomSampler(
        weights=torch.from_numpy(train_ds.weights),
        num_samples=args.steps * args.batch_size,
        replacement=True,
    )
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.workers > 0,
    )
    val_loader = (
        DataLoader(val_ds, batch_size=max(4, args.batch_size // 2), shuffle=False, num_workers=2, pin_memory=True)
        if val_ds is not None
        else None
    )

    # Fresh RANDOM initialization of MIT ReaderV5 architecture (100% clean-room Track A!)
    raw_model = ReaderV5(w_volumetric=0.80, w_plain=0.55).to(device)
    ema_model = ReaderV5(w_volumetric=0.80, w_plain=0.55).to(device).eval().requires_grad_(False)
    ema_model.load_state_dict(raw_model.state_dict())
    model = torch.compile(raw_model) if (args.compile and device.type == "cuda") else raw_model

    opt = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, weight_decay=1e-2, fused=(device.type == "cuda"))

    def _lr_mult(step: int) -> float:
        warm = min(400, max(20, args.steps // 20))
        if step < warm:
            return float(step + 1) / float(warm)
        prog = (step - warm) / max(1, args.steps - warm)
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    it = iter(loader)
    t0 = time.perf_counter()
    running: dict[str, float] = {}
    best_score = -1e9
    log_path = args.out_dir / "train_log.jsonl"

    print(
        f"=== Training Clean-Room ReaderV5-Legal from scratch ({args.steps} steps, bs={args.batch_size}, hw={args.crop_hw}, compile={args.compile}) ===",
        flush=True,
    )
    model.train()
    for step in range(1, args.steps + 1):
        batch = next(it)
        slab25 = batch["slab25"].to(device, non_blocking=True)
        ink_gt = batch["ink"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)

        warped21, dz_target = apply_synthetic_peel_warp(slab25, max_shift=3.5)
        x_in = norm_mad_3d_batch(warped21)

        # 20% verso-zero hard negatives: teach ReaderV5-Legal to output 0.00 on z-flipped verso/back-of-sheet!
        verso_neg = torch.rand((x_in.shape[0],), device=device) < 0.20
        x_train = torch.where(verso_neg[:, None, None, None, None], torch.flip(x_in, dims=(2,)), x_in)
        ink_tgt = torch.where(verso_neg[:, None, None], torch.zeros_like(ink_gt), ink_gt)
        dz_valid = valid * (~verso_neg).float()[:, None, None]

        flip_mask = torch.rand((x_in.shape[0],), device=device) < 0.5
        x_pol = torch.where(flip_mask[:, None, None, None, None], torch.flip(x_in, dims=(2,)), x_in)
        pol_tgt = (~flip_mask).float()

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            ink_lg, dz_pred = model(x_train)
            ink_lg = ink_lg[:, 0].float()
            dz_pred = dz_pred.float()

            bce = (F.binary_cross_entropy_with_logits(ink_lg, ink_tgt, reduction="none") * valid).sum() / valid.sum().clamp_min(1.0)
            dice = soft_dice_loss(ink_lg, ink_tgt, valid)
            dz_loss = (F.smooth_l1_loss(dz_pred, dz_target, reduction="none")[:, 0] * dz_valid).sum() / dz_valid.sum().clamp_min(1.0)
            pol_lg = raw_model.side(x_pol)
            pol_loss = F.binary_cross_entropy_with_logits(pol_lg, pol_tgt)

            loss = bce + 0.65 * dice + 0.18 * dz_loss + 0.10 * pol_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 2.0)
        opt.step()
        sched.step()

        d_ema = min(0.996, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for ep, mp in zip(ema_model.state_dict().values(), raw_model.state_dict().values()):
                if ep.is_floating_point():
                    ep.mul_(d_ema).add_(mp, alpha=1.0 - d_ema)
                else:
                    ep.copy_(mp)

        for k, val in [("tot", float(loss.detach())), ("bce", float(bce.detach())), ("dice", float(dice.detach())), ("dz", float(dz_loss.detach())), ("pol", float(pol_loss.detach()))]:
            running[k] = 0.92 * running.get(k, val) + 0.08 * val

        if step == 1 or step % 50 == 0 or step == args.steps:
            dt = time.perf_counter() - t0
            print(
                f"step {step:5d}/{args.steps} ({dt:6.0f}s, {step/max(dt,1e-3):.2f} it/s) | "
                f"tot={running['tot']:.3f} bce={running['bce']:.3f} dice={running['dice']:.3f} dz={running['dz']:.3f} pol={running['pol']:.3f}",
                flush=True,
            )

        if step % args.val_every == 0 or step == args.steps:
            vm = evaluate_val(ema_model, val_loader, device) if val_loader is not None else {}
            score = vm.get("val_auc", 0.0) + 0.7 * vm.get("val_ap", 0.0) + 0.5 * vm.get("val_dice", 0.0) - 0.10 * vm.get("val_dz_mae", 0.0)
            rec = {"step": step, **vm, "score": round(score, 4), "sec": round(time.perf_counter() - t0, 1)}
            print(f"=== VAL step {step}: {rec} (best={best_score:.4f}) ===", flush=True)
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

            ck = {
                "format": "reader-v5",
                "w_volumetric": raw_model.w_volumetric,
                "w_plain": raw_model.w_plain,
                "step": step,
                "seed": args.seed,
                "clean_room_legal_trackA": True,
                "val": vm,
                "state_dict": {k: v.cpu() for k, v in ema_model.state_dict().items()},
            }
            out_p = args.out_dir / f"reader_v5_legal_step{step:05d}.pt"
            torch.save(ck, out_p)
            torch.save(ck, args.out_dir / "reader_v5_legal_latest.pt")
            if score > best_score or val_loader is None:
                best_score = score
                best_p = args.out_dir / "reader_v5_legal_best.pt"
                torch.save(ck, best_p)
                print(f"  -> NEW BEST ReaderV5-Legal! Saved {best_p}", flush=True)
                _maybe_push_hf(best_p, args.hf_repo or None, "reader_v5_legal_best.pt")
            model.train()

    print(f"\nALL DONE ReaderV5-Legal in {time.perf_counter()-t0:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
