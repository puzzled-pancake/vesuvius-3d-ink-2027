"""DinoVolDirect-3D v5.1 training script (96d `ink_32d + dense_64d` residual head).

Trains across 29 legal scrolls (313 true-mesh 116/113 keV cubes, 209 interior 23-scroll
distillation cubes, and 189 human STOS cubes):
  1. Places off-sheet bleed negatives strictly in the inter-wrap air gap (`d = +-6.5` vox,
     `CT < 68`) with `margin_lambda = 0.06` and balanced ~42% positive sampling.
  2. Combines 313 true-mesh cubes (`PHerc1447` legal Band B 116 keV + `PHerc0814` 113 keV)
     with 23 interior `distill_9um` scrolls and 6 human STOS scrolls (29 legal scrolls total).
  3. Uses a zero-init 96d residual head, crack-rim hard negatives, L2-SP anchor (`3000.0`),
     and deterministic per-worker prefetch queues.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import queue
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pillar2.model_dinovol_ink3d import normalize_ct_robust_gpu
from pillar2.train_dinovol_direct import DinoVolDirect3D, SparsePointDataset, evaluate_direct, set_seed
from pillar2.train_dinovol_ink3d import BlindPHerc0343Validator, BlindPHerc0841Validator
from pillar2.train_dinovol_v5 import _augment_ct_pts_nrm


class Unified29ScrollV51Dataset:
    """29-scroll legal sparse-point sampler: True-Mesh 116/113 + 23-Scroll Pure-Interior Distill + Human STOS."""

    def __init__(
        self,
        truemesh_manifest: Path,
        distill_manifest: Path,
        stos_manifest: Path,
    ) -> None:
        # Reuse v4's proven 23-scroll pure-interior distill + 6-scroll human STOS loader!
        self.v4_ds = SparsePointDataset(stos_manifest, distill_manifest, min_snr=3.5, bleed_neg_frac=0.28, w_116_mult=3.0)

        # Load 313 True-Mesh v5 cubes (split cleanly into 116 keV PHerc1447 Band B & 113 keV PHerc0814)
        tm_metas = json.loads(truemesh_manifest.read_text())
        self.tm116_items: list[dict[str, Any]] = []
        self.tm113_items: list[dict[str, Any]] = []
        for m in tm_metas:
            if m.get("is_grand_prize_reserved_scroll"):
                z1 = int(m["bbox_zyx"][3])
                res_z = int(m["reserved_z_min"])
                assert z1 < res_z, f"PRIZE VIOLATION: {m['scroll']} z1={z1} >= {res_z}"
            fp = Path(m["file"])
            if not fp.exists():
                continue
            d = np.load(fp)
            item = {
                "scroll": m["scroll"],
                "kind": m["kind"],
                "ct": d["ct"],
                "pos_pts": d["pos_pts"].astype(np.float32),
                "pos_nrm": d["pos_nrm"].astype(np.float32),
                "neg_recto": d["neg_recto"].astype(np.float32),
                "neg_crack": d["neg_crack"].astype(np.float32),
            }
            if float(m["energy_keV"]) >= 115.0:
                self.tm116_items.append(item)
            else:
                self.tm113_items.append(item)
        print(
            f"Loaded Unified29ScrollV51Dataset: tm116={len(self.tm116_items)} | tm113={len(self.tm113_items)} | "
            f"distill23={len(self.v4_ds.dist_items)} | human_stos={len(self.v4_ds.human_items)}",
            flush=True,
        )

    def _sample_truemesh_balanced(
        self,
        pool: list[dict[str, Any]],
        crop_size: int,
        n_pts: int,
        rng: np.random.Generator,
    ) -> dict[str, np.ndarray]:
        """Balanced ~42% pos / 58% neg sampling with air-gap-only (+-6.5 vox, CT<60) paired margin!"""
        item = pool[int(rng.integers(0, len(pool)))]
        ct = item["ct"]
        S = ct.shape[0]
        if S > crop_size:
            if len(item["pos_pts"]) > 0 and rng.random() < 0.85:
                anc = item["pos_pts"][int(rng.integers(0, len(item["pos_pts"])))]
                oz = int(np.clip(round(float(anc[0]) - crop_size / 2 + rng.uniform(-24, 24)), 0, S - crop_size))
                oy = int(np.clip(round(float(anc[1]) - crop_size / 2 + rng.uniform(-24, 24)), 0, S - crop_size))
                ox = int(np.clip(round(float(anc[2]) - crop_size / 2 + rng.uniform(-24, 24)), 0, S - crop_size))
            else:
                oz, oy, ox = [int(rng.integers(0, S - crop_size + 1)) for _ in range(3)]
            ct_c = ct[oz : oz + crop_size, oy : oy + crop_size, ox : ox + crop_size].astype(np.float32)
            off = np.array([oz, oy, ox], dtype=np.float32)
        else:
            ct_c = ct.astype(np.float32)
            off = np.zeros(3, dtype=np.float32)

        def _crop_pts(arr: np.ndarray, pad: float, pair: np.ndarray | None = None):
            if len(arr) == 0:
                z0 = np.zeros((0, 3), dtype=np.float32)
                return (z0, z0) if pair is not None else z0
            a = arr - off
            m = (
                (a[:, 0] >= pad) & (a[:, 0] <= crop_size - 1.0 - pad)
                & (a[:, 1] >= pad) & (a[:, 1] <= crop_size - 1.0 - pad)
                & (a[:, 2] >= pad) & (a[:, 2] <= crop_size - 1.0 - pad)
            )
            return (a[m], pair[m]) if pair is not None else a[m]

        pos, nrm = _crop_pts(item["pos_pts"], 9.0, item["pos_nrm"])
        neg_r = _crop_pts(item["neg_recto"], 4.0)
        neg_c = _crop_pts(item["neg_crack"], 4.0)

        # Exact layout (n_pts = 3072):
        #   [0 .. 1280)       : 1280 positive ink points (41.7% pos, matching v4!)
        #   [1280 .. 1664)    : 384 paired air-gap off-sheet points at d = +-6.5 (strictly masked to CT < 65!)
        #   [1664 .. 2688)    : 1024 blank recto papyrus negatives
        #   [2688 .. 3072)    : 384 explicit crack/delamination-rim hard negatives!
        n_pos = 1280
        n_pair = 384
        n_crk = 384
        n_rec = n_pts - n_pos - n_pair - n_crk

        pts = np.zeros((n_pts, 3), dtype=np.float32)
        y = np.zeros(n_pts, dtype=np.float32)
        w = np.zeros(n_pts, dtype=np.float32)
        pair_mask = np.zeros(n_pair, dtype=np.float32)

        if len(pos) >= 8:
            sel = rng.choice(len(pos), n_pos, replace=(len(pos) < n_pos))
            p_sel = np.clip(pos[sel] + rng.uniform(-0.35, 0.35, size=(n_pos, 3)).astype(np.float32), 9.0, crop_size - 10.0)
            n_sel = nrm[sel]
            pts[:n_pos] = p_sel
            y[:n_pos] = 1.0
            w[:n_pos] = 1.0

            # For the first 384 positives, probe BOTH -6.5 and +6.5 and pick the AIR-GAP side (lower CT < 68)!
            p0 = p_sel[:n_pair]
            n0 = n_sel[:n_pair]
            d_mag = rng.uniform(5.8, 7.2, size=(n_pair, 1)).astype(np.float32)
            q_minus = np.clip(p0 - d_mag * n0, 2.0, crop_size - 3.0)
            q_plus = np.clip(p0 + d_mag * n0, 2.0, crop_size - 3.0)
            qm_i = np.round(q_minus).astype(np.int32)
            qp_i = np.round(q_plus).astype(np.int32)
            ct_m = ct_c[qm_i[:, 0], qm_i[:, 1], qm_i[:, 2]]
            ct_p = ct_c[qp_i[:, 0], qp_i[:, 1], qp_i[:, 2]]
            use_minus = ct_m <= ct_p
            q_air = np.where(use_minus[:, None], q_minus, q_plus)
            ct_air = np.where(use_minus, ct_m, ct_p)
            is_air = (ct_air < 68.0).astype(np.float32)  # NEVER supervise solid adjacent sheet as negative!
            pts[n_pos : n_pos + n_pair] = q_air
            y[n_pos : n_pos + n_pair] = 0.0
            w[n_pos : n_pos + n_pair] = is_air * 1.15
            pair_mask[:] = is_air
        else:
            # Pure-blank cube: fill with blank recto negatives
            if len(neg_r) > 0:
                pts[: n_pos + n_pair] = neg_r[rng.choice(len(neg_r), n_pos + n_pair, replace=(len(neg_r) < n_pos + n_pair))]
                w[: n_pos + n_pair] = 0.65

        cur = n_pos + n_pair
        if len(neg_r) > 0:
            pts[cur : cur + n_rec] = neg_r[rng.choice(len(neg_r), n_rec, replace=(len(neg_r) < n_rec))]
            w[cur : cur + n_rec] = 1.0
        cur += n_rec
        if len(neg_c) > 0:
            pts[cur : cur + n_crk] = neg_c[rng.choice(len(neg_c), n_crk, replace=(len(neg_c) < n_crk))]
            w[cur : cur + n_crk] = 1.15
        elif len(neg_r) > 0:
            pts[cur : cur + n_crk] = neg_r[rng.choice(len(neg_r), n_crk, replace=(len(neg_r) < n_crk))]
            w[cur : cur + n_crk] = 1.0

        ct_a, [pts_a], _ = _augment_ct_pts_nrm(ct_c, [pts], [], rng)
        return {"ct": ct_a, "pts": pts_a, "y": y, "w": w, "pair_mask": pair_mask}

    def sample_batch(self, batch_size: int, crop_size: int, n_pts: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        cts, ptss, ys, ws, pms = [], [], [], [], []
        n_pair = 384
        for _ in range(batch_size):
            r = rng.random()
            if r < 0.35 and self.tm116_items:
                s = self._sample_truemesh_balanced(self.tm116_items, crop_size, n_pts, rng)
            elif r < 0.50 and self.tm113_items:
                s = self._sample_truemesh_balanced(self.tm113_items, crop_size, n_pts, rng)
            elif r < 0.80:
                # 23-scroll pure-interior native 113+116 keV distill cube!
                b1 = self.v4_ds.sample_batch(1, crop_size, n_pts, rng, human_mix=0.0)
                s = {
                    "ct": b1["ct"][0, 0].numpy(),
                    "pts": b1["pts"][0].numpy(),
                    "y": b1["y"][0].numpy(),
                    "w": b1["w"][0].numpy(),
                    "pair_mask": np.zeros(n_pair, dtype=np.float32),
                }
            else:
                # 6-scroll human STOS L2 cube!
                b1 = self.v4_ds.sample_batch(1, crop_size, n_pts, rng, human_mix=1.0)
                s = {
                    "ct": b1["ct"][0, 0].numpy(),
                    "pts": b1["pts"][0].numpy(),
                    "y": b1["y"][0].numpy(),
                    "w": b1["w"][0].numpy(),
                    "pair_mask": np.zeros(n_pair, dtype=np.float32),
                }
            cts.append(s["ct"]); ptss.append(s["pts"]); ys.append(s["y"]); ws.append(s["w"]); pms.append(s["pair_mask"])
        return {
            "ct": torch.from_numpy(np.stack(cts, axis=0))[:, None],
            "pts": torch.from_numpy(np.stack(ptss, axis=0)),
            "y": torch.from_numpy(np.stack(ys, axis=0)),
            "w": torch.from_numpy(np.stack(ws, axis=0)),
            "pair_mask": torch.from_numpy(np.stack(pms, axis=0)),
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truemesh-manifest", type=Path, default=Path("data/truemesh_v5/manifest.json"))
    ap.add_argument("--distill-manifest", type=Path, default=Path("data/distill_9um/training_coordinates_manifest.json"))
    ap.add_argument("--stos-manifest", type=Path, default=Path("data/stos_l2_cubes/stos_l2_manifest.json"))
    ap.add_argument("--dinovol-ckpt", type=Path, default=Path("checkpoints/dinovol_ps8_9.6um/teacher_305k.pt"))
    ap.add_argument("--init-ink32", type=Path, default=Path("pillar2/init_ink32_human.pt"))
    ap.add_argument("--run-dir", type=Path, default=Path("runs/dinovol_direct_v51_29scrolls96d"))
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--crop-size", type=int, default=128)
    ap.add_argument("--n-pts", type=int, default=3072)
    ap.add_argument("--unfreeze-last-blocks", type=int, default=6)
    ap.add_argument("--lr-head", type=float, default=1.5e-4)
    ap.add_argument("--lr-backbone", type=float, default=1.0e-5)
    ap.add_argument("--l2sp-lambda", type=float, default=3000.0)
    ap.add_argument("--margin-lambda", type=float, default=0.06)
    ap.add_argument("--margin-target", type=float, default=2.0)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    args.run_dir.mkdir(parents=True, exist_ok=True)

    ds = Unified29ScrollV51Dataset(args.truemesh_manifest, args.distill_manifest, args.stos_manifest)
    v841 = BlindPHerc0841Validator()
    v343 = BlindPHerc0343Validator()

    model = DinoVolDirect3D(
        args.dinovol_ckpt,
        init_ink32_path=args.init_ink32,
        unfreeze_last_blocks=args.unfreeze_last_blocks,
        unfreeze_dense_head=True,
        use_dense_res=True,
        device=device,
    ).to(device)

    sp_anchor: list[tuple[nn.Parameter, torch.Tensor]] = []
    head_params, bb_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("backbone."):
            bb_params.append(p)
            sp_anchor.append((p, p.detach().clone()))
        elif name.startswith("dense_head."):
            head_params.append(p)
            sp_anchor.append((p, p.detach().clone()))
        else:
            head_params.append(p)

    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    param_groups = [{"params": head_params, "lr": args.lr_head, "base_lr": args.lr_head}]
    if bb_params:
        param_groups.append({"params": bb_params, "lr": args.lr_backbone, "base_lr": args.lr_backbone})
    opt = torch.optim.AdamW(param_groups, weight_decay=0.01, fused=True)

    print(
        f"DinoVolDirect-3D v5.1 (29 scrolls + 96d + air-gap +-6.5 margin={args.margin_lambda}) | "
        f"head={sum(p.numel() for p in head_params)/1e6:.3f}M | bb={sum(p.numel() for p in bb_params)/1e6:.3f}M | "
        f"bs={args.batch_size}x{args.grad_accum} | L2-SP={args.l2sp_lambda}",
        flush=True,
    )

    m8 = evaluate_direct(ema_model, v841, is_116=False, crop_size=args.crop_size, device=device, save_png=args.run_dir / "val_0841_step000000.png")
    m3 = evaluate_direct(ema_model, v343, is_116=True, crop_size=args.crop_size, device=device, save_png=args.run_dir / "val_0343_step000000.png")
    print(f"=== VAL step 0 (INIT): { {**m8, **m3} } ===", flush=True)

    # 100% deterministic per-worker prefetch queues
    n_workers = 3
    qs: list[queue.Queue[dict[str, torch.Tensor]]] = [queue.Queue(maxsize=2) for _ in range(n_workers)]
    stop_ev = threading.Event()

    def _worker(wid: int) -> None:
        w_rng = np.random.default_rng(args.seed + 1337 + wid * 997)
        while not stop_ev.is_set():
            b = ds.sample_batch(args.batch_size, args.crop_size, args.n_pts, w_rng)
            while not stop_ev.is_set():
                try:
                    qs[wid].put(b, timeout=0.5)
                    break
                except queue.Full:
                    pass

    for wid in range(n_workers):
        threading.Thread(target=_worker, args=(wid,), daemon=True).start()

    t0 = time.perf_counter()
    best_score = -1e9
    log_path = args.run_dir / "train_log.jsonl"
    micro_idx = 0
    n_pos = 1280
    n_pair = 384

    for step in range(1, args.steps + 1):
        if step <= 120:
            lr_mult = step / 120.0
        else:
            prog = (step - 120) / max(1, args.steps - 120)
            lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * lr_mult

        opt.zero_grad(set_to_none=True)
        bce_acc = mrg_acc = sp_acc = 0.0

        for _ in range(args.grad_accum):
            batch = qs[micro_idx % n_workers].get()
            micro_idx += 1
            ct = batch["ct"].to(device, non_blocking=True)
            ct_n = normalize_ct_robust_gpu(ct)
            pts = batch["pts"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            w = batch["w"].to(device, non_blocking=True)
            pm = batch["pair_mask"].to(device, non_blocking=True)

            with torch.autocast(device.type, dtype=torch.bfloat16):
                logits = model.forward_points_logits(ct_n, pts).float()
                y_sm = y * 0.96 + 0.02
                raw_bce = F.binary_cross_entropy_with_logits(logits, y_sm, reduction="none")
                bce = (raw_bce * w).sum() / w.sum().clamp_min(1.0)

                l_pos = logits[:, :n_pair]
                l_air = logits[:, n_pos : n_pos + n_pair]
                mrg_raw = F.softplus(args.margin_target - (l_pos - l_air))
                mrg = (mrg_raw * pm).sum() / pm.sum().clamp_min(1.0)

                loss = bce + args.margin_lambda * mrg
                sp_v = 0.0
                if sp_anchor and args.l2sp_lambda > 0.0:
                    sp_pen = sum((p - p0).float().square().mean() for p, p0 in sp_anchor) / len(sp_anchor)
                    sp_term = args.l2sp_lambda * sp_pen
                    loss = loss + sp_term
                    sp_v = float(sp_term.item())
                (loss / args.grad_accum).backward()

            bce_acc += float(bce.item()) / args.grad_accum
            mrg_acc += float(mrg.item()) / args.grad_accum
            sp_acc += sp_v / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()

        with torch.no_grad():
            d_ema = min(args.ema_decay, (1.0 + step) / (10.0 + step))
            for ep, mp in zip(ema_model.parameters(), model.parameters()):
                if mp.requires_grad:
                    ep.mul_(d_ema).add_(mp, alpha=1.0 - d_ema)

        if step % args.log_every == 0 or step == 1:
            rec = {
                "step": step,
                "bce": round(bce_acc, 4),
                "margin": round(mrg_acc, 4),
                "sp_loss": round(sp_acc, 5),
                "lr_hd": round(opt.param_groups[0]["lr"], 7),
                "sec": round(time.perf_counter() - t0, 1),
            }
            print(json.dumps(rec), flush=True)
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

        if step % args.val_every == 0 or step == args.steps:
            m8 = evaluate_direct(
                ema_model, v841, is_116=False, crop_size=args.crop_size, device=device,
                save_png=args.run_dir / f"val_0841_step{step:06d}.png",
            )
            m3 = evaluate_direct(
                ema_model, v343, is_116=True, crop_size=args.crop_size, device=device,
                save_png=args.run_dir / f"val_0343_step{step:06d}.png",
            )
            vm = {**m8, **m3}
            score = (
                1.0 * m8["auc113"]
                + 0.6 * m8["ap113"]
                - 0.8 * m8["bl113"]
                + 1.0 * m3["auc116"]
                + 0.5 * m3["corr116"]
                - 0.8 * m3["bl116"]
            )
            print(f"=== VAL step {step}: {vm} | composite={score:.4f} (best={best_score:.4f}) ===", flush=True)
            ckpt = {
                "step": step,
                "arch": "dinovol_v51_29scrolls96d",
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "val": vm,
                "model": model.state_dict(),
                "ema": ema_model.state_dict(),
            }
            torch.save(ckpt, args.run_dir / "latest.pt")
            if score > best_score:
                best_score = score
                torch.save(ckpt, args.run_dir / "best.pt")
                print(
                    f"  -> NEW BEST v5.1 (113: AUC={m8['auc113']} AP={m8['ap113']} bl6={m8['bl113']} | "
                    f"116: AUC={m3['auc116']} corr={m3['corr116']} bl6={m3['bl116']})",
                    flush=True,
                )

    stop_ev.set()
    print(f"\nALL DONE in {time.perf_counter()-t0:.1f}s -> {args.run_dir}", flush=True)


if __name__ == "__main__":
    main()
