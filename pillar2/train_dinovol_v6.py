"""DinoVolDirect-3D v6 training script: 96d (`ink_32d + dense_64d` residual) across 30 legal scrolls
using 2.4um super-resolution true-mesh oracles (`truemesh_v6`), legal Band-B 116 keV cubes,
23-scroll pure-interior distillation cubes, and 6-scroll human STOS L2 cubes.

Portable for local RTX 5060 Ti and Colab 80 GB A100/H100 (zero C++ dependencies when
`--val-bundle` is supplied).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from pillar2.model_dinovol_ink3d import normalize_ct_robust_gpu
from pillar2.train_dinovol_direct import DinoVolDirect3D, SparsePointDataset, evaluate_direct, set_seed
from pillar2.val_bundle import BundledBlindValidator

try:
    from pillar2.train_dinovol_ink3d import BlindPHerc0343Validator, BlindPHerc0841Validator
except Exception:
    BlindPHerc0343Validator = BlindPHerc0841Validator = None

RESERVED_GP_Z_MIN: dict[str, int] = {
    "PHerc0022": 10040,
    "PHerc0145": 11695,
    "PHerc0172": 13173,
    "PHerc0211": 10433,
    "PHerc0229": 12266,
    "PHerc0332": 16560,
    "PHerc0343": 14666,
    "PHerc0362": 11791,
    "PHerc1334": 15284,
    "PHerc1447": 16198,
    "PHerc1457": 13633,
    "PHerc1537": 12362,
    "PHerc1725": 12985,
}
HOLDOUT_SCROLLS = {"PHerc0343", "PHerc0841", "PHerc0211"}


def _augment_ct_pts_nrm(
    ct: np.ndarray,
    pts_list: list[np.ndarray],
    nrm_list: list[np.ndarray],
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Exact 48-element 3D octahedral symmetry plus cross-energy photometric jitter."""
    S = ct.shape[0]
    perm = rng.permutation(3)
    ct = np.transpose(ct, perm)
    pts_out = [p[:, perm].copy() for p in pts_list]
    nrm_out = [n[:, perm].copy() for n in nrm_list]
    for ax in range(3):
        if rng.random() < 0.5:
            ct = np.flip(ct, axis=ax)
            for p in pts_out:
                p[:, ax] = (S - 1.0) - p[:, ax]
            for n in nrm_out:
                n[:, ax] = -n[:, ax]

    if rng.random() < 0.85:
        gain = float(rng.uniform(0.75, 1.28))
        bias = float(rng.uniform(-16.0, 16.0))
        gamma = float(rng.uniform(0.76, 1.28))
        nz = ct > 0
        ct_n = (np.clip(ct / 255.0, 0.0, 1.0) ** gamma) * 255.0
        ct = np.where(nz, np.clip(ct_n * gain + bias, 1.0, 255.0), 0.0)
    if rng.random() < 0.55:
        sigma = float(rng.uniform(0.5, 5.5))
        noise = rng.standard_normal(ct.shape, dtype=np.float32) * sigma
        ct = np.where(ct > 0, np.clip(ct + noise, 1.0, 255.0), 0.0)
    return (
        np.ascontiguousarray(ct, dtype=np.float32),
        [np.ascontiguousarray(p, dtype=np.float32) for p in pts_out],
        [np.ascontiguousarray(n, dtype=np.float32) for n in nrm_out],
    )


def _assert_legal_meta(m: dict[str, Any]) -> None:
    sc = str(m["scroll"])
    assert sc not in HOLDOUT_SCROLLS, f"HOLDOUT VIOLATION: {sc}"
    if sc in RESERVED_GP_Z_MIN:
        z1 = int(m["bbox_zyx"][3])
        res_z = RESERVED_GP_Z_MIN[sc]
        assert z1 < res_z, f"PRIZE VIOLATION: {sc} z1={z1} >= reserved_z_min={res_z}"
    if m.get("is_grand_prize_reserved_scroll") and m.get("reserved_z_min") is not None:
        z1 = int(m["bbox_zyx"][3])
        assert z1 < int(m["reserved_z_min"]), f"PRIZE VIOLATION: {sc} z1={z1} >= {m['reserved_z_min']}"


class Unified30ScrollV6Dataset:
    """30-scroll legal sparse-point sampler: super-res v6 + Band-B 116keV + 23-scroll distill + human STOS."""

    def __init__(
        self,
        truemesh_v6_manifest: Path,
        truemesh_v5_manifest: Path,
        distill_manifest: Path,
        stos_manifest: Path,
    ) -> None:
        self.v4_ds = SparsePointDataset(
            stos_manifest, distill_manifest, min_snr=3.5, bleed_neg_frac=0.28, w_116_mult=3.0
        )

        self.tm113_sr_items: list[dict[str, Any]] = []
        self.tm116_items: list[dict[str, Any]] = []
        self.tm54_sr_items: list[dict[str, Any]] = []
        seen_files: set[str] = set()

        def _load_cube(m: dict[str, Any], is_superres: bool, manifest_dir: Path) -> dict[str, Any] | None:
            _assert_legal_meta(m)
            fp = Path(m["file"])
            if not fp.exists():
                fp = manifest_dir / fp.name
            if not fp.exists() or str(fp) in seen_files:
                return None
            try:
                d = np.load(fp)
                ct = d["ct"]
                pos_pts = d["pos_pts"].astype(np.float32)
                pos_nrm = d["pos_nrm"].astype(np.float32)
                pos_prob = d["pos_prob"].astype(np.float32) if "pos_prob" in d.files else np.ones(len(pos_pts), dtype=np.float32)
                neg_recto = d["neg_recto"].astype(np.float32)
                neg_crack = d["neg_crack"].astype(np.float32)
            except Exception as e:
                print(f"  [WARN] Skipping unreadable cube {fp.name}: {e}", flush=True)
                return None
            seen_files.add(str(fp))
            return {
                "scroll": str(m["scroll"]),
                "kind": str(m.get("kind", "ink")),
                "energy_keV": float(m["energy_keV"]),
                "is_superres": is_superres,
                "ct": ct,
                "pos_pts": pos_pts,
                "pos_nrm": pos_nrm,
                "pos_prob": pos_prob,
                "neg_recto": neg_recto,
                "neg_crack": neg_crack,
            }

        if truemesh_v6_manifest.exists():
            for m in json.loads(truemesh_v6_manifest.read_text()):
                e = float(m["energy_keV"])
                is_sr = "new_canon_autoresearch_recipe" in str(m.get("oracle", ""))
                item = _load_cube(m, is_superres=is_sr, manifest_dir=truemesh_v6_manifest.parent)
                if item is None:
                    continue
                if e >= 115.0:
                    self.tm116_items.append(item)
                elif e < 80.0:
                    self.tm54_sr_items.append(item)
                else:
                    self.tm113_sr_items.append(item)

        if truemesh_v5_manifest.exists():
            for m in json.loads(truemesh_v5_manifest.read_text()):
                if float(m["energy_keV"]) < 115.0:
                    continue
                item = _load_cube(m, is_superres=False, manifest_dir=truemesh_v5_manifest.parent)
                if item is not None:
                    self.tm116_items.append(item)

        sc113 = Counter(x["scroll"] for x in self.tm113_sr_items)
        w113 = np.array([1.0 / math.sqrt(max(1, sc113[x["scroll"]])) for x in self.tm113_sr_items], dtype=np.float64)
        self.tm113_probs = w113 / max(1e-12, w113.sum()) if len(w113) > 0 else np.array([], dtype=np.float64)

        print(
            f"Loaded Unified30ScrollV6Dataset:\n"
            f"  tm113_sr={len(self.tm113_sr_items)} {dict(sc113)}\n"
            f"  tm116={len(self.tm116_items)} (PHerc1447 legal z1<16198)\n"
            f"  tm54_sr={len(self.tm54_sr_items)} (PHercParis4 super-res)\n"
            f"  distill23={len(self.v4_ds.dist_items)} | human_stos={len(self.v4_ds.human_items)}",
            flush=True,
        )

    def _sample_truemesh_balanced(
        self,
        pool: list[dict[str, Any]],
        probs: np.ndarray | None,
        crop_size: int,
        n_pts: int,
        rng: np.random.Generator,
    ) -> dict[str, np.ndarray]:
        idx = int(rng.choice(len(pool), p=probs)) if probs is not None and len(probs) == len(pool) else int(rng.integers(0, len(pool)))
        item = pool[idx]
        ct = item["ct"]
        S = ct.shape[0]
        if S > crop_size:
            if len(item["pos_pts"]) > 0 and rng.random() < 0.85:
                anc = item["pos_pts"][int(rng.integers(0, len(item["pos_pts"])))]
                oz = int(np.clip(round(float(anc[0]) - crop_size / 2 + rng.uniform(-28, 28)), 0, S - crop_size))
                oy = int(np.clip(round(float(anc[1]) - crop_size / 2 + rng.uniform(-28, 28)), 0, S - crop_size))
                ox = int(np.clip(round(float(anc[2]) - crop_size / 2 + rng.uniform(-28, 28)), 0, S - crop_size))
            else:
                oz, oy, ox = [int(rng.integers(0, S - crop_size + 1)) for _ in range(3)]
            ct_c = ct[oz : oz + crop_size, oy : oy + crop_size, ox : ox + crop_size].astype(np.float32)
            off = np.array([oz, oy, ox], dtype=np.float32)
        else:
            ct_c = ct.astype(np.float32)
            off = np.zeros(3, dtype=np.float32)

        def _crop_pts(arr: np.ndarray, pad: float, extras: tuple[np.ndarray, ...] = ()):
            if len(arr) == 0:
                z0 = np.zeros((0, 3), dtype=np.float32)
                if not extras:
                    return z0
                return (z0, *[np.zeros((0,) + e.shape[1:], dtype=np.float32) for e in extras])
            a = arr - off
            m = (
                (a[:, 0] >= pad) & (a[:, 0] <= crop_size - 1.0 - pad)
                & (a[:, 1] >= pad) & (a[:, 1] <= crop_size - 1.0 - pad)
                & (a[:, 2] >= pad) & (a[:, 2] <= crop_size - 1.0 - pad)
            )
            if not extras:
                return a[m]
            return (a[m], *[e[m] for e in extras])

        pos, nrm, pprob = _crop_pts(item["pos_pts"], 9.0, (item["pos_nrm"], item["pos_prob"]))
        neg_r = _crop_pts(item["neg_recto"], 4.0)
        neg_c = _crop_pts(item["neg_crack"], 4.0)

        n_pos = int(round(n_pts * 1280 / 3072))
        n_pair = int(round(n_pts * 384 / 3072))
        n_crk = int(round(n_pts * 384 / 3072))
        n_rec = n_pts - n_pos - n_pair - n_crk

        pts = np.zeros((n_pts, 3), dtype=np.float32)
        y = np.full(n_pts, 0.02, dtype=np.float32)
        w = np.zeros(n_pts, dtype=np.float32)
        pair_mask = np.zeros(n_pair, dtype=np.float32)

        if len(pos) >= 8:
            sel = rng.choice(len(pos), n_pos, replace=(len(pos) < n_pos))
            p_sel = np.clip(pos[sel] + rng.uniform(-0.35, 0.35, size=(n_pos, 3)).astype(np.float32), 9.0, crop_size - 10.0)
            n_sel = nrm[sel]
            pr_sel = pprob[sel]
            pts[:n_pos] = p_sel
            y[:n_pos] = np.clip(0.86 + 0.12 * pr_sel, 0.86, 0.98) if item["is_superres"] else 0.98
            w[:n_pos] = 1.0

            p0 = p_sel[:n_pair]
            n0 = n_sel[:n_pair]
            d_mag = rng.uniform(5.8, 8.0, size=(n_pair, 1)).astype(np.float32)
            q_minus = np.clip(p0 - d_mag * n0, 2.0, crop_size - 3.0)
            q_plus = np.clip(p0 + d_mag * n0, 2.0, crop_size - 3.0)
            qm_i = np.round(q_minus).astype(np.int32)
            qp_i = np.round(q_plus).astype(np.int32)
            ct_m = ct_c[qm_i[:, 0], qm_i[:, 1], qm_i[:, 2]]
            ct_p = ct_c[qp_i[:, 0], qp_i[:, 1], qp_i[:, 2]]
            use_minus = ct_m <= ct_p
            q_air = np.where(use_minus[:, None], q_minus, q_plus)
            ct_air = np.where(use_minus, ct_m, ct_p)
            is_air = (ct_air < 68.0).astype(np.float32)
            pts[n_pos : n_pos + n_pair] = q_air
            y[n_pos : n_pos + n_pair] = 0.02
            w[n_pos : n_pos + n_pair] = is_air * 1.20
            pair_mask[:] = is_air
        elif len(neg_r) > 0:
            pts[: n_pos + n_pair] = neg_r[rng.choice(len(neg_r), n_pos + n_pair, replace=(len(neg_r) < n_pos + n_pair))]
            w[: n_pos + n_pair] = 0.65

        cur = n_pos + n_pair
        if len(neg_r) > 0:
            pts[cur : cur + n_rec] = neg_r[rng.choice(len(neg_r), n_rec, replace=(len(neg_r) < n_rec))]
            w[cur : cur + n_rec] = 1.0
        cur += n_rec
        if len(neg_c) > 0:
            pts[cur : cur + n_crk] = neg_c[rng.choice(len(neg_c), n_crk, replace=(len(neg_c) < n_crk))]
            w[cur : cur + n_crk] = 1.20
        elif len(neg_r) > 0:
            pts[cur : cur + n_crk] = neg_r[rng.choice(len(neg_r), n_crk, replace=(len(neg_r) < n_crk))]
            w[cur : cur + n_crk] = 1.0

        ct_a, [pts_a], _ = _augment_ct_pts_nrm(ct_c, [pts], [], rng)
        return {"ct": ct_a, "pts": pts_a, "y": y, "w": w, "pair_mask": pair_mask}

    def sample_batch(self, batch_size: int, crop_size: int, n_pts: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        cts, ptss, ys, ws, pms = [], [], [], [], []
        n_pair = int(round(n_pts * 384 / 3072))
        has_54 = len(self.tm54_sr_items) > 0
        has_dist = len(self.v4_ds.dist_items) > 0
        has_human = len(self.v4_ds.human_items) > 0
        for _ in range(batch_size):
            r = rng.random()
            if r < (0.32 if has_54 else 0.40) and self.tm113_sr_items:
                s = self._sample_truemesh_balanced(self.tm113_sr_items, self.tm113_probs, crop_size, n_pts, rng)
            elif has_54 and r < 0.40:
                s = self._sample_truemesh_balanced(self.tm54_sr_items, None, crop_size, n_pts, rng)
            elif r < 0.68 and self.tm116_items:
                s = self._sample_truemesh_balanced(self.tm116_items, None, crop_size, n_pts, rng)
            elif r < 0.88 and has_dist:
                b1 = self.v4_ds.sample_batch(1, crop_size, n_pts, rng, human_mix=0.0)
                s = {
                    "ct": b1["ct"][0, 0].numpy(),
                    "pts": b1["pts"][0].numpy(),
                    "y": b1["y"][0].numpy() * 0.96 + 0.02,
                    "w": b1["w"][0].numpy(),
                    "pair_mask": np.zeros(n_pair, dtype=np.float32),
                }
            elif has_human:
                b1 = self.v4_ds.sample_batch(1, crop_size, n_pts, rng, human_mix=1.0)
                s = {
                    "ct": b1["ct"][0, 0].numpy(),
                    "pts": b1["pts"][0].numpy(),
                    "y": b1["y"][0].numpy() * 0.96 + 0.02,
                    "w": b1["w"][0].numpy(),
                    "pair_mask": np.zeros(n_pair, dtype=np.float32),
                }
            else:
                s = self._sample_truemesh_balanced(self.tm113_sr_items, self.tm113_probs, crop_size, n_pts, rng)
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
    ap.add_argument("--truemesh-v6-manifest", type=Path, required=True)
    ap.add_argument("--truemesh-v5-manifest", type=Path, required=True)
    ap.add_argument("--distill-manifest", type=Path, required=True)
    ap.add_argument("--stos-manifest", type=Path, required=True)
    ap.add_argument("--dinovol-ckpt", type=Path, required=True)
    ap.add_argument("--init-ink32", type=Path, default=REPO_ROOT / "pillar2/init_ink32_human.pt")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--val-bundle", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--crop-size", type=int, default=128)
    ap.add_argument("--n-pts", type=int, default=3072)
    ap.add_argument("--unfreeze-last-blocks", type=int, default=8)
    ap.add_argument("--unfreeze-stem", action="store_true")
    ap.add_argument("--lr-head", type=float, default=1.4e-4)
    ap.add_argument("--lr-backbone", type=float, default=1.0e-5)
    ap.add_argument("--l2sp-lambda", type=float, default=3000.0)
    ap.add_argument("--margin-lambda", type=float, default=0.08)
    ap.add_argument("--margin-target", type=float, default=2.1)
    ap.add_argument("--ema-decay", type=float, default=0.993)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--hf-repo", type=str, default="")
    ap.add_argument("--hf-name", type=str, default="dinovol_v6_h100_best.pt")
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    args.run_dir.mkdir(parents=True, exist_ok=True)

    ds = Unified30ScrollV6Dataset(
        args.truemesh_v6_manifest,
        args.truemesh_v5_manifest,
        args.distill_manifest,
        args.stos_manifest,
    )
    if args.val_bundle is not None and args.val_bundle.exists():
        v841 = BundledBlindValidator(args.val_bundle, "v841")
        v343 = BundledBlindValidator(args.val_bundle, "v343")
    else:
        assert BlindPHerc0841Validator is not None
        v841 = BlindPHerc0841Validator()
        v343 = BlindPHerc0343Validator()

    model = DinoVolDirect3D(
        args.dinovol_ckpt,
        init_ink32_path=args.init_ink32,
        unfreeze_last_blocks=args.unfreeze_last_blocks,
        unfreeze_stem=args.unfreeze_stem,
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
        f"DinoVolDirect-3D v6 (seed={args.seed}) | unfreeze={args.unfreeze_last_blocks} stem={args.unfreeze_stem} | "
        f"head={sum(p.numel() for p in head_params)/1e6:.3f}M | bb={sum(p.numel() for p in bb_params)/1e6:.3f}M | "
        f"bs={args.batch_size}x{args.grad_accum} | n_pts={args.n_pts}",
        flush=True,
    )

    m8 = evaluate_direct(ema_model, v841, is_116=False, crop_size=args.crop_size, device=device, save_png=args.run_dir / "val_0841_step000000.png")
    m3 = evaluate_direct(ema_model, v343, is_116=True, crop_size=args.crop_size, device=device, save_png=args.run_dir / "val_0343_step000000.png")
    print(f"=== VAL step 0 (INIT): { {**m8, **m3} } ===", flush=True)

    n_workers = 4
    qs: list[queue.Queue[dict[str, torch.Tensor]]] = [queue.Queue(maxsize=2) for _ in range(n_workers)]
    stop_ev = threading.Event()

    def _worker(wid: int) -> None:
        w_rng = np.random.default_rng(args.seed + 2600 + wid * 997)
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
    n_pos = int(round(args.n_pts * 1280 / 3072))
    n_pair = int(round(args.n_pts * 384 / 3072))

    for step in range(1, args.steps + 1):
        if step <= 150:
            lr_mult = step / 150.0
        else:
            prog = (step - 150) / max(1, args.steps - 150)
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
            y_sm = batch["y"].to(device, non_blocking=True)
            w = batch["w"].to(device, non_blocking=True)
            pm = batch["pair_mask"].to(device, non_blocking=True)

            with torch.autocast(device.type, dtype=torch.bfloat16):
                logits = model.forward_points_logits(ct_n, pts).float()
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
                + 0.65 * m8["ap113"]
                - 0.85 * m8["bl113"]
                + 1.0 * m3["auc116"]
                + 0.55 * m3["corr116"]
                - 0.85 * m3["bl116"]
            )
            print(f"=== VAL step {step}: {vm} | composite={score:.4f} (best={best_score:.4f}) ===", flush=True)
            ckpt = {
                "step": step,
                "seed": args.seed,
                "arch": "dinovol_v6_superres30s_96d",
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "val": vm,
                "ema": ema_model.state_dict(),
            }
            torch.save(ckpt, args.run_dir / f"ema_step{step:05d}.pt")
            if score > best_score:
                best_score = score
                best_p = args.run_dir / "best.pt"
                torch.save({**ckpt, "model": model.state_dict()}, best_p)
                print(
                    f"  -> NEW BEST v6 (113: AUC={m8['auc113']} AP={m8['ap113']} bl6={m8['bl113']} | "
                    f"116: AUC={m3['auc116']} corr={m3['corr116']} bl6={m3['bl116']})",
                    flush=True,
                )
                if args.hf_repo and os.environ.get("HF_TOKEN"):
                    try:
                        from huggingface_hub import HfApi
                        HfApi(token=os.environ["HF_TOKEN"]).upload_file(
                            path_or_fileobj=str(best_p),
                            path_in_repo=args.hf_name,
                            repo_id=args.hf_repo,
                            repo_type="model",
                            commit_message=f"Update {args.hf_name} step={step} score={score:.4f}",
                        )
                        print(f"  [HF] Pushed {args.hf_name} -> {args.hf_repo}", flush=True)
                    except Exception as e:
                        print(f"  [HF WARN] Push skipped: {e}", flush=True)

    stop_ev.set()
    print(f"\nALL DONE in {time.perf_counter()-t0:.1f}s -> {args.run_dir}", flush=True)


if __name__ == "__main__":
    main()
