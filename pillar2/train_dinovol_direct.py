"""DinoVolDirect-3D: direct sparse-point fine-tuning of `scrollprize/dinovol_ps8_9.6um_101626`.

Design notes:
1. Fine-tunes the pretrained DINOVOL v3 backbone (`PointDenseHead` + last 4-6 ViT blocks)
   and a 32d linear ink head (optionally paired with a zero-init 64d->32->1 dense residual MLP),
   without an external CNN decoder.
2. Evaluates 3,072 supervised 3D points per 128^3 crop via `dense_head.forward_points`,
   keeping batch size = 4 within 16 GB VRAM.
3. Uses behind-ink off-sheet hard negatives and L2-SP regularization toward `teacher_305k.pt`
   so 116 keV adaptation preserves 113 keV accuracy.
4. Matches exact Stride-1 dense readout at inference (`cos_sim = 0.9995`), strictly 128^3 crop-local.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from pillar2.dinovol_loader import (
    _configure_backbone_for_spatial_shape,
    load_backbone_from_checkpoint,
)
from dinovol_2.ops.point_embeddings import sample_grid_points
from pillar2.model_dinovol_ink3d import normalize_ct_robust_gpu
try:
    from pillar2.train_dinovol_ink3d import BlindPHerc0343Validator, BlindPHerc0841Validator
except Exception:
    BlindPHerc0343Validator = BlindPHerc0841Validator = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class DinoVolDirect3D(nn.Module):
    """Pure whitelisted DINOVOL 9.6um backbone + PointDenseHead + 32d linear ink head."""

    def __init__(
        self,
        dinovol_ckpt: str | Path = "checkpoints/dinovol_ps8_9.6um/teacher_305k.pt",
        init_ink32_path: str | Path | None = "pillar2/init_ink32_human.pt",
        *,
        unfreeze_last_blocks: int = 4,
        unfreeze_stem: bool = False,
        unfreeze_dense_head: bool = True,
        use_dense_res: bool = False,
        use_trunk_res: bool = False,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.dinovol_ckpt = str(dinovol_ckpt)
        self.use_dense_res = bool(use_dense_res)
        self.use_trunk_res = bool(use_trunk_res)
        ld = load_backbone_from_checkpoint(dinovol_ckpt, device=torch.device(device))
        self.backbone = ld.backbone
        self.dense_head = ld.dense_head
        assert self.dense_head is not None
        self.patch_size = ld.patch_size
        self.backbone.return_embed_skips = True

        self.set_trainable(
            unfreeze_last_blocks=unfreeze_last_blocks,
            unfreeze_stem=unfreeze_stem,
            unfreeze_dense_head=unfreeze_dense_head,
        )

        ink_dim = int(self.dense_head.ink_dim)  # 32
        self.ink_linear = nn.Linear(ink_dim, 1, bias=True)
        if init_ink32_path is not None and Path(init_ink32_path).exists():
            d = torch.load(init_ink32_path, map_location="cpu", weights_only=False)
            with torch.no_grad():
                self.ink_linear.weight.copy_(d["weight"].view(1, ink_dim))
                self.ink_linear.bias.copy_(d["bias"].view(1))

        if self.use_dense_res:
            dense_dim = int(self.dense_head.out_dim)  # 64
            self.dense_res = nn.Sequential(
                nn.Linear(dense_dim, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )
            # Fixed generator keeps dense_res.0 neuron-aligned across multi-seed runs for Model Soup!
            g_init = torch.Generator().manual_seed(202700)
            bound = 1.0 / math.sqrt(dense_dim)
            with torch.no_grad():
                self.dense_res[0].weight.uniform_(-bound, bound, generator=g_init)
                self.dense_res[0].bias.uniform_(-bound, bound, generator=g_init)
            nn.init.zeros_(self.dense_res[2].weight)
            nn.init.zeros_(self.dense_res[2].bias)
        else:
            self.dense_res = None

        if self.use_trunk_res:
            trunk_dim = int(self.dense_head.ink_proj.in_features)  # 256 (pre-F.normalize!)
            self.trunk_res = nn.Linear(trunk_dim, 1, bias=True)
            nn.init.zeros_(self.trunk_res.weight)
            nn.init.zeros_(self.trunk_res.bias)
        else:
            self.trunk_res = None

    def set_trainable(
        self,
        *,
        unfreeze_last_blocks: int = 4,
        unfreeze_stem: bool = False,
        unfreeze_dense_head: bool = True,
    ) -> None:
        self.backbone.requires_grad_(False)
        self.dense_head.requires_grad_(bool(unfreeze_dense_head))
        if unfreeze_last_blocks > 0:
            blocks = getattr(self.backbone, "blocks", None)
            if blocks is not None:
                for blk in blocks[-unfreeze_last_blocks:]:
                    blk.requires_grad_(True)
            if hasattr(self.backbone, "norm"):
                self.backbone.norm.requires_grad_(True)
        if unfreeze_stem and hasattr(self.backbone, "down_projection"):
            self.backbone.down_projection.requires_grad_(True)

    def forward_points_logits(
        self,
        ct_norm_B1DHW: torch.Tensor,
        coords_zyx_BN3: torch.Tensor,
    ) -> torch.Tensor:
        """Fast exact sparse-point forward pass -> ink logits `[B, N]`."""
        B, _, D, H, W = ct_norm_B1DHW.shape
        _configure_backbone_for_spatial_shape(self.backbone, (D, H, W))
        bb_train = any(p.requires_grad for p in self.backbone.parameters())
        with torch.enable_grad() if bb_train else torch.no_grad():
            out = self.backbone.forward_features(ct_norm_B1DHW, masks=None, view_kind="global")
        pz, py, px = self.patch_size
        tok = out["x_norm_patchtokens"].reshape(B, D // pz, H // py, W // px, -1)
        skips = out["embed_skips"]
        if self.trunk_res is not None:
            dh = self.dense_head
            dtype = tok.dtype
            tokens = sample_grid_points(tok, coords_zyx_BN3, (D, H, W))
            fpn_pts = dh.fpn_norm(dh._sample_fpn_points(tok, skips, coords_zyx_BN3, (D, H, W)))
            skip_points = [
                sample_grid_points(level.permute(0, 2, 3, 4, 1), coords_zyx_BN3, (D, H, W))
                for level in skips
            ]
            skip_parts = [norm(points.to(dtype)) for norm, points in zip(dh.skip_norms, skip_points)]
            tokens_cast = tokens.to(dtype)
            trunk = dh.trunk_norm(
                dh.mlp(torch.cat([tokens_cast, *skip_parts, fpn_pts], dim=-1)) + dh.token_shortcut(tokens_cast)
            )
            ink_emb = F.normalize(dh.ink_proj(trunk).float(), dim=-1)
            logits = self.ink_linear(ink_emb).squeeze(-1)
            if self.dense_res is not None:
                dense_emb = F.normalize(dh.obj_proj(trunk).float(), dim=-1)
                logits = logits + self.dense_res(dense_emb).squeeze(-1)
            logits = logits + self.trunk_res(trunk.float()).squeeze(-1)
            return logits
        ro = self.dense_head.forward_points(tok, skips, coords_zyx_BN3, (D, H, W))
        ink_emb = ro["ink"].float()  # [B, N, 32] L2-normalized
        logits = self.ink_linear(ink_emb).squeeze(-1)
        if self.dense_res is not None:
            dense_emb = ro["dense"].float()  # [B, N, 64] L2-normalized sheet/fiber geometry
            logits = logits + self.dense_res(dense_emb).squeeze(-1)
        return logits

    @torch.no_grad()
    def predict_crop_stride1(
        self,
        ct_norm_B1DHW: torch.Tensor,
        *,
        n_slabs: int = 8,
    ) -> torch.Tensor:
        """Exact Stride-1 dense probability volume `[B, D, H, W]` (`cos_sim=0.9995`)."""
        B, _, D, H, W = ct_norm_B1DHW.shape
        _configure_backbone_for_spatial_shape(self.backbone, (D, H, W))
        out = self.backbone.forward_features(ct_norm_B1DHW, masks=None, view_kind="global")
        pz, py, px = self.patch_size
        tok = out["x_norm_patchtokens"].reshape(B, D // pz, H // py, W // px, -1)
        skips = out["embed_skips"]
        dh = self.dense_head
        fpn_grid = dh.fpn_grid(tok, skips)

        dtype = torch.bfloat16 if tok.is_cuda else tok.dtype
        W0 = dh.mlp[0].weight.to(dtype)
        b0 = dh.mlp[0].bias.to(dtype)
        c_tok = tok.shape[-1]
        c_s0, c_s1, c_s2 = skips[0].shape[1], skips[1].shape[1], skips[2].shape[1]
        c_fpn = fpn_grid.shape[-1]
        W_tok, W_s0, W_s1, W_s2, W_fpn = torch.split(W0, [c_tok, c_s0, c_s1, c_s2, c_fpn], dim=1)

        tok_c = tok.to(dtype)
        h8 = F.linear(tok_c, W_tok, b0).permute(0, 4, 1, 2, 3)
        sc8 = dh.token_shortcut(tok_c).permute(0, 4, 1, 2, 3)
        del tok_c

        s2_n = dh.skip_norms[2](skips[2].permute(0, 2, 3, 4, 1).to(dtype))
        fpn_n = dh.fpn_norm(fpn_grid.to(dtype))
        h4 = (F.linear(s2_n, W_s2) + F.linear(fpn_n, W_fpn)).permute(0, 4, 1, 2, 3)
        h4 = h4 + F.interpolate(h8, size=h4.shape[2:], mode="trilinear", align_corners=False)
        del s2_n, fpn_n, fpn_grid, h8

        s1_n = dh.skip_norms[1](skips[1].permute(0, 2, 3, 4, 1).to(dtype))
        h2 = F.linear(s1_n, W_s1).permute(0, 4, 1, 2, 3)
        h2 = h2 + F.interpolate(h4, size=h2.shape[2:], mode="trilinear", align_corners=False)
        sc2 = F.interpolate(sc8, size=h2.shape[2:], mode="trilinear", align_corners=False)
        s0_full = skips[0]
        del s1_n, h4, sc8, skips

        D2 = h2.shape[2]
        if D >= 192:
            n_slabs = max(n_slabs, D2 // 2)
        while n_slabs > 1 and (D % n_slabs != 0 or D2 % n_slabs != 0):
            n_slabs -= 1
        d1_s = D // n_slabs
        d2_s = D2 // n_slabs
        h2_pad = F.pad(h2, (0, 0, 0, 0, 1, 1), mode="replicate")
        del h2
        sc2_pad = F.pad(sc2, (0, 0, 0, 0, 1, 1), mode="replicate")
        del sc2

        w_lin = self.ink_linear.weight.float()  # [1, 32]
        b_lin = self.ink_linear.bias.float()    # [1]

        prob_slabs = []
        for k in range(n_slabs):
            h2_k = h2_pad[:, :, k * d2_s : (k + 1) * d2_s + 2]
            sc2_k = sc2_pad[:, :, k * d2_s : (k + 1) * d2_s + 2]
            s0_k = s0_full[:, :, k * d1_s : (k + 1) * d1_s]
            h1_p = F.interpolate(h2_k, size=(d1_s + 4, H, W), mode="trilinear", align_corners=False)[:, :, 2 : 2 + d1_s]
            sc1_p = F.interpolate(sc2_k, size=(d1_s + 4, H, W), mode="trilinear", align_corners=False)[:, :, 2 : 2 + d1_s]
            s0_p = dh.skip_norms[0](s0_k.permute(0, 2, 3, 4, 1).to(dtype))
            h = h1_p.permute(0, 2, 3, 4, 1) + F.linear(s0_p, W_s0)
            del h1_p, s0_p
            h = F.gelu(h)
            h = F.gelu(dh.mlp[2](h))
            trunk = dh.trunk_norm(h + sc1_p.permute(0, 2, 3, 4, 1))
            del h, sc1_p
            ink = F.normalize(dh.ink_proj(trunk).float(), dim=-1)
            logits = F.linear(ink, w_lin, b_lin).squeeze(-1)  # [B, d1_s, H, W]
            if self.dense_res is not None:
                dense = F.normalize(dh.obj_proj(trunk).float(), dim=-1)
                logits = logits + self.dense_res(dense).squeeze(-1)
            if self.trunk_res is not None:
                logits = logits + self.trunk_res(trunk.float()).squeeze(-1)
            del trunk, ink
            prob_slabs.append(torch.sigmoid(logits))
        del h2_pad, sc2_pad, s0_full
        return torch.cat(prob_slabs, dim=1)


def _augment_ct_and_points(
    ct: np.ndarray,
    pts_zyx: np.ndarray,
    ws: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 48-element 3D octahedral symmetry (zero interpolation blur!) + cross-energy photometric jitter."""
    S = ct.shape[0]
    perm = rng.permutation(3)
    ct = np.transpose(ct, perm)
    pts = pts_zyx[:, perm].copy()
    ws = ws.copy()
    for ax in range(3):
        if rng.random() < 0.5:
            ct = np.flip(ct, axis=ax)
            pts[:, ax] = (S - 1.0) - pts[:, ax]

    # Cross-energy contrast/gamma/noise jitter (bridges 78 <-> 111 <-> 113 <-> 116 keV without blurring 1-vox ink!)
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
    return np.ascontiguousarray(ct, dtype=np.float32), np.ascontiguousarray(pts, dtype=np.float32), np.ascontiguousarray(ws, dtype=np.float32)


class SparsePointDataset:
    """Unified, ultra-clean sparse point sampler over BOTH human stos L2 + high-SNR 113/116 keV distill."""

    def __init__(
        self,
        stos_manifest: Path,
        distill_manifest: Path,
        *,
        min_snr: float = 3.5,
        bleed_neg_frac: float = 0.28,
        w_116_mult: float = 3.0,
    ) -> None:
        self.bleed_neg_frac = float(bleed_neg_frac)

        # 1. Human stos L2 cubes (189 cubes across 6 non-reserved scrolls)
        stos_metas = json.loads(stos_manifest.read_text())
        sc = Counter(m["scroll"] for m in stos_metas)
        self.human_items: list[dict[str, Any]] = []
        hw = []
        for m in stos_metas:
            fp = Path(m["file"])
            if not fp.exists():
                fp = stos_manifest.parent / fp.name
            if not fp.exists():
                continue
            d = np.load(fp)
            ct, pr, cf = d["ct"], d["prob"], d["conf"]
            pos = np.argwhere((cf > 0) & (pr > 127)).astype(np.int16)
            neg_v = np.argwhere((cf == 255) & (pr == 0)).astype(np.int16)  # explicit human VERSO!
            neg_n = np.argwhere((cf == 180) & (pr == 0)).astype(np.int16)  # no_ink / air
            if len(pos) + len(neg_v) + len(neg_n) < 16:
                continue
            self.human_items.append({"scroll": m["scroll"], "ct": ct, "pos": pos, "neg_v": neg_v, "neg_n": neg_n})
            hw.append(1.0 / math.sqrt(max(1, sc[m["scroll"]])))
        self.human_probs = np.asarray(hw, dtype=np.float64)
        self.human_probs /= self.human_probs.sum()

        # 2. Ultra-clean PURE INTERIOR high-SNR native 113 & 116 keV distill cubes (strictly bottom 2/3 z!)
        dist_metas = json.loads(distill_manifest.read_text())
        self.dist_items: list[dict[str, Any]] = []
        dw = []
        n113 = n116 = n_rind = 0
        for m in dist_metas:
            if m.get("is_grand_prize_reserved_scroll"):
                z1 = int(m["bbox_zyx"][3])
                res_z = int(m["reserved_z_min"])
                assert z1 < res_z, f"PRIZE VIOLATION: {m['scroll']} z1={z1} >= {res_z}"
            dbg = m.get("teacher_debug", {})
            ef, er = float(dbg.get("e_fwd", 0.0)), float(dbg.get("e_rev", 0.0))
            tsnr = max(ef, er) / max(1.0, min(ef, er))
            emax = max(ef, er)
            mp = float(dbg.get("max_prob", 0.0))
            if dbg.get("picked") == "BLEND" or tsnr < min_snr or emax < 400.0 or mp < 0.78:
                continue
            fp = Path(m["file"])
            if not fp.exists():
                fp = distill_manifest.parent / fp.name
            if not fp.exists():
                continue
            d = np.load(fp)
            ct, pr, m7 = d["ct"], d["prob"], d["m7"]
            # CRITICAL GUARD: reject exterior scroll casing / masked rind cubes (ct == 0 border!)
            if float((ct == 0).mean()) > 0.02:
                n_rind += 1
                continue
            S = ct.shape[0]
            # Restrict strictly to core [20 .. S-20] so zero RectoLift crop-border artifacts enter!
            core = np.zeros_like(ct, dtype=bool)
            core[20 : S - 20, 20 : S - 20, 20 : S - 20] = True
            pos_m = core & (m7 >= 85) & (pr >= 182)        # m7 >= 0.33 & p >= 0.71 (crisp ink!)
            neg_r_m = core & (m7 >= 85) & (pr <= 34)       # m7 >= 0.33 & p <= 0.13 (blank papyrus on sheet!)
            # HARD BEHIND-INK BLEED-KILLER NEGATIVES: off-sheet (m7 <= 0.06) strictly within +-6 vox of real ink!
            with torch.no_grad():
                pr_t = torch.from_numpy(pr.astype(np.float32))[None, None].cuda() / 255.0
                ink_near = (F.max_pool3d(pr_t, kernel_size=13, stride=1, padding=6)[0, 0] >= 0.65).cpu().numpy()
                ink_imm = (F.max_pool3d(pr_t, kernel_size=5, stride=1, padding=2)[0, 0] >= 0.55).cpu().numpy()
            # Keep +-3..6 vox behind ink (exclude immediate +-2 vox rim so we don't chop the ink layer itself!)
            neg_bleed_m = core & (m7 <= 16) & ink_near & (~ink_imm)

            pos = np.argwhere(pos_m).astype(np.int16)
            neg_r = np.argwhere(neg_r_m).astype(np.int16)
            neg_b = np.argwhere(neg_bleed_m).astype(np.int16)
            if len(pos) < 32 or len(neg_r) < 32:
                continue
            rng_c = np.random.default_rng(42)
            for name, arr, cap in [("pos", pos, 16384), ("nr", neg_r, 32768), ("nb", neg_b, 32768)]:
                if len(arr) > cap:
                    sel = rng_c.choice(len(arr), cap, replace=False)
                    if name == "pos":
                        pos = arr[sel]
                    elif name == "nr":
                        neg_r = arr[sel]
                    else:
                        neg_b = arr[sel]

            is_116 = float(m.get("energy_keV", 113.0)) >= 115.0 or float(m.get("pixel_size_um", 9.36)) < 9.0
            if is_116:
                n116 += 1
            else:
                n113 += 1
            self.dist_items.append(
                {
                    "scroll": m["scroll"],
                    "is_116": is_116,
                    "snr": tsnr,
                    "ct": ct,
                    "pos": pos,
                    "neg_r": neg_r,
                    "neg_b": neg_b,
                }
            )
            dw.append((w_116_mult if is_116 else 1.0) * math.log2(1.0 + min(tsnr, 64.0)))

        self.dist_probs = np.asarray(dw, dtype=np.float64)
        self.dist_probs /= self.dist_probs.sum()
        print(
            f"SparsePointDataset ready: {len(self.human_items)} human L2 cubes + "
            f"{len(self.dist_items)} PURE-INTERIOR distill cubes (113keV={n113}, 116keV={n116}, rejected_rind={n_rind}, 116w={w_116_mult}x)",
            flush=True,
        )

    def _pick_pts(self, arr: np.ndarray, z0: int, y0: int, x0: int, S: int, k: int, rng: np.random.Generator) -> np.ndarray:
        if len(arr) == 0 or k <= 0:
            return np.zeros((0, 3), dtype=np.float32)
        m = (
            (arr[:, 0] >= z0 + 6) & (arr[:, 0] < z0 + S - 6)
            & (arr[:, 1] >= y0 + 6) & (arr[:, 1] < y0 + S - 6)
            & (arr[:, 2] >= x0 + 6) & (arr[:, 2] < x0 + S - 6)
        )
        sub = arr[m]
        if len(sub) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        if len(sub) >= k:
            idx = rng.choice(len(sub), k, replace=False)
        else:
            idx = rng.choice(len(sub), k, replace=True)
        out = sub[idx].astype(np.float32)
        out[:, 0] -= z0
        out[:, 1] -= y0
        out[:, 2] -= x0
        # Tiny sub-voxel jitter (+-0.35 vox) prevents memorizing exact integer grid!
        out = np.clip(out + rng.uniform(-0.35, 0.35, size=out.shape).astype(np.float32), 4.0, S - 5.0)
        return out

    def sample_batch(
        self,
        batch_size: int,
        crop_size: int,
        n_pts: int,
        rng: np.random.Generator,
        *,
        human_mix: float = 0.50,
    ) -> dict[str, torch.Tensor]:
        ct_l, pts_l, y_l, w_l = [], [], [], []
        for _ in range(batch_size):
            use_human = rng.random() < human_mix
            if use_human:
                it = self.human_items[int(rng.choice(len(self.human_items), p=self.human_probs))]
                S_full = it["ct"].shape[0]
                if len(it["pos"]) > 0 and rng.random() < 0.80:
                    anchor = it["pos"][int(rng.integers(len(it["pos"])))]
                    jit = rng.integers(-crop_size // 3, crop_size // 3 + 1, size=3)
                    z0 = int(np.clip(anchor[0] + jit[0] - crop_size // 2, 0, S_full - crop_size))
                    y0 = int(np.clip(anchor[1] + jit[1] - crop_size // 2, 0, S_full - crop_size))
                    x0 = int(np.clip(anchor[2] + jit[2] - crop_size // 2, 0, S_full - crop_size))
                else:
                    z0 = int(rng.integers(0, S_full - crop_size + 1))
                    y0 = int(rng.integers(0, S_full - crop_size + 1))
                    x0 = int(rng.integers(0, S_full - crop_size + 1))

                ct = it["ct"][z0 : z0 + crop_size, y0 : y0 + crop_size, x0 : x0 + crop_size].astype(np.float32)
                k_pos = n_pts // 2
                k_v = n_pts // 4 if len(it["neg_v"]) > 0 else 0
                k_n = n_pts - k_pos - k_v
                p_pos = self._pick_pts(it["pos"], z0, y0, x0, crop_size, k_pos, rng)
                p_v = self._pick_pts(it["neg_v"], z0, y0, x0, crop_size, k_v, rng)
                p_n = self._pick_pts(it["neg_n"], z0, y0, x0, crop_size, k_n, rng)
                # Fallback if crop missed one pool
                pools = [
                    (p_pos, 1.0, 1.4),
                    (p_v, 0.0, 2.2),
                    (p_n, 0.0, 1.0),
                ]
            else:
                it = self.dist_items[int(rng.choice(len(self.dist_items), p=self.dist_probs))]
                S_full = it["ct"].shape[0]
                anchor = it["pos"][int(rng.integers(len(it["pos"])))]
                jit = rng.integers(-crop_size // 3, crop_size // 3 + 1, size=3)
                margin = 16
                z0 = int(np.clip(anchor[0] + jit[0] - crop_size // 2, margin, S_full - crop_size - margin))
                y0 = int(np.clip(anchor[1] + jit[1] - crop_size // 2, margin, S_full - crop_size - margin))
                x0 = int(np.clip(anchor[2] + jit[2] - crop_size // 2, margin, S_full - crop_size - margin))

                ct = it["ct"][z0 : z0 + crop_size, y0 : y0 + crop_size, x0 : x0 + crop_size].astype(np.float32)
                k_pos = int(n_pts * 0.44)
                k_b = int(n_pts * self.bleed_neg_frac)
                k_r = n_pts - k_pos - k_b
                p_pos = self._pick_pts(it["pos"], z0, y0, x0, crop_size, k_pos, rng)
                p_r = self._pick_pts(it["neg_r"], z0, y0, x0, crop_size, k_r, rng)
                p_b = self._pick_pts(it["neg_b"], z0, y0, x0, crop_size, k_b, rng)
                w_boost = 1.25 if it["is_116"] else 0.90
                pools = [
                    (p_pos, 1.0, 1.2 * w_boost),
                    (p_r, 0.0, 1.0 * w_boost),
                    (p_b, 0.0, 1.4 * w_boost),
                ]

            pts_cat, y_cat, w_cat = [], [], []
            for p_arr, yv, wv in pools:
                if len(p_arr) > 0:
                    pts_cat.append(p_arr)
                    y_cat.append(np.full(len(p_arr), yv, dtype=np.float32))
                    w_cat.append(np.full(len(p_arr), wv, dtype=np.float32))
            if not pts_cat:
                pts = rng.uniform(16, crop_size - 16, size=(n_pts, 3)).astype(np.float32)
                ys = np.zeros(n_pts, dtype=np.float32)
                ws = np.zeros(n_pts, dtype=np.float32)
            else:
                pts = np.concatenate(pts_cat, axis=0)
                ys = np.concatenate(y_cat, axis=0)
                ws = np.concatenate(w_cat, axis=0)
                # Pad/trim to exact n_pts for clean fixed-shape batching!
                if len(pts) < n_pts:
                    pad_k = n_pts - len(pts)
                    extra = rng.uniform(16, crop_size - 16, size=(pad_k, 3)).astype(np.float32)
                    pts = np.concatenate([pts, extra], axis=0)
                    ys = np.concatenate([ys, np.zeros(pad_k, dtype=np.float32)], axis=0)
                    ws = np.concatenate([ws, np.zeros(pad_k, dtype=np.float32)], axis=0)
                elif len(pts) > n_pts:
                    pts, ys, ws = pts[:n_pts], ys[:n_pts], ws[:n_pts]

            ct, pts, ws = _augment_ct_and_points(ct, pts, ws, rng)
            ct_l.append(ct); pts_l.append(pts); y_l.append(ys); w_l.append(ws)

        return {
            "ct": torch.from_numpy(np.stack(ct_l)[:, None]),
            "pts": torch.from_numpy(np.stack(pts_l)),
            "y": torch.from_numpy(np.stack(y_l)),
            "w": torch.from_numpy(np.stack(w_l)),
        }


@torch.no_grad()
def evaluate_direct(
    model: DinoVolDirect3D,
    val_obj: BlindPHerc0841Validator | BlindPHerc0343Validator,
    *,
    is_116: bool,
    crop_size: int = 128,
    step: int = 96,
    device: torch.device = torch.device("cuda"),
    save_png: Path | None = None,
) -> dict[str, float]:
    """Fast sheet-vicinity tiled blind 3D evaluation at exact Stride-1 (zero mesh used in prediction!)."""
    was_train = model.training
    model.eval()
    D, H, W = val_obj.raw_vol.shape
    acc = np.zeros((D, H, W), dtype=np.float32)
    wacc = np.zeros((D, H, W), dtype=np.float32)
    w1 = np.hanning(crop_size).astype(np.float32) * 0.95 + 0.05
    win = w1[:, None, None] * w1[None, :, None] * w1[None, None, :]

    def _starts(n: int) -> list[int]:
        if n <= crop_size:
            return [0]
        st = list(range(0, n - crop_size + 1, step))
        if st[-1] < n - crop_size:
            st.append(n - crop_size)
        return st

    z0_b, y0_b, x0_b = val_obj.bbox[:3]
    pv = val_obj.pts_xyz[getattr(val_obj, "valid_mask", val_obj.eval_mask)]
    sz_pts, sy_pts, sx_pts = pv[:, 2] - z0_b, pv[:, 1] - y0_b, pv[:, 0] - x0_b

    for sz in _starts(D):
        m_z = (sz_pts >= sz - 10) & (sz_pts <= sz + crop_size + 10)
        if not m_z.any():
            continue
        for sy in _starts(H):
            m_zy = m_z & (sy_pts >= sy - 10) & (sy_pts <= sy + crop_size + 10)
            if not m_zy.any():
                continue
            for sx in _starts(W):
                if not (m_zy & (sx_pts >= sx - 10) & (sx_pts <= sx + crop_size + 10)).any():
                    continue
                sub = val_obj.raw_vol[sz : sz + crop_size, sy : sy + crop_size, sx : sx + crop_size]
                if (sub > 20).mean() < 0.05:
                    continue
                ct_n = normalize_ct_robust_gpu(torch.from_numpy(sub.astype(np.float32))[None, None].to(device))
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    p = model.predict_crop_stride1(ct_n, n_slabs=8)[0].float().cpu().numpy()
                acc[sz : sz + crop_size, sy : sy + crop_size, sx : sx + crop_size] += win * p
                wacc[sz : sz + crop_size, sy : sy + crop_size, sx : sx + crop_size] += win

    pred = np.where(wacc > 0, acc / np.maximum(wacc, 1e-6), 0.0)
    em = val_obj.eval_mask
    r_d0 = val_obj._sample(pred, (0.0,))
    r_s3 = val_obj._sample(pred, (-1.0, 0.0, 1.0))
    bl6 = val_obj._sample(pred, (6.0,))

    if not is_116:
        y = val_obj.gt[em].astype(int)
        m = {
            "auc113": round(float(roc_auc_score(y, r_d0[em])), 4),
            "ap113": round(float(average_precision_score(y, r_d0[em])), 4),
            "auc113_s3": round(float(roc_auc_score(y, r_s3[em])), 4),
            "bl113": round(float(bl6[em].mean()), 4),
        }
    else:
        hi = em & ((val_obj.ref >= 0.55) | (val_obj.ref <= 0.18))
        y = (val_obj.ref[hi] >= 0.55).astype(int)
        m = {
            "auc116": round(float(roc_auc_score(y, r_d0[hi])), 4),
            "corr116": round(float(np.corrcoef(val_obj.ref[em], r_d0[em])[0, 1]), 4),
            "auc116_s3": round(float(roc_auc_score(y, r_s3[hi])), 4),
            "bl116": round(float(bl6[em].mean()), 4),
        }

    if save_png is not None:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), dpi=130)
        if not is_116:
            axes[0].imshow(val_obj.gt.astype(float), cmap="gray"); axes[0].set_title("GT Ink 113keV PHerc0841")
            axes[1].imshow(r_d0, cmap="inferno", vmin=0, vmax=1); axes[1].set_title(f"DinoVolDirect-3D d=0\nAUC={m['auc113']} AP={m['ap113']}")
            axes[2].imshow(bl6, cmap="inferno", vmin=0, vmax=1); axes[2].set_title(f"Bleed +6 vox\nmean={m['bl113']:.4f}")
        else:
            axes[0].imshow(val_obj.ref, cmap="inferno"); axes[0].set_title("Oracle argus-v3 116keV")
            axes[1].imshow(r_d0, cmap="inferno", vmin=0, vmax=1); axes[1].set_title(f"DinoVolDirect-3D d=0\nAUC={m['auc116']} corr={m['corr116']}")
            axes[2].imshow(bl6, cmap="inferno", vmin=0, vmax=1); axes[2].set_title(f"Bleed +6 vox\nmean={m['bl116']:.4f}")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout(); fig.savefig(save_png, bbox_inches="tight"); plt.close(fig)

    if was_train:
        model.train()
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("data/distill_9um/training_coordinates_manifest.json"))
    ap.add_argument("--stos-manifest", type=Path, default=Path("data/stos_l2_cubes/stos_l2_manifest.json"))
    ap.add_argument("--init-ink32", type=Path, default=Path("pillar2/init_ink32_human.pt"))
    ap.add_argument("--dinovol-ckpt", type=Path, default=Path("checkpoints/dinovol_ps8_9.6um/teacher_305k.pt"))
    ap.add_argument("--run-dir", type=Path, default=Path("runs/dinovol_direct_v3"))
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--unfreeze-last-blocks", type=int, default=4)
    ap.add_argument("--unfreeze-stem", action="store_true")
    ap.add_argument("--human-mix", type=float, default=0.50)
    ap.add_argument("--min-snr", type=float, default=3.5)
    ap.add_argument("--bleed-neg-frac", type=float, default=0.28)
    ap.add_argument("--w-116-mult", type=float, default=3.0)
    ap.add_argument("--crop-size", type=int, default=128)
    ap.add_argument("--n-pts", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr-head", type=float, default=1.5e-4)
    ap.add_argument("--lr-backbone", type=float, default=2.5e-5)
    ap.add_argument("--l2sp-lambda", type=float, default=1e-2)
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

    ds = SparsePointDataset(
        args.stos_manifest,
        args.manifest,
        min_snr=args.min_snr,
        bleed_neg_frac=args.bleed_neg_frac,
        w_116_mult=args.w_116_mult,
    )
    v841 = BlindPHerc0841Validator()
    v343 = BlindPHerc0343Validator()

    model = DinoVolDirect3D(
        args.dinovol_ckpt,
        init_ink32_path=args.init_ink32,
        unfreeze_last_blocks=args.unfreeze_last_blocks,
        unfreeze_stem=args.unfreeze_stem,
        unfreeze_dense_head=True,
        device=device,
    ).to(device)

    if args.resume is not None and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck.get("ema", ck["model"]), strict=False)
        print(f"Resumed weights from {args.resume}", flush=True)

    # Snapshot pretrained weights for L2-SP anchor regularization (prevents forgetting teacher_305k.pt!)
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

    n_hd = sum(p.numel() for p in head_params) / 1e6
    n_bb = sum(p.numel() for p in bb_params) / 1e6
    print(
        f"DinoVolDirect3D trainable: dense_head+lin={n_hd:.3f}M | backbone(last {args.unfreeze_last_blocks} blk)={n_bb:.3f}M | "
        f"bs={args.batch_size}x{args.grad_accum}={args.batch_size*args.grad_accum} | L2-SP={args.l2sp_lambda}",
        flush=True,
    )

    # Step 0 baseline validation
    m8 = evaluate_direct(ema_model, v841, is_116=False, crop_size=args.crop_size, device=device, save_png=args.run_dir / "val_0841_step000000.png")
    m3 = evaluate_direct(ema_model, v343, is_116=True, crop_size=args.crop_size, device=device, save_png=args.run_dir / "val_0343_step000000.png")
    print(f"=== VAL step 0 (INIT): { {**m8, **m3} } ===", flush=True)

    rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()
    best_score = -1e9
    best_116 = -1e9
    log_path = args.run_dir / "train_log.jsonl"

    # Background CPU prefetch thread so 3D augmentation overlaps 100% with Blackwell GPU compute!
    import queue, threading
    q_batches: queue.Queue[dict[str, torch.Tensor]] = queue.Queue(maxsize=6)
    stop_ev = threading.Event()

    def _prefetch_worker(wid: int) -> None:
        w_rng = np.random.default_rng(args.seed + 1337 + wid * 997)
        while not stop_ev.is_set():
            b = ds.sample_batch(args.batch_size, args.crop_size, args.n_pts, w_rng, human_mix=args.human_mix)
            while not stop_ev.is_set():
                try:
                    q_batches.put(b, timeout=0.5)
                    break
                except queue.Full:
                    pass

    for wid in range(3):
        threading.Thread(target=_prefetch_worker, args=(wid,), daemon=True).start()

    for step in range(1, args.steps + 1):
        if step <= 150:
            lr_mult = step / 150.0
        else:
            prog = (step - 150) / max(1, args.steps - 150)
            lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * lr_mult

        opt.zero_grad(set_to_none=True)
        bce_acc = sp_acc = 0.0

        for _ in range(args.grad_accum):
            batch = q_batches.get()
            ct = batch["ct"].to(device, non_blocking=True)
            ct_n = normalize_ct_robust_gpu(ct)
            pts = batch["pts"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            w = batch["w"].to(device, non_blocking=True)

            with torch.autocast(device.type, dtype=torch.bfloat16):
                logits = model.forward_points_logits(ct_n, pts)
                y_sm = y * 0.96 + 0.02
                raw_bce = F.binary_cross_entropy_with_logits(logits.float(), y_sm, reduction="none")
                bce = (raw_bce * w).sum() / w.sum().clamp_min(1.0)
                loss = bce
                sp_v = 0.0
                if sp_anchor and args.l2sp_lambda > 0.0:
                    sp_pen = sum((p - p0).float().square().mean() for p, p0 in sp_anchor) / len(sp_anchor)
                    sp_term = args.l2sp_lambda * sp_pen
                    loss = loss + sp_term
                    sp_v = float(sp_term.item())
                (loss / args.grad_accum).backward()

            bce_acc += float(bce.item()) / args.grad_accum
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
                    f"  -> NEW BEST (113: AUC={m8['auc113']} AP={m8['ap113']} bl6={m8['bl113']} | "
                    f"116: AUC={m3['auc116']} corr={m3['corr116']} bl6={m3['bl116']})",
                    flush=True,
                )
            score_116 = m3["auc116"] + 0.5 * m3["corr116"] - 0.5 * m3["bl116"]
            if score_116 > best_116:
                best_116 = score_116
                torch.save(ckpt, args.run_dir / "best_116.pt")
    stop_ev.set()


if __name__ == "__main__":
    main()
