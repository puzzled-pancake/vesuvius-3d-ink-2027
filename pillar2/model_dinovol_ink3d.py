"""Pillar 2: DinoVolInk3D — Native 3D 8-9.6um Ink Detector built on whitelisted DINOVOL v3.

Architecture:
1. Pretrained whitelisted `scrollprize/dinovol_ps8_9.6um_101626` (`teacher_305k.pt`):
   - Deeper 3D CNN stem (`skips` at stride 1 [16ch], stride 2 [48ch], stride 4 [128ch])
   - 10-layer 3D Mixed-RoPE Vision Transformer (`tokens` at stride 8 [288ch])
   - Pretrained `PointDenseHead` top-down 3D FPN (`fpn_grid` at stride 4 [64ch])
     + semantic `ink` (32ch) & `dense` sheet/fiber (64ch) embeddings evaluated at stride 2!
2. Lightweight Spacing-FiLM + Umbilicus-Aware 3D Residual FPN Decoder (`stride 8 -> 4 -> 2 -> 1`):
   - Decodes to FULL NATIVE 1-VOXEL RESOLUTION (`field_stride = 1`), completely eliminating
     the 38.4um stride-4 blur that caused `stos-25.57m` to collapse at 9.6um.
   - Multi-task heads:
     * `ink_logit`: crisp recto-localized 3D ink probability
     * `surf_logit`: auxiliary recto surface head (regularizes sheet geometry and reduces verso bleed)
3. 100% compliant with the $150k 3D Ink Detection Prize:
   - Strictly crop-local `<= 2.5 mm` (`128^3` or `256^3` at 8.6-9.6um)
   - Optional umbilicus radial direction (Exception 1, trained with 50% modality dropout so
     inference works with or without an umbilicus file).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from pillar2.dinovol_loader import (
    _configure_backbone_for_spatial_shape,
    load_backbone_from_checkpoint,
)


def normalize_ct_robust_gpu(ct_B1DHW: torch.Tensor) -> torch.Tensor:
    """Fast per-crop robust normalization matching dinovol_2 (`robust` scheme)."""
    B = ct_B1DHW.shape[0]
    out = torch.zeros_like(ct_B1DHW, dtype=torch.float32)
    for b in range(B):
        x = ct_B1DHW[b, 0].float()
        nz = x[x > 0]
        if nz.numel() < 128:
            continue
        sub = nz[:: max(1, nz.numel() // 131_072)] if nz.numel() > 131_072 else nz
        lo = torch.quantile(sub, 0.005)
        hi = torch.quantile(sub, 0.995)
        xc = sub.clamp(lo, hi)
        mean = xc.mean()
        std = xc.std().clamp_min(1e-5)
        out[b, 0] = torch.where(x > 0, (x.clamp(lo, hi) - mean) / std, 0.0)
    return out


class SpacingFiLM3D(nn.Module):
    """InstanceNorm3d + FiLM modulation conditioned on log2(pixel_size_um / 9.362)."""

    def __init__(self, channels: int, hidden: int = 24) -> None:
        super().__init__()
        self.norm = nn.InstanceNorm3d(channels, affine=False, eps=1e-5)
        self.mlp = nn.Sequential(
            nn.Linear(1, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * channels),
        )
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, x: torch.Tensor, spacing_ratio: torch.Tensor) -> torch.Tensor:
        y = self.norm(x)
        cond = torch.log2(spacing_ratio.clamp(0.2, 5.0))[:, None].to(x.dtype)
        gamma, beta = self.mlp(cond).chunk(2, dim=1)
        return (1.0 + gamma[:, :, None, None, None]) * y + beta[:, :, None, None, None]


class ResBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.c1 = nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False)
        self.n1 = SpacingFiLM3D(out_ch)
        self.c2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.n2 = SpacingFiLM3D(out_ch)
        self.skip = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, sp: torch.Tensor) -> torch.Tensor:
        h = F.leaky_relu(self.n1(self.c1(x), sp), 0.01, inplace=True)
        h = self.n2(self.c2(h), sp)
        return F.leaky_relu(h + self.skip(x), 0.01, inplace=True)


class DinoVolInk3D(nn.Module):
    """Native 3D ink + recto-surface model powered by whitelisted DINOVOL 9.6um ps8."""

    def __init__(
        self,
        dinovol_ckpt: str | Path = "checkpoints/dinovol_ps8_9.6um/teacher_305k.pt",
        *,
        freeze_backbone: bool = True,
        unfreeze_last_blocks: int = 0,
        use_dense_head_feats: bool = True,
        decoder_widths: tuple[int, int, int, int] = (160, 112, 64, 24),
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.dinovol_ckpt = str(dinovol_ckpt)
        self.use_dense_head_feats = bool(use_dense_head_feats)

        loaded = load_backbone_from_checkpoint(dinovol_ckpt, device=torch.device(device))
        self.backbone = loaded.backbone
        self.dense_head = loaded.dense_head
        self.patch_size = loaded.patch_size  # (8, 8, 8)
        self.backbone.return_embed_skips = True

        # Dynamically read channel widths so BOTH dinovol_ps8_9.6um (288d) AND dinovol_8um_ps192 (480d) work!
        token_dim = int(getattr(self.backbone, "embed_dim", 288))
        skip_chs = tuple(int(c) for c in self.backbone.down_projection.skip_channels)  # e.g. (16,48,128) or (32,64,128)
        s0_ch, s1_ch, s2_ch = skip_chs[0], skip_chs[1], skip_chs[2]

        # Freeze / selective-unfreeze policy
        self.set_backbone_trainable(freeze=freeze_backbone, unfreeze_last_blocks=unfreeze_last_blocks)

        w8, w4, w2, w1 = decoder_widths
        # Stage 8 (stride 8): ViT tokens + optional umbilicus dir (3)
        self.dec8 = ResBlock3D(token_dim + 3, w8)
        # Stage 4 (stride 4): up(w8) + skips[2] + dense_head fpn_grid
        fpn_ch = int(self.dense_head.fpn_dim) if (self.dense_head is not None and self.use_dense_head_feats) else 0
        self.dec4 = ResBlock3D(w8 + s2_ch + fpn_ch, w4)
        # Stage 2 (stride 2): up(w4) + skips[1] + optional pretrained ink+obj embeddings
        emb_ch = (
            int(self.dense_head.ink_dim + self.dense_head.out_dim)
            if (self.dense_head is not None and self.use_dense_head_feats)
            else 0
        )
        self.dec2 = ResBlock3D(w4 + s1_ch + emb_ch, w2)
        # Pre-project stride-2 features before upsampling to stride-1 to slash peak 3D VRAM 3x!
        self.up2_proj = nn.Conv3d(w2, w1, 1, bias=False)
        # Stage 1 (stride 1, FULL NATIVE RESOLUTION): up(w1) + skips[0] + raw norm CT (1) + umbilicus (3)
        self.dec1 = ResBlock3D(w1 + s0_ch + 1 + 3, w1)

        self.ink_head = nn.Sequential(
            nn.Conv3d(w1, w1, 3, padding=1),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(w1, 1, 1),
        )
        self.surf_head = nn.Sequential(
            nn.Conv3d(w1, w1 // 2, 3, padding=1),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(w1 // 2, 1, 1),
        )

    def set_backbone_trainable(self, *, freeze: bool = True, unfreeze_last_blocks: int = 0) -> None:
        self.backbone.requires_grad_(not freeze)
        if self.dense_head is not None:
            self.dense_head.requires_grad_(not freeze)
        if freeze and unfreeze_last_blocks > 0:
            blocks = getattr(self.backbone, "blocks", None)
            if blocks is not None:
                for blk in blocks[-unfreeze_last_blocks:]:
                    blk.requires_grad_(True)
            if hasattr(self.backbone, "norm"):
                self.backbone.norm.requires_grad_(True)
            if self.dense_head is not None:
                self.dense_head.requires_grad_(True)

    def _compute_stride2_dense_embeddings(
        self,
        token_grid: torch.Tensor,
        skips: list[torch.Tensor],
        fpn_grid: torch.Tensor,
    ) -> torch.Tensor:
        """Compute pretrained dense_head (ink [32ch] + obj [64ch]) densely on stride-2 grid."""
        head = self.dense_head
        assert head is not None
        B, D2, H2, W2 = skips[1].shape[0], skips[1].shape[2], skips[1].shape[3], skips[1].shape[4]
        dtype = token_grid.dtype

        # Align all inputs to stride-2 spatial shape (D2, H2, W2) via fast trilinear ops!
        tok_s2 = F.interpolate(token_grid.permute(0, 4, 1, 2, 3), size=(D2, H2, W2), mode="trilinear", align_corners=False)
        fpn_s2 = F.interpolate(fpn_grid.permute(0, 4, 1, 2, 3), size=(D2, H2, W2), mode="trilinear", align_corners=False)
        s0_s2 = F.avg_pool3d(skips[0], kernel_size=2, stride=2)
        s1_s2 = skips[1]
        s2_s2 = F.interpolate(skips[2], size=(D2, H2, W2), mode="trilinear", align_corners=False)

        # Reshape to [B*D2*H2*W2, C] and run head.readout in chunks for tiny peak VRAM
        N = B * D2 * H2 * W2
        tok_f = tok_s2.permute(0, 2, 3, 4, 1).reshape(N, -1)
        fpn_f = head.fpn_norm(fpn_s2.permute(0, 2, 3, 4, 1).reshape(N, -1).to(dtype))
        sk_f = [
            s0_s2.permute(0, 2, 3, 4, 1).reshape(N, -1),
            s1_s2.permute(0, 2, 3, 4, 1).reshape(N, -1),
            s2_s2.permute(0, 2, 3, 4, 1).reshape(N, -1),
        ]
        out_emb = torch.empty((N, head.ink_dim + head.out_dim), device=token_grid.device, dtype=dtype)
        chunk = 65_536
        for i in range(0, N, chunk):
            j = min(N, i + chunk)
            r = head.readout(
                tok_f[i:j],
                [s[i:j] for s in sk_f],
                fpn_f[i:j],
                dtype=dtype,
            )
            out_emb[i:j] = torch.cat([r["ink"], r["dense"]], dim=-1).to(dtype)
        return out_emb.view(B, D2, H2, W2, -1).permute(0, 4, 1, 2, 3).contiguous()

    def forward(
        self,
        ct_norm_B1DHW: torch.Tensor,
        *,
        spacing_ratio_B: torch.Tensor | None = None,
        umbilicus_dir_B3: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        B, _, D, H, W = ct_norm_B1DHW.shape
        device = ct_norm_B1DHW.device
        if spacing_ratio_B is None:
            spacing_ratio_B = torch.ones((B,), device=device, dtype=torch.float32)
        if umbilicus_dir_B3 is None:
            umbilicus_dir_B3 = torch.zeros((B, 3), device=device, dtype=ct_norm_B1DHW.dtype)

        _configure_backbone_for_spatial_shape(self.backbone, (D, H, W))
        backbone_trainable = any(p.requires_grad for p in self.backbone.parameters())
        if backbone_trainable:
            out = self.backbone.forward_features(ct_norm_B1DHW, masks=None, view_kind="global")
        else:
            with torch.no_grad():
                out = self.backbone.forward_features(ct_norm_B1DHW, masks=None, view_kind="global")

        pz, py, px = self.patch_size
        D8, H8, W8 = D // pz, H // py, W // px
        token_grid = out["x_norm_patchtokens"].reshape(B, D8, H8, W8, -1)
        skips = out["embed_skips"]  # [s0 (16,D), s1 (48,D/2), s2 (128,D/4)]

        fpn_grid = None
        emb_s2 = None
        if self.dense_head is not None and self.use_dense_head_feats:
            dh_trainable = any(p.requires_grad for p in self.dense_head.parameters())
            ctx = torch.enable_grad() if dh_trainable else torch.no_grad()
            with ctx:
                fpn_grid = self.dense_head.fpn_grid(token_grid, skips)
                emb_s2 = self._compute_stride2_dense_embeddings(token_grid, skips, fpn_grid)

        # Decode stride 8 -> 4 -> 2 -> 1
        u8 = umbilicus_dir_B3[:, :, None, None, None].to(token_grid.dtype).expand(B, 3, D8, H8, W8)
        x8 = self.dec8(torch.cat([token_grid.permute(0, 4, 1, 2, 3), u8], dim=1), spacing_ratio_B)

        x4_in = [F.interpolate(x8, size=skips[2].shape[2:], mode="trilinear", align_corners=False), skips[2]]
        if fpn_grid is not None:
            x4_in.append(fpn_grid.permute(0, 4, 1, 2, 3))
        x4 = self.dec4(torch.cat(x4_in, dim=1), spacing_ratio_B)

        x2_in = [F.interpolate(x4, size=skips[1].shape[2:], mode="trilinear", align_corners=False), skips[1]]
        if emb_s2 is not None:
            x2_in.append(emb_s2)
        x2 = self.dec2(torch.cat(x2_in, dim=1), spacing_ratio_B)

        u1 = umbilicus_dir_B3[:, :, None, None, None].to(x2.dtype).expand(B, 3, D, H, W)
        x2_up = F.interpolate(self.up2_proj(x2), size=(D, H, W), mode="trilinear", align_corners=False)
        x1 = self.dec1(
            torch.cat(
                [
                    x2_up,
                    skips[0],
                    ct_norm_B1DHW.to(x2.dtype),
                    u1,
                ],
                dim=1,
            ),
            spacing_ratio_B,
        )

        return {
            "ink_logit": self.ink_head(x1),
            "surf_logit": self.surf_head(x1),
        }
