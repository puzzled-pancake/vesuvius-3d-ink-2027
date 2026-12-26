"""Lightweight 3D Signed-Normal Polarity Head (`WSMPolarityHead`) atop frozen `WSM-v2`.

Solves recto-vs-verso polarity on tightly compressed / crushed zero-air-gap scrolls (e.g., PHerc0846A
and compressed Grand Prize scrolls PHerc0268, 0358, 0826, 1218, 1545) and hairpin folds where
scalar `CT(+3) - CT(-3)` air-gap asymmetry collapses or flips sign.

Trained strictly on non-GP scroll geometry (`PHerc0139`, `0009B`, `0814`, `Paris4`; validated on
`PHerc0306B`) with zero Grand Prize scrolls, zero holdout scrolls, and zero ink labels.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResBlock3D(nn.Module):
    def __init__(self, ch: int, groups: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(groups, ch),
            nn.SiLU(inplace=True),
            nn.Conv3d(ch, ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, ch),
            nn.SiLU(inplace=True),
            nn.Conv3d(ch, ch, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class WSMPolarityHead(nn.Module):
    """Predicts dense 3D signed recto->verso normal field `v_signed (B, 3, S/2, S/2, S/2)` from frozen WSM-v2 features.

    Takes:
      - `feat`:   `(B, 32, S, S, S)` full-res 1-voxel WSM-v2 decoder features (captures 9 um horizontal vs vertical fibers)
      - `x_dec`:  `(B, 1, S, S, S)`  normalized CT volume
      - `y_96`:   `(B, 64, S/2, S/2, S/2)` 2-voxel WSM-v2 features (captures full 1.8 mm wrap/curvature context)
      - `band_p`: `(B, 1, S, S, S)`  WSM-v2 recto band probability in `[0, 1]`
      - `Q`:      `(B, 5, S, S, S)`  WSM-v2 traceless orientation tensor
    """

    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        # Stride-2 3x3x3 stem preserves 1-voxel high-frequency fiber anisotropy (recto horiz vs verso vert)
        self.hi_stem = nn.Sequential(
            nn.Conv3d(33, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
        )
        # 32 (hi_stem) + 64 (y_96) + 1 (band_p) + 5 (Q) = 102 channels at S/2
        self.proj = nn.Conv3d(102, hidden, kernel_size=1, bias=False)
        self.blocks = nn.Sequential(
            _ResBlock3D(hidden, groups=8),
            _ResBlock3D(hidden, groups=8),
            _ResBlock3D(hidden, groups=8),
        )
        self.out_norm = nn.GroupNorm(8, hidden)
        self.out_conv = nn.Conv3d(hidden, 3, kernel_size=1, bias=True)

    def forward(
        self,
        feat: torch.Tensor,
        x_dec: torch.Tensor,
        y_96: torch.Tensor,
        band_p: torch.Tensor,
        Q: torch.Tensor,
    ) -> torch.Tensor:
        hi = self.hi_stem(torch.cat([feat, x_dec], dim=1))
        bp2 = F.avg_pool3d(band_p, 2)
        q2 = F.avg_pool3d(Q, 2)
        h = self.proj(torch.cat([hi, y_96, bp2, q2], dim=1))
        h = self.blocks(h)
        return self.out_conv(F.silu(self.out_norm(h)))  # (B, 3, S/2, S/2, S/2) in ZYX order


def load_wsm_polarity_head(ckpt_path: str | Path, device: torch.device | str = "cuda") -> WSMPolarityHead:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    hidden = int(ck.get("hidden", 64))
    head = WSMPolarityHead(hidden=hidden).to(device)
    sd = ck.get("ema", ck["model"])
    head.load_state_dict(sd, strict=True)
    head.eval()
    return head


@torch.no_grad()
def predict_wsm_with_polarity(
    wsm_model: nn.Module,
    pol_head: WSMPolarityHead,
    ct_sub_11sss: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single fused forward pass through frozen WSM-v2 + WSMPolarityHead on `(1, 1, S, S, S)` raw CT.

    Returns:
      band_p:   `(S, S, S)` float32 sigmoid recto probability
      Q:        `(5, S, S, S)` float32 orientation tensor
      v_signed: `(3, S/2, S/2, S/2)` float32 signed recto->verso normal field in ZYX
    """
    dev = ct_sub_11sss.device
    with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        x_dec, skips, (y_24, y_48, y_96, feat) = wsm_model.decode(ct_sub_11sss, phase_only=False)
        out = wsm_model._heads_forward(ct_sub_11sss, x_dec, x_dec, skips, y_24, y_48, y_96, feat, False)
        bp = out["band"].float().sigmoid()
        Q = out["Q"].float()
        v_signed = pol_head(feat.float(), x_dec.float(), y_96.float(), bp, Q).float()
    return bp[0, 0], Q[0], v_signed[0]
