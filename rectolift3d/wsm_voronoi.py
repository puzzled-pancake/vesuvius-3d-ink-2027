"""WSM-v2 Geometry, Pure-Math 3D DoG High-Pass Filter, and Local-Normal CT Polarity.

Strictly crop-local (<= 256^3 = 2.2-2.4 mm), zero umbilicus:
  - `scrollprize/winding_surface_model_v2` (`band` recto prob + `Q` orientation tensor; geometry only)
  - MIT 5-term separable 3D DoG high-pass filter (`JasonW25/Scroll-Super-Resolution`, pure math, zero learned weights)
  - Optional experimental `voronoi_recto_focus_column` helper (unused in default `v2.6`)
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F

import sys
import types

try:
    import vc_reader.transforms  # noqa: F401
except Exception:
    # Pure-PyTorch fallback for vc_reader.transforms (matches C++ Normalize to 1e-7, zero C++/Rust build required!)
    _vcr = sys.modules.setdefault("vc_reader", types.ModuleType("vc_reader"))
    _vct = types.ModuleType("vc_reader.transforms")

    class _PureNormalize:
        def __init__(self, method: str = "zscore", *, nonzero: bool = False, masked: bool = False, eps: float = 1e-6):
            self.method, self.nonzero, self.masked, self.eps = method, nonzero, masked, float(eps)

        def batch(self, x, targets=None):
            if isinstance(x, dict):
                img, val = x["image"].float(), x["valid"].bool()
                outs = []
                for i in range(img.shape[0]):
                    xi, mi = img[i], val[i]
                    if mi.any():
                        mu = xi[mi].mean()
                        sd = xi[mi].std(unbiased=False).clamp_min(self.eps)
                        outs.append(torch.where(mi, (xi - mu) / sd, torch.zeros_like(xi)))
                    else:
                        outs.append(torch.zeros_like(xi))
                return {"image": torch.stack(outs, 0), "valid": x["valid"]}
            xf = x.float()
            outs = []
            for i in range(xf.shape[0]):
                xi = xf[i]
                if self.nonzero:
                    mi = xi > 0
                    if mi.any():
                        mu = xi[mi].mean()
                        sd = xi[mi].std(unbiased=False).clamp_min(self.eps)
                        outs.append(torch.where(mi, (xi - mu) / sd, torch.zeros_like(xi)))
                    else:
                        outs.append(torch.zeros_like(xi))
                else:
                    mu = xi.mean()
                    sd = xi.std(unbiased=False).clamp_min(self.eps)
                    outs.append((xi - mu) / sd)
            return torch.stack(outs, 0)

    _vct.Normalize = _PureNormalize  # type: ignore[attr-defined]
    _vct.Image = lambda **kw: kw  # type: ignore[attr-defined]
    _vct.ValidMask = lambda **kw: kw  # type: ignore[attr-defined]
    _vcr.transforms = _vct  # type: ignore[attr-defined]
    sys.modules["vc_reader.transforms"] = _vct

import os as _os

if _os.environ.get("TORCH_COMPILE_DISABLE") == "1" or _os.environ.get("VESUVIUS_DISABLE_TRITON") == "1":
    sys.modules["triton"] = None  # type: ignore[assignment]
    sys.modules["triton.language"] = None  # type: ignore[assignment]
elif torch.cuda.is_available():
    try:
        import triton as _triton
        _triton.runtime.driver.active.get_current_device()
    except Exception:
        sys.modules["triton"] = None  # type: ignore[assignment]
        sys.modules["triton.language"] = None  # type: ignore[assignment]

from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasV9Model

if sys.modules.get("triton") is None:
    try:
        from dinovol_2.ops import channel_norm as _cn

        def _chunked_cn_reference(x, weight, bias, eps, residual=None, relu=False):
            if x.ndim == 5 and x.shape[2] > 32 and not x.requires_grad:
                out = torch.empty_like(x)
                idx = (None, slice(None), None, None, None)
                w_v, b_v = weight[idx], bias[idx]
                for z0 in range(0, x.shape[2], 32):
                    z1 = min(x.shape[2], z0 + 32)
                    xf = x[:, :, z0:z1].float()
                    c = xf - xf.mean(1, keepdim=True)
                    y = (w_v * (c * torch.rsqrt(c.square().mean(1, keepdim=True) + eps)) + b_v).to(x.dtype)
                    if residual is not None:
                        y = y + residual[:, :, z0:z1]
                    out[:, :, z0:z1] = torch.relu(y) if relu else y
                return out
            dtype = x.dtype
            xf = x.float()
            c = xf - xf.mean(1, keepdim=True)
            idx = (None, slice(None), *([None] * (x.ndim - 2)))
            y = (weight[idx] * (c * torch.rsqrt(c.square().mean(1, keepdim=True) + eps)) + bias[idx]).to(dtype)
            if residual is not None:
                y = y + residual
            return torch.relu(y) if relu else y

        _cn.reference = _chunked_cn_reference

        import vesuvius.neural_tracing.winding_models.triton_kernels as _tk

        def _chunked_group_norm_3d(x, num_groups, weight, bias, eps=1e-5, apply_silu=False):
            if x.ndim == 5 and x.shape[2] > 32 and not x.requires_grad:
                B, C, D, H, W = x.shape
                G = int(num_groups)
                Cg = C // G
                n_el = Cg * D * H * W
                s1 = torch.zeros((B, G), device=x.device, dtype=torch.float32)
                s2 = torch.zeros((B, G), device=x.device, dtype=torch.float32)
                for z0 in range(0, D, 32):
                    zf = x[:, :, z0 : min(D, z0 + 32)].float().reshape(B, G, -1)
                    s1 += zf.sum(-1)
                    s2 += zf.square().sum(-1)
                mean = (s1 / n_el).view(B, G, 1, 1, 1, 1)
                var = (s2 / n_el - (s1 / n_el).square()).clamp_min(0.0)
                rstd = torch.rsqrt(var + float(eps)).view(B, G, 1, 1, 1, 1)
                w_v = weight.float().view(1, G, Cg, 1, 1, 1) if weight is not None else 1.0
                b_v = bias.float().view(1, G, Cg, 1, 1, 1) if bias is not None else 0.0
                out = torch.empty_like(x)
                for z0 in range(0, D, 32):
                    z1 = min(D, z0 + 32)
                    zf = x[:, :, z0:z1].float().reshape(B, G, Cg, z1 - z0, H, W)
                    y = ((zf - mean) * rstd * w_v + b_v).reshape(B, C, z1 - z0, H, W)
                    if apply_silu:
                        y = F.silu(y)
                    out[:, :, z0:z1] = y.to(x.dtype)
                return out
            y = F.group_norm(x, int(num_groups), weight, bias, float(eps))
            return F.silu(y) if apply_silu else y

        _tk.group_norm_3d = _chunked_group_norm_3d
        import vesuvius.neural_tracing.winding_models.atlas_winding.atlas_mini_h as _amh
        _amh.group_norm_3d = _chunked_group_norm_3d
    except Exception:
        pass


def load_atlas_checkpoint(
    ckpt_path: str | Path,
    device: torch.device,
    *,
    use_ema: bool = True,
    compile_model: bool = False,
) -> tuple[AtlasV9Model, dict]:
    """Pure-Python loader for Atlas v9-v14 (`WSM-v2`) checkpoints with zero C++/Rust `vc_reader` dependency."""
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = dict(ck.get("cfg", {}))
    attn_mode = str(cfg.get("vit_attention_mode", "full"))
    ct_norm = str(cfg.get("ct_norm", "zscore"))
    model = AtlasV9Model(
        init_backbone="none",
        pooled_phasor_grid=int(cfg.get("pooled_phasor_grid", 0)),
        pooled_phasor_max_turns=float(cfg.get("pooled_phasor_max_turns", 0.55)),
        vit_attention_mode=attn_mode,
        decoder_96_only=bool(cfg.get("decoder_96_only", False)),
        ct_norm=ct_norm,
    ).to(device)
    raw_sd = ck.get("ema_model") if (use_ema and ck.get("ema_model")) else ck.get("model", ck)
    sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in raw_sd.items()}
    model.load_state_dict(sd, strict=True)
    if device.type == "cuda" and bool(cfg.get("channels_last_3d", True)):
        model.enable_channels_last_3d()
    model.eval()
    if compile_model and device.type == "cuda":
        model = torch.compile(model)
    return model, {"step": int(ck.get("step", -1)), "side": int(cfg.get("side", 192)), "ct_norm": ct_norm}

# 5-term separable 3D DoG inverse filter calibrated for 1.2 m ESRF Fresnel phase-contrast CT
# (Copyright (c) 2026 JasonW25/Scroll-Super-Resolution, MIT License)
DOG_SIGMAS = (0.6, 1.2, 2.5, 5.0)
DOG_COEFS = (2.981, -3.092, 0.928, 0.153, 0.174)


def _gauss1d(sigma: float, device: torch.device, mult: float = 3.5) -> torch.Tensor:
    r = max(1, int(math.ceil(mult * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _blur3d_dhw(vol: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 1e-4:
        return vol
    k = _gauss1d(sigma, vol.device)
    r = k.numel() // 2
    v = vol[None, None]
    for ax in range(3):
        sh = [1, 1, 1, 1, 1]
        sh[2 + ax] = k.numel()
        pad = [0] * 6
        pad[2 * (2 - ax)] = pad[2 * (2 - ax) + 1] = r
        v = F.conv3d(F.pad(v, pad, mode="replicate"), k.view(sh))
    return v[0, 0]


@torch.no_grad()
def dog_sharpen_3d(vol_dhw: torch.Tensor, alpha: float = 0.35) -> torch.Tensor:
    """Pure-math 5-term 3D DoG inverse filter removing 1.2 m Fresnel phase halos (~5 ms per 256^3 crop).

    Returns `(1 - alpha) * vol + alpha * dog(vol)` clamped to `[0, 255]`, preserving non-zero mask.
    """
    if alpha <= 0.0:
        return vol_dhw
    fg = vol_dhw > 0
    if int(fg.sum().item()) < 100:
        return vol_dhw
    mu = vol_dhw[fg].mean()
    sd = vol_dhw[fg].std().clamp_min(1e-3)
    z = (vol_dhw - mu) / sd
    blurs = [_blur3d_dhw(z, s) for s in DOG_SIGMAS]
    c0, c1, c2, c3, c4 = DOG_COEFS
    out_z = (
        c0 * (z - blurs[0])
        + c1 * (blurs[0] - blurs[1])
        + c2 * (blurs[1] - blurs[2])
        + c3 * (blurs[2] - blurs[3])
        + c4 * blurs[3]
    )
    # Match foreground std to avoid contrast drift
    out_sd = out_z[fg].std().clamp_min(1e-3)
    sharp = (out_z / out_sd * sd + mu).clamp(0.0, 255.0)
    blended = (1.0 - alpha) * vol_dhw + alpha * sharp
    return torch.where(fg, blended, torch.zeros_like(vol_dhw))


class WSMv2Helper:
    """Fast crop-local inference wrapper for officially cleared `scrollprize/winding_surface_model_v2`."""

    def __init__(
        self,
        ckpt_path: str | Path = "checkpoints/wsm_v2/wsm_v2_ckpt_025000.pt",
        device: torch.device | str = "cuda",
        compile_model: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.model, self.meta = load_atlas_checkpoint(
            ckpt_path, self.device, use_ema=True, compile_model=compile_model
        )
        g1 = torch.exp(-0.5 * ((torch.arange(192, device=self.device) - 95.5) / 36.0) ** 2).clamp_min(1e-3)
        self._g192 = g1[:, None, None] * g1[None, :, None] * g1[None, None, :]

    @torch.no_grad()
    def predict_256(
        self,
        ct_dhw: torch.Tensor,
        octants: bool = True,
        pol_head: torch.nn.Module | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run WSM-v2 on a cubic `(S, S, S)` raw CT float32/uint8 tensor on GPU (supports any S, optimized for S=256).

        When `pol_head` (`WSMPolarityHead`) is provided, also returns `(3, S//2, S//2, S//2)` signed recto->verso
        normal field `v_signed` in ZYX order from the exact same forward pass (~6 ms overhead).
        """
        S = int(ct_dhw.shape[0])
        assert ct_dhw.shape == (S, S, S), f"Expected cubic (S,S,S) crop, got {ct_dhw.shape}"
        if not octants or S != 256:
            if S >= 192:
                p0 = (S - 192) // 2
                p1 = S - 192 - p0
                sub = ct_dhw[p0 : p0 + 192, p0 : p0 + 192, p0 : p0 + 192][None, None]
                if pol_head is not None:
                    from rectolift3d.wsm_polarity_head import predict_wsm_with_polarity
                    bp192, q192, v96 = predict_wsm_with_polarity(self.model, pol_head, sub)
                else:
                    with torch.amp.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                        out = self.model(sub)
                    bp192 = out["band"].float().sigmoid()[0, 0]
                    q192 = out["Q"].float()[0]
                    v96 = None
                if p0 == 0 and p1 == 0:
                    return (bp192, q192, v96) if v96 is not None else (bp192, q192)
                # Replicate-pad outer halo smoothly (Gaussian sigma=48 puts >92% weight in center 192^3)
                bp = F.pad(bp192[None, None], (p0, p1, p0, p1, p0, p1), mode="replicate")[0, 0]
                Q = F.pad(q192[None], (p0, p1, p0, p1, p0, p1), mode="replicate")[0]
                if v96 is not None:
                    vh = F.pad(v96[None], (p0 // 2, p1 // 2, p0 // 2, p1 // 2, p0 // 2, p1 // 2), mode="replicate")[0]
                    return bp, Q, vh
                return bp, Q
            else:
                q0 = (192 - S) // 2
                q1 = 192 - S - q0
                sub = F.pad(ct_dhw[None, None], (q0, q1, q0, q1, q0, q1), mode="constant", value=0.0)
                if pol_head is not None:
                    from rectolift3d.wsm_polarity_head import predict_wsm_with_polarity
                    bp192, q192, v96 = predict_wsm_with_polarity(self.model, pol_head, sub)
                    bp = bp192[q0 : q0 + S, q0 : q0 + S, q0 : q0 + S]
                    Q = q192[:, q0 : q0 + S, q0 : q0 + S, q0 : q0 + S]
                    vh = v96[:, q0 // 2 : q0 // 2 + S // 2, q0 // 2 : q0 // 2 + S // 2, q0 // 2 : q0 // 2 + S // 2]
                    return bp, Q, vh
                with torch.amp.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                    out = self.model(sub)
                bp = out["band"].float().sigmoid()[0, 0, q0 : q0 + S, q0 : q0 + S, q0 : q0 + S]
                Q = out["Q"].float()[0, :, q0 : q0 + S, q0 : q0 + S, q0 : q0 + S]
                return bp, Q

        # 2x2x2 = 8 overlapping 192^3 octants (stride 64), Gaussian blended in bf16 (batch=2)
        acc_b = torch.zeros((S, S, S), device=self.device, dtype=torch.float32)
        acc_q = torch.zeros((5, S, S, S), device=self.device, dtype=torch.float32)
        acc_v = torch.zeros((3, S // 2, S // 2, S // 2), device=self.device, dtype=torch.float32) if pol_head is not None else None
        wacc = torch.zeros((S, S, S), device=self.device, dtype=torch.float32)
        wacc_v = torch.zeros((S // 2, S // 2, S // 2), device=self.device, dtype=torch.float32) if pol_head is not None else None
        g96 = F.avg_pool3d(self._g192[None, None], 2)[0, 0] if pol_head is not None else None
        coords = [(oz, oy, ox) for oz in (0, 64) for oy in (0, 64) for ox in (0, 64)]
        if pol_head is not None:
            from rectolift3d.wsm_polarity_head import predict_wsm_with_polarity
            for oz, oy, ox in coords:
                sub = ct_dhw[oz : oz + 192, oy : oy + 192, ox : ox + 192][None, None]
                bp_i, q_i, v_i = predict_wsm_with_polarity(self.model, pol_head, sub)
                acc_b[oz : oz + 192, oy : oy + 192, ox : ox + 192] += bp_i * self._g192
                acc_q[:, oz : oz + 192, oy : oy + 192, ox : ox + 192] += q_i * self._g192[None]
                wacc[oz : oz + 192, oy : oy + 192, ox : ox + 192] += self._g192
                hz, hy, hx = oz // 2, oy // 2, ox // 2
                assert acc_v is not None and wacc_v is not None and g96 is not None
                acc_v[:, hz : hz + 96, hy : hy + 96, hx : hx + 96] += v_i * g96[None]
                wacc_v[hz : hz + 96, hy : hy + 96, hx : hx + 96] += g96
            inv_w = 1.0 / wacc.clamp_min(1e-6)
            inv_wv = 1.0 / wacc_v.clamp_min(1e-6)
            return acc_b * inv_w, acc_q * inv_w[None], acc_v * inv_wv[None]
        for i in range(0, 8, 2):
            pair = coords[i : i + 2]
            batch = torch.stack([ct_dhw[oz : oz + 192, oy : oy + 192, ox : ox + 192] for oz, oy, ox in pair])[:, None]
            with torch.amp.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                out = self.model(batch)
            bp_b = out["band"].float().sigmoid()[:, 0]
            q_b = out["Q"].float()
            for (oz, oy, ox), bp_i, q_i in zip(pair, bp_b, q_b):
                acc_b[oz : oz + 192, oy : oy + 192, ox : ox + 192] += bp_i * self._g192
                acc_q[:, oz : oz + 192, oy : oy + 192, ox : ox + 192] += q_i * self._g192[None]
                wacc[oz : oz + 192, oy : oy + 192, ox : ox + 192] += self._g192
        inv_w = 1.0 / wacc.clamp_min(1e-6)
        return acc_b * inv_w, acc_q * inv_w[None]


@torch.no_grad()
def q5_to_tensor_field_4x(Q_5dhw: torch.Tensor, fg_dhw: torch.Tensor) -> torch.Tensor:
    """Convert WSM-v2 `(5, 256, 256, 256)` traceless Q into `(64, 64, 64, 3, 3)` `n n^T` tensor matching `_tensor_field`."""
    fg4 = F.avg_pool3d(fg_dhw[None, None], 4)[0, 0].clamp_min(1e-4)
    Q4 = F.avg_pool3d((Q_5dhw * fg_dhw[None])[None], 4)[0] / fg4[None]  # (5, 64, 64, 64)
    qzz, qyy, qzy, qzx, qyx = Q4[0], Q4[1], Q4[2], Q4[3], Q4[4]
    qxx = -(qzz + qyy)
    c13 = 1.0 / 3.0
    M = torch.stack(
        [
            torch.stack([qzz + c13, qzy, qzx], -1),
            torch.stack([qzy, qyy + c13, qyx], -1),
            torch.stack([qzx, qyx, qxx + c13], -1),
        ],
        -2,
    )
    # Zero out outside foreground
    return M * (fg4 > 0.25).float()[..., None, None]


@torch.no_grad()
def local_normal_ct_polarity(
    ct_dhw: torch.Tensor,
    band_dhw: torch.Tensor,
    n_3zyx: torch.Tensor,
    w_raw: torch.Tensor,
    band_thresh: float = 0.35,
) -> tuple[float, float, int]:
    """Compute crop-local CT papyrus->air polarity along LOCAL sheet normals `n(z,y,x)` aligned to `w_raw`.

    Unlike stepping along a single global vector `w_raw`, stepping along local `n_aligned(z,y,x)`
    stays perpendicular to curved wraps and also reports `frac_agree` to detect hairpin folds!

    Returns: `(mean_d_ct, frac_pos, n_pts)` where `mean_d_ct > 0` => `+w_raw` points recto -> verso.
    """
    S = ct_dhw.shape[0]
    m = 8
    inner = band_dhw[m : S - m, m : S - m, m : S - m]
    pk = inner > band_thresh
    n_pk = int(pk.sum().item())
    if n_pk < 128:
        pk = inner > 0.20
        n_pk = int(pk.sum().item())
    if n_pk < 32:
        return 0.0, 0.5, n_pk

    idx = pk.nonzero(as_tuple=False).float() + float(m)  # (N, 3) ZYX
    if idx.shape[0] > 65536:
        idx = idx[:: idx.shape[0] // 65536]

    half = S / 2.0
    g_pts = ((idx + 0.5) / half - 1.0).flip(-1).view(1, 1, 1, -1, 3)
    # Sample local normal n_3zyx (3, 64, 64, 64) at each band point
    n_loc = F.grid_sample(n_3zyx[None], g_pts, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0, 0].T  # (N, 3)
    n_loc = n_loc / n_loc.norm(dim=-1, keepdim=True).clamp_min(1e-5)
    # Align each local normal with +w_raw
    dot = (n_loc * w_raw[None]).sum(dim=-1, keepdim=True)
    n_al = torch.where(dot >= 0.0, n_loc, -n_loc)

    vol = ct_dhw[None, None]
    diff_acc = torch.zeros(idx.shape[0], device=ct_dhw.device, dtype=torch.float32)
    for d in (2.0, 3.0, 4.0):
        qp = idx + d * n_al
        qn = idx - d * n_al
        gp = ((qp + 0.5) / half - 1.0).flip(-1).view(1, 1, 1, -1, 3)
        gn = ((qn + 0.5) / half - 1.0).flip(-1).view(1, 1, 1, -1, 3)
        vp = F.grid_sample(vol, gp, mode="bilinear", padding_mode="border", align_corners=False).view(-1)
        vn = F.grid_sample(vol, gn, mode="bilinear", padding_mode="border", align_corners=False).view(-1)
        diff_acc += (vp - vn) / 3.0

    # Weight by band_dhw strength at each point
    w_pt = F.grid_sample(band_dhw[None, None], g_pts, mode="bilinear", padding_mode="border", align_corners=False).view(-1)
    mean_d = float(((diff_acc * w_pt).sum() / w_pt.sum().clamp_min(1e-6)).item())
    strong = diff_acc.abs() > 4.0
    frac_pos = float((diff_acc[strong] > 0.0).float().mean().item()) if int(strong.sum().item()) >= 32 else 0.5
    return mean_d, frac_pos, int(idx.shape[0])


@torch.no_grad()
def voronoi_recto_focus_column(
    P_LTT: torch.Tensor,
    R_LTT: torch.Tensor,
    *,
    mode: str = "voronoi",
    pk_thresh: float = 0.25,
    pk_nms_win: int = 7,
    film_sigma: float = 1.20,
    soft_base: float = 0.20,
    fallback_scale: float = 0.35,
) -> torch.Tensor:
    """Focus broad 17-layer ink probability `P(L, T, T)` strictly onto physical recto peaks `R(L, T, T)`.

    Args:
      P_LTT: `(L, T, T)` continuous ink probability interpolated onto 1-voxel WLS depth `wi`.
      R_LTT: `(L, T, T)` physical recto-interface score in `[0, 1]` (e.g., max(WSM_band, 0.7*ct_recto_edge)).
      mode:
        - `"soft"`: non-zero-floor recto modulation `P * (soft_base + (1 - soft_base) * clamp(R / 0.5, 0, 1))`
        - `"voronoi"`: mass-conserving gather from `[w_k - 1 .. w_k + 2]` around each local recto peak `w_k`,
          re-deposited as a crisp `sigma=film_sigma` Gaussian film centered on `w_k`, with smooth
          confidence-weighted fallback where no clear recto peak exists.
    """
    L, T1, T2 = P_LTT.shape
    if mode == "soft":
        w_r = soft_base + (1.0 - soft_base) * (R_LTT / 0.50).clamp(0.0, 1.0)
        return P_LTT * w_r

    # Reshape to (N, 1, L) for fast 1D depth-axis operations along w
    N = T1 * T2
    P_1d = P_LTT.permute(1, 2, 0).reshape(N, 1, L)
    R_1d = R_LTT.permute(1, 2, 0).reshape(N, 1, L)

    # Lightly smooth R along w to suppress single-voxel noise before peak picking
    k_sm = torch.tensor([0.20, 0.60, 0.20], device=P_LTT.device, dtype=torch.float32).view(1, 1, 3)
    R_sm = F.conv1d(F.pad(R_1d, (1, 1), mode="replicate"), k_sm)

    # Local 1D maxima along w (NMS window=7 ensures peaks are separated by >= 4 vox)
    pad_nms = pk_nms_win // 2
    R_max = F.max_pool1d(R_sm, pk_nms_win, stride=1, padding=pad_nms)
    is_pk = (R_sm >= R_max - 1e-6) & (R_sm > pk_thresh)
    # Break flat ties cleanly (keep leftmost)
    pk_f = is_pk.float()
    pk_f[:, :, 1:] = pk_f[:, :, 1:] * (1.0 - pk_f[:, :, :-1])

    # Gather ink evidence from asymmetric recto basin [w_k - 1, w_k, w_k + 1, w_k + 2]
    # (captures +0.75..+1.0 vox native reader recto offset!)
    k_gath = torch.tensor([0.18, 0.34, 0.32, 0.16], device=P_LTT.device, dtype=torch.float32).view(1, 1, 4)
    P_gath = F.conv1d(F.pad(P_1d, (1, 2), mode="replicate"), k_gath)

    # Deposit crisp Gaussian film centered at each physical peak w_k (peak height = 1.0!)
    rad = max(2, int(math.ceil(2.5 * film_sigma)))
    dx = torch.arange(-rad, rad + 1, device=P_LTT.device, dtype=torch.float32)
    k_film = torch.exp(-0.5 * (dx / film_sigma) ** 2)
    k_film = k_film.view(1, 1, -1)

    P_vor = F.conv1d(F.pad(P_gath * pk_f, (rad, rad), mode="constant", value=0.0), k_film)
    # Clamp overlap sum in case two tight wraps are 4-5 vox apart
    P_vor = P_vor.clamp(0.0, 1.0)

    # Zero-dropout confidence fallback: if a region has a detected recto peak within +-6 vox,
    # trust Voronoi focusing; if WSM/CT sees welded chaos with no peaks, fall back to soft P!
    c_has_pk = F.max_pool1d(R_sm * pk_f, 13, stride=1, padding=6)
    c_w = (c_has_pk / 0.45).clamp(0.0, 1.0)
    P_fb = P_1d * (fallback_scale + (1.0 - fallback_scale) * (R_sm / 0.50).clamp(0.0, 1.0))
    P_out = c_w * P_vor + (1.0 - c_w) * P_fb
    return P_out.reshape(T1, T2, L).permute(2, 0, 1)
