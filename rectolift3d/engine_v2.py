"""RectoLift-3D v2.0: Fast, crop-local (<= 2.5 mm) CT-normal smooth surface-stack 3D ink engine.

Architecture & attribution:
  - Per-depth non-crossing thin-plate WLS surface stack (`step=4`, `smax=96`), 3D CT structure
    tensor normals, scroll-axis Z-aligned `(u, v, w)` reading frame, `fast_mad` histogram
    normalization, and `0° / 180°` tile averaging follow Yupeng Tang's MIT-licensed
    `yupengtang/vesuvius-3d-ink` (`ink3d_lift.py`, Copyright (c) 2026 Yupeng Tang).
  - Key RectoLift-3D extensions:
    1. Crop-local CT papyrus->air polarity (`d_CT` from a fast single-pass `160^3` center
       `surface_m7` probe, with 3-surface reader contrast fallback and optional Exception-1
       umbilicus tie-breaker) — eliminates umbilicus polarity errors on folded/crushed scrolls
       without requiring an external umbilicus.
    2. Monotonic label-smoothing de-smoothing for `bce_label_smoothing=0.5` readers (`argus-v3`,
       `reader-v3`), stripping the ~0.29 blank-papyrus haze with zero AUROC loss.
    3. Optional gentle air-gap masking (`ct_air_floor`) and optional soft `surface_m7` WiSE-FT
       single-sheet localization + optional confidence-gated Pillar 2 (`DinoVolDirect-3D`) fusion.
"""
from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from vesuvius.ink_detection.models.checkpoint import (
    config_from_checkpoint,
    load_checkpoint,
    load_model_state,
    select_inference_weights,
)
from vesuvius.ink_detection.models.model import make_model

M7_CLIP_MIN = 0.0
M7_CLIP_MAX = 212.0
M7_MEAN = 87.54424285888672
M7_STD = 47.74376678466797


@dataclass
class RectoLiftV2Config:
    crop_size: int = 256
    reader_checkpoints: tuple[tuple[str, float], ...] = (
        ("checkpoints/readers/argus-v3.pth", 1.0),
    )
    surface_m7_dir: str = "checkpoints/surface_m7_legal_v2_best"
    # Geometry & surface stack (matches MIT ink3d_lift.py proven defaults)
    surface_step: int = 4
    tile_size: int = 256
    wls_grid: int = 8
    layers: int = 17
    reader_batch: int = 16
    smooth: float = 4.0
    rot180: bool = True
    wls_iters: int = 8
    wls_lam: float = 0.05
    wls_anch: float = 0.03
    wls_cg: int = 30
    smax: float = 96.0
    # Polarity & optional localization
    use_ct_polarity: bool = True
    polarity_m7_patch: int = 160       # single fast center m7 pass (~0.10s) for d_CT polarity
    polarity_dct_thresh: float = 3.0
    full_m7_for_normals: bool = False  # if True, run full crop m7 & mix into normals + optional soft gate
    m7_normal_mix: float = 0.0
    desmooth_readers: bool = True
    desmooth_base: float = 0.25
    desmooth_scale: float = 0.50
    desmooth_gamma: float = 1.15
    ct_air_floor: float = 0.0          # e.g. 32.0 to suppress empty inter-wrap air gaps
    sharp: float = 0.0                 # 0.0 = off (hard sharpening hurts AUC; use cautiously!)
    sharp_win: float = 8.0
    compile_readers: bool = True
    device: str = "cuda"


def _gauss1d(s: float, dev: torch.device) -> torch.Tensor:
    r = max(1, int(3 * s + 0.5))
    x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / s) ** 2)
    return k / k.sum()


def _blur3d(v: torch.Tensor, s: float) -> torch.Tensor:
    k = _gauss1d(s, v.device)
    r = len(k) // 2
    for ax in (2, 3, 4):
        sh = [1, 1, 1, 1, 1]
        sh[ax] = len(k)
        pad = [0] * 6
        pad[2 * (4 - ax)] = pad[2 * (4 - ax) + 1] = r
        v = F.conv3d(F.pad(v, pad, mode="replicate"), k.view(sh))
    return v


def _tensor_field(x: torch.Tensor, sig_grad: float = 1.0, sig_int: float = 4.0, ref: torch.Tensor | None = None) -> torch.Tensor:
    ref = x if ref is None else ref
    v = F.avg_pool3d(_blur3d(x[None, None], sig_grad), 2)
    inside = (F.avg_pool3d((ref[None, None] > 0).float(), 2) > 0.99).float()
    inside = -F.max_pool3d(-inside, 5, 1, 2)
    g = []
    for ax in (2, 3, 4):
        pad = [0] * 6
        pad[2 * (4 - ax)] = pad[2 * (4 - ax) + 1] = 1
        p = F.pad(v, pad, mode="replicate")
        n = p.shape[ax]
        g.append((p.narrow(ax, 2, n - 2) - p.narrow(ax, 0, n - 2)) * inside)
    J = [F.avg_pool3d(g[a] * g[b], 2) for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
    J = [_blur3d(j, sig_int / 4.0)[0, 0] for j in J]
    return torch.stack(
        [
            torch.stack([J[0], J[3], J[4]], -1),
            torch.stack([J[3], J[1], J[5]], -1),
            torch.stack([J[4], J[5], J[2]], -1),
        ],
        -2,
    )


def safe_eigh_3x3(M: torch.Tensor, chunk: int = 32768) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked batched 3x3 symmetric eigendecomposition (avoids cuSOLVER >65535 batch limit on CUDA 12.4/12.6)."""
    orig_shape = M.shape[:-2]
    flat = M.reshape(-1, 3, 3)
    N = flat.shape[0]
    if N <= chunk or M.device.type == "cpu":
        ev, vec = torch.linalg.eigh(flat.double().cpu() if M.device.type == "cpu" else flat)
        return ev.reshape(*orig_shape, 3).to(M.device), vec.reshape(*orig_shape, 3, 3).to(M.device)
    evs, vecs = [], []
    for i in range(0, N, chunk):
        e_i, v_i = torch.linalg.eigh(flat[i : i + chunk])
        evs.append(e_i)
        vecs.append(v_i)
    return torch.cat(evs, 0).reshape(*orig_shape, 3), torch.cat(vecs, 0).reshape(*orig_shape, 3, 3)


def sheet_normals(
    x: torch.Tensor,
    sig_grad: float = 1.0,
    sig_int: float = 4.0,
    m7: torch.Tensor | None = None,
    mix: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 3D sheet unit normals (3, d, h, w) in ZYX and confidence (d, h, w) on 4-vox cells."""
    if m7 is not None and mix > 0.0:
        A = _tensor_field(x, sig_grad, sig_int)
        B = _tensor_field(m7 * 255.0, sig_grad, sig_int, x)
        nrm = lambda T: T / T.diagonal(dim1=-2, dim2=-1).sum(-1).flatten()[::7].float().quantile(0.75).clamp_min(1e-6)
        M = (1.0 - mix) * nrm(A) + mix * nrm(B)
    else:
        M = _tensor_field(x, sig_grad, sig_int)
    tr = M.diagonal(dim1=-2, dim2=-1).sum(-1)
    M = M / (tr[..., None, None] + 1e-6)
    ev, vec = safe_eigh_3x3(M)
    n = vec[..., 2].float().to(x.device)
    ev = ev.float().to(x.device)
    thr = 0.02 * tr[tr > 0].median() if (tr > 0).any() else 0.0
    conf = (ev[..., 2] - ev[..., 1]) * (tr > thr)
    return n.permute(3, 0, 1, 2), conf


def fast_mad(x: torch.Tensor, valid: torch.Tensor, nb: int = 2048) -> torch.Tensor:
    """Fast GPU batched histogram robust_mad normalization (1/8 gray-level bins, matches vc_reader)."""
    N = x.shape[0]
    bw = 256.0 / nb
    dev = x.device
    idx = (x / bw).long().clamp(0, nb - 1) + nb * torch.arange(N, device=dev).view(-1, 1, 1, 1)
    h = torch.bincount(idx.flatten()[valid.flatten()], minlength=N * nb).view(N, nb).double()
    n = h.sum(1, keepdim=True)
    c = h.cumsum(1)

    def qt(f: float) -> torch.Tensor:
        t = f * n
        i = torch.searchsorted(c, t).clamp(max=nb - 1)
        p = c.gather(1, i) - h.gather(1, i)
        return (i + ((t - p) / h.gather(1, i).clamp_min(1.0)).clamp(0.0, 1.0)) * bw

    lo, hi, med = qt(0.01), qt(0.99), qt(0.50)
    d = (((torch.arange(nb, device=dev) + 0.5) * bw)[None] - med).abs()
    o = d.argsort(1)
    i = torch.searchsorted(h.gather(1, o).cumsum(1), 0.5 * n).clamp(max=nb - 1)
    mad = 1.4826 * d.gather(1, o).gather(1, i)
    lo, hi, med, mad = (t.float().view(N, 1, 1, 1) for t in (lo, hi, med, mad))
    y = torch.where(valid, (torch.minimum(torch.maximum(x, lo), hi) - med) / mad.clamp_min(1e-3), torch.zeros_like(x))
    return y * (n.view(N, 1, 1, 1) >= 2000)


def _load_reader(ckpt_path: str | Path, device: torch.device, compile_it: bool) -> torch.nn.Module:
    path = Path(ckpt_path)
    payload = load_checkpoint(path)
    raw_cfg = copy.deepcopy(payload["config"])
    for k in ("loss", "augmentation_preset", "augmentation_rotation_axes", "consistency"):
        raw_cfg.pop(k, None)
    cfg = config_from_checkpoint({**payload, "config": raw_cfg}, source=path)
    model = make_model(cfg)
    _, state = select_inference_weights(payload, source=path)
    load_model_state(model, state)
    model.eval().to(device)
    if compile_it and device.type == "cuda":
        model = torch.compile(model, dynamic=False)
    return model


class RectoLiftV2Engine:
    """Strictly crop-local (<= 2.5 mm) CT-normal WLS surface-stack 3D ink engine with CT polarity."""

    def __init__(self, cfg: RectoLiftV2Config) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.readers: list[tuple[torch.nn.Module, float]] = []
        tot_w = sum(w for _, w in cfg.reader_checkpoints)
        for p, w in cfg.reader_checkpoints:
            self.readers.append((_load_reader(p, self.device, cfg.compile_readers), float(w) / tot_w))

        self.m7_net: torch.nn.Module | None = None
        if cfg.use_ct_polarity or cfg.full_m7_for_normals:
            from vesuvius.utils.models.load_nnunet_model import load_model_for_inference
            os.environ["nnUNet_compile"] = "0"
            info = load_model_for_inference(str(cfg.surface_m7_dir), fold=0, checkpoint_name="checkpoint_best.pth", device_str="cpu")
            net = getattr(info["network"], "_orig_mod", info["network"]).to(self.device).eval().float()
            if hasattr(net, "decoder") and hasattr(net.decoder, "deep_supervision"):
                net.decoder.deep_supervision = False
            self.m7_net = net
            g1 = torch.exp(-0.5 * ((torch.arange(192, device=self.device) - 95.5) / 24.0) ** 2).clamp_min(1e-3)
            self._m7_g192 = g1[:, None, None] * g1[None, :, None] * g1[None, None, :]

    @torch.no_grad()
    def _predict_m7_center(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Fast single-pass center `P^3` surface_m7 inference (~0.10s on 5060 Ti) for crop-local CT polarity."""
        assert self.m7_net is not None
        S = x.shape[0]
        P = min(S, (self.cfg.polarity_m7_patch // 32) * 32)
        c0 = (S - P) // 2
        sub = x[c0 : c0 + P, c0 : c0 + P, c0 : c0 + P]
        y = (sub.clamp(M7_CLIP_MIN, M7_CLIP_MAX) - M7_MEAN) / M7_STD
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            out = self.m7_net(y[None, None])
        return torch.softmax(out.float(), dim=1)[0, 1], c0

    @torch.no_grad()
    def _predict_m7_full(self, x: torch.Tensor) -> torch.Tensor:
        assert self.m7_net is not None
        S = x.shape[0]
        y = (x.clamp(M7_CLIP_MIN, M7_CLIP_MAX) - M7_MEAN) / M7_STD
        a = torch.zeros_like(x)
        w = torch.zeros_like(x)
        o = sorted({0, max(0, S - 192)})
        st = [(i, j, k) for i in o for j in o for k in o]
        for n in range(0, len(st), 2):
            b = torch.stack([y[i : i + 192, j : j + 192, k : k + 192] for i, j, k in st[n : n + 2]])[:, None]
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                r = torch.softmax(self.m7_net(b).float(), dim=1)[:, 1]
            for (i, j, k), t in zip(st[n : n + 2], r):
                a[i : i + 192, j : j + 192, k : k + 192] += t * self._m7_g192
                w[i : i + 192, j : j + 192, k : k + 192] += self._m7_g192
        return a / w.clamp_min(1e-6)

    @torch.no_grad()
    def _ct_polarity_score(self, x: torch.Tensor, m7_sub: torch.Tensor, c0: int, w_raw: torch.Tensor) -> tuple[float, int]:
        """Measure `d_CT = mean(CT[pk + d*w_raw] - CT[pk - d*w_raw])` at surface_m7 recto peaks.

        Physics: surface_m7 sits at the recto air-papyrus interface. Moving outward (recto -> verso)
        enters bright papyrus (~115 CT), while moving inward (verso -> recto) enters dark air (~55 CT).
        Hence d_CT > 0 implies +w_raw points outward (recto -> verso)!
        """
        P = m7_sub.shape[0]
        S = x.shape[0]
        m = 6
        inner = m7_sub[m : P - m, m : P - m, m : P - m]
        pk = inner > 0.35
        n_pk = int(pk.sum().item())
        if n_pk < 64:
            pk = inner > 0.20
            n_pk = int(pk.sum().item())
        if n_pk < 32:
            return 0.0, n_pk
        idx = pk.nonzero(as_tuple=False).float() + float(m + c0)  # (N, 3) in ZYX coords of x
        if idx.shape[0] > 65536:
            stride = idx.shape[0] // 65536
            idx = idx[::stride]
        half = S / 2.0
        vol = x[None, None]
        pos_sum = 0.0
        neg_sum = 0.0
        for d in (2.0, 3.0, 4.0):
            qp = idx + d * w_raw[None]
            qn = idx - d * w_raw[None]
            gp = ((qp + 0.5) / half - 1.0).flip(-1).view(1, 1, 1, -1, 3)
            gn = ((qn + 0.5) / half - 1.0).flip(-1).view(1, 1, 1, -1, 3)
            vp = F.grid_sample(vol, gp, mode="bilinear", padding_mode="border", align_corners=False).view(-1)
            vn = F.grid_sample(vol, gn, mode="bilinear", padding_mode="border", align_corners=False).view(-1)
            pos_sum += float(vp.mean().item())
            neg_sum += float(vn.mean().item())
        return (pos_sum - neg_sum) / 3.0, n_pk

    def _build_frame(self, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = torch.tensor([1.0, 0.0, 0.0], device=self.device, dtype=torch.float32)
        v = -(z - (z @ w) * w)
        if float(v.norm().item()) < 1e-4:
            z = torch.tensor([0.0, 1.0, 0.0], device=self.device, dtype=torch.float32)
            v = -(z - (z @ w) * w)
        v = v / v.norm()
        u = -torch.linalg.cross(w, -v)
        u = u / u.norm()
        return u, v, w

    @torch.no_grad()
    def _solve_heights(
        self,
        n: torch.Tensor,
        conf: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
        size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Solve per-depth non-crossing thin-plate WLS height fields `h(S, G, G)` following local normals."""
        cfg = self.cfg
        G = cfg.tile_size // cfg.wls_grid
        a = (torch.arange(G, device=self.device) + 0.5) * cfg.wls_grid - cfg.tile_size / 2.0
        R = 0.5 * size * math.sqrt(3.0)
        s = torch.arange(-R, R, cfg.surface_step, device=self.device, dtype=torch.float32)
        half = size / 2.0 - 0.5
        ext = half * w.abs().sum()
        s = s[(s >= -ext) & (s <= ext) & (s.abs() <= cfg.smax)]
        S = len(s)

        nw = torch.einsum("azyx,a->zyx", n, w)
        sg = torch.where(nw < 0, -1.0, 1.0)
        nw = (nw * sg).clamp_min(0.25)
        slope = torch.stack(
            [
                -torch.einsum("azyx,a->zyx", n, u) * sg / nw,
                -torch.einsum("azyx,a->zyx", n, v) * sg / nw,
                torch.ones_like(nw),
            ]
        )
        fld = (slope * conf)[None]
        fld = _blur3d(fld.transpose(0, 1), cfg.smooth / 4.0).transpose(0, 1)

        V, U = torch.meshgrid(a, a, indexing="ij")
        base = U[..., None] * u + V[..., None] * v

        def at(h_cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            P = base[None] + h_cur[..., None] * w
            q = P / (size / 2.0)
            f = F.grid_sample(fld, q.flip(-1)[None], mode="bilinear", padding_mode="zeros", align_corners=False)[0]
            return f[0] / f[2].clamp_min(1e-4), f[1] / f[2].clamp_min(1e-4), f[2]

        h = s[:, None, None].expand(S, G, G).clone()
        r2 = U ** 2 + V ** 2
        anchor = cfg.wls_anch * torch.exp(-r2 / (2.0 * (2.0 * cfg.wls_grid) ** 2))

        for it in range(cfg.wls_iters):
            gu, gv, cw = at(h)
            cw = cw + 1e-3
            wu = 0.5 * (cw[:, :, 1:] + cw[:, :, :-1])
            wv = 0.5 * (cw[:, 1:] + cw[:, :-1])
            bu = 0.5 * (gu[:, :, 1:] + gu[:, :, :-1]) * cfg.wls_grid
            bv = 0.5 * (gv[:, 1:] + gv[:, :-1]) * cfg.wls_grid

            def A(t: torch.Tensor) -> torch.Tensor:
                du = wu * (t[:, :, 1:] - t[:, :, :-1])
                dv = wv * (t[:, 1:] - t[:, :-1])
                o = anchor * t
                o = o - F.pad(du, (0, 1)) + F.pad(du, (1, 0)) - F.pad(dv, (0, 0, 0, 1)) + F.pad(dv, (0, 0, 1, 0))
                for d in (1, 2):
                    k = t.narrow(d, 2, G - 2) - 2.0 * t.narrow(d, 1, G - 2) + t.narrow(d, 0, G - 2)
                    p = [0, 0, 0, 0]
                    i_ax = 2 * (2 - d)
                    for off, mult in ((0, 1.0), (1, -2.0), (2, 1.0)):
                        pp = list(p)
                        pp[i_ax] = off
                        pp[i_ax + 1] = 2 - off
                        o = o + cfg.wls_lam * mult * F.pad(k, pp)
                return o

            b = anchor * s[:, None, None]
            tu, tv = wu * bu, wv * bv
            b = b - F.pad(tu, (0, 1)) + F.pad(tu, (1, 0)) - F.pad(tv, (0, 0, 0, 1)) + F.pad(tv, (0, 0, 1, 0))
            xk = h.clone()
            rk = b - A(xk)
            pk = rk.clone()
            rs = (rk * rk).sum((1, 2), keepdim=True)
            for _ in range(cfg.wls_cg):
                Ap = A(pk)
                al = rs / (pk * Ap).sum((1, 2), keepdim=True).clamp_min(1e-12)
                xk = xk + al * pk
                rk = rk - al * Ap
                rn = (rk * rk).sum((1, 2), keepdim=True)
                pk = rk + rn / rs.clamp_min(1e-12) * pk
                rs = rn
            h = 0.3 * h + 0.7 * xk if it < cfg.wls_iters - 1 else xk

        h = torch.cummax(h, 0)[0] + 1e-3 * torch.arange(S, device=self.device)[:, None, None]
        return s, h

    @torch.no_grad()
    def _run_readers_on_batch(self, inp_B1KHW: torch.Tensor) -> torch.Tensor:
        fl = [(), (3, 4)] if self.cfg.rot180 else [()]
        acc = None
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            for f in fl:
                x_f = torch.flip(inp_B1KHW, f) if f else inp_B1KHW
                for net, w_r in self.readers:
                    o = net(x_f)
                    if isinstance(o, dict):
                        o = o["ink"]
                    if isinstance(o, (list, tuple)):
                        o = o[0]
                    p = torch.sigmoid(o.float()).reshape(inp_B1KHW.shape[0], inp_B1KHW.shape[3], inp_B1KHW.shape[4])
                    if f:
                        p = torch.flip(p, [t - 2 for t in f])
                    acc = (w_r / len(fl)) * p if acc is None else acc + (w_r / len(fl)) * p
        assert acc is not None
        return acc

    @torch.no_grad()
    def _probe_polarity_readers(
        self,
        x: torch.Tensor,
        H: torch.Tensor,
        base: torch.Tensor,
        w: torch.Tensor,
        N: torch.Tensor,
    ) -> float:
        """Fallback polarity check when |d_CT| < thresh: compare argus-v3 contrast on 3 center surfaces."""
        S, T, _ = H.shape
        size = x.shape[0]
        half = size / 2.0 - 0.5
        idxs = [max(0, S // 2 - 2), S // 2, min(S - 1, S // 2 + 2)]
        vol = x[None, None]
        ks_base = torch.arange(self.cfg.layers, device=self.device, dtype=torch.float32) - self.cfg.layers // 2
        scores = []
        for sign in (-1.0, 1.0):  # -1.0 = flip_w=True (+8..-8), +1.0 = reversed (-8..+8)
            ks = sign * ks_base
            c = base[None] + H[idxs][..., None] * w
            q = c[:, None] + ks.view(1, -1, 1, 1, 1) * N[idxs][:, None]
            ins = (q.abs() <= half).all(-1)
            lay = F.grid_sample(vol, (q / (size / 2.0)).flip(-1).view(1, len(idxs) * self.cfg.layers, T, T, 3), mode="bilinear", padding_mode="border", align_corners=False)[0, 0]
            lay = lay.view(len(idxs), self.cfg.layers, T, T)
            ok = ins & (lay > 0)
            inp = fast_mad(lay, ok)[:, None]
            p = self._run_readers_on_batch(inp)
            # Right polarity produces strong spatial ink/background variance & high p98-p50 spread!
            v = p[ok.float().mean(1) > 0.5]
            if v.numel() < 100:
                scores.append(0.0)
            else:
                scores.append(float((torch.quantile(v, 0.98) - torch.quantile(v, 0.50)).item()))
        return scores[0] - scores[1]  # > 0 means +w is right, < 0 means flip w!

    @torch.no_grad()
    def predict_crop(
        self,
        ct_crop_DHW: np.ndarray | torch.Tensor,
        origin_zyx: tuple[int, int, int] | None = None,
        umbilicus_zyx: np.ndarray | None = None,
        *,
        outward_hint_zyx: np.ndarray | None = None,
        return_debug: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
        cfg = self.cfg
        x = (
            ct_crop_DHW.to(self.device, dtype=torch.float32)
            if isinstance(ct_crop_DHW, torch.Tensor)
            else torch.from_numpy(np.asarray(ct_crop_DHW, dtype=np.float32)).to(self.device)
        )
        size = x.shape[0]
        half = size / 2.0 - 0.5
        T = cfg.tile_size

        # 1. Optional surface_m7 (either full crop for normal mixing or fast 160^3 center for CT polarity)
        m7_full = self._predict_m7_full(x) if cfg.full_m7_for_normals else None
        n, conf = sheet_normals(x, m7=m7_full, mix=cfg.m7_normal_mix if m7_full is not None else 0.0)

        # 2. Dominant sheet normal w_raw + polarity resolution (CT papyrus->air > umbilicus > reader probe)
        Tmat = torch.einsum("azyx,bzyx,zyx->ab", n, n, conf)
        w_raw = torch.linalg.eigh(Tmat.double().cpu())[1][:, 2].float().to(self.device)

        # Optional Exception-1 umbilicus outward vector at crop center
        umb_out = None
        if outward_hint_zyx is not None:
            umb_out = torch.as_tensor(outward_hint_zyx, dtype=torch.float32, device=self.device)
        elif umbilicus_zyx is not None and origin_zyx is not None:
            cz = origin_zyx[0] + size / 2.0
            cy = origin_zyx[1] + size / 2.0
            cx = origin_zyx[2] + size / 2.0
            k_z = int(np.argmin(np.abs(umbilicus_zyx[:, 0] - cz)))
            dy = cy - float(umbilicus_zyx[k_z, 1])
            dx = cx - float(umbilicus_zyx[k_z, 2])
            dn = math.hypot(dy, dx)
            if dn > 1.0:
                umb_out = torch.tensor([0.0, dy / dn, dx / dn], dtype=torch.float32, device=self.device)

        d_ct = 0.0
        n_pk = 0
        picked = "DEFAULT"
        w = w_raw
        if cfg.use_ct_polarity and self.m7_net is not None:
            if m7_full is not None:
                d_ct, n_pk = self._ct_polarity_score(x, m7_full, 0, w_raw)
            else:
                m7_c, c0 = self._predict_m7_center(x)
                d_ct, n_pk = self._ct_polarity_score(x, m7_c, c0, w_raw)
            if abs(d_ct) >= cfg.polarity_dct_thresh:
                w = w_raw if d_ct > 0.0 else -w_raw
                picked = "CT_FWD" if d_ct > 0.0 else "CT_REV"
            elif umb_out is not None:
                w = w_raw if float((w_raw @ umb_out).item()) >= 0.0 else -w_raw
                picked = "UMB_TIE"
            else:
                picked = "PROBE_NEEDED"
        elif umb_out is not None:
            w = w_raw if float((w_raw @ umb_out).item()) >= 0.0 else -w_raw
            picked = "UMB"
        else:
            picked = "PROBE_NEEDED"

        u, v, w = self._build_frame(w)
        s, h = self._solve_heights(n, conf, u, v, w, size)
        S = len(s)
        H = F.interpolate(h[:, None], size=(T, T), mode="bilinear", align_corners=False)[:, 0]

        a = torch.arange(T, device=self.device, dtype=torch.float32) + 0.5 - T / 2.0
        V, U = torch.meshgrid(a, a, indexing="ij")
        base = U[..., None] * u + V[..., None] * v
        gu = torch.gradient(H, dim=2)[0]
        gv = torch.gradient(H, dim=1)[0]
        nl = torch.sqrt(1.0 + gu ** 2 + gv ** 2)
        N = (w[None, None, None] - gu[..., None] * u - gv[..., None] * v) / nl[..., None]

        # If CT polarity was weak AND no umbilicus was given, break tie via 3-surface reader contrast probe
        if picked == "PROBE_NEEDED":
            p_diff = self._probe_polarity_readers(x, H, base, w, N)
            if p_diff < 0.0:
                w = -w
                u, v, w = self._build_frame(w)
                s, h = self._solve_heights(n, conf, u, v, w, size)
                S = len(s)
                H = F.interpolate(h[:, None], size=(T, T), mode="bilinear", align_corners=False)[:, 0]
                base = U[..., None] * u + V[..., None] * v
                gu = torch.gradient(H, dim=2)[0]
                gv = torch.gradient(H, dim=1)[0]
                nl = torch.sqrt(1.0 + gu ** 2 + gv ** 2)
                N = (w[None, None, None] - gu[..., None] * u - gv[..., None] * v) / nl[..., None]
                picked = "PROBE_REV"
            else:
                picked = "PROBE_FWD"

        # 3. Sample 17 orthogonal local-normal CT layers (+8..-8 = verso -> recto) & run 2.5D reader(s)
        ks = -(torch.arange(cfg.layers, device=self.device, dtype=torch.float32) - cfg.layers // 2)
        P = torch.zeros((S, T, T), device=self.device, dtype=torch.float32)
        G = torch.zeros_like(P)
        vol = x[None, None]

        for i in range(0, S, cfg.reader_batch):
            H_b = H[i : i + cfg.reader_batch]
            N_b = N[i : i + cfg.reader_batch]
            B = H_b.shape[0]
            c = base[None] + H_b[..., None] * w
            q = c[:, None] + ks.view(1, -1, 1, 1, 1) * N_b[:, None]
            ins = (q.abs() <= half).all(-1)
            lay = F.grid_sample(
                vol,
                (q / (size / 2.0)).flip(-1).view(1, B * cfg.layers, T, T, 3),
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )[0, 0]
            lay = lay.view(B, cfg.layers, T, T)
            ok = ins & (lay > 0)
            occ = ok.float().mean((1, 2, 3))
            if not (occ > 0.02).any():
                continue
            inp = fast_mad(lay, ok)[:, None]
            p = self._run_readers_on_batch(inp)
            if cfg.desmooth_readers:
                p = ((p - cfg.desmooth_base) / cfg.desmooth_scale).clamp(0.0, 1.0).pow(cfg.desmooth_gamma)
            g_b = (ok.float().mean(1) > 0.5).float()
            G[i : i + B] = g_b
            P[i : i + B] = p * g_b

        if cfg.sharp > 0.0:
            k_sh = max(1, int(round(cfg.sharp_win / cfg.surface_step)))
            M_sh = F.max_pool1d(P.permute(1, 2, 0).reshape(-1, 1, S), 2 * k_sh + 1, 1, k_sh).reshape(T, T, S).permute(2, 0, 1)
            P = P * (P / M_sh.clamp_min(1e-3)) ** cfg.sharp

        # 4. Exact back-projection to 3D voxel grid via per-(v, u) linear interpolation between neighboring surfaces
        wi = torch.arange(int(math.floor(float(s[0]))) - 2, int(math.ceil(float(s[-1]))) + 3, device=self.device, dtype=torch.float32)
        Hc = H.permute(1, 2, 0).reshape(-1, S).contiguous()
        Pc = P.permute(1, 2, 0).reshape(-1, S)
        Gc = G.permute(1, 2, 0).reshape(-1, S)
        W = wi[None].expand(Hc.shape[0], -1).contiguous()
        j = torch.searchsorted(Hc, W).clamp(1, S - 1)
        h0, h1 = Hc.gather(1, j - 1), Hc.gather(1, j)
        t = ((W - h0) / (h1 - h0).clamp_min(1e-3)).clamp(0.0, 1.0)
        inr = ((W >= Hc[:, :1]) & (W <= Hc[:, -1:])).float()
        Rv = torch.stack(
            [
                (Pc.gather(1, j - 1) * (1.0 - t) + Pc.gather(1, j) * t) * inr,
                (Gc.gather(1, j - 1) * (1.0 - t) + Gc.gather(1, j) * t) * inr,
            ]
        )
        Rv = Rv.reshape(2, T * T, len(wi)).transpose(1, 2).reshape(1, 2, len(wi), T, T)

        g = torch.arange(size, device=self.device, dtype=torch.float32) - half
        Z, Y, X = torch.meshgrid(g, g, g, indexing="ij")
        Q = torch.stack([Z, Y, X], -1)
        cu, cv, cw = Q @ u, Q @ v, Q @ w
        co = torch.stack([cu / (T / 2.0), cv / (T / 2.0), 2.0 * (cw - wi[0] + 0.5) / len(wi) - 1.0], -1)[None]
        out = F.grid_sample(Rv, co, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
        ink_zyx = out[0] * (x > 0).float()
        valid_zyx = out[1] * (x > 0).float()

        if cfg.ct_air_floor > 0.0:
            # Gentle papyrus-presence mask (soft sigmoid ramp centered at ct_air_floor, preserves surface edges)
            pap_w = ((x - (cfg.ct_air_floor - 10.0)) / 20.0).clamp(0.0, 1.0)
            ink_zyx = ink_zyx * pap_w

        out_np = ink_zyx.cpu().numpy()
        if return_debug:
            dbg = {
                "picked": picked,
                "d_ct": round(d_ct, 2),
                "n_pk": n_pk,
                "n_surfaces": S,
                "max_prob": round(float(out_np.max()), 4),
                "valid_zyx": valid_zyx.cpu().numpy(),
            }
            return out_np, dbg
        return out_np
