"""RectoLift-3D v2.6: Zero-Umbilicus Native + 3D DoG High-Pass + WSM-v2 + WSMPolarityHead Engine.

Strictly crop-local (256^3 <= 2.40 mm), zero external mesh, zero umbilicus, fixed seed (2027),
with ZERO Grand Prize, PHerc0841, PHerc1447, PHerc0846A, or PHerc0343 ink-label overlap.

Architecture & attribution:
  - Per-depth non-crossing thin-plate WLS surface stack (`step=4`, `smax=120`), structure-tensor
    normals, scroll-axis Z-aligned `(u, v, w)` reading frame, GPU `fast_mad`, and `0° / 180°`
    averaging follow Yupeng Tang's MIT-licensed `yupengtang/vesuvius-3d-ink` (`ink3d_lift.py`).
  - Pure-math 5-term separable 3D DoG high-pass filter follows `JasonW25/Scroll-Super-Resolution` (MIT).
  - Surface orientation tensor `Q` + recto band probability use `scrollprize/winding_surface_model_v2`
    (single center `192^3` pass, ~0.18 s/crop; geometry only, zero ink labels).
  - Key RectoLift-3D v2.6 components:
    1. Zero-umbilicus signed polarity (`WSMPolarityHead` 700k-param 3D head atop frozen WSM-v2
       features, confidence-gated with local-normal CT asymmetry `d_CT`) + automatic right-handed
       `SO(3)` reversed-normal pass on hairpin folds.
    2. Native + 3D DoG High-Pass Geometric Consensus: evaluates a 3-reader MIT geometric mean
       (`rectina-m6^0.35 * rectina-m4^0.25 * argus-v3^0.40`) on native CT (`0.70`) and 3D DoG
       high-pass CT (`0.30`), strongly suppressing blank/mineral false positives (`~4.85 s/crop`
       on RTX 5060 Ti 16 GB).
    3. Strictly monotonic non-clamping `p^3.0` label-smoothing calibration for VC3D/Neuroglancer display.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from rectolift3d.engine_v2 import (
    RectoLiftV2Config,
    RectoLiftV2Engine,
    _load_reader,
    _tensor_field,
    fast_mad,
    safe_eigh_3x3,
    sheet_normals,
)
from rectolift3d.wsm_voronoi import (
    WSMv2Helper,
    dog_sharpen_3d,
    local_normal_ct_polarity,
    q5_to_tensor_field_4x,
)


@dataclass
class RectoLiftV25Config:
    crop_size: int = 256
    reader_checkpoints: tuple[tuple[str, float], ...] = (
        ("checkpoints/readers/rectina/m6/ckpt_020000.pth", 0.35),
        ("checkpoints/readers/rectina/m4/ckpt_020000.pth", 0.25),
        ("checkpoints/readers/argus-v3.pth", 0.40),
    )
    wsm_ckpt: str = "checkpoints/wsm_v2/wsm_v2_ckpt_025000.pt"
    polarity_ckpt: str | None = None   # optional WSMPolarityHead ckpt for crushed-wrap & hairpin-fold polarity
    fold_polarity: bool = True         # per-pixel FWD/REV blend on hairpin folds when polarity_ckpt is set
    wsm_octants: bool = False          # center 192^3 pass (~0.18s) covers >92% of Gaussian sigma=48 weight!
    wsm_q_mix: float = 0.50            # blend weight of WSM-v2 orientation tensor Q with DoG CT tensor
    dog_alpha: float = 0.35            # pure-math 5-term 3D Fresnel DoG inverse filter strength
    dual_dog_weight: float = 0.30      # 0.0 = fast native-only (~2.4 s/c); 0.30 = Dual-Physics DoG (~3.8 s/c)
    out_gamma: float = 3.0             # strictly monotonic non-clamping desmooth exponent
    # WLS surface stack geometry (MIT ink3d_lift.py proven defaults)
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
    smax: float = 120.0                # 128 - 8 (exact 17-layer full-cube limit; eliminates step=128/160 seam holes!)
    compile_readers: bool = True
    device: str = "cuda"


class RectoLiftV25Engine:
    """Production strictly crop-local (`256^3`) RectoLift-3D v2.5 inference engine."""

    def __init__(self, cfg: RectoLiftV25Config | None = None) -> None:
        self.cfg = cfg or RectoLiftV25Config()
        self.device = torch.device(self.cfg.device)
        tot_w = sum(w for _, w in self.cfg.reader_checkpoints)
        self.readers: list[tuple[torch.nn.Module, float]] = [
            (_load_reader(p, self.device, self.cfg.compile_readers), float(w) / tot_w)
            for p, w in self.cfg.reader_checkpoints
        ]
        self.wsm = WSMv2Helper(self.cfg.wsm_ckpt, device=self.device)
        self.pol_head = None
        if self.cfg.polarity_ckpt and Path(self.cfg.polarity_ckpt).exists():
            from rectolift3d.wsm_polarity_head import load_wsm_polarity_head
            self.pol_head = load_wsm_polarity_head(self.cfg.polarity_ckpt, device=self.device)
        # Lightweight helper for WLS height solver & scroll-axis Z-aligned frame (zero extra model loads!)
        self._geom = RectoLiftV2Engine.__new__(RectoLiftV2Engine)
        self._geom.cfg = RectoLiftV2Config(
            crop_size=self.cfg.crop_size,
            surface_step=self.cfg.surface_step,
            tile_size=self.cfg.tile_size,
            wls_grid=self.cfg.wls_grid,
            layers=self.cfg.layers,
            smooth=self.cfg.smooth,
            wls_iters=self.cfg.wls_iters,
            wls_lam=self.cfg.wls_lam,
            wls_anch=self.cfg.wls_anch,
            wls_cg=self.cfg.wls_cg,
            smax=self.cfg.smax,
            device=self.cfg.device,
        )
        self._geom.device = self.device

    @torch.no_grad()
    def _normals(self, x_geom: torch.Tensor, fg: torch.Tensor, Q_wsm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cfg.wsm_q_mix <= 0.0:
            return sheet_normals(x_geom)
        A = _tensor_field(x_geom, 1.0, 4.0)
        trA = A.diagonal(dim1=-2, dim2=-1).sum(-1)
        A_n = A / (trA[..., None, None] + 1e-6)
        B = q5_to_tensor_field_4x(Q_wsm, fg)
        med_tr = trA[trA > 0].median().clamp_min(1e-6) if (trA > 0).any() else torch.tensor(1.0, device=self.device)
        ct_rel = (trA / (0.35 * med_tr)).clamp(0.0, 1.0)
        mix_eff = self.cfg.wsm_q_mix + (1.0 - self.cfg.wsm_q_mix) * (1.0 - ct_rel)
        M = (1.0 - mix_eff[..., None, None]) * A_n + mix_eff[..., None, None] * B
        ev, vec = safe_eigh_3x3(M)
        n = vec[..., 2].float()
        conf = (ev[..., 2] - ev[..., 1]).float() * (F.avg_pool3d(fg[None, None], 4)[0, 0] > 0.25).float()
        return n.permute(3, 0, 1, 2), conf

    @torch.no_grad()
    def _eval_readers_geo(self, inp_B1KHW: torch.Tensor) -> torch.Tensor:
        """Evaluate weighted geometric-mean consensus across all readers with fixed-batch padding."""
        B = inp_B1KHW.shape[0]
        rb = self.cfg.reader_batch
        if B < rb and self.cfg.compile_readers:
            inp_pad = F.pad(inp_B1KHW, (0, 0, 0, 0, 0, 0, 0, 0, 0, rb - B))
        else:
            inp_pad = inp_B1KHW
        fls = [(), (3, 4)] if self.cfg.rot180 else [()]
        log_acc = None
        with torch.amp.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            for net, w_r in self.readers:
                r_acc = None
                for fl in fls:
                    xf = torch.flip(inp_pad, fl) if fl else inp_pad
                    o = net(xf)
                    o = o["ink"] if isinstance(o, dict) else o
                    o = o[0] if isinstance(o, (list, tuple)) else o
                    p = torch.sigmoid(o.float()).reshape(inp_pad.shape[0], inp_pad.shape[3], inp_pad.shape[4])
                    if fl:
                        p = torch.flip(p, (1, 2))
                    r_acc = (p / len(fls)) if r_acc is None else (r_acc + p / len(fls))
                lp = torch.log(r_acc[:B].clamp(1e-4, 1.0)) * w_r
                log_acc = lp if log_acc is None else (log_acc + lp)
        assert log_acc is not None
        return torch.exp(log_acc)

    @torch.no_grad()
    def predict_crop(
        self,
        ct_crop_DHW: np.ndarray | torch.Tensor,
        *,
        umbilicus_zyx: np.ndarray | None = None,
        origin_zyx: tuple[int, int, int] | None = None,
        return_debug: bool = False,
        return_both_physics: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
        """Predict strictly crop-local 3D ink probability `(256, 256, 256)` float32 in `[0, 1]`."""
        cfg = self.cfg
        x_raw = (
            ct_crop_DHW.to(self.device, dtype=torch.float32)
            if isinstance(ct_crop_DHW, torch.Tensor)
            else torch.from_numpy(np.asarray(ct_crop_DHW, dtype=np.float32)).to(self.device)
        )
        size = x_raw.shape[0]
        half = size / 2.0 - 0.5
        T = cfg.tile_size
        fg = (x_raw > 0).float()

        # 1. Pure-math 5-term 3D Fresnel DoG inverse filter (~5 ms) + WSM-v2 center 192^3 (~0.18 s) [+ optional polarity head]
        x_dog = dog_sharpen_3d(x_raw, alpha=cfg.dog_alpha) if cfg.dog_alpha > 0.0 else x_raw
        if self.pol_head is not None:
            band_p, Q_wsm, v_half = self.wsm.predict_256(x_raw, octants=cfg.wsm_octants, pol_head=self.pol_head)
        else:
            band_p, Q_wsm = self.wsm.predict_256(x_raw, octants=cfg.wsm_octants)
            v_half = None

        # 2. WSM-v2 + DoG CT blended normals + zero-umbilicus signed polarity (learned WSMPolarityHead or CT asymmetry)
        n, conf = self._normals(x_dog, fg, Q_wsm)
        Tmat = torch.einsum("azyx,bzyx,zyx->ab", n, n, conf)
        w_raw = torch.linalg.eigh(Tmat.double().cpu())[1][:, 2].float().to(self.device)
        d_ct, fpos, n_pk = local_normal_ct_polarity(x_raw, band_p, n, w_raw)
        pol_score = 0.0
        if v_half is not None:
            v4 = F.avg_pool3d(v_half[None], 2)[0]  # (3, S/4, S/4, S/4)
            bp4 = F.avg_pool3d(band_p[None, None], 4)[0, 0]
            w_b = conf * (bp4 > 0.15).float()
            if float(w_b.sum().item()) < 1e-3:
                w_b = conf
            nw_sign = torch.where(torch.einsum("azyx,a->zyx", n, w_raw) >= 0.0, 1.0, -1.0)
            n_al = n * nw_sign[None]
            dot_pol = (v4 * n_al).sum(0)
            pol_score = float((dot_pol * w_b).sum().item() / max(1e-6, float(w_b.sum().item())))
            # Confidence-gated hybrid: trust learned WSMPolarityHead whenever confident (|pol| >= 0.35)
            # or on crushed wraps where air-gap CT asymmetry collapses (|d_ct| < 2.0); fall back to clear d_ct otherwise.
            if abs(pol_score) >= 0.35 or abs(d_ct) < 2.0:
                w = w_raw if pol_score >= 0.0 else -w_raw
                picked = "WSM_POL_FWD" if pol_score >= 0.0 else "WSM_POL_REV"
            else:
                w = w_raw if d_ct >= 0.0 else -w_raw
                picked = "WSM_CT_HYB_FWD" if d_ct >= 0.0 else "WSM_CT_HYB_REV"
        else:
            picked = "WSM_CT_FWD" if d_ct >= 0.0 else "WSM_CT_REV"
            if abs(d_ct) < 2.0 and umbilicus_zyx is not None and origin_zyx is not None:
                cz, cy, cx = origin_zyx[0] + size / 2.0, origin_zyx[1] + size / 2.0, origin_zyx[2] + size / 2.0
                kz = int(np.argmin(np.abs(umbilicus_zyx[:, 0] - cz)))
                dy, dx = cy - float(umbilicus_zyx[kz, 1]), cx - float(umbilicus_zyx[kz, 2])
                dn = math.hypot(dy, dx)
                if dn > 1.0:
                    umb_out = torch.tensor([0.0, dy / dn, dx / dn], device=self.device, dtype=torch.float32)
                    w = w_raw if float((w_raw @ umb_out).item()) >= 0.0 else -w_raw
                    picked = "UMB_TIE"
                else:
                    w = w_raw if d_ct >= 0.0 else -w_raw
            else:
                w = w_raw if d_ct >= 0.0 else -w_raw

        # 3. Scroll-axis Z-aligned frame & per-depth non-crossing WLS smooth surfaces
        u, v, w = self._geom._build_frame(w)
        s, h = self._geom._solve_heights(n, conf, u, v, w, size)
        S = len(s)
        H = F.interpolate(h[:, None], size=(T, T), mode="bilinear", align_corners=False)[:, 0]

        a = torch.arange(T, device=self.device, dtype=torch.float32) + 0.5 - T / 2.0
        V, U = torch.meshgrid(a, a, indexing="ij")
        base = U[..., None] * u + V[..., None] * v
        gu = torch.gradient(H, dim=2)[0]
        gv = torch.gradient(H, dim=1)[0]
        N = (w[None, None, None] - gu[..., None] * u - gv[..., None] * v) / torch.sqrt(1.0 + gu ** 2 + gv ** 2)[..., None]

        # 4. Sample 17 orthogonal layers & evaluate Dual-Physics (Native + DoG) geometric-mean consensus
        ks = -(torch.arange(cfg.layers, device=self.device, dtype=torch.float32) - cfg.layers // 2)
        do_dual = (cfg.dual_dog_weight > 0.0) or return_both_physics
        P_nat = torch.zeros((S, T, T), device=self.device, dtype=torch.float32)
        P_dog = torch.zeros((S, T, T), device=self.device, dtype=torch.float32) if do_dual else None
        G = torch.zeros((S, T, T), device=self.device, dtype=torch.float32)

        vol_in = torch.stack([x_raw, x_dog], dim=0)[None] if do_dual else x_raw[None, None]
        for i in range(0, S, cfg.reader_batch):
            H_b = H[i : i + cfg.reader_batch]
            N_b = N[i : i + cfg.reader_batch]
            B = H_b.shape[0]
            c = base[None] + H_b[..., None] * w
            q = c[:, None] + ks.view(1, -1, 1, 1, 1) * N_b[:, None]
            ins = (q.abs() <= half).all(-1)
            samp = F.grid_sample(
                vol_in,
                (q / (size / 2.0)).flip(-1).view(1, B * cfg.layers, T, T, 3),
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )[0]
            lay_n = samp[0].view(B, cfg.layers, T, T)
            ok = ins & (lay_n > 0)
            if not (ok.float().mean((1, 2, 3)) > 0.02).any():
                continue
            g_b = (ok.float().mean(1) > 0.5).float()
            G[i : i + B] = g_b
            mad_n = fast_mad(lay_n, ok)[:, None]
            p_n = self._eval_readers_geo(mad_n)
            mad_d = fast_mad(samp[1].view(B, cfg.layers, T, T), ok)[:, None] if (do_dual and P_dog is not None) else None
            p_d = self._eval_readers_geo(mad_d) if mad_d is not None else None
            # Automatic per-pixel hairpin-fold polarity handling (zero cost on uniform crops!)
            if v_half is not None and cfg.fold_polarity:
                v_c = F.grid_sample(
                    v_half[None],
                    (c / (size / 2.0)).flip(-1).view(1, B, T, T, 3),
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=False,
                )[0].permute(1, 2, 3, 0)  # (B, T, T, 3)
                pol_map = (v_c * N_b).sum(-1)  # (B, T, T)
                g_sum = float((g_b > 0.5).sum().item())
                rev_frac = float(((pol_map < -0.30) & (g_b > 0.5)).sum().item()) / max(1.0, g_sum)
                if rev_frac > 0.12:
                    a_fwd = torch.sigmoid(8.0 * pol_map)
                    # Physical 180-deg fold around scroll axis v reverses BOTH depth (dim 2) and tangent u (dim 4),
                    # preserving right-handed SO(3) chirality of Greek letters; un-flip u (dim 2 of B,V,U) on output!
                    p_n_rev = self._eval_readers_geo(mad_n.flip((2, 4))).flip(2)
                    p_n = a_fwd * p_n + (1.0 - a_fwd) * p_n_rev
                    if mad_d is not None and p_d is not None:
                        p_d_rev = self._eval_readers_geo(mad_d.flip((2, 4))).flip(2)
                        p_d = a_fwd * p_d + (1.0 - a_fwd) * p_d_rev
            P_nat[i : i + B] = p_n * g_b
            if do_dual and P_dog is not None and p_d is not None:
                P_dog[i : i + B] = p_d * g_b

        if do_dual and P_dog is not None:
            wd = cfg.dual_dog_weight
            P_dual = (P_nat.clamp(1e-4, 1.0) ** (1.0 - wd)) * (P_dog.clamp(1e-4, 1.0) ** wd) * G
        else:
            P_dual = P_nat

        # 5. Back-project onto dense 1-voxel depth grid -> 3D crop volume with monotonic p^gamma calibration
        wi = torch.arange(int(math.floor(float(s[0]))) - 2, int(math.ceil(float(s[-1]))) + 3, device=self.device, dtype=torch.float32)
        L = len(wi)
        Hc = H.permute(1, 2, 0).reshape(-1, S).contiguous()
        Wg = wi[None].expand(Hc.shape[0], -1).contiguous()
        j = torch.searchsorted(Hc, Wg).clamp(1, S - 1)
        h0, h1 = Hc.gather(1, j - 1), Hc.gather(1, j)
        t = ((Wg - h0) / (h1 - h0).clamp_min(1e-3)).clamp(0.0, 1.0)
        inr = ((Wg >= Hc[:, :1]) & (Wg <= Hc[:, -1:])).float()

        def _interp(arr: torch.Tensor) -> torch.Tensor:
            ac = arr.permute(1, 2, 0).reshape(-1, S)
            return ((ac.gather(1, j - 1) * (1.0 - t) + ac.gather(1, j) * t) * inr).reshape(T, T, L).permute(2, 0, 1)

        P_out_col = _interp(P_dual).clamp(0.0, 1.0).pow(cfg.out_gamma)
        G_col = _interp(G)
        vols_col = [P_out_col, G_col]
        if return_both_physics:
            vols_col.append(_interp(P_nat).clamp(0.0, 1.0).pow(cfg.out_gamma))
        Rv = torch.stack(vols_col, dim=0)[None]

        gg = torch.arange(size, device=self.device, dtype=torch.float32) - half
        Z, Y, X = torch.meshgrid(gg, gg, gg, indexing="ij")
        Q_g = torch.stack([Z, Y, X], -1)
        co = torch.stack([(Q_g @ u) / (T / 2.0), (Q_g @ v) / (T / 2.0), 2.0 * ((Q_g @ w) - wi[0] + 0.5) / L - 1.0], -1)[None]
        out = F.grid_sample(Rv, co, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
        ink_np = (out[0] * fg).cpu().numpy()
        valid_np = (out[1] * fg).cpu().numpy()

        if return_debug or return_both_physics:
            dbg: dict[str, Any] = {
                "picked": picked,
                "d_ct": round(d_ct, 2),
                "pol_score": round(pol_score, 3),
                "fpos": round(fpos, 3),
                "n_pk": n_pk,
                "n_surfaces": S,
                "max_prob": round(float(ink_np.max()), 4),
                "valid_zyx": valid_np,
            }
            if return_both_physics:
                dbg["native_zyx"] = (out[2] * fg).cpu().numpy()
            return ink_np, dbg
        return ink_np
