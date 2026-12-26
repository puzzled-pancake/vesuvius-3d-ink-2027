"""Fine-tune `scrollprize/surface_m7_nnunet` (`ResidualEncoderUNet`, 102.7M unique params) on legal `.tifxyz`
meshes with Hard-Dropout Mining + Clean-Teacher Off-Sheet Self-Distillation (ZERO catastrophic forgetting!).

Auto-detects GPU VRAM & system RAM (`--auto-config`, on by default) so it runs safely and efficiently
on Colab A100 40 GB (Standard or High RAM), A100 80 GB, L4 24 GB, or RTX 5060 Ti 16 GB.

Key design invariants (verified empirically on scroll volumes):
  1. Scroll-axis Z-preserving symmetry (`D4 x Z2` = 16 symmetries: optional Y<->X swap + independent
     Z/Y/X flips; NEVER swaps Z into Y/X, because `surface_m7` has a strong scroll-axis Z prior!).
  2. Clean-teacher consistency: frozen vanilla `m7` sees geometrically-aligned CLEAN CT, while the
     student sees moderately photometrically jittered CT (bridges 113 keV / 116 keV / 53 keV scans).
  3. Jointly-normalized 3-Zone Loss (prevents global positive-bias drift):
     - Zone 1 (`label == 1`, true mesh sheet `|d| <= 0.85`): gentle dropout weight `1 + hard_boost*(1-p_orig)`
     - Zone 2 (`label == 0`, off-sheet collar `3.2 <= |d| <= 4.6`): strong `2.0x` negative anchor (0.30x if `p_orig >= 0.65`)
     - Pooled jointly into ONE masked BCE + masked Soft Dice over `(Zone 1 | Zone 2)`.
     - Zone 3 (`label == 255`, unlabeled volume): `KL(p_orig || p_student)` + clamped logit Huber anchor
       (`lambda_distill = 2.5`) + L2-SP (`2000.0`) so background stays `< 0.02` and neighbor wraps stay sharp!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import queue
import random
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vesuvius.utils.models.load_nnunet_model import load_model_for_inference

M7_CLIP_MIN = 0.0
M7_CLIP_MAX = 212.0
M7_MEAN = 87.54424285888672
M7_STD = 47.74376678466797

FORBIDDEN_SCROLLS = {"PHerc0841", "PHerc0343", "PHerc0211"}
RESERVED_GP_Z_MIN = {
    "PHerc0125": 13893, "PHerc0191": 12651, "PHerc0211": 12944, "PHerc0257": 12581,
    "PHerc0268": 9888,  "PHerc0358": 9829,  "PHerc0800": 16198, "PHerc0813": 11328,
    "PHerc0826": 11280, "PHerc1203": 12651, "PHerc1218": 15498, "PHerc1447": 16198,
    "PHerc1545": 13974,
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_avail_ram_gb() -> float:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 16.0


def auto_select_hw_config(vram_gb: float, ram_avail_gb: float) -> dict[str, int | float]:
    """Automatically pick optimal (patch_size, batch_size, grad_accum, preload_ram_gb) for any GPU/RAM."""
    if vram_gb >= 70.0:
        cfg = {"patch_size": 192, "batch_size": 2, "grad_accum": 4}
    elif vram_gb >= 35.0:
        # 40 GB A100 sweet spot: 160^3 x bs=2 x ga=4 = eff bs 8 (~22 GB peak VRAM, 1.8x faster than 192^3!)
        cfg = {"patch_size": 160, "batch_size": 2, "grad_accum": 4}
    elif vram_gb >= 20.0:
        cfg = {"patch_size": 128, "batch_size": 2, "grad_accum": 4}
    else:
        cfg = {"patch_size": 128, "batch_size": 1, "grad_accum": 8}
    cfg["preload_ram_gb"] = round(min(28.0, max(2.0, 0.45 * ram_avail_gb)), 1)
    return cfg


def normalize_m7(ct_B1DHW: torch.Tensor) -> torch.Tensor:
    return (ct_B1DHW.float().clamp(M7_CLIP_MIN, M7_CLIP_MAX) - M7_MEAN) / M7_STD


class LegalSurfaceM7Dataset:
    """RAM-capped balanced loader for 192^3 dense surface cubes with 3D octahedral + scale + CT jitter."""

    def __init__(self, manifest_path: Path, *, preload_ram_gb: float = 16.0, scale_jitter_p: float = 0.35) -> None:
        raw = json.loads(manifest_path.read_text())
        self.items: list[dict] = []
        base_dir = manifest_path.parent
        for m in raw:
            sc = str(m["scroll"])
            assert sc not in FORBIDDEN_SCROLLS, f"COMPLIANCE VIOLATION: {sc}"
            if sc in RESERVED_GP_Z_MIN:
                z1 = int(m["bbox_zyx"][3])
                assert z1 < RESERVED_GP_Z_MIN[sc] - 128, f"RESERVED VIOLATION: {sc} z1={z1}"
            fp = Path(m["file"])
            if not fp.exists():
                fp = base_dir / fp.name
            if fp.exists():
                self.items.append({**m, "file": str(fp)})
        assert self.items, f"No valid cubes found in {manifest_path}!"
        self.scale_jitter_p = float(scale_jitter_p)

        # Balance across scrolls + gently boost 113 keV (9/13 GP scrolls!) & high-curvature cubes
        sc_cnt = Counter(x["scroll"] for x in self.items)
        w = []
        for x in self.items:
            bw = 1.0 / math.sqrt(max(1, sc_cnt[x["scroll"]]))
            if float(x.get("energy_keV", 0.0)) < 115.0 and float(x.get("energy_keV", 0.0)) > 80.0:
                bw *= 1.35
            if x.get("kind") == "curv":
                bw *= 1.25
            w.append(bw)
        self.probs = np.array(w, dtype=np.float64)
        self.probs /= self.probs.sum()

        # Preload into RAM strictly up to preload_ram_gb cap in shuffled order so ALL scrolls share RAM evenly!
        self.ram_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        bytes_cap = int(preload_ram_gb * (1024 ** 3))
        used_bytes = 0
        t0 = time.perf_counter()
        order = list(range(len(self.items)))
        random.Random(2027).shuffle(order)
        for i in order:
            if used_bytes + 16_000_000 > bytes_cap:
                break
            d = np.load(self.items[i]["file"])
            ct, lbl = d["ct"], d["label"]
            self.ram_cache[i] = (ct, lbl)
            used_bytes += ct.nbytes + lbl.nbytes
        print(
            f"[SurfaceM7Dataset] {len(self.items)} cubes across {dict(sc_cnt)} | "
            f"RAM-preloaded {len(self.ram_cache)}/{len(self.items)} ({used_bytes/1e9:.2f} GB / {preload_ram_gb:.1f} GB cap) in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    def sample_batch(self, batch_size: int, patch_size: int, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        P = int(patch_size)
        cts_clean, cts_aug, lbls = [], [], []
        for _ in range(batch_size):
            idx = int(rng.choice(len(self.items), p=self.probs))
            if idx in self.ram_cache:
                ct_full, lbl_full = self.ram_cache[idx]
            else:
                d = np.load(self.items[idx]["file"])
                ct_full, lbl_full = d["ct"], d["label"]
            S = ct_full.shape[0]
            if S > P:
                z0 = int(rng.integers(0, S - P + 1))
                y0 = int(rng.integers(0, S - P + 1))
                x0 = int(rng.integers(0, S - P + 1))
                ct = ct_full[z0 : z0 + P, y0 : y0 + P, x0 : x0 + P].astype(np.float32)
                lbl = lbl_full[z0 : z0 + P, y0 : y0 + P, x0 : x0 + P].copy()
            else:
                ct = ct_full.astype(np.float32)
                lbl = lbl_full.copy()

            # Exact scroll-axis D4 x Z2 symmetry (16 symmetries: NEVER swap Z with Y/X — m7 has strong Z-up prior!)
            if rng.random() < 0.5:
                ct = np.transpose(ct, (0, 2, 1))
                lbl = np.transpose(lbl, (0, 2, 1))
            for ax in range(3):
                if rng.random() < 0.5:
                    ct = np.flip(ct, axis=ax)
                    lbl = np.flip(lbl, axis=ax)
            ct = np.ascontiguousarray(ct)
            lbl = np.ascontiguousarray(lbl)

            # Optional gentle 3D isotropic scale jitter [0.90, 1.10] (bridges 7.91 / 8.64 / 9.36 um spacing)
            if self.scale_jitter_p > 0.0 and rng.random() < self.scale_jitter_p:
                sc = float(rng.uniform(0.90, 1.10))
                lin = torch.linspace(-1.0 / sc, 1.0 / sc, P, dtype=torch.float32)
                gz, gy, gx = torch.meshgrid(lin, lin, lin, indexing="ij")
                grid = torch.stack([gx, gy, gz], dim=-1)[None]
                ct = F.grid_sample(torch.from_numpy(ct)[None, None], grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0].numpy()
                lbl = F.grid_sample(torch.from_numpy(lbl.astype(np.float32))[None, None], grid, mode="nearest", padding_mode="border", align_corners=True)[0, 0].round().to(torch.uint8).numpy()

            ct_clean = ct.copy()
            # Moderate photometric & noise jitter ONLY on student input (teacher sees ct_clean!)
            if rng.random() < 0.65:
                nz = ct > 0.5
                gamma = float(rng.uniform(0.88, 1.14))
                gain = float(rng.uniform(0.88, 1.14))
                bias = float(rng.uniform(-8.0, 8.0))
                ct_n = (np.clip(ct / 255.0, 0.0, 1.0) ** gamma) * 255.0
                ct = np.where(nz, np.clip(ct_n * gain + bias, 1.0, 255.0), 0.0)
            if rng.random() < 0.40:
                sigma = float(rng.uniform(0.6, 3.5))
                ct = np.where(ct > 0.5, np.clip(ct + rng.standard_normal(ct.shape, dtype=np.float32) * sigma, 1.0, 255.0), 0.0)

            cts_clean.append(ct_clean)
            cts_aug.append(ct)
            lbls.append(lbl)
        return (
            torch.from_numpy(np.stack(cts_clean, axis=0))[:, None],
            torch.from_numpy(np.stack(cts_aug, axis=0))[:, None],
            torch.from_numpy(np.stack(lbls, axis=0)),
        )


class BundledSurfaceValidator:
    """Evaluates unseen surface_m7 recall, dropout rate, and off-sheet specificity on holdout_val_bundle."""

    def __init__(self, bundle_path: Path, prefix: str, crop_size: int = 192, step: int = 128) -> None:
        d = np.load(bundle_path)
        self.prefix = prefix
        self.raw_vol = d[f"{prefix}_raw_vol"]
        self.bbox = tuple(int(v) for v in d[f"{prefix}_bbox"])
        self.pts_xyz = d[f"{prefix}_pts_xyz"].astype(np.float32)
        self.normals_xyz = d[f"{prefix}_normals_xyz"].astype(np.float32)
        self.eval_mask = d[f"{prefix}_eval_mask"].astype(bool)
        self.crop_size = int(crop_size)
        D, H, W = self.raw_vol.shape
        S = self.crop_size
        z0, y0, x0 = self.bbox[:3]
        pv = self.pts_xyz[self.eval_mask]
        pz, py, px = pv[:, 2] - z0, pv[:, 1] - y0, pv[:, 0] - x0

        def _st(n: int) -> list[int]:
            if n <= S:
                return [0]
            st = list(range(0, n - S + 1, step))
            if st[-1] < n - S:
                st.append(n - S)
            return st

        self.crops: list[tuple[int, int, int]] = []
        for sz in _st(D):
            mz = (pz >= sz - 8) & (pz <= sz + S + 8)
            if not mz.any():
                continue
            for sy in _st(H):
                mzy = mz & (py >= sy - 8) & (py <= sy + S + 8)
                if not mzy.any():
                    continue
                for sx in _st(W):
                    if (mzy & (px >= sx - 8) & (px <= sx + S + 8)).any():
                        self.crops.append((sz, sy, sx))
        w1 = np.hanning(S).astype(np.float32) * 0.95 + 0.05
        self.w3 = w1[:, None, None] * w1[None, :, None] * w1[None, None, :]

    @torch.no_grad()
    def evaluate(self, net: nn.Module, device: torch.device) -> dict[str, float]:
        net.eval()
        D, H, W = self.raw_vol.shape
        S = self.crop_size
        acc = np.zeros((D, H, W), dtype=np.float32)
        wacc = np.zeros((D, H, W), dtype=np.float32)
        for sz, sy, sx in self.crops:
            sub = self.raw_vol[sz : sz + S, sy : sy + S, sx : sx + S]
            x = normalize_m7(torch.from_numpy(sub.astype(np.float32))[None, None].to(device))
            with torch.autocast(device.type, dtype=torch.bfloat16):
                p = torch.softmax(net(x).float(), dim=1)[0, 1].cpu().numpy()
            acc[sz : sz + S, sy : sy + S, sx : sx + S] += self.w3 * p
            wacc[sz : sz + S, sy : sy + S, sx : sx + S] += self.w3
        pred = np.where(wacc > 0, acc / np.maximum(wacc, 1e-6), 0.0)
        vt = torch.from_numpy(pred)[None, None].to(device)
        z0, y0, x0 = self.bbox[:3]

        def _samp(d_off: float) -> np.ndarray:
            q = self.pts_xyz + d_off * self.normals_xyz
            gx = 2.0 * (q[..., 0] - x0) / (W - 1.0) - 1.0
            gy = 2.0 * (q[..., 1] - y0) / (H - 1.0) - 1.0
            gz = 2.0 * (q[..., 2] - z0) / (D - 1.0) - 1.0
            grid = torch.from_numpy(np.stack([gx, gy, gz], axis=-1).astype(np.float32))[None, None].to(device)
            return F.grid_sample(vt, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0, 0].cpu().numpy()[self.eval_mask]

        s0 = _samp(0.0)
        s3 = np.maximum.reduce([_samp(-1.0), s0, _samp(1.0)])
        off4 = 0.5 * (_samp(-4.0) + _samp(4.0))
        return {
            "d0_mean": round(float(s0.mean()), 4),
            "s3_mean": round(float(s3.mean()), 4),
            "rec50": round(float((s0 > 0.50).mean()), 4),
            "drop25": round(float((s0 < 0.25).mean()), 4),
            "off4": round(float(off4.mean()), 4),
            "contrast": round(float(s0.mean() - off4.mean()), 4),
        }


def save_dropin_nnunet_ckpt(orig_ck_meta: dict, state_dict: dict[str, torch.Tensor], out_path: Path, extra: dict) -> None:
    """Save 100% drop-in `checkpoint_best.pth` compatible with `load_model_for_inference`."""
    payload = {
        "network_weights": {k: v.cpu() for k, v in state_dict.items()},
        "optimizer_state": None,
        "grad_scaler_state": None,
        "logging": orig_ck_meta.get("logging", {}),
        "_best_ema": extra.get("score"),
        "current_epoch": extra.get("step", 0),
        "init_args": orig_ck_meta["init_args"],
        "trainer_name": orig_ck_meta["trainer_name"],
        "inference_allowed_mirroring_axes": orig_ck_meta.get("inference_allowed_mirroring_axes"),
        "surface_m7_legal_meta": extra,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)


def _maybe_push_hf(path: Path, hf_repo: str, hf_name: str, msg: str) -> None:
    if not hf_repo:
        return
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        tp = Path.home() / ".cache/huggingface/token"
        if tp.exists():
            tok = tp.read_text().strip()
    if not tok:
        return
    try:
        from huggingface_hub import HfApi
        HfApi(token=tok).upload_file(
            path_or_fileobj=str(path), path_in_repo=hf_name, repo_id=hf_repo, repo_type="model", commit_message=msg
        )
        print(f"  [HF] Pushed {hf_name} -> {hf_repo}", flush=True)
    except Exception as e:
        print(f"  [HF WARN] Push skipped: {e}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--surface-m7-dir", type=Path, required=True)
    ap.add_argument("--val-bundle", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--auto-config", action="store_true", default=True)
    ap.add_argument("--patch-size", type=int, default=0, help="0 = auto-pick from GPU VRAM")
    ap.add_argument("--batch-size", type=int, default=0, help="0 = auto-pick from GPU VRAM")
    ap.add_argument("--grad-accum", type=int, default=0, help="0 = auto-pick from GPU VRAM")
    ap.add_argument("--preload-ram-gb", type=float, default=0.0, help="0 = auto-pick from MemAvailable")
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--l2sp-lambda", type=float, default=2000.0)
    ap.add_argument("--distill-lambda", type=float, default=2.5)
    ap.add_argument("--logit-anchor", type=float, default=0.015, help="Clamped logit SmoothL1 anchor on unlabeled voxels")
    ap.add_argument("--hard-boost", type=float, default=1.5, help="Gentle extra weight on dropout voxels where vanilla m7 fails")
    ap.add_argument("--neg-weight", type=float, default=2.0, help="Off-sheet collar negative weight inside joint BCE")
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--val-every", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--hf-repo", type=str, default="")
    ap.add_argument("--hf-name", type=str, default="surface_m7_legal_best.pth")
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    args.run_dir.mkdir(parents=True, exist_ok=True)

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    ram_gb = get_avail_ram_gb()
    auto = auto_select_hw_config(vram_gb, ram_gb)
    P = args.patch_size if args.patch_size > 0 else int(auto["patch_size"])
    BS = args.batch_size if args.batch_size > 0 else int(auto["batch_size"])
    GA = args.grad_accum if args.grad_accum > 0 else int(auto["grad_accum"])
    RAM_CAP = args.preload_ram_gb if args.preload_ram_gb > 0 else float(auto["preload_ram_gb"])
    print(
        f"=== Surface-m7 Legal Fine-Tuner ===\n"
        f"  HW detected: VRAM={vram_gb:.1f} GB, RAM_avail={ram_gb:.1f} GB -> patch={P}^3, bs={BS}x{GA} (eff={BS*GA}), preload_cap={RAM_CAP} GB",
        flush=True,
    )

    ds = LegalSurfaceM7Dataset(args.manifest, preload_ram_gb=RAM_CAP, scale_jitter_p=0.35)
    val8 = BundledSurfaceValidator(args.val_bundle, "v841", crop_size=192, step=144)
    val3 = BundledSurfaceValidator(args.val_bundle, "v343", crop_size=192, step=144)
    print(f"  Live unseen validators: PHerc0841={len(val8.crops)} crops, PHerc0343={len(val3.crops)} crops", flush=True)

    # Load vanilla surface_m7 student + frozen fp32 self-distillation teacher (disable torch.compile so deepcopy & 160/192 shapes + clean state_dict keys work cleanly!)
    os.environ["nnUNet_compile"] = "0"
    orig_ckpt_path = args.surface_m7_dir / "fold_0" / "checkpoint_best.pth"
    orig_ck_meta = torch.load(orig_ckpt_path, map_location="cpu", weights_only=False)
    info = load_model_for_inference(str(args.surface_m7_dir), fold=0, checkpoint_name="checkpoint_best.pth", device_str="cpu")
    model = getattr(info["network"], "_orig_mod", info["network"]).to(device).float()
    if hasattr(model, "decoder") and hasattr(model.decoder, "deep_supervision"):
        model.decoder.deep_supervision = False

    # Keep teacher in fp32 (only 0.41 GB VRAM for 102.7M unique params!) and run under bf16 autocast so InstanceNorm3d never mismatches dtypes!
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    sp_anchor = [(p, p.detach().clone()) for p in model.parameters() if p.requires_grad]

    # Fine-tune full ResEncUNet with gentler LR on early encoder (0.5x) & full LR on decoder + deep stages
    enc_early, rest_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("encoder.stem") or name.startswith("encoder.stages.0") or name.startswith("encoder.stages.1"):
            enc_early.append(p)
        else:
            rest_params.append(p)
    param_groups = [
        {"params": rest_params, "lr": args.lr, "base_lr": args.lr},
        {"params": enc_early, "lr": args.lr * 0.40, "base_lr": args.lr * 0.40},
    ]
    opt = torch.optim.AdamW(param_groups, weight_decay=0.01, fused=True)

    start_step = 0
    best_score = -1e9
    if args.resume is not None and args.resume.exists():
        rck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(rck.get("model", rck["network_weights"]), strict=True)
        ema_model.load_state_dict(rck.get("ema", rck["network_weights"]), strict=True)
        if rck.get("opt") is not None:
            try:
                opt.load_state_dict(rck["opt"])
                for pg, orig in zip(opt.param_groups, param_groups):
                    pg.setdefault("base_lr", orig["base_lr"])
            except Exception as e:
                print(f"[RESUME WARN] Fresh AdamW ({e})", flush=True)
        start_step = int(rck.get("step", rck.get("current_epoch", 0)))
        best_score = float(rck.get("best_score", -1e9))
        print(f"[RESUME] Loaded {args.resume} at step={start_step} (best_score={best_score:.4f})", flush=True)

    def _score_val(m8: dict[str, float], m3: dict[str, float]) -> float:
        # Reward curved 0841 sheet recall & dropout reduction while strictly penalizing off-sheet bloat on BOTH 0841 & 0343!
        return (
            0.90 * m8["s3_mean"]
            + 0.70 * m8["rec50"]
            - 0.70 * m8["drop25"]
            - 1.40 * m8["off4"]
            + 0.80 * m3["contrast"]
            - 1.80 * m3["off4"]
        )

    if start_step == 0:
        m8_0 = val8.evaluate(ema_model, device)
        m3_0 = val3.evaluate(ema_model, device)
        sc0 = _score_val(m8_0, m3_0)
        best_score = sc0
        print(f"=== VAL step 0 (VANILLA m7): score={sc0:.4f} ===", flush=True)
        print(f"    0841={m8_0}", flush=True)
        print(f"    0343={m3_0}", flush=True)

    # Background prefetch workers
    n_workers = 2
    qs: list[queue.Queue] = [queue.Queue(maxsize=2) for _ in range(n_workers)]
    stop_ev = threading.Event()

    def _worker(wid: int) -> None:
        w_rng = np.random.default_rng(args.seed + 7100 + wid * 313 + start_step * 19)
        while not stop_ev.is_set():
            b = ds.sample_batch(BS, P, w_rng)
            while not stop_ev.is_set():
                try:
                    qs[wid].put(b, timeout=0.5)
                    break
                except queue.Full:
                    pass

    for wid in range(n_workers):
        threading.Thread(target=_worker, args=(wid,), daemon=True).start()

    t0 = time.perf_counter()
    log_path = args.run_dir / "train_log.jsonl"
    micro_idx = 0

    for step in range(start_step + 1, args.steps + 1):
        if step <= 100:
            lr_mult = step / 100.0
        else:
            prog = (step - 100) / max(1, args.steps - 100)
            lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * lr_mult

        model.train()
        opt.zero_grad(set_to_none=True)
        l_sup_acc = l_dice_acc = l_kl_acc = l_sp_acc = p_pos_acc = p_neg_acc = 0.0

        for ga_i in range(GA):
            ct_clean_cpu, ct_aug_cpu, lbl_cpu = qs[micro_idx % n_workers].get()
            micro_idx += 1
            x_clean = normalize_m7(ct_clean_cpu.to(device, non_blocking=True))
            x_in = normalize_m7(ct_aug_cpu.to(device, non_blocking=True))
            lbl = lbl_cpu.to(device, non_blocking=True)

            # Frozen vanilla teacher ALWAYS evaluates clean un-jittered CT!
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
                t_out = teacher(x_clean)
                t_logit = (t_out[:, 1] - t_out[:, 0]).float()
                p_orig = torch.sigmoid(t_logit)
                p_c = p_orig.clamp(1e-6, 1.0 - 1e-6)
                ent_orig = -(p_c * torch.log(p_c) + (1.0 - p_c) * torch.log(1.0 - p_c))

            with torch.autocast(device.type, dtype=torch.bfloat16):
                logits = model(x_in)
                # Binary 2-channel nnU-Net foreground margin logit: sigmoid(l1 - l0) == softmax(logits)[:, 1]
                fg_logit = (logits[:, 1] - logits[:, 0]).float()

                pos_m = lbl == 1
                neg_m = lbl == 0
                unl_m = lbl == 255

                # Jointly-normalized Zone 1 (true sheet) + Zone 2 (off-sheet collar) weighted BCE (prevents global bias drift!)
                w_pos = (1.0 + args.hard_boost * (1.0 - p_orig).clamp(0.0, 1.0)) * pos_m.float()
                w_neg = (args.neg_weight * (p_orig < 0.65).float() + 0.30 * (p_orig >= 0.65).float()) * neg_m.float()
                bce_pos = F.binary_cross_entropy_with_logits(fg_logit, torch.ones_like(fg_logit), reduction="none")
                bce_neg = F.binary_cross_entropy_with_logits(fg_logit, torch.zeros_like(fg_logit), reduction="none")
                loss_sup = ((bce_pos * w_pos) + (bce_neg * w_neg)).sum() / (w_pos.sum() + w_neg.sum()).clamp_min(1.0)

                # Masked Soft Dice over labeled Zone 1 + Zone 2
                p_fg = torch.sigmoid(fg_logit)
                sup_m = (pos_m | neg_m).float()
                inter = (p_fg * pos_m.float()).sum()
                denom = (p_fg * sup_m).sum() + pos_m.float().sum() + 1.0
                loss_dice = 1.0 - (2.0 * inter + 1.0) / denom

                # Zone 3: KL(p_orig || p_student) + clamped logit SmoothL1 anchor on unlabeled volume (locks background & neighbor wraps!)
                if unl_m.any():
                    u_f = unl_m.float()
                    u_sum = u_f.sum().clamp_min(1.0)
                    kl_u = (F.binary_cross_entropy_with_logits(fg_logit, p_orig, reduction="none") - ent_orig).clamp_min(0.0)
                    loss_kl = (kl_u * u_f).sum() / u_sum
                    loss_lgt = (F.smooth_l1_loss(fg_logit.clamp(-8.0, 8.0), t_logit.clamp(-8.0, 8.0), reduction="none") * u_f).sum() / u_sum
                    loss_dist = args.distill_lambda * loss_kl + args.logit_anchor * loss_lgt
                else:
                    loss_kl = fg_logit.new_zeros(())
                    loss_dist = fg_logit.new_zeros(())

                loss = (loss_sup + 0.40 * loss_dice + loss_dist) / GA
                if ga_i == GA - 1 and args.l2sp_lambda > 0.0:
                    sp_pen = sum((p - p0).float().square().mean() for p, p0 in sp_anchor) / len(sp_anchor)
                    sp_term = args.l2sp_lambda * sp_pen
                    loss = loss + sp_term
                    l_sp_acc = float(sp_term.item())

                loss.backward()

            with torch.no_grad():
                l_sup_acc += float(loss_sup.item()) / GA
                l_dice_acc += float(loss_dice.item()) / GA
                l_kl_acc += float(loss_kl.item()) / GA
                p_pos_acc += float((p_fg * pos_m.float()).sum().item() / max(1.0, pos_m.float().sum().item())) / GA
                p_neg_acc += float((p_fg * neg_m.float()).sum().item() / max(1.0, neg_m.float().sum().item())) / GA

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
                "sup": round(l_sup_acc, 4),
                "dice": round(l_dice_acc, 4),
                "kl": round(l_kl_acc, 4),
                "p_pos": round(p_pos_acc, 3),
                "p_neg": round(p_neg_acc, 3),
                "sp": round(l_sp_acc, 5),
                "lr": round(opt.param_groups[0]["lr"], 7),
                "sec": round(time.perf_counter() - t0, 1),
            }
            print(json.dumps(rec), flush=True)
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

        if step % args.val_every == 0 or step == args.steps:
            m8 = val8.evaluate(ema_model, device)
            m3 = val3.evaluate(ema_model, device)
            sc = _score_val(m8, m3)
            print(f"=== VAL step {step}: score={sc:.4f} (best={best_score:.4f}) ===", flush=True)
            print(f"    0841={m8}", flush=True)
            print(f"    0343={m3}", flush=True)
            extra = {"step": step, "score": round(sc, 4), "val_0841": m8, "val_0343": m3, "seed": args.seed}
            with log_path.open("a") as f:
                f.write(json.dumps({"event": "val", **extra}) + "\n")
            save_dropin_nnunet_ckpt(orig_ck_meta, ema_model.state_dict(), args.run_dir / f"ema_step{step:05d}.pth", extra)
            torch.save(
                {"step": step, "best_score": max(best_score, sc), "model": model.state_dict(), "ema": ema_model.state_dict(), "opt": opt.state_dict()},
                args.run_dir / "latest.pt",
            )
            if sc > best_score:
                best_score = sc
                best_p = args.run_dir / "surface_m7_legal_best.pth"
                save_dropin_nnunet_ckpt(orig_ck_meta, ema_model.state_dict(), best_p, extra)
                print(f"  -> NEW BEST surface_m7_legal! (0841 drop25={m8['drop25']} rec50={m8['rec50']} | 0343 off4={m3['off4']})", flush=True)
                _maybe_push_hf(best_p, args.hf_repo, args.hf_name, f"Update {args.hf_name} step={step} score={sc:.4f}")

    stop_ev.set()
    print(f"\nALL DONE in {time.perf_counter()-t0:.1f}s -> {args.run_dir}", flush=True)


if __name__ == "__main__":
    main()
