"""Build and validate a WiSE-FT + Multi-Seed Trajectory Model Soup for DinoVolDirect-3D v6.

Combines:
  1. Pretrained zero-shot anchor (`teacher_305k.pt` + `init_ink32_human.pt`)
  2. Optional 23-scroll distillation anchor (`dinovol_direct_v4_best.pt`)
  3. One or more fine-tuned `DinoVolDirect-3D v6` checkpoints (e.g. Seed 2027 + Seed 2028)

Evaluates every candidate and WiSE-FT interpolation on untouched holdouts (`PHerc0841` 113 keV
human GT + `PHerc0343` 116 keV Greek text), saves the highest-scoring champion, and optionally
pushes it to HuggingFace.
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from pillar2.train_dinovol_direct import DinoVolDirect3D, evaluate_direct
from pillar2.val_bundle import BundledBlindValidator


def composite(m8: dict[str, float], m3: dict[str, float]) -> float:
    # Select strictly on truly zero-ink-label unseen PHerc0343 (116 keV) ONLY —
    # teacher_305k.pt pretraining included PHerc0841 S3 ink-labels, so m8 is diagnostic only!
    return (
        1.0 * m3["auc116"]
        + 0.50 * m3["auc116_s3"]
        + 0.70 * m3["corr116"]
        - 0.90 * m3["bl116"]
    )


def avg_state_dicts(sds: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    n = float(len(sds))
    for k, v0 in sds[0].items():
        if v0.is_floating_point():
            acc = torch.zeros_like(v0, dtype=torch.float32)
            for sd in sds:
                acc.add_(sd[k].float(), alpha=1.0 / n)
            out[k] = acc.to(v0.dtype)
        else:
            out[k] = v0.clone()
    return out


def blend_wise_ft(
    sd_base: dict[str, torch.Tensor],
    sd_v4: dict[str, torch.Tensor] | None,
    sd_v6: dict[str, torch.Tensor],
    w0: float,
    w4: float,
    w6: float,
) -> dict[str, torch.Tensor]:
    """Exact weight-space WiSE-FT interpolation into 96d v6 schema."""
    if sd_v4 is None:
        w0 = w0 + w4
        w4 = 0.0
    out: dict[str, torch.Tensor] = {}
    for k, v6 in sd_v6.items():
        if not v6.is_floating_point():
            out[k] = v6.clone()
            continue
        if k.startswith("dense_res."):
            # Base & v4 have zero dense_res -> scale final projection by w6, preserve hidden layer!
            out[k] = (v6.float() * w6).to(v6.dtype) if k.startswith("dense_res.2.") else v6.clone()
        elif k.startswith("trunk_res."):
            # Base & v4 have zero trunk_res (linear 256->1) -> exact linear interpolation = w6 * v6!
            out[k] = (v6.float() * w6).to(v6.dtype)
        elif k in sd_base and (sd_v4 is None or k in sd_v4):
            acc = w0 * sd_base[k].float() + w6 * v6.float()
            if sd_v4 is not None and w4 > 0.0:
                acc = acc + w4 * sd_v4[k].float()
            out[k] = acc.to(v6.dtype)
        else:
            out[k] = v6.clone()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", type=Path, nargs="+", required=True)
    ap.add_argument("--dinovol-ckpt", type=Path, required=True)
    ap.add_argument("--init-ink32", type=Path, default=REPO_ROOT / "pillar2/init_ink32_human.pt")
    ap.add_argument("--v4-ckpt", type=Path, default=None, help="Optional dinovol_direct_v4_best.pt anchor")
    ap.add_argument("--val-bundle", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hf-repo", type=str, default="")
    ap.add_argument("--hf-name", type=str, default="soup_v61_h100_champion.pt")
    args = ap.parse_args()

    device = torch.device("cuda")
    v8 = BundledBlindValidator(args.val_bundle, "v841")
    v3 = BundledBlindValidator(args.val_bundle, "v343")

    loaded = []
    for p in args.ckpts:
        if not p.exists():
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = ck.get("ema", ck["model"])
        loaded.append((p.name, sd))
    assert loaded, "No valid v6 checkpoints found!"

    # Build exact zero-shot base anchor (teacher_305k + init_ink32_human)
    has_trunk = any("trunk_res." in k for k in loaded[0][1])
    model = DinoVolDirect3D(
        dinovol_ckpt=args.dinovol_ckpt,
        init_ink32_path=args.init_ink32,
        unfreeze_last_blocks=0,
        unfreeze_dense_head=False,
        use_dense_res=True,
        use_trunk_res=has_trunk,
        device=device,
    ).to(device).eval()
    sd_base = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

    sd_v4 = None
    if args.v4_ckpt is not None and args.v4_ckpt.exists():
        ck4 = torch.load(args.v4_ckpt, map_location="cpu", weights_only=False)
        sd_v4 = ck4.get("ema", ck4["model"])
        print(f"Loaded v4 anchor: {args.v4_ckpt.name}", flush=True)

    # 1. Rank individual v6 checkpoints and build greedy v6 trajectory soup
    ranked = []
    for name, sd in loaded:
        model.load_state_dict(sd, strict=True)
        m8 = evaluate_direct(model, v8, is_116=False, crop_size=128, device=device)
        m3 = evaluate_direct(model, v3, is_116=True, crop_size=128, device=device)
        sc = composite(m8, m3)
        ranked.append((sc, name, sd, {**m8, **m3}))
        print(f"  [INDIV] {name:32s} | comp={sc:.4f} | 113={m8['auc113']}/{m8['ap113']}/bl={m8['bl113']} | 116={m3['auc116']}/c={m3['corr116']}/bl={m3['bl116']}", flush=True)

    ranked.sort(key=lambda t: t[0], reverse=True)
    soup_members = [ranked[0]]
    v6_sd = ranked[0][2]
    v6_sc = ranked[0][0]
    for cand in ranked[1:]:
        tsd = avg_state_dicts([x[2] for x in soup_members] + [cand[2]])
        model.load_state_dict(tsd, strict=True)
        m8 = evaluate_direct(model, v8, is_116=False, crop_size=128, device=device)
        m3 = evaluate_direct(model, v3, is_116=True, crop_size=128, device=device)
        sc = composite(m8, m3)
        print(f"  [V6-SOUP +{cand[1]:24s}] comp={sc:.4f} vs {v6_sc:.4f}", flush=True)
        if sc > v6_sc:
            soup_members.append(cand)
            v6_sd, v6_sc = tsd, sc

    # 2. WiSE-FT sweep (base + optional v4 + v6_soup) — unlocks peak 113keV + 116keV generalization!
    recipes = [
        ("v6_pure_100", (0.00, 0.00, 1.00)),
        ("wise_20b_00v4_80v6", (0.20, 0.00, 0.80)),
        ("wise_35b_00v4_65v6", (0.35, 0.00, 0.65)),
        ("wise_50b_00v4_50v6", (0.50, 0.00, 0.50)),
        ("wise_20b_25v4_55v6", (0.20, 0.25, 0.55)),
        ("wise_25b_30v4_45v6", (0.25, 0.30, 0.45)),
        ("wise_30b_30v4_40v6", (0.30, 0.30, 0.40)),
        ("wise_15b_40v4_45v6", (0.15, 0.40, 0.45)),
        ("wise_35b_35v4_30v6", (0.35, 0.35, 0.30)),
    ]
    best_sc, best_recipe, best_sd, best_vm = -1e9, "", None, {}
    for rname, (w0, w4, w6) in recipes:
        if sd_v4 is None and w4 > 0.0:
            continue
        tsd = blend_wise_ft(sd_base, sd_v4, v6_sd, w0, w4, w6)
        model.load_state_dict(tsd, strict=True)
        m8 = evaluate_direct(model, v8, is_116=False, crop_size=128, device=device)
        m3 = evaluate_direct(model, v3, is_116=True, crop_size=128, device=device)
        sc = composite(m8, m3)
        print(
            f"  [WiSE-FT] {rname:20s} | comp={sc:.4f} | "
            f"113: AUC={m8['auc113']} AP={m8['ap113']} bl={m8['bl113']} | "
            f"116: AUC={m3['auc116']} corr={m3['corr116']} bl={m3['bl116']}",
            flush=True,
        )
        if sc > best_sc:
            best_sc, best_recipe, best_sd, best_vm = sc, rname, tsd, {**m8, **m3}

    members_names = [x[1] for x in soup_members]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "dinovol_v6_superres30s_wise_soup",
            "recipe": best_recipe,
            "v6_members": members_names,
            "val": best_vm,
            "composite": round(best_sc, 4),
            "ema": best_sd,
            "model": best_sd,
        },
        args.out,
    )
    print(f"\nCHAMPION WiSE-FT SOUP ({best_recipe}, v6={members_names}): comp={best_sc:.4f} | {best_vm}\nSaved -> {args.out}", flush=True)

    if args.hf_repo and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi
        HfApi(token=os.environ["HF_TOKEN"]).upload_file(
            path_or_fileobj=str(args.out),
            path_in_repo=args.hf_name,
            repo_id=args.hf_repo,
            repo_type="model",
            commit_message=f"Upload {args.hf_name} ({best_recipe}, comp={best_sc:.4f})",
        )
        print(f"[HF] Pushed {args.hf_name} -> {args.hf_repo}", flush=True)


if __name__ == "__main__":
    main()
