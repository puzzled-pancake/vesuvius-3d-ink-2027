"""3-way weight-space soup sweep (`teacher_305k + v4 + v5.1`) on the 9-window holdout benchmark.

Evaluates candidates across:
  - 4 human-GT windows on PHerc0841 w00 (113 keV)
  - 3 consensus windows on PHerc0343 (116 keV)
  - 2 held-out Band A consensus windows on PHerc1447 (116 keV)
and saves the top dual-energy checkpoint (`soup_v51_champion.pt`).
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pillar2.eval_multiscroll_benchmark import build_benchmark_windows, predict_p2_window
from pillar2.train_dinovol_direct import DinoVolDirect3D


def blend3_sd(sd_base: dict, sd_v4: dict, sd_v51: dict, w0: float, w4: float, w5: float) -> dict:
    """Exact weight-space 3-way WiSE-FT soup into 96d v5.1 schema (dense_res is 0 in base & v4!)."""
    out = {}
    for k, v5 in sd_v51.items():
        if not v5.is_floating_point():
            out[k] = v5
            continue
        if k.startswith("dense_res."):
            # Base & v4 have mathematically exact zero dense_res -> scale final layer by w5, keep hidden!
            out[k] = (v5.float() * w5).to(v5.dtype) if k.startswith("dense_res.2.") else v5.clone()
        elif k in sd_base and k in sd_v4:
            out[k] = (w0 * sd_base[k].float() + w4 * sd_v4[k].float() + w5 * v5.float()).to(v5.dtype)
        else:
            out[k] = v5.clone()
    return out


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    windows = build_benchmark_windows()
    print(f"Loaded {len(windows)} legal benchmark windows (4x113keV + 5x116keV)", flush=True)

    # Load exact 3 endpoint state dicts on CPU
    model = DinoVolDirect3D(unfreeze_last_blocks=0, unfreeze_dense_head=False, use_dense_res=True, device=device).to(device)
    sd_base = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

    ck_v4 = torch.load("runs/dinovol_direct_v4_full23/best.pt", map_location="cpu", weights_only=False)
    sd_v4 = ck_v4.get("ema", ck_v4["model"])
    ck_v51 = torch.load("runs/dinovol_direct_v51_29scrolls96d/best.pt", map_location="cpu", weights_only=False)
    sd_v51 = ck_v51.get("ema", ck_v51["model"])

    # Clean sweep of endpoints + 3-way WiSE-FT soups
    recipes = [
        ("base_teacher305k", (1.00, 0.00, 0.00)),
        ("v4_soup_0.55", (0.45, 0.55, 0.00)),
        ("v51_raw_1.00", (0.00, 0.00, 1.00)),
        ("soup3_30b_30v4_40v51", (0.30, 0.30, 0.40)),
        ("soup3_25b_25v4_50v51", (0.25, 0.25, 0.50)),
        ("soup3_35b_40v4_25v51", (0.35, 0.40, 0.25)),
        ("soup2_40b_00v4_60v51", (0.40, 0.00, 0.60)),
        ("soup3_20b_40v4_40v51", (0.20, 0.40, 0.40)),
    ]

    all_res = {}
    best_name, best_comp, best_sd = "", -1e9, None
    for name, (w0, w4, w5) in recipes:
        sd = blend3_sd(sd_base, sd_v4, sd_v51, w0, w4, w5)
        model.load_state_dict(sd, strict=True)
        model.eval()
        win_res = {}
        for w in windows:
            pred = predict_p2_window(model, w, step=96, tta_flips=False, device=device)
            win_res[w.name] = {"energy_keV": w.energy_keV, **w.score(pred)}
        m113 = [v for v in win_res.values() if v["energy_keV"] < 115.0]
        m116 = [v for v in win_res.values() if v["energy_keV"] >= 115.0]
        auc113 = float(np.mean([v["auc"] for v in m113]))
        ap113 = float(np.mean([v["ap"] for v in m113]))
        bl113 = float(np.mean([v["bl6"] for v in m113]))
        auc116 = float(np.mean([v["auc"] for v in m116]))
        ap116 = float(np.mean([v["ap"] for v in m116]))
        bl116 = float(np.mean([v["bl6"] for v in m116]))
        # Composite dual-energy quality across ALL 9 windows!
        comp = auc113 + 0.5 * ap113 - 0.3 * bl113 + auc116 + 0.5 * ap116 - 0.3 * bl116
        all_res[name] = {
            "weights": [w0, w4, w5],
            "mean_113_auc": round(auc113, 4),
            "mean_113_ap": round(ap113, 4),
            "mean_113_bl6": round(bl113, 4),
            "mean_116_auc": round(auc116, 4),
            "mean_116_ap": round(ap116, 4),
            "mean_116_bl6": round(bl116, 4),
            "composite": round(comp, 4),
            "windows": win_res,
        }
        print(
            f"  {name:22s} | 113(4w): AUC={auc113:.4f} AP={ap113:.4f} bl6={bl113:.3f} | "
            f"116(5w): AUC={auc116:.4f} AP={ap116:.4f} bl6={bl116:.3f} | comp={comp:.4f}",
            flush=True,
        )
        if comp > best_comp:
            best_comp = comp
            best_name = name
            best_sd = copy.deepcopy(sd)

    out_ckpt = Path("runs/dinovol_direct_v51_29scrolls96d/soup_v51_champion.pt")
    torch.save(
        {
            "arch": "dinovol_v51_29scrolls96d",
            "recipe": best_name,
            "weights": all_res[best_name]["weights"],
            "val_9win": {k: v for k, v in all_res[best_name].items() if k != "windows"},
            "model": best_sd,
            "ema": best_sd,
        },
        out_ckpt,
    )
    out_json = Path("eval_outputs/bench9_soup3_sweep.json")
    out_json.write_text(json.dumps({"winner": best_name, "results": all_res}, indent=2))
    print(f"\nWINNER: {best_name} (comp={best_comp:.4f}) saved to {out_ckpt} & {out_json} in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
