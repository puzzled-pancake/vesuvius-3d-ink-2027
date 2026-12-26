# RectoLift-3D (v2.6)

Crop-local 3D ink detection directly on raw 8 to 9.6 um Herculaneum scroll CT volumes, built for the [Vesuvius Challenge 3D Ink Detection Prize](https://scrollprize.org/prizes#3d-ink-detection-prize).

Given an OME-Zarr CT volume, `infer_3d_ink.py` streams out a `uint8` multiscale OME-Zarr (`0` full-res judged volume; `1` and `2` max-pooled pyramid for VC3D/Neuroglancer). It runs on a single 16 GB GPU in under 8 GB host RAM at `--tile-yx 1024` (under 4 GB at `--tile-yx 512`), or on 6 to 8 GB GPUs with `--reader-batch 4 --no-compile`. No external segmentation, mesh, or umbilicus centerline is used at inference, no data crosses crop boundaries, and the same weights, settings, and fixed seed (`2027`) run on every scroll.

The four auditable checkpoints in `v2.6` (`rectina-m6`, `rectina-m4`, `argus-v3`, and `WSMPolarityHead v1`) are MIT-licensed and checked from embedded metadata for zero overlap with all 13 Grand Prize scrolls and our evaluation scrolls (`PHerc0841`, `PHerc1447`, `PHerc0846A`, `PHerc0343`). Surface orientation uses `scrollprize/winding_surface_model_v2` (official `scrollprize` HF release from 2026-12-15, geometry only, zero ink labels; see [THIRD_PARTY.md](THIRD_PARTY.md)).

![RectoLift-3D v2.6 before/after ablations and mesh-free vs 2D-on-mesh comparison](docs/before_after_v26.png)

## How it works

Everything runs inside one cubic crop capped at `<= 2.500 mm`:
`S = min(256, int(2500 / voxel_size_um) // 32 * 32)` (`256 = 2.212 mm` at `8.640 um`, `256 = 2.397 mm` at `9.362 um`). If voxel spacing metadata is missing, the CLI exits with an error unless `--voxel-size-um` is given. Across overlapping crops, the only combining step is 3D Gaussian weighted averaging (`sigma = 48`, masked by each crop's inside-surface validity, Exception 2).

Inside each crop (`rectolift3d/engine_v25.py`):

1. **Surface normals (WSM-v2 + 3D DoG structure tensor):** Runs one center `192^3` pass of `scrollprize/winding_surface_model_v2` (~0.18 s) to get the sheet orientation tensor `Q` and recto band probability, then blends `Q` with the 3D structure tensor of a 5-band separable 3D DoG high-pass filtered CT volume (pure math, ~5 ms, coefficients from `JasonW25/Scroll-Super-Resolution`, no learned weights).
2. **Signed polarity without an umbilicus (`WSMPolarityHead`):** Checking `CT(+3) - CT(-3)` across the sheet works on open wraps, but breaks or flips on compressed scrolls (62 to 73% of crops flipped on parts of `PHerc0846A`, and `|d_CT| < 2` on 5 of 13 GP crops). We added a 700k-param 3D head (`rectolift3d/wsm_polarity_head.py`, <6 ms on frozen `WSM-v2` features) trained on 4 non-GP scrolls with synthetic air-gap-crush augmentation and no ink labels (exact 1,390-cube bboxes in [data/wsm_polarity_training_regions.csv](data/wsm_polarity_training_regions.csv)). We trust `WSMPolarityHead` when `|pol_score| >= 0.35` or `|d_CT| < 2.0`, and fall back to clear `d_CT` otherwise. On tight folds where more than 12% of a surface reverses polarity (`pol_map < -0.30`), the engine runs a right-handed `SO(3)` reversed pass (flipping depth `K` and tangent `U`, then un-flipping `U` so letters are not mirrored) and blends across the crease.
3. **Full-cube WLS surface stack (`smax = 120`):** Uses Yupeng Tang's MIT `ink3d_lift.py` per-depth thin-plate WLS solver (`step = 4`) in a scroll-axis Z-aligned `(u, v, w)` frame, raising `smax` from `96` to `120` (`128 - 8`, the 17-slice limit in a `256^3` cube). At `smax = 96`, corners left `1.07%` uncovered holes at `step = 128` (`2.25%` at `step = 160`); raising it to `120` brings uncovered pixels to `0.00%`.
4. **Native + 3D DoG reader blend:** Runs three MIT 2.5D readers (`rectina-m6^0.35 * rectina-m4^0.25 * argus-v3^0.40`, `0 / 180` deg averaged) on both raw CT (`0.70`) and the 3D DoG view (`0.30`). This drops false positives on blank papyrus (`PHerc0800`) and mineral glare (`PHerc0125`) compared to raw CT alone, with a small drop (~0.15 to 0.4 pp) in human-GT AUC.
5. **Output scaling (`p^3.0`):** Because these readers were trained with label smoothing, blank papyrus sits around `0.25 to 0.30`. Applying `p^3.0` before `uint8` quantization pushes the blank floor down (`0.28^3 = 0.022`) without changing AUROC or matched-recall FPR (`FPR@TPR`). The downside is that real strokes also get compressed into `u8 = 25 to 120` (see Limitations).

## Benchmarks

All runs below use `RectoLift-3D v2.6` (`--mode v26`, `seed = 2027`, no mesh, no umbilicus, `4.85 s/crop` on one RTX 5060 Ti 16 GB). `PHerc0841` (`1,087` crops) and `PHerc0846A` (`420` crops) ran at `step = 128`; `PHerc1447` (`998` active crops) ran at `step = 160` to save eval time (the CLI defaults to `--step 128`). Human-labelled ground truth (`5,923,193` px/pts) is kept separate from 2D reference renders (`PHerc0343`).

### 1. Human-labelled ground truth (5.92M px/pts) and blank controls

For reference, we include **2D `Argus-v3` run on official hand-traced meshes** from the [`ruiconte/argus-v3`](https://huggingface.co/ruiconte/argus-v3) model card. Without any mesh input, `v2.6` comes in slightly above that 2D-on-mesh floor on `PHerc0841` (`0.881` vs `0.872` 3-sheet mean) and matches it on `PHerc1447` (`0.824` Dual / `0.828` Native vs `0.826` 2-sheet mean).

| Benchmark | Human GT | 2D `Argus-v3` *(official mesh)* | **`v2.6` Dual-DoG30** *(default, mesh-free)* | **`v2.6` Native** (`--dual-dog-weight 0`) | Per-sheet `AUC_s3` & localization |
|---|---:|---:|---:|---:|---|
| **`PHerc0841` (3 full sheets, 113 keV, `step=128`)** | 3,870,143 px | 0.872 *(0.924 / 0.837 / 0.855)* | **0.8814** mean / **0.8898** pooled (`AP = 0.753`, `FPR@70% = 12.11%`) | **0.8823** mean / **0.8913** pooled (`AP = 0.758`, `FPR@70% = 11.62%`) | `w00 = 0.9272`, `s2 = 0.8529`, `s3 = 0.8641`; `bl6 = 0.074`, `loc6 = 1.42`, `loc8 = 1.77` |
| **`PHerc1447` (`w058 + w060`, 116 keV, `z < 14500`, `step=160`)** | 1,773,050 px | 0.826 *(0.860 / 0.791)* | **0.8237** mean / **0.8261** pooled (`AP = 0.676`, `FPR@70% = 21.17%`) | **0.8277** mean / **0.8299** pooled (`AP = 0.689`, `FPR@70% = 20.85%`) | `w058 = 0.8588` (`loc8 = 2.53`), `w060 = 0.7885` (`loc8 = 2.08`); `bl6 = 0.035`, `loc6 = 1.65` |
| **`PHerc0846A` (7 compressed sheets, 113 keV, `step=128`)** | 280,000 pts | - | **0.7230** 7-sheet mean (`AP = 0.548`, `bl6 = 0.023`, `loc6 = 1.38`) | **0.7190** 7-sheet mean (`AP = 0.544`, `loc6 = 1.46`, `loc8 = 1.91`) | `+5.53 pp` over `v2.5` (`d_CT` only: `0.6677`), no umbilicus |
| **`PHerc0800` blank (`p^3 > 0.35`, raw `> 0.705`)** | 3 crops | - | **0.023%** (`> 0.50 = 0.001%`, `p99.5 = 0.158`) | 0.471% (`p99.5 = 0.336`) | 20x lower same-scale blank tail vs Native-`p^3` (`p99.5` 2.1x lower; Dual also reduces `fg` ~30%) |
| **`PHerc0125` mineral (`p^3 > 0.35`)** | 2 crops | - | **0.276%** (`> 0.50 = 0.000%`, `p99.5 = 0.314`) | 2.099% (`p99.5 = 0.490`) | 7.6x lower same-scale mineral tail vs Native-`p^3` |

*Note on community numbers:* Published results on overlapping datasets (for example `yupengtang/vesuvius-3d-ink`, single-reader `argus-v3` with a CT umbilicus, reporting `0.8818` on a 965k-px `PHerc0841` sample and `0.8183` on `PHerc1447`) use different reader counts, umbilicus setups, and eval masks, so differences under ~1 pp are within protocol noise.

#### Compressed `PHerc0846A` per-sheet ablation (`v2.5` `d_CT` vs `v2.6` `WSMPolarityHead`)

| `PHerc0846A` sheet | `v2.5` (`d_CT` only) `AUC_s3` | **`v2.6` (`WSMPolarityHead`) `AUC_s3`** | Delta |
|---|---:|---:|---:|
| `20260921094413` | 0.5545 | **0.5610** | +0.65 pp |
| `20261012065813` | 0.8088 | **0.8677** (`max9 = 0.8855`) | **+5.89 pp** |
| `20261012065817` | 0.8120 | **0.8513** | **+3.93 pp** |
| `20261012065819` | 0.4829 | **0.5970** | **+11.41 pp** |
| `20261012065821` | 0.5950 | **0.7534** (`AP 0.401 -> 0.617`) | **+15.84 pp** |
| `20261012065823` | 0.6150 | **0.6441** | **+2.91 pp** |
| `20261012073244` | 0.8057 | 0.7862 | -1.95 pp |
| **7-sheet mean** | **0.6677** | **0.7230** (`s5 = 0.7239`) | **+5.53 pp** |

#### Visual plates (human GT vs blind 3D predictions)

*Display note:* The 2D plates below show `s5`-averaged normal slabs (`d = -2..+2`) with per-sheet percentile display stretch (`p2 to p99.6`) for print visibility. Output OME-Zarr files store linear `uint8` values at `s0`.

![Full 3-sheet PHerc0841 v2.6 human-labelled evaluation](docs/pherc0841_3sheets_v26.png)

![Full PHerc1447 w058 and w060 v2.6 human-labelled evaluation](docs/pherc1447_full_v26.png)

### 2. Blind 3D vs 2D reference render (`PHerc0343`, pseudo-GT only)

`PHerc0343` has no public human labels on S3. The `1.77 cm` (`768x2048` at `8.64 um`) strip in the top figure only measures correlation against a 2D `argus-v3 + reader-v4` render on the traced mesh (which shares `argus-v3` with our ensemble, so it is not independent GT). Raising `smax = 96 -> 120` removes the diagonal seam cutouts (`corr = 0.890` Dual-DoG30 / `0.938` Native, `loc8 = 2.77`).

### 3. Inference smoke test on all 13 Grand Prize reserved regions

We ran inference-only on one `256^3` crop in the reserved top third of each of the 13 GP scrolls (`PHerc0125` through `PHerc1545`, `gp13_reserved_v26_final.json`). This checks that inference runs, polarity locks, and blank medians stay low; it is **not** a legibility proof across the full reserved volumes:
- On compressed crops where `d_CT` dropped near zero, `WSMPolarityHead` locked onto signed polarity (`PHerc1218`: `d_CT = +0.18 -> pol = +0.975`; `PHerc0826`: `d_CT = +0.72 -> pol = +0.808`; `PHerc0358`: `d_CT = -1.77 -> pol = -0.521`). Where `pol` was low-confidence (`PHerc0191`: `-0.084`), the hybrid fell back to `d_CT = -5.11` (`WSM_CT_HYB_REV`).
- Blank medians sit at `0.010 to 0.014` across all 13 crops (`> 0.35 = 0.000%` on 10/13 crops; `0.105%` on `PHerc0826`, `0.361%` on `PHerc1218`, `0.930%` on `PHerc0125`).

![All 13 Grand Prize reserved top-1/3 scroll smoke test](docs/gp13_reserved_verification.png)

## Known limitations & work toward Jan 10

- **Slab thickness and neighbor bleed:** Measuring our shipped `sample_pherc0343_v26_ome.zarr` with a 3D Euclidean distance transform gives a median ink thickness of **11.4 voxels (99 um)** (`p90 = 22.8` vox, ~20% of mass within `|d| <= 2`), and scale-invariant `loc6` is `1.42` (`0841`) / `1.65` (`1447`). Tighter single-sheet localization is the main thing we still need to solve before Jan 10.
- **Linear `uint8` brightness (`p^3.0`):** Cubing suppresses the `~0.28` blank floor, but also pushes real `0.45 to 0.75` ink down to `u8 = 23 to 107` (`sample_pherc0343_v26_ome.zarr` has `max_u8 = 160`). Native (`--dual-dog-weight 0`) gives slightly higher human-GT AUC/AP and 30 to 40% brighter foreground strokes than `Dual-DoG30`. We are testing lower gamma (`2.0 to 2.5`) and `SO(3)` chiral background subtraction to keep linear `uint8` strokes bright without raising blank false positives.
- **Fragmentation on 116 keV ink and tight folds:** `PHerc1447 w060` (`0.789`) and fainter parts of `0841` (`M`, `s2` `E`) are still broken up, and tight hairpin folds (`0846A 094413 = 0.561`) cannot be fit well by a single global `(u, v, w)` height field.
- **`WSM-v2` eligibility note:** `scrollprize/winding_surface_model_v2` is an official `scrollprize` HF release (`2026-12-15`, geometry only, zero ink labels, and upstream `villa` `certify_wrap_ids.py:53-55` enforces `z < 2/3 * z_max`), though it is not yet listed by name next to `DINOVOL` and `ATLAS-15k` in `34_prizes.md`. We are checking with organizers for the Jan 10 prize and will swap the geometry backbone if required.

## Compliance, zero-leakage & reproducibility

Two test scripts ship in the repo:

```bash
# 1. Audits all 4 auditable v2.6 checkpoints (rectina m6/m4, argus-v3, wsm_polarity_head_v1)
#    plus the committed 1,390-cube WSMPolarityHead manifest (exits nonzero if weights are missing)
python verify_zero_leakage.py

# 2. Checks <= 2.500 mm crop cap across all 13 GP scrolls + coarse spacings up to 35 um,
#    multi-crop overlapping tiling locality (max_u8_diff == 0), same-input determinism,
#    and OME-Zarr 0/1/2 schema on live CUDA v2.6 weights
python test_compliance.py --gpu-real
```

- **Pinned checksums:** SHA-256 hashes for all 5 downloaded weights are in [weights_sha256.json](weights_sha256.json).
- **Training coordinates:** Exact bboxes for all 1,390 non-GP cubes used to train/validate `WSMPolarityHead v1` (`PHerc0009B`, `0139`, `0814`, `Paris4` train; `0306B` val) are in [data/wsm_polarity_training_regions.csv](data/wsm_polarity_training_regions.csv) and [data/wsm_polarity_head_manifest.json](data/wsm_polarity_head_manifest.json).
- **Credits:** Third-party code, weights, and benchmark sources are listed in [THIRD_PARTY.md](THIRD_PARTY.md) and [LICENSE](LICENSE).

## Quickstart & inference

Pure Python (no C++ or Rust build required; `vc_reader` and Triton fallbacks are in `rectolift3d/wsm_voronoi.py`). Runs on Linux GPUs (6 to 80 GB VRAM) and Google Colab ([colab/verify_trackA_colab.ipynb](colab/verify_trackA_colab.ipynb)):

```bash
git clone --depth 1 https://github.com/ScrollPrize/villa.git ../villa
pip install -r requirements.txt

python -c "
from huggingface_hub import hf_hub_download
hf_hub_download('Ooze1317/vesuvius-3d-ink-2027', 'wsm_polarity_head_v1.pt', local_dir='checkpoints')
hf_hub_download('scrollprize/winding_surface_model_v2', 'wsm_v2_ckpt_025000.pt', local_dir='checkpoints/wsm_v2')
hf_hub_download('evilaliv3/rectina', 'm6/ckpt_020000.pth', local_dir='checkpoints/readers/rectina')
hf_hub_download('evilaliv3/rectina', 'm4/ckpt_020000.pth', local_dir='checkpoints/readers/rectina')
hf_hub_download('ruiconte/argus-v3', 'argus-v3.pth', local_dir='checkpoints/readers')
"

PYTHONPATH=".:../villa/vesuvius/src:../villa/dinovol" \
VESUVIUS_CKPT_DIR="$(pwd)/checkpoints" \
python -u infer_3d_ink.py \
  --volume "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343/volumes/20250521140437-8.640um-1.2m-116keV-masked.zarr/" \
  --bbox 10112 4352 5632 10624 4864 6144 \
  --out sample_pherc0343_v26_ome.zarr \
  --mode v26 --step 128 --seed 2027
```

- **Pre-computed sample OME-Zarr:** Ready to open directly in VC3D/Neuroglancer from `Ooze1317/vesuvius-3d-ink-2027` (`sample_pherc0343_v26_ome.zarr/`).
- **6 to 8 GB VRAM / low-RAM machines:** Add `--reader-batch 4 --no-compile --tile-yx 512` (keeps host RAM under 4 GB).
- **VC3D / Neuroglancer viewing:** Open the `.zarr` directly (`0` full-res judged volume; `1`/`2` max-pooled display levels with micrometer scales). Suggested display window is `0 to 120` (`uint8`) with a 3-voxel slab (`d = -1, 0, +1`).
- **Retraining `WSMPolarityHead` (~55 min on one 16 GB GPU):**
  `python rectolift3d/train_wsm_polarity_head.py --manifest data/wsm_polarity_head_manifest.json --steps 1000`
