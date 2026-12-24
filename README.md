# Vesuvius Challenge 3D Ink Detection

![Clean-room CLI inference on PHerc0343, PHerc0841, and PHerc0211](docs/proof_3scroll_cli.png)

Crop-local 3D ink detection directly on raw 8–9.6 µm Herculaneum scroll CT volumes, built for the [Vesuvius Challenge 3D Ink Detection Prize](https://scrollprize.org/prizes#3d-ink-detection-prize).

The pipeline takes only an OME-Zarr CT volume (and an optional umbilicus centerline) and outputs a uint8 3D ink probability Zarr volume. It does not use any external segmentation or surface meshes, never exchanges information across crop boundaries, and runs with fixed weights, fixed settings, and a fixed random seed (`2027`) across all scroll energies (`113 keV / 9.36 µm`, `116 keV / 8.64 µm`, and unseen scan resolutions).

## How it works

Every prediction happens strictly inside a single cubic crop capped at `<= 2.500 mm`:
`S = min(256, int(2500 / voxel_size_um) // 16 * 16)` (defaults to `240` if voxel spacing is missing). Across overlapping crops, the only combination step is standard 3D Hann weighted averaging (Exception 2).

Inside each crop, two complementary branches run and fuse in the same local frame:

1. **RectoLift-3D (`rectolift3d/engine.py`)**
   - Predicts local recto sheet probabilities with `scrollprize/surface_m7_nnunet`.
   - Rotates the crop to the dominant local sheet normal (structure tensor of `surface_m7`) and flattens parallel curved wraps using 3-pass, 3-band R-windowed Neumann-BC 2D-FFT Poisson integration (`max_shift = 48` voxels, invertible via fixed-point unwarping).
   - Locks recto-vs-verso depth polarity directly from CT intensity asymmetry across local `surface_m7` peaks (`d_CT = mean(CT[r+2..4] - CT[r-4..-2])`), matching the `papyrus -> air` slice order expected by 2.5D readers without needing an umbilicus. Falls back to a coarse stride-8 probe if `|d_CT| < 3.0`.
   - Runs a dense stride-2 17-slice sweep (`depth_shift_eval = (-1, +1)`) with `ruiconte/argus-v3`, `domenicor046/reader-v4`, and `domenicor046/reader-v3`, gated by a soft recto tolerance and papyrus occupancy mask.

2. **DinoVolDirect-3D (`pillar2/train_dinovol_v51.py`, `pillar2/soup_and_select_v51.py`)**
   - Fine-tunes `scrollprize/dinovol_ps8_9.6um_101626` (`PointDenseHead` + last 6 ViT blocks) directly with sparse 3D point supervision and a 96-dim residual head (`ink_32d` initialized from human labels + zero-initialized `dense_64d -> 32 -> 1` residual MLP).
   - Trained across 29 legal scrolls (313 true-mesh 113/116 keV cubes, 209 interior bottom-2/3 distillation cubes, and 189 human STOS L2 cubes) with air-gap-only (`d = +-6.5`, `CT < 68`) paired margin loss and L2-SP anchoring to `teacher_305k.pt`.
   - Final weights (`soup_v51_champion.pt`) are a 3-way weight-space average (`0.30 teacher_305k + 0.30 v4 + 0.40 v5.1`). At inference, exact stride-1 dense readout runs on overlapping `128^3` sub-crops strictly inside the current `<= 2.5 mm` crop.

3. **In-crop 1D normal-ray fusion (`rectolift3d/engine.py`)**
   - Rotates and warps the DinoVolDirect-3D prediction into the same flattened `(R, Z, T)` frame inside the crop.
   - Applies intra-wrap 1D normal-ray self-peak-locking (`kernel = (9, 1, 1)`, `p2_cal * ratio^1.45`) with zero tangential reach to suppress off-sheet bleed without dropping ink inside `surface_m7` delamination gaps.
   - Blends both branches (`w1 = 0.05 + 0.40 * c_sheet`), then unwarps and rotates back to `(Z, Y, X)`.

4. **Streaming Zarr output (`infer_3d_ink.py`)**
   - Processes `1024x1024` Y-X macro-columns with a Z-rolling float32 ring buffer written directly to `chunks=(128, 128, 128)` uint8 Zarr, keeping RAM under 4 GB even on full top-1/3 scroll volumes.
   - Uses `vc_reader` when installed and falls back automatically to pure-Python `zarr` + `fsspec` + `pillar2/dinovol_loader.py` on standard Python 3.10–3.14 GPU environments (including Google Colab).

## Validation results

All metrics below are blind 3D predictions with zero mesh input, zero umbilicus, and no test-time augmentation.

### Dual-energy crop-local holdout benchmark

| Method | 113 keV `PHerc0841 w00` (Human GT) | 116 keV `PHerc0343` (Greek text) |
|---|---|---|
| Official `stos-25.57m` 3D baseline | AUC 0.5523, AP 0.3438 | — |
| *2.5D Oracle `argus-v3` (with hand-traced mesh)* | *AUC 0.9184, AP 0.7702* | *Reference* |
| RectoLift-3D only | AUC 0.7425 (s3 0.7710), AP 0.5996, bl6 0.132 | AUC 0.9919, corr 0.887, bl6 0.053 |
| DinoVolDirect-3D only (in-crop) | AUC 0.9227, AP 0.8487, bl6 0.201 | AUC 0.8822 (s3 0.8888), corr 0.607, bl6 0.246 |
| **Combined crop-local ensemble** | **AUC 0.8779 (s3 0.8822), AP 0.8257, bl6 0.122** | **AUC 0.9586, corr 0.787, bl6 0.101** |

### End-to-end CLI `.zarr` checks (`infer_3d_ink.py`, `step=160`, `seed=2027`)

- **Physical `<= 2.500 mm` cap:** verified across `8.64 µm` (`256 = 2.212 mm`), `9.366 µm` (`256 = 2.398 mm`), `9.77 µm` (`240 = 2.345 mm`), `10.0 µm` (`240 = 2.400 mm`), `12.0 µm` (`208 = 2.496 mm`), and missing spacing metadata (`240`).
- **Determinism & zero-C++ parity:** repeated subprocess runs agree within `max_u8_diff <= 1`; pure-Python fallback (`vc_reader` disabled) matches `vc_reader` within `max_u8_diff <= 1` (`30.8 s` for a `256^3` crop on RTX 5060 Ti).
- **Never-seen 116 keV `PHerc0343` (`1536x512` strip):** `AUC_s3 = 0.9291`, `corr = 0.7422`, `bl6 = 0.0976`.
- **Never-seen 113 keV `PHerc0841 w00` (`1024x512` human GT strip):** `AUC_s3 = 0.8887`, `AP_s3 = 0.7529`, `bl6 = 0.1129`.
- **Zero-overlap 113 keV `PHerc0211 lines123` (`1536x768` multi-line strip):** `AUC_s3 = 0.8325`, `corr = 0.5503`, `bl6 = 0.0208` (CT polarity lock improved AUC from `0.6984` to `0.8325` and cut runtime by 25%).

### 9-window multi-scroll holdout (DinoVolDirect-3D standalone)

Evaluated across 4 human-GT windows on `PHerc0841 w00` (113 keV), 3 consensus windows on `PHerc0343` (116 keV), and 2 held-out Band A windows on `PHerc1447` (`z = 3016..6964`, 116 keV):

| Checkpoint | 113 keV mean (4w) | `0841 w0 / w1 / w3` | 116 keV mean (5w) | `0343 w0 / w1` | `1447A w1` | Composite |
|---|---:|---|---:|---|---:|---:|
| `base_teacher305k` | 0.9105 / 0.7408 | 0.920 / 0.928 / 0.965 | 0.6728 / 0.3323 | 0.805 / 0.831 | 0.595 | 1.9861 |
| `v4_soup_0.55` | 0.8891 / 0.6965 | 0.912 / 0.943 / 0.957 | 0.7689 / 0.5215 | 0.886 / 0.970 | 0.717 | 2.1427 |
| `v5.1_raw` | 0.8066 / 0.5141 | 0.890 / 0.858 / 0.892 | 0.7971 / 0.6010 | 0.835 / 0.994 | 0.897 (bl6 0.080) | 2.0239 |
| **`soup_v51_champion.pt`** | **0.8714 / 0.6605** | **0.910 / 0.925 / 0.951** | **0.7973 / 0.5805** | **0.888 / 0.986** | **0.811 (bl6 0.171)** | **2.1631** |

## Data provenance & compliance

`verify_zero_leakage.py` audits all 877 training cubes against `scroll_registry.json` (`training_provenance_report.json`: **0 violations**):

- **189 human-labeled STOS L2 cubes** across 6 non-reserved scrolls (`PHerc1667`, `PHerc0139`, `PHercParis4`, `PHerc0814`, `PHerc0009B`, `PHerc0500P2`).
- **375 bottom-2/3 distillation cubes** across 23 native 113 and 116 keV scrolls (`z1 <= safe_train_z_max < reserved_z_min`, at least 256 voxels below every reserved top-1/3 boundary).
- **313 true-mesh cubes** (`160` on `PHerc1447` Band B `8000 <= z <= 15900`, well below `reserved_z_min = 16198`, plus `153` on non-reserved `PHerc0814`).
- **Pretrained weights:** `scrollprize/dinovol_ps8_9.6um_101626`, `scrollprize/surface_m7_nnunet` (Apache-2.0), `domenicor046/reader-v3` and `domenicor046/reader-v4` (MIT), and `ruiconte/argus-v3` (MIT, trained only on `0139, 1667, Paris4, 0814, 0009B, 0343P, 0500P2, 0172` — zero overlap with the 13 `grand-prize-2027` scrolls).
- **Weights & training datasets:** hosted on HuggingFace at [`Ooze1317/vesuvius-3d-ink-2027`](https://huggingface.co/Ooze1317/vesuvius-3d-ink-2027) (MIT) and [`Ooze1317/vesuvius-3d-ink-2027-data`](https://huggingface.co/Ooze1317/vesuvius-3d-ink-2027-data) (CC-BY-NC 4.0).
- **Fixed seed:** `2027`
- **Preferred viewing slab thickness:** `3` voxels (`d = -1, 0, +1`)

## Setup & inference

Works on any Linux GPU machine or Google Colab (Python 3.10–3.14, no C++ build required):

```bash
git clone --depth 1 https://github.com/ScrollPrize/villa.git ../villa
pip install -r requirements.txt

python -c "
from huggingface_hub import hf_hub_download, snapshot_download
hf_hub_download('Ooze1317/vesuvius-3d-ink-2027', 'soup_v51_champion.pt', local_dir='checkpoints')
hf_hub_download('scrollprize/dinovol_ps8_9.6um_101626', 'teacher_305k.pt', local_dir='checkpoints/dinovol_ps8_9.6um')
snapshot_download('scrollprize/surface_m7_nnunet', local_dir='checkpoints/surface_m7')
hf_hub_download('ruiconte/argus-v3', 'argus-v3.pth', local_dir='checkpoints/readers')
hf_hub_download('domenicor046/reader-v4', 'reader-v4.pth', local_dir='checkpoints/readers')
hf_hub_download('domenicor046/reader-v3', 'reader-v3.pth', local_dir='checkpoints/readers')
"

PYTHONPATH=".:../villa/vesuvius/src:../villa/dinovol" \
VESUVIUS_CKPT_DIR="$(pwd)/checkpoints" \
python -u infer_3d_ink.py \
  --volume <OME_ZARR_URL_OR_PATH> \
  --z-range <Z0> <Z1> \
  --mode ensemble \
  --dinovol-ckpt checkpoints/soup_v51_champion.pt \
  --step 128 \
  --tile-yx 1024 \
  --seed 2027 \
  --umbilicus <OPTIONAL_UMBILICUS_JSON> \
  --out output_3d_ink.zarr
```

For a quick cloud check on a T4 or L4 GPU (~5 minutes), see [colab/verify_trackA_colab.ipynb](colab/verify_trackA_colab.ipynb).

## License

Code and trained model weights are released under the [MIT License](LICENSE). Custom training datasets are released under CC-BY-NC 4.0.
