# December 2026 Monthly Progress Prize - Submission Notes

- **Form URL:** https://docs.google.com/forms/d/e/1FAIpQLSf79zOCx905RYLP0LnlKZpOrlQfCu1oI7hApFwiQAPDJSwiew/viewform
- **Deadline:** December 31, 2026, 11:59 PM PT
- **Repository:** https://github.com/puzzled-pancake/vesuvius-3d-ink-2027
- **Weights & Sample OME-Zarr:** https://huggingface.co/Ooze1317/vesuvius-3d-ink-2027

## Title
RectoLift-3D v2.6: Zero-Umbilicus Polarity Head and Native/3D-DoG Consensus for Crop-Local 3D Ink Detection

## Summary (for the submission form)
This release shares the code, MIT polarity weights (`wsm_polarity_head_v1.pt`), training-region coordinate CSV, SHA-256 weight manifest, compliance/locality tests, and VC3D/Neuroglancer OME-Zarr CLI for **RectoLift-3D v2.6**, a crop-local (`<= 2.500 mm`), mesh-free, zero-umbilicus 3D ink detection pipeline. It runs at ~4.85 s per `256^3` crop on one 16 GB consumer GPU in under 8 GB host RAM (under 4 GB with `--tile-yx 512`), in pure Python without compiling C++ or Rust extensions. All four auditable checkpoints (`rectina-m6`, `rectina-m4`, `argus-v3`, and `WSMPolarityHead v1`) are MIT-licensed and verified from embedded metadata to have zero overlap with the 13 Grand Prize scrolls or our evaluation scrolls (`PHerc0841`, `PHerc1447`, `PHerc0846A`, `PHerc0343`).

### What is new in v2.6
1. **Zero-umbilicus signed polarity (`WSMPolarityHead v1`, 700k params, <6 ms, MIT):** Scalar CT air-gap asymmetry (`CT(+3) - CT(-3)`) flips backwards on 62 to 73% of crops on compressed wraps (`PHerc0846A`) and drops near zero on 5 of 13 GP reserved crops. We trained a small 3D head on frozen `WSM-v2` features using 4 non-GP scrolls (`PHerc0009B/0139/0814/Paris4`, val on `PHerc0306B`, with synthetic air-gap-crush augmentation and no ink labels; exact 1,390-cube bboxes in `data/wsm_polarity_training_regions.csv`). Combined with a confidence-gated `d_CT` fallback and a right-handed `SO(3)` reversed pass on hairpin folds (flipping depth and tangent `u` so letters stay unmirrored), it raises 7-sheet mean AUC on compressed `PHerc0846A` by **+5.53 pp** (`0.6677 -> 0.7230`, with `+15.84 pp` on `065821` and `+11.41 pp` on `065819`) without an umbilicus.
2. **Native + 3D DoG reader blend:** Running the 3-reader MIT geometric mean (`rectina-m6^0.35 * rectina-m4^0.25 * argus-v3^0.40`) on raw CT (`0.70`) and a pure-math 5-band 3D DoG high-pass view (`0.30`) cuts same-scale `p^3 > 0.35` false positives by **20x** on blank `PHerc0800` (`0.471% -> 0.023%`, `p99.5` `0.336 -> 0.158`) and **7.6x** on mineral-heavy `PHerc0125` (`2.10% -> 0.276%`, `> 0.50 = 0.000%`).
3. **Full-cube seam fix (`smax = 96 -> 120`) and pure-Python portability:** Raising `smax` to `120` (`128 - 8`) removes the 1.07 to 2.25% uncovered corner/seam holes left by `smax = 96` (shown in `docs/before_after_v26.png`). Also added chunked `safe_eigh_3x3` (avoiding CUDA 12.x cuSOLVER crashes) and pure-PyTorch/Z-chunked fallbacks for 6 to 8 GB GPUs.
4. **Compliance and provenance scripts:** `test_compliance.py --gpu-real` checks the `<= 2.500 mm` cap across all 13 GP scrolls plus spacings up to `35 um`, multi-crop overlapping tiling locality (`max_u8_diff == 0`), same-input determinism, and OME-Zarr `0/1/2` output on live CUDA weights. `verify_zero_leakage.py` inspects the 4 auditable checkpoints plus the committed 1,390-cube manifest.

### Human-labelled benchmarks (5.92M px/pts, mesh-free, zero umbilicus)
- **`PHerc0841` (3 full sheets, 3.87M px, 113 keV, `step=128`):** **0.8814** mean / **0.8898** pooled (`AP = 0.753`, `FPR@70% = 12.11%`) Dual-DoG30; **0.8823** mean / **0.8913** pooled (`AP = 0.758`, `FPR@70% = 11.62%`) Native. Slightly above 2D `Argus-v3` on official hand-traced meshes (`0.872` mean on `ruiconte/argus-v3`) with no mesh input.
- **`PHerc1447` (`w058 + w060`, 1.77M px, 116 keV, `z < 14500`, `step=160`):** **0.8237** mean / **0.8261** pooled (`w058 = 0.8588`, `w060 = 0.7885`, `FPR@70% = 21.17%`) Dual-DoG30; **0.8277** mean / **0.8299** pooled (`AP = 0.689`, `FPR@70% = 20.85%`) Native. Matches 2D `Argus-v3` on official meshes (`0.826` mean) with no mesh input.
- **`PHerc0846A` (7 compressed/folded sheets, 280k pts, 113 keV, `step=128`):** **0.7230** 7-sheet mean (`AP = 0.548`, `bl6 = 0.023`), `+5.53 pp` over `v2.5` (`d_CT` only).
- **Known limitations:** The sample `PHerc0343` OME-Zarr has an `11.4`-voxel (`99 um`) median EDT slab thickness (`loc6 = 1.42 to 1.65`), and `p^3.0` compresses real foreground strokes into `u8 = 25 to 120`. Single-sheet depth refocusing and linear `uint8` calibration are our main focus for Jan 10. We are also checking with organizers on explicit `scrollprize/winding_surface_model_v2` eligibility for Jan 10 (geometry only, zero ink labels).
