# Third-Party Code, Weights, and Evaluation Data Attribution

RectoLift-3D v2.6 builds directly on open-source work from the Vesuvius Challenge community. Upstream MIT copyright notices are included in [LICENSE](LICENSE).

## Code

- **Yupeng Tang (`yupengtang/vesuvius-3d-ink`)** - MIT License, Copyright (c) 2026 Yupeng Tang
  - Per-depth non-crossing thin-plate WLS surface stack, 3D structure-tensor normals, scroll-axis Z-aligned `(u, v, w)` frame, batched GPU `fast_mad`, and `0 / 180` deg tile averaging in `rectolift3d/engine_v2.py` are adapted from `ink3d_lift.py`.
- **Vesuvius Scroll 2x Upscaler Contributors (`JasonW25/Scroll-Super-Resolution`)** - MIT License, Copyright (c) 2026 Vesuvius Scroll 2x Upscaler Contributors
  - Pure-math 5-term separable 3D DoG high-pass filter coefficients (`DOG_SIGMAS`, `DOG_COEFS`) in `rectolift3d/wsm_voronoi.py` (no learned weights loaded in `v2.6`).
- **ScrollPrize (`ScrollPrize/villa`)** - MIT License, Copyright (c) 2024 ScrollPrize Contributors
  - `vesuvius` ink-detection model loader, Zarr/tifxyz I/O, `AtlasV9Model` architecture, and pure-PyTorch `Normalize` fallback in `rectolift3d/wsm_voronoi.py`.

## Model Weights

Exact SHA-256 hashes for all 5 default `v2.6` weight files are pinned in [weights_sha256.json](weights_sha256.json).

| Component | Source | License / Status | Training Scrolls & Audit |
| :--- | :--- | :--- | :--- |
| **Winding Surface Model v2 (`WSM-v2`)** | `scrollprize/winding_surface_model_v2` (`wsm_v2_ckpt_025000.pt`) | Official `scrollprize` HF release (2026-12-15; no HF card/license) | Geometry only, zero ink labels. Training scroll list is not embedded in the checkpoint; upstream `villa` `certify_wrap_ids.py:53-55` enforces `z < 2/3 * z_max`. Not yet listed by name next to DINOVOL/ATLAS-15k in `34_prizes.md`; checking with organizers for Jan 10. |
| **WSM Signed-Normal Polarity Head (`WSMPolarityHead v1`)** | Trained in this repo (`rectolift3d/train_wsm_polarity_head.py`, `wsm_polarity_head_v1.pt`, 699,747 params) | MIT | Audited: trained on 4 non-GP scrolls (`PHerc0009B`, `PHerc0139`, `PHerc0814`, `PHercParis4`), validated only on `PHerc0306B` (exact 1,390-cube bboxes in `data/wsm_polarity_training_regions.csv`); zero ink labels. |
| **Rectina m6 & m4** | `evilaliv3/rectina` (`m6/ckpt_020000.pth`, `m4/ckpt_020000.pth`) | MIT | Audited from embedded `config.datasets`: 8 non-GP scrolls (`0009B`, `0139`, `0172`, `0343P`, `0500P2`, `0814`, `1667`, `Paris4`). `PHerc0343P` is a separate scan from `PHerc0343`. Zero GP or eval overlap. |
| **Argus v3** | `ruiconte/argus-v3` (`argus-v3.pth`) | MIT | Audited from embedded `config.datasets`: same 8 non-GP scrolls (`0009B`, `0139`, `0172`, `0343P`, `0500P2`, `0814`, `1667`, `Paris4`). Zero GP or eval overlap. |
| **Surface m7** *(legacy `v1.0` mode only; unused in `v2.6`)* | `scrollprize/surface_m7_nnunet` | Apache-2.0 | Official surface segmentation model (zero ink labels). |

## Evaluation Data

- **PHerc0841 (3 sheets, 3,870,143 human-labelled px):** Official Vesuvius Challenge open data (`20260918` ink labels and supervision masks; Villa PR #2877). 2D-on-official-mesh `Argus-v3` scores from the [`ruiconte/argus-v3`](https://huggingface.co/ruiconte/argus-v3) model card (`0.924 / 0.837 / 0.855`, mean `0.872`).
- **PHerc1447 (windings `w058` & `w060`, `z = 11000 to 14500`, below reserved `z = 16198`):** `YoussefMoNader/ink-8um-pherc1447-surfaces` (CC BY-NC 4.0). 2D-on-official-mesh `Argus-v3` scores from `ruiconte/argus-v3` (`0.860 / 0.791`, mean `0.826`).
- **PHerc0846A (7 compressed/folded sheets, 280,000 human-labelled pts):** `jeff-j-chen/HercUeNet` (MIT) and tile extraction protocol from `ToukoUrsin/ink3d` (MIT).
- **PHerc0800, PHerc0125 blank/mineral controls & GP-13 reserved smoke tests:** Official Vesuvius Challenge open data volumes.
