"""Automated Vesuvius Challenge $150k 3D Ink Detection Prize compliance & locality test suite.

Verifies:
  1. Physical crop-size cap (`S * voxel_size_um <= 2500.0 um`) across all 13 Grand Prize scrolls
     plus coarse/edge spacings (up to 35 um) and rejects placeholder `[1, 1, 1]` metadata scales.
  2. True multi-crop exterior-mutation locality (`step = 128`, overlapping `256^3` crops, ring-buffer
     streaming): mutates ALL voxels outside `[0:256]^3` inside a larger `384^3` / `512^3` volume and
     verifies the interior `[0:128]^3` (touched only by the interior crop) is bit-exact (`max_u8_diff == 0`).
  3. Same-input double-run determinism (`max_u8_diff == 0` under fixed seed `2027`).
  4. Multiscale OME-Zarr (`0`, `1`, `2` max-pooled pyramid) VC3D/Neuroglancer schema compliance.
  5. Optional `--gpu-real` end-to-end locality + determinism proof on live CUDA `RectoLift-3D v2.6`
     (asserting `WSMPolarityHead` is actually loaded, never silently skipped).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
from infer_3d_ink import detect_voxel_size_um, legal_crop_size_for_vox, run_streamed_zarr, set_seed


class _MockCropLocalV26Engine:
    """Fast deterministic CPU stand-in with identical `predict_crop` signature for unit-testing tiling locality."""

    def predict_crop(self, raw_crop: np.ndarray, *, origin_zyx=None, umbilicus_zyx=None, return_debug: bool = False):
        x = raw_crop.astype(np.float32) / 255.0
        mu = float(x.mean())
        p = np.clip((x - 0.5 * mu) ** 2, 0.0, 1.0).astype(np.float32)
        valid = (raw_crop > 0).astype(np.float32)
        if return_debug:
            return p, {"picked": "MOCK", "valid_zyx": valid}
        return p


def test_legal_crop_sizes() -> None:
    reg_p = REPO_ROOT / "scroll_registry.json"
    reg = json.loads(reg_p.read_text())
    gp = [k for k, v in reg.items() if v.get("is_grand_prize_reserved")]
    assert len(gp) == 13, f"Expected 13 GP scrolls, found {len(gp)}"
    for sc in gp:
        tv = next(v for v in reg[sc]["volumes"] if v["id"] == reg[sc]["target_volume_id"])
        vox = float(tv["pixel_size_um"])
        S = legal_crop_size_for_vox(vox, max_crop=256)
        mm = S * vox / 1000.0
        assert mm <= 2.500 + 1e-9, f"{sc}: S={S} at {vox}um -> {mm:.4f}mm > 2.500mm!"
    for vox in (7.91, 8.64, 9.362, 10.0, 12.5, 15.0, 20.0, 25.0, 35.0):
        S = legal_crop_size_for_vox(vox, max_crop=256)
        assert S * vox <= 2500.0 + 1e-6, f"Failed for {vox}um: S={S}"
        assert S % 32 == 0 and 64 <= S <= 256
    assert legal_crop_size_for_vox(None, max_crop=256) == 128
    # Rejects impossible spacing (> 39.06 um where even 64^3 > 2.500 mm)
    raised = False
    try:
        legal_crop_size_for_vox(45.0, max_crop=256)
    except ValueError:
        raised = True
    assert raised, "Expected ValueError for 45.0 um spacing!"
    # Rejects placeholder [1.0, 1.0, 1.0] scale even when units say micrometer
    with tempfile.TemporaryDirectory() as td:
        zp = Path(td) / "placeholder.zarr"
        zp.mkdir()
        (zp / "zarr.json").write_text(json.dumps({
            "attributes": {
                "multiscales": [{
                    "axes": [{"name": "z", "unit": "micrometer"}],
                    "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.0, 1.0]}]}],
                }]
            }
        }))
        assert detect_voxel_size_um(str(zp)) is None, "Placeholder [1,1,1] micrometer scale must be rejected!"
    print("  [PASS] Crop-size cap <= 2.500 mm verified across all 13 GP scrolls + edge spacings up to 35 um + placeholder rejection.")


def test_multicrop_locality_determinism_and_ome_zarr(engine=None, *, vol_side: int = 512) -> None:
    """Multi-crop tiling (`step=128`) locality + same-input double-run determinism + OME-Zarr 0/1/2 test.

    In a `vol_side^3` volume tiled with `crop_size=256, step=128`, crop `(0,0,0)` covers `[0:256]^3`
    while every neighboring crop starts at `>= 128` on at least one axis. Therefore the octant
    `[0:128, 0:128, 0:128]` depends ONLY on voxels in `[0:256]^3` — mutating ALL voxels outside
    `[0:256]^3` across the overlapping multi-crop run must leave `[0:128]^3` bit-exact (`max_u8_diff == 0`).
    """
    rng = np.random.default_rng(2027)
    vol_a = rng.integers(40, 220, size=(vol_side, vol_side, vol_side), dtype=np.uint8)
    vol_b = vol_a.copy()
    mask_in = np.zeros_like(vol_a, dtype=bool)
    mask_in[0:256, 0:256, 0:256] = True
    vol_b[~mask_in] = rng.integers(0, 255, size=int((~mask_in).sum()), dtype=np.uint8)

    eng = engine if engine is not None else _MockCropLocalV26Engine()
    bbox = (0, 0, 0, vol_side, vol_side, vol_side)

    with tempfile.TemporaryDirectory() as td:
        p_a1 = Path(td) / "a1.zarr"
        p_a2 = Path(td) / "a2.zarr"
        p_b = Path(td) / "b.zarr"
        kw = dict(
            mode="v26", crop_size=256, step=128, engine=eng, p2_model=None,
            umbilicus_zyx=None, tta_flips=False, base_w1=1.0, hole_w1=0.0, valley_w1=1.0, valley_damp=0.0,
            tile_yx=256, chunk_size=128, voxel_size_um=9.362,
        )
        set_seed(2027)
        root_a1, st_a1 = run_streamed_zarr(vol_a, bbox, p_a1, **kw)
        set_seed(2027)
        root_a2, _ = run_streamed_zarr(vol_a, bbox, p_a2, **kw)
        set_seed(2027)
        root_b, _ = run_streamed_zarr(vol_b, bbox, p_b, **kw)
        assert st_a1["crops_run"] > 1, f"Expected multi-crop run, got crops_run={st_a1['crops_run']}"

        for lvl, div in (("0", 1), ("1", 2), ("2", 4)):
            arr_a1 = np.asarray(root_a1[lvl])
            arr_a2 = np.asarray(root_a2[lvl])
            arr_b = np.asarray(root_b[lvl])
            exp = (vol_side // div, vol_side // div, vol_side // div)
            assert arr_a1.shape == exp and arr_a1.dtype == np.uint8
            det_diff = int(np.abs(arr_a1.astype(np.int16) - arr_a2.astype(np.int16)).max())
            assert det_diff == 0, f"Non-deterministic output at level {lvl}: max_u8_diff={det_diff}!"
            s_in = 128 // div
            loc_diff = int(np.abs(arr_a1[:s_in, :s_in, :s_in].astype(np.int16) - arr_b[:s_in, :s_in, :s_in].astype(np.int16)).max())
            assert loc_diff == 0, f"Exterior mutation leaked across overlapping crops at level {lvl}: max_u8_diff={loc_diff}!"
        ms = root_a1.attrs["multiscales"]
        assert len(ms) == 1 and len(ms[0]["datasets"]) == 3
        assert ms[0]["axes"][0]["unit"] == "micrometer"
    tag = "REAL GPU RectoLift-3D v2.6" if engine is not None else "MockCropLocalV26Engine"
    print(f"  [PASS] Multi-crop ({st_a1['crops_run']} crops, {vol_side}^3) exterior locality, same-input determinism (`max_u8_diff == 0`), and OME-Zarr 0/1/2 verified ({tag}).")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-real", action="store_true", help="Also run multi-crop locality & determinism test on live CUDA RectoLift-3D v2.6")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile during --gpu-real check")
    args = ap.parse_args()
    print("=== Running Vesuvius 3D Ink Prize Compliance Suite ===")
    test_legal_crop_sizes()
    test_multicrop_locality_determinism_and_ome_zarr(engine=None, vol_side=512)
    if args.gpu_real:
        ckpt_dir = Path(os.environ.get("VESUVIUS_CKPT_DIR", str(REPO_ROOT / "checkpoints")))
        pol_p = ckpt_dir / "wsm_polarity_head_v1.pt"
        assert pol_p.exists(), f"Missing required v2.6 WSMPolarityHead checkpoint: {pol_p}"
        from rectolift3d.engine_v25 import RectoLiftV25Config, RectoLiftV25Engine
        eng = RectoLiftV25Engine(
            RectoLiftV25Config(
                reader_checkpoints=(
                    (str(ckpt_dir / "readers/rectina/m6/ckpt_020000.pth"), 0.35),
                    (str(ckpt_dir / "readers/rectina/m4/ckpt_020000.pth"), 0.25),
                    (str(ckpt_dir / "readers/argus-v3.pth"), 0.40),
                ),
                wsm_ckpt=str(ckpt_dir / "wsm_v2/wsm_v2_ckpt_025000.pt"),
                polarity_ckpt=str(pol_p),
                fold_polarity=True,
                smax=120.0,
                compile_readers=bool(args.compile),
            )
        )
        assert eng.pol_head is not None, "WSMPolarityHead failed to attach!"
        # 384^3 with crop_size=256, step=128 runs 2x2x2 = 8 overlapping crops on real CUDA weights!
        test_multicrop_locality_determinism_and_ome_zarr(engine=eng, vol_side=384)
    print("ALL COMPLIANCE TESTS PASSED!")


if __name__ == "__main__":
    main()
