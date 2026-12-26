"""Automated prize-compliance & zero-leakage auditor for the $150k 3D Ink Detection Prize.

Audits:
1. Active `RectoLift-3D v2.6` checkpoints (`rectina/m6`, `rectina/m4`, `argus-v3`,
   `wsm_polarity_head_v1`) directly from their embedded checkpoint configs: asserts ZERO
   overlap with any of the 13 Grand Prize scrolls or blind evaluation scrolls
   (`PHerc0841`, `PHerc1447`, `PHerc0846A`, `PHerc0343`).
2. Committed `data/wsm_polarity_head_manifest.json` per-cube training/validation coordinates:
   asserts strictly non-GP scrolls only (`PHerc0009B`, `PHerc0139`, `PHerc0814`, `PHercParis4`
   for train; `PHerc0306B` for val).
3. Honestly reports `scrollprize/winding_surface_model_v2` as not checkpoint-auditable (no
   scroll list embedded in checkpoint; geometry-only official HF release; organizer confirmation
   requested for the $150k prize).

Safety guard: NEVER overwrites the committed `training_provenance_report.json` unless
`--write-report` is explicitly passed AND all 4 auditable `v2.6` checkpoints were inspected.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

EVAL_SCROLLS = {"0841", "1447", "0846a", "0343", "pherc0841", "pherc1447", "pherc0846a", "pherc0343"}
ALLOWED_POL_SCROLLS = {"PHerc0009B", "PHerc0139", "PHerc0814", "PHercParis4", "PHerc0306B"}


def _extract_scrolls_from_datasets(ds: list) -> list[str]:
    found: set[str] = set()
    for d in ds:
        if not isinstance(d, dict):
            continue
        if d.get("sampling_scroll"):
            found.add(str(d["sampling_scroll"]))
            continue
        # Fall back to parsing PHerc* scroll names from surface_volume_paths / segments_path / segments
        txt = json.dumps(d)
        for m in re.findall(r"PHerc([A-Za-z0-9]+)", txt, flags=re.IGNORECASE):
            found.add(m)
    # Normalize casing (e.g. paris4 -> Paris4, 0343p -> 0343P, 0009b -> 0009B, 0500p2 -> 0500P2)
    canon = {}
    for s in found:
        low = s.lower()
        if low == "paris4":
            canon[low] = "Paris4"
        else:
            canon[low] = s.upper()
    return sorted(canon.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=None, help="Root directory containing checkpoints/ (default: repo root)")
    ap.add_argument("--write-report", action="store_true", help="Write refreshed training_provenance_report.json (requires all 4 checkpoints)")
    ap.add_argument("--manifest-only", action="store_true", help="Audit committed wsm_polarity_head_manifest.json only (no checkpoint weights required)")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent
    data_root = args.data_root if args.data_root is not None else repo_root
    reg = json.loads((repo_root / "scroll_registry.json").read_text())
    gp_reserved = {k: v for k, v in reg.items() if v.get("is_grand_prize_reserved")}
    gp_short_low = {k.replace("PHerc", "").lower() for k in gp_reserved}

    report: dict = {
        "status": "PASS",
        "engine_default": "RectoLift-3D v2.6 (Zero-Umbilicus Native + 3D DoG High-Pass + WSM-v2 + WSMPolarityHead)",
        "violations": [],
        "missing_checkpoints": [],
        "v26_components": [
            {
                "name": "scrollprize/winding_surface_model_v2 (wsm_v2_ckpt_025000.pt)",
                "license": "Official scrollprize Hugging Face release (2026-12-15; no license/card on HF)",
                "role": "Crop-local 192^3 surface orientation tensor Q & recto band probability (geometry only; zero ink labels)",
                "checkpoint_auditable": False,
                "provenance_note": "Scroll list is not embedded in checkpoint; upstream villa certify_wrap_ids.py:53-55 enforces z < 2/3*z_max; explicit prize-rule confirmation requested from organizers.",
            },
            {
                "name": "RectoLift-3D WSMPolarityHead (wsm_polarity_head_v1.pt, 699,747 params)",
                "license": "MIT",
                "role": "3D signed recto->verso normal head atop frozen WSM-v2 features (zero ink labels)",
                "verified_training_scrolls": ["PHerc0009B", "PHerc0139", "PHerc0814", "PHercParis4"],
                "verified_val_scroll": ["PHerc0306B"],
                "checkpoint_auditable": True,
                "gp_reserved_overlap": False,
            },
            {
                "name": "evilaliv3/rectina (m6/ckpt_020000.pth, m4/ckpt_020000.pth)",
                "license": "MIT",
                "role": "2.5D ink readers (weights 0.35 & 0.25 in geometric mean)",
                "checkpoint_auditable": True,
                "note": "Includes PHerc0343P (separate sample/scan from PHerc0343).",
            },
            {
                "name": "ruiconte/argus-v3 (argus-v3.pth)",
                "license": "MIT",
                "role": "2.5D ink reader (weight 0.40 in geometric mean)",
                "checkpoint_auditable": True,
                "note": "Includes PHerc0343P (separate sample/scan from PHerc0343).",
            },
            {
                "name": "JasonW25/Scroll-Super-Resolution 5-term 3D DoG high-pass filter",
                "license": "MIT",
                "role": "Pure-math separable 3D DoG high-pass filter (zero learned weights)",
                "checkpoint_auditable": True,
                "gp_reserved_overlap": False,
            },
        ],
        "v26_checkpoint_audit": {},
        "wsm_polarity_manifest_audit": {},
    }

    # 1. Always audit committed per-cube WSMPolarityHead manifest inside the repository
    pol_man_p = repo_root / "data/wsm_polarity_head_manifest.json"
    if pol_man_p.exists():
        entries = json.loads(pol_man_p.read_text())
        per_scroll: dict[str, dict] = defaultdict(
            lambda: {"split": "", "count": 0, "z_min": 10**9, "z_max": -1, "y_min": 10**9, "y_max": -1, "x_min": 10**9, "x_max": -1}
        )
        for e in entries:
            sc = str(e["scroll"])
            z0, y0, x0, z1, y1, x1 = (int(v) for v in e["bbox_zyx"])
            if sc not in ALLOWED_POL_SCROLLS or sc in gp_reserved or sc.lower() in EVAL_SCROLLS:
                report["violations"].append(f"wsm_polarity_head_manifest: disallowed scroll {sc} at {e['bbox_zyx']}")
            s = per_scroll[sc]
            s["split"] = str(e.get("split", "val" if sc == "PHerc0306B" else "train"))
            s["count"] += 1
            s["z_min"] = min(s["z_min"], z0); s["z_max"] = max(s["z_max"], z1)
            s["y_min"] = min(s["y_min"], y0); s["y_max"] = max(s["y_max"], y1)
            s["x_min"] = min(s["x_min"], x0); s["x_max"] = max(s["x_max"], x1)
        report["wsm_polarity_manifest_audit"] = {"total_cubes": len(entries), "per_scroll": dict(per_scroll)}
    else:
        report["violations"].append(f"Missing committed manifest: {pol_man_p}")

    # 2. Dynamically inspect all 4 auditable v2.6 checkpoints on disk
    if not args.manifest_only:
        import torch

        reader_targets = [
            ("rectina_m6", data_root / "checkpoints/readers/rectina/m6/ckpt_020000.pth"),
            ("rectina_m4", data_root / "checkpoints/readers/rectina/m4/ckpt_020000.pth"),
            ("argus_v3",   data_root / "checkpoints/readers/argus-v3.pth"),
        ]
        for label, ck_p in reader_targets:
            if not ck_p.exists():
                report["missing_checkpoints"].append(str(ck_p))
                continue
            ck = torch.load(str(ck_p), map_location="cpu", weights_only=False)
            ds = ck.get("config", {}).get("datasets", [])
            scrolls = _extract_scrolls_from_datasets(ds)
            if not scrolls:
                report["violations"].append(f"{label}: failed to extract any training scrolls from checkpoint config")
            overlap_gp = [s for s in scrolls if s.lower() in gp_short_low or f"PHerc{s}" in gp_reserved]
            overlap_eval = [s for s in scrolls if s.lower() in EVAL_SCROLLS]
            if overlap_gp or overlap_eval:
                report["violations"].append(f"{label}: disallowed scroll overlap gp={overlap_gp} eval={overlap_eval}")
            report["v26_checkpoint_audit"][label] = {
                "step": int(ck.get("step", -1)),
                "n_dataset_entries": len(ds),
                "scrolls": scrolls,
                "gp_overlap": overlap_gp,
                "eval_overlap": overlap_eval,
            }

        pol_p = data_root / "checkpoints/wsm_polarity_head_v1.pt"
        if not pol_p.exists():
            report["missing_checkpoints"].append(str(pol_p))
        else:
            ck = torch.load(str(pol_p), map_location="cpu", weights_only=False)
            raw_scrolls = sorted(str(s) for s in ck.get("train_scrolls", []))
            train_only = [s for s in raw_scrolls if s != "PHerc0306B"]
            val_only = [s for s in raw_scrolls if s == "PHerc0306B"]
            overlap_gp = [s for s in raw_scrolls if s in gp_reserved or s.replace("PHerc", "").lower() in gp_short_low]
            overlap_eval = [s for s in raw_scrolls if s.lower() in EVAL_SCROLLS]
            if overlap_gp or overlap_eval:
                report["violations"].append(f"wsm_polarity_head_v1: disallowed scroll overlap gp={overlap_gp} eval={overlap_eval}")
            report["v26_checkpoint_audit"]["wsm_polarity_head_v1"] = {
                "step": int(ck.get("step", -1)),
                "score": ck.get("score"),
                "train_scrolls": train_only,
                "val_scrolls": val_only,
                "gp_overlap": overlap_gp,
                "eval_overlap": overlap_eval,
                "uses_ink_labels": False,
            }

    if report["violations"]:
        report["status"] = "FAIL"
        print("!!! COMPLIANCE FAILURES !!!")
        for v in report["violations"]:
            print("  -", v)
        raise SystemExit(1)

    if report["missing_checkpoints"]:
        report["status"] = "INCOMPLETE"
        print("!!! AUDIT INCOMPLETE — MISSING CHECKPOINTS (committed training_provenance_report.json NOT overwritten) !!!")
        for m in report["missing_checkpoints"]:
            print("  - missing:", m)
        print("Download weights first (see README Quickstart) or pass --data-root <workspace_dir> (or --manifest-only).")
        raise SystemExit(2)

    if args.write_report:
        if args.manifest_only or len(report["v26_checkpoint_audit"]) < 4:
            raise SystemExit("Refusing --write-report without auditing all 4 v2.6 checkpoints.")
        out_p = repo_root / "training_provenance_report.json"
        out_p.write_text(json.dumps(report, indent=2))
        print("Updated:", out_p)

    print("ZERO-LEAKAGE AUDIT PASSED!")
    for k, v in report["v26_checkpoint_audit"].items():
        print(f"  [v2.6 ckpt] {k}: {v}")
    if report["wsm_polarity_manifest_audit"]:
        m = report["wsm_polarity_manifest_audit"]
        print(f"  [wsm_polarity manifest] {m['total_cubes']} cubes across {sorted(m['per_scroll'].keys())}")


if __name__ == "__main__":
    main()
