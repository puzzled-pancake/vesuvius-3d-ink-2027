"""Zero-C++ DINOVOL v3 checkpoint loader with transparent fallback when `vc_reader` is absent.

On environments with the official ScrollPrize `villa` C++ `vc_reader` extension installed,
delegates directly to `dinovol_2.eval.napari_visualizer`. On fresh Python 3.10-3.14 GPU
containers (e.g. Google Colab) where only pure-Python `villa/dinovol` is on `PYTHONPATH`,
loads the exact same backbone + `PointDenseHead` without importing `vc_reader`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass
class LoadedBackboneCompat:
    checkpoint_path: Path
    backbone: torch.nn.Module
    source_branch: str
    device: torch.device
    patch_size: tuple[int, int, int]
    input_channels: int
    normalization_scheme: str
    intensity_properties: dict[str, Any] | None
    embedding_type: str
    global_input_size: tuple[int, int, int]
    dense_head: Any = None


def _as_3tuple(value: Any, *, name: str) -> tuple[int, int, int]:
    if isinstance(value, int):
        result = (int(value), int(value), int(value))
    else:
        result = tuple(int(v) for v in value)
    if len(result) != 3:
        raise ValueError(f"{name} must contain 3 integers, got {result}")
    return result


def _configure_backbone_for_spatial_shape(
    backbone: torch.nn.Module,
    spatial_shape: tuple[int, int, int],
) -> None:
    if getattr(backbone, "embedding_type", "default") != "deeper":
        return
    spatial_shape = tuple(int(v) for v in spatial_shape)
    backbone.global_crops_size = spatial_shape
    backbone.local_crops_size = spatial_shape
    backbone.global_ref_feat_shape = tuple(
        int(size) // int(patch) for size, patch in zip(spatial_shape, backbone.patch_size)
    )
    backbone.local_ref_feat_shape = backbone.global_ref_feat_shape


def load_backbone_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: torch.device | None = None,
    preferred_branch: str = "teacher",
):
    try:
        from dinovol_2.eval.napari_visualizer import (
            load_backbone_from_checkpoint as _nv_load,
        )

        return _nv_load(checkpoint_path, device=device, preferred_branch=preferred_branch)
    except (ImportError, ModuleNotFoundError):
        pass

    from dinovol_2.model import build_backbone
    from dinovol_2.model.model import PointDenseHead, _upgrade_weight_norm_state_dict_keys
    from dinovol_2.training.checkpoint import backbone_state, method_state
    from dinovol_2.training.config import as_legacy_config

    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise ValueError("checkpoint does not contain a saved config dictionary")
    legacy = as_legacy_config(config, legacy_checkpoint=True)
    model_config = legacy.get("model")
    if not isinstance(model_config, dict):
        raise ValueError("checkpoint config does not contain a model configuration")
    dataset_config = legacy.get("dataset") if isinstance(legacy.get("dataset"), dict) else {}

    state, source_branch = backbone_state(checkpoint, preferred_branch=preferred_branch)
    state = _upgrade_weight_norm_state_dict_keys(state)
    backbone = build_backbone(model_config)
    backbone.load_state_dict(state, strict=True)

    selected_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = backbone.to(selected_device).eval()

    dense_head = None
    down_proj = getattr(backbone, "down_projection", None)
    skip_channels = getattr(down_proj, "skip_channels", None)
    branch_state = method_state(checkpoint).get(source_branch)
    if skip_channels and isinstance(branch_state, dict):
        dense_state = {
            key.replace("dense_head.", "", 1): value
            for key, value in branch_state.items()
            if key.startswith("dense_head.")
        }
        if dense_state:
            obj_cfg = legacy.get("object_losses") if isinstance(legacy.get("object_losses"), dict) else {}
            head_cfg = obj_cfg.get("head") if isinstance(obj_cfg.get("head"), dict) else {}
            if "obj_proj.weight" in dense_state:
                out_dim, hidden_dim = (int(v) for v in dense_state["obj_proj.weight"].shape)
            else:
                hidden_dim = int(head_cfg.get("hidden_dim", 256))
                out_dim = int(head_cfg.get("out_dim", 64))
            ink_dim = (
                int(dense_state["ink_proj.weight"].shape[0])
                if "ink_proj.weight" in dense_state
                else int(head_cfg.get("ink_dim", min(32, out_dim)))
            )
            if "fpn_in.weight" in dense_state:
                fpn_dim = int(dense_state["fpn_in.weight"].shape[0])
            else:
                raw_fpn = head_cfg.get("fpn_dim")
                fpn_dim = int(raw_fpn) if raw_fpn is not None else None
            dense_head = PointDenseHead(
                token_dim=int(backbone.embed_dim),
                skip_channels=tuple(int(ch) for ch in skip_channels),
                hidden_dim=hidden_dim,
                out_dim=out_dim,
                ink_dim=ink_dim,
                fpn_dim=fpn_dim,
            )
            has_full = ("fpn_in.weight" in dense_state) and ("ink_proj.weight" in dense_state)
            dense_head.load_state_dict(dense_state, strict=has_full)
            dense_head = dense_head.to(selected_device).eval()

    return LoadedBackboneCompat(
        checkpoint_path=checkpoint_path,
        backbone=backbone,
        source_branch=source_branch,
        device=selected_device,
        patch_size=_as_3tuple(model_config.get("patch_size", (16, 16, 16)), name="patch_size"),
        input_channels=int(model_config.get("input_channels", 1)),
        normalization_scheme=str(dataset_config.get("normalization_scheme", "robust")).strip().lower(),
        intensity_properties=dataset_config.get("intensity_properties"),
        embedding_type=str(model_config.get("embedding_type", "default")).strip().lower(),
        global_input_size=_as_3tuple(model_config.get("global_crops_size", (16, 16, 16)), name="global_crops_size"),
        dense_head=dense_head,
    )
