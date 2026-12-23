# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate residual features shared by GLM Loop draft backends."""

from transformers import PreTrainedConfig


def validate_glm_loop_draft(
    method: str | None,
    draft: PreTrainedConfig | None,
    *,
    effective_layers: int,
    hidden_size: int,
    pipeline_parallel_size: int,
) -> tuple[int, ...]:
    """Return execution boundaries in the order expected by the draft FC."""
    architecture = {"dflash": "DFlash2DraftModel", "dspark": "Qwen3DSparkModel"}.get(
        method or ""
    )
    if (
        not architecture
        or draft is None
        or not draft.architectures
        or draft.architectures[0] != architecture
    ):
        raise ValueError(
            "GLM Loop supports MTP, DFlash2 (method=dflash) and Qwen3 DSpark "
            "(method=dspark) with a matching draft checkpoint"
        )
    if pipeline_parallel_size != 1:
        raise ValueError("GLM Loop auxiliary hidden states require PP=1")
    source = getattr(draft, "aux_hidden_state", None)
    if source not in (None, "residual"):
        raise ValueError(f"Unsupported GLM Loop aux_hidden_state={source!r}")
    dflash = getattr(draft, "dflash_config", None) or {}
    if (
        dflash.get("use_aux_hidden_state", getattr(draft, "use_aux_hidden_state", True))
        is False
    ):
        raise ValueError("GLM Loop drafts require auxiliary hidden states")
    width = getattr(draft, "target_hidden_size", None) or draft.hidden_size
    if width != hidden_size:
        raise ValueError(
            f"GLM Loop target width {hidden_size} differs from draft width {width}"
        )

    # The runner prioritizes explicit boundaries. DFlash and DSpark also
    # store zero-based layer indices used to size their context projection.
    ids = tuple(getattr(draft, "eagle_aux_hidden_state_layer_ids", None) or ())
    for indices in (
        dflash.get("target_layer_ids"),
        getattr(draft, "dspark_target_layer_ids", None),
        getattr(draft, "target_layer_ids", None),
    ):
        if not indices:
            continue
        if any(type(i) is not int for i in indices):
            raise ValueError("GLM Loop draft layer indices must be integers")
        boundaries = tuple(i + 1 for i in indices)
        if ids and ids != boundaries:
            raise ValueError("GLM Loop draft auxiliary layer IDs disagree")
        ids = ids or boundaries
    if not ids:
        raise ValueError(
            f"GLM Loop needs auxiliary boundaries in [0, {effective_layers}]"
        )
    return validate_glm_loop_boundaries(ids, effective_layers)


def validate_glm_loop_boundaries(
    layers: tuple[int, ...], effective_layers: int
) -> tuple[int, ...]:
    """Check the runner's final capture order before Eagle can sort or deduplicate.

    An empty runtime request disables capture. The terminal boundary is the
    residual before the final norm, not another decoder layer.
    """
    ids = tuple(layers)
    if any(type(i) is not int or not 0 <= i <= effective_layers for i in ids):
        raise ValueError(
            f"GLM Loop needs auxiliary boundaries in [0, {effective_layers}], got {ids}"
        )
    if tuple(sorted(set(ids))) != ids:
        raise ValueError("GLM Loop auxiliary boundaries must be strictly increasing")
    return ids
