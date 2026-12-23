# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the draft config converters without importing the CUDA decoder."""

import pytest
from transformers import Qwen3Config

from vllm.models.glm_loop.common.layout import expand_glm_loop_config
from vllm.models.glm_loop.common.spec_decode import (
    validate_glm_loop_boundaries,
    validate_glm_loop_draft,
)
from vllm.transformers_utils.configs.glm_loop import GlmLoopTextConfig
from vllm.transformers_utils.configs.speculators.algos import (
    update_dflash2,
    update_dspark,
)


def _validate(method, draft, pp=1):
    target = GlmLoopTextConfig()
    expand_glm_loop_config(target)
    return validate_glm_loop_draft(
        method,
        draft,
        effective_layers=target.num_hidden_layers,
        hidden_size=target.hidden_size,
        pipeline_parallel_size=pp,
    )


@pytest.mark.parametrize(
    ("method", "convert", "ids"),
    [
        ("dflash", update_dflash2, [82, 88, 94, 100, 106]),
        ("dspark", update_dspark, [1, 26, 54, 82, 106]),
    ],
)
def test_draft_expanded_boundaries(method, convert, ids):
    fields = {"hidden_size": 6144}
    convert({"aux_hidden_state_layer_ids": ids, "mask_token_id": 154856}, fields)
    assert _validate(method, Qwen3Config(**fields)) == tuple(ids)
    del fields["eagle_aux_hidden_state_layer_ids"]
    assert _validate(method, Qwen3Config(**fields)) == tuple(ids)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"target_layer_ids": [0, 106]}, "boundaries in"),
        ({"target_layer_ids": [False]}, "integers"),
        ({"target_layer_ids": [1, 1]}, "strictly increasing"),
        ({"target_layer_ids": [88, 50]}, "strictly increasing"),
        (
            {"target_layer_ids": [81], "eagle_aux_hidden_state_layer_ids": [81]},
            "disagree",
        ),
        ({"target_layer_ids": []}, "boundaries in"),
        ({"target_hidden_size": 4096}, "target width"),
    ],
)
def test_reject_bad_draft_features(fields, message):
    draft = Qwen3Config(architectures=["Qwen3DSparkModel"], hidden_size=6144, **fields)
    with pytest.raises(ValueError, match=message):
        _validate("dspark", draft)


def test_draft_architecture_and_pipeline():
    draft = Qwen3Config(
        architectures=["Qwen3DSparkModel"],
        hidden_size=6144,
        dspark_target_layer_ids=[0, 105],
    )
    assert _validate("dspark", draft) == (1, 106)
    with pytest.raises(ValueError, match="matching draft"):
        _validate("dflash", draft)
    with pytest.raises(ValueError, match="PP=1"):
        _validate("dspark", draft, pp=2)


@pytest.mark.parametrize("source", [None, "residual", "block_input", "hc_mix"])
@pytest.mark.parametrize(
    ("method", "convert"), [("dspark", update_dspark), ("dflash", update_dflash2)]
)
def test_feature_source(source, method, convert):
    fields = {"hidden_size": 6144}
    convert(
        {
            "aux_hidden_state_layer_ids": [0, 54, 106],
            "mask_token_id": 154856,
            "aux_hidden_state": source,
        },
        fields,
    )
    draft = Qwen3Config(**fields)
    if source in (None, "residual"):
        assert _validate(method, draft) == (0, 54, 106)
    else:
        with pytest.raises(ValueError, match="aux_hidden_state"):
            _validate(method, draft)


def test_dspark_no_auxiliary_features():
    draft = Qwen3Config(
        architectures=["Qwen3DSparkModel"],
        hidden_size=6144,
        use_aux_hidden_state=False,
        target_layer_ids=[81],
    )
    with pytest.raises(ValueError, match="require auxiliary"):
        _validate("dspark", draft)


@pytest.mark.parametrize("ids", [(0, 26, 54, 82, 106), (82, 88, 94, 100, 106), ()])
def test_runtime_boundaries(ids):
    assert validate_glm_loop_boundaries(ids, 106) == ids


@pytest.mark.parametrize("ids", [(True,), (-1,), (107,), (54, 54), (82, 26)])
def test_invalid_runtime_boundaries(ids):
    with pytest.raises(ValueError, match="boundaries"):
        validate_glm_loop_boundaries(ids, 106)


def test_disabled_nested_dflash_features():
    draft = Qwen3Config(
        architectures=["DFlash2DraftModel"],
        hidden_size=6144,
        dflash_config={"target_layer_ids": [81, 105], "use_aux_hidden_state": False},
    )
    with pytest.raises(ValueError, match="require auxiliary"):
        _validate("dflash", draft)
