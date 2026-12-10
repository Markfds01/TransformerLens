"""Unit tests for Direct Logit Attribution guards and argument validation.

These exercise the fast-failing checks (argument validation, the Bridge
compatibility-mode requirement, and the structural refusals) without
loading a real model — using a ``spec``-ed mock TransformerBridge so the checks
fire before any forward pass.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.model_bridge.generalized_components import (
    BlockBridge,
    LinearBridge,
)
from transformer_lens.tools.analysis import direct_logit_attribution
from transformer_lens.tools.analysis.direct_logit_attribution import (
    _require_every_writer_decomposed,
)
from transformer_lens.utilities import Slice

TOKENS = torch.tensor([[1, 2, 3, 4]])


def _mock_bridge(compatibility_mode=True):
    """A mock TransformerBridge that satisfies isinstance checks."""
    bridge = MagicMock(spec=TransformerBridge)
    bridge.compatibility_mode = compatibility_mode
    return bridge


def test_invalid_unit_raises():
    bridge = _mock_bridge()
    with pytest.raises(ValueError, match="unit must be one of"):
        direct_logit_attribution(bridge, "hi", answer_tokens=" world", unit="neuron")


def test_missing_answer_tokens_raises():
    bridge = _mock_bridge()
    with pytest.raises(ValueError, match="answer_tokens is required"):
        direct_logit_attribution(bridge, "hi")


def test_requires_compatibility_mode():
    bridge = _mock_bridge(compatibility_mode=False)
    with pytest.raises(ValueError, match="compatibility mode"):
        direct_logit_attribution(bridge, "hi", answer_tokens=" world")


def test_layer_unit_refuses_blocks_without_resid_mid_before_any_forward():
    bridge = _mock_bridge()
    bridge.blocks = [SimpleNamespace(), SimpleNamespace()]
    bridge.hook_dict = {"blocks.0.hook_resid_mid": object()}
    with pytest.raises(ValueError, match=r"unit='layer' .* blocks \[1\]"):
        direct_logit_attribution(bridge, "hi", answer_tokens=" world", unit="layer")
    bridge.run_with_cache.assert_not_called()


def _model_over_blocks(*slots_per_block):
    blocks = [
        SimpleNamespace(_modules={slot: object() for slot in slots}) for slots in slots_per_block
    ]
    return SimpleNamespace(
        blocks=blocks, cfg=SimpleNamespace(n_layers=len(blocks), attn_only=False)
    )


def test_component_unit_refuses_a_mixer_decompose_resid_would_not_emit():
    # A mixer beside attention (Falcon-H1) gets its own row, so the parallel block passes.
    _require_every_writer_decomposed(_model_over_blocks(("attn",), ("attn", "mamba")))
    _require_every_writer_decomposed(_model_over_blocks(("attn",), ("mamba",)))
    _require_every_writer_decomposed(_model_over_blocks(("linear_attn",), ("attn",)))
    # An attn-only config drops the MLP slot, and an MLP-typed mixer's row with it.
    model = _model_over_blocks(("attn",), ("mixer",))
    model.cfg.attn_only = True
    model.cfg.layers_block_type = ["attention", "mlp"]
    with pytest.raises(ValueError, match="block 1: its mixer output is not decomposed yet"):
        _require_every_writer_decomposed(model)


def test_component_unit_refuses_an_undecomposed_mixer_before_any_forward():
    bridge = _mock_bridge()
    bridge.cfg = SimpleNamespace(n_layers=2, attn_only=True, layers_block_type=["attention", "mlp"])
    bridge.blocks = [
        SimpleNamespace(_modules={"attn": object()}),
        SimpleNamespace(_modules={"mixer": object()}),
    ]
    with pytest.raises(ValueError, match="block 1: its mixer output is not decomposed yet"):
        direct_logit_attribution(bridge, "hi", answer_tokens=" world", unit="component")
    bridge.run_with_cache.assert_not_called()


def test_direct_logit_attribution_is_exported_from_analysis_package():
    from transformer_lens.tools import analysis

    assert analysis.direct_logit_attribution is direct_logit_attribution


def _native_bridge(compat=True):
    cfg = TransformerBridgeConfig(
        n_layers=2,
        d_model=32,
        d_head=8,
        n_heads=4,
        d_mlp=64,
        d_vocab=16,
        n_ctx=8,
        act_fn="gelu",
        normalization_type="LN",
        seed=0,
    )
    model = TransformerBridge.boot_native(cfg).eval()
    if compat:
        model.enable_compatibility_mode()
    return model


def _forbid_forward(model, monkeypatch, reason="the model was run before the readout-path check"):
    def forward_ran(*args, **kwargs):
        raise AssertionError(reason)

    monkeypatch.setattr(model, "run_with_cache", forward_ran)


class _StackedStreamBlock(BlockBridge):
    hook_out_is_single_residual_stream = False


@pytest.mark.parametrize("compat", [True, False])
def test_rejects_head_transform_component_before_any_forward(compat, monkeypatch):
    model = _native_bridge(compat)
    model.add_module("mlm_head", LinearBridge(name="cls.predictions.transform.dense").eval())
    _forbid_forward(model, monkeypatch)
    with pytest.raises(ValueError, match=r"DLA .* mounts \['mlm_head'\]"):
        direct_logit_attribution(model, TOKENS, answer_tokens=5)


def test_rejects_multi_stream_block_before_any_forward(monkeypatch):
    model = _native_bridge()
    model.blocks[0].__class__ = _StackedStreamBlock
    _forbid_forward(model, monkeypatch)
    with pytest.raises(ValueError, match="DLA requires single-stream"):
        direct_logit_attribution(model, TOKENS, answer_tokens=5)


def test_prompt_path_rejects_a_readout_transform_it_cannot_see():
    model = _native_bridge()
    torch.manual_seed(1)
    dense = torch.nn.Linear(32, 32)
    model.unembed.register_forward_pre_hook(lambda module, args: (torch.tanh(dense(args[0])),))
    with pytest.raises(ValueError, match="differs from the model's own log-probabilities"):
        direct_logit_attribution(model, TOKENS, answer_tokens=5, incorrect_tokens=6)


def _training_flags(model):
    modules = [*model.named_modules(), *model.original_model.named_modules()]
    return [(name, module.training) for name, module in modules]


@pytest.mark.parametrize(
    ("enter_training", "root_training"),
    [
        (lambda model: model.train(), True),
        (lambda model: model.blocks[1].mlp.train(), False),
    ],
    ids=["whole-model", "one-mlp"],
)
def test_prompt_path_refuses_training_mode_before_any_forward(
    monkeypatch, enter_training, root_training
):
    model = _native_bridge()
    enter_training(model)
    flags = _training_flags(model)
    _forbid_forward(model, monkeypatch, "the model was run before the eval-mode check")
    with pytest.raises(ValueError, match=r"direct_logit_attribution\(\) .*model\.eval\(\)"):
        direct_logit_attribution(model, TOKENS, answer_tokens=5)
    assert model.training is root_training
    assert _training_flags(model) == flags


def test_supplied_cache_is_accepted_after_the_model_enters_training_mode(monkeypatch):
    model = _native_bridge()
    _, cache = model.run_with_cache(TOKENS)
    expected = direct_logit_attribution(model, answer_tokens=5, incorrect_tokens=6, cache=cache)
    model.train()
    _forbid_forward(model, monkeypatch, "a supplied cache must not rerun the model")
    result = direct_logit_attribution(model, answer_tokens=5, incorrect_tokens=6, cache=cache)
    assert torch.equal(result.attribution, expected.attribution)
    assert result.labels == expected.labels


def _bridge_with_mask(mask):
    bridge = _mock_bridge()
    bridge._to_tokens_and_mask.return_value = (torch.zeros_like(mask), mask)
    return bridge


def test_right_padded_rows_resolve_pos_from_the_attention_mask():
    from transformer_lens.tools.analysis.direct_logit_attribution import (
        _right_padded_row_positions,
    )

    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    bridge = _bridge_with_mask(mask)
    for pos, expected in ((-1, [4, 2]), (-2, [3, 1]), (1, [1, 1]), (Slice(-1), [4, 2])):
        assert _right_padded_row_positions(bridge, ["a", "b"], pos).tolist() == expected
    # No position to resolve: nothing is tokenized.
    untouched = _bridge_with_mask(mask)
    for pos in (None, Slice(None)):
        assert _right_padded_row_positions(untouched, ["a", "b"], pos) is None
    untouched._to_tokens_and_mask.assert_not_called()


def test_left_padded_and_unpadded_batches_keep_the_shared_column():
    from transformer_lens.tools.analysis.direct_logit_attribution import (
        _right_padded_row_positions,
    )

    for mask in (torch.tensor([[1, 1, 1], [0, 1, 1]]), torch.ones(2, 3, dtype=torch.long)):
        assert _right_padded_row_positions(_bridge_with_mask(mask), ["a", "b"], -1) is None


def test_right_padded_batch_rejects_non_int_pos():
    from transformer_lens.tools.analysis.direct_logit_attribution import (
        _right_padded_row_positions,
    )

    bridge = _bridge_with_mask(torch.tensor([[1, 1, 1], [1, 0, 0]]))
    with pytest.raises(ValueError, match="right-padded"):
        _right_padded_row_positions(bridge, ["a", "b"], (-2, 5))
    with pytest.raises(ValueError, match="outside the real tokens"):
        _right_padded_row_positions(bridge, ["a", "b"], 2)


def _positions_with_appended_eos(tokens, mask, eos):
    from transformer_lens.tools.analysis.direct_logit_attribution import (
        _right_padded_row_positions,
    )

    bridge = _mock_bridge()
    bridge._to_tokens_and_mask.return_value = (tokens, mask)
    bridge.cfg = MagicMock(tokenizer_appends_eos=True)
    bridge.tokenizer = MagicMock(eos_token_id=eos)
    return _right_padded_row_positions(bridge, ["a", "b"], -1).tolist()


def test_appended_eos_is_not_counted_as_a_rows_last_real_token():
    """A lone prompt has its appended EOS stripped; a padded row keeps it, pad id or not."""
    eos, pad = 9, 0
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    # pad differs from EOS: nothing was stripped, so both rows still end in EOS
    tokens = torch.tensor([[5, 6, 7, 8, eos], [5, 6, eos, pad, pad]])
    assert _positions_with_appended_eos(tokens, mask, eos) == [3, 1]
    # shared pad/EOS id: the longest row's EOS was stripped with the all-EOS columns
    tokens = torch.tensor([[5, 6, 7, 8, 4], [5, 6, eos, eos, eos]])
    assert _positions_with_appended_eos(tokens, mask, eos) == [4, 1]
    # one token apart with a shared id: the shorter row's EOS fills the last column
    tokens = torch.tensor([[5, 6, 7, 8], [5, 6, 7, eos]])
    assert _positions_with_appended_eos(tokens, torch.ones_like(tokens), eos) == [3, 2]
