"""DLA on a batch of strings of different token lengths.

GPT-2's tokenizer pads shorter rows on the right, so a shared ``pos=-1`` would read
them at a pad token. Each row of a batched call must equal that prompt run alone.
GPT-2 BOS and pad share an id, so the fix has to use the attention mask.
"""

import pytest
import torch

# Token lengths 12, 6, 9 and 4 on GPT-2: every row but the longest gets a different pad count.
PROMPTS = [
    "The Eiffel Tower is located in the city of",
    "The capital of Italy is",
    "Mount Everest is the highest mountain in the",
    "Moscow is in",
]
ANSWERS = [" Paris", " Rome", " world", " Russia"]


ATOL = RTOL = 1e-4


def _assert_row_matches_alone(batched, row, alone):
    """Every component/head of one batched row equals the prompt run alone."""
    assert batched.labels == alone.labels
    expected = alone.attribution.reshape(-1)
    actual = batched.attribution[:, row]
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)


def _answer_ids(model):
    return torch.tensor([model.to_single_token(a) for a in ANSWERS])


def test_batch_has_a_different_pad_count_per_row(gpt2_bridge_compat):
    _, mask = gpt2_bridge_compat._to_tokens_and_mask(PROMPTS)
    pads = (mask == 0).sum(-1).tolist()
    assert len(set(pads)) == len(PROMPTS) and min(pads) == 0


@pytest.mark.parametrize("n_prompts", [2, 4])
@pytest.mark.parametrize("unit", ["component", "head", "layer"])
def test_batched_rows_match_single_prompt_runs(gpt2_bridge_compat, unit, n_prompts):
    from transformer_lens.tools.analysis import direct_logit_attribution

    model = gpt2_bridge_compat
    prompts, answers = PROMPTS[:n_prompts], ANSWERS[:n_prompts]
    batched = direct_logit_attribution(
        model, prompts, answer_tokens=_answer_ids(model)[:n_prompts], unit=unit
    )
    for row, (prompt, answer) in enumerate(zip(prompts, answers)):
        alone = direct_logit_attribution(model, prompt, answer_tokens=answer, unit=unit)
        _assert_row_matches_alone(batched, row, alone)


@pytest.mark.parametrize("unit", ["component", "head", "layer"])
def test_negative_pos_counts_from_each_rows_last_real_token(gpt2_bridge_compat, unit):
    from transformer_lens.tools.analysis import direct_logit_attribution

    model = gpt2_bridge_compat
    batched = direct_logit_attribution(
        model, PROMPTS, answer_tokens=_answer_ids(model), unit=unit, pos=-2
    )
    for row, (prompt, answer) in enumerate(zip(PROMPTS, ANSWERS)):
        alone = direct_logit_attribution(model, prompt, answer_tokens=answer, unit=unit, pos=-2)
        _assert_row_matches_alone(batched, row, alone)


def test_left_padding_is_unchanged(gpt2_bridge_compat, monkeypatch):
    from transformer_lens.tools.analysis import direct_logit_attribution

    model = gpt2_bridge_compat
    with monkeypatch.context() as patch:
        patch.setattr(model.tokenizer, "padding_side", "left")
        batched = direct_logit_attribution(model, PROMPTS, answer_tokens=_answer_ids(model))
    for row, (prompt, answer) in enumerate(zip(PROMPTS, ANSWERS)):
        alone = direct_logit_attribution(model, prompt, answer_tokens=answer)
        _assert_row_matches_alone(batched, row, alone)


def test_slice_pos_on_right_padded_batch_is_rejected(gpt2_bridge_compat):
    from transformer_lens.tools.analysis import direct_logit_attribution

    model = gpt2_bridge_compat
    with pytest.raises(ValueError, match="right-padded"):
        direct_logit_attribution(model, PROMPTS, answer_tokens=_answer_ids(model), pos=(-3, 5))


@pytest.mark.parametrize("pos", [9, 12, -5, -20])
def test_pos_beyond_a_rows_real_tokens_is_rejected(gpt2_bridge_compat, pos):
    """Inside the padded width (9, -5) or beyond it (12, -20), before any forward pass."""
    from transformer_lens.tools.analysis import direct_logit_attribution

    model = gpt2_bridge_compat
    with pytest.raises(ValueError, match="outside the real tokens"):
        direct_logit_attribution(model, PROMPTS, answer_tokens=_answer_ids(model), pos=pos)


def test_non_negative_pos_reads_the_same_column_in_every_row(gpt2_bridge_compat):
    from transformer_lens.tools.analysis import direct_logit_attribution

    model = gpt2_bridge_compat
    batched = direct_logit_attribution(model, PROMPTS, answer_tokens=_answer_ids(model), pos=1)
    for row, (prompt, answer) in enumerate(zip(PROMPTS, ANSWERS)):
        alone = direct_logit_attribution(model, prompt, answer_tokens=answer, pos=1)
        _assert_row_matches_alone(batched, row, alone)


def test_incorrect_tokens_follow_their_rows(gpt2_bridge_compat):
    from transformer_lens.tools.analysis import direct_logit_attribution

    model = gpt2_bridge_compat
    answers = _answer_ids(model)
    incorrect = answers.flip(0)
    batched = direct_logit_attribution(
        model, PROMPTS, answer_tokens=answers, incorrect_tokens=incorrect
    )
    for row, prompt in enumerate(PROMPTS):
        alone = direct_logit_attribution(
            model,
            prompt,
            answer_tokens=answers[row : row + 1],
            incorrect_tokens=incorrect[row : row + 1],
        )
        _assert_row_matches_alone(batched, row, alone)


def test_rows_sharing_a_column_with_one_shared_answer(gpt2_bridge_compat):
    """Two rows of equal length are read in one pass; a string answer applies to every row."""
    from transformer_lens.tools.analysis import direct_logit_attribution

    model = gpt2_bridge_compat
    prompts = [PROMPTS[1], PROMPTS[0], "The capital of France is"]
    _, mask = model._to_tokens_and_mask(prompts)
    lengths = mask.sum(-1).tolist()
    assert lengths[0] == lengths[2] < lengths[1]
    batched = direct_logit_attribution(model, prompts, answer_tokens=" Paris")
    for row, prompt in enumerate(prompts):
        alone = direct_logit_attribution(model, prompt, answer_tokens=" Paris")
        _assert_row_matches_alone(batched, row, alone)


@pytest.mark.parametrize("shape", [(-1, 1), (1, -1)])
def test_one_answer_per_row_is_accepted_as_a_column_or_a_row(gpt2_bridge_compat, shape):
    from transformer_lens.tools.analysis import direct_logit_attribution

    model = gpt2_bridge_compat
    answers = _answer_ids(model)
    flat = direct_logit_attribution(model, PROMPTS, answer_tokens=answers)
    shaped = direct_logit_attribution(model, PROMPTS, answer_tokens=answers.reshape(shape))
    torch.testing.assert_close(shaped.attribution, flat.attribution)


def test_supplied_cache_is_read_at_the_shared_column(gpt2_bridge_compat):
    """A cache carries no mask, so it behaves like the token tensor it was built from."""
    from transformer_lens.tools.analysis import direct_logit_attribution

    model = gpt2_bridge_compat
    tokens, _ = model._to_tokens_and_mask(PROMPTS)
    _, cache = model.run_with_cache(tokens)
    answers = _answer_ids(model)
    from_cache = direct_logit_attribution(model, answer_tokens=answers, cache=cache)
    from_tokens = direct_logit_attribution(model, tokens, answer_tokens=answers)
    torch.testing.assert_close(from_cache.attribution, from_tokens.attribution)


@pytest.fixture(scope="module")
def opt_bridge_compat():
    from transformer_lens.model_bridge.bridge import TransformerBridge

    model = TransformerBridge.boot_transformers(
        "hf-internal-testing/tiny-random-OPTForCausalLM", device="cpu"
    )
    model.enable_compatibility_mode()
    model.eval()
    # This tokenizer pads on the left by default; per-row positions are the right-padded path.
    model.tokenizer.padding_side = "right"
    return model


@pytest.mark.parametrize("unit", ["component", "head", "layer"])
def test_opt_rows_match_single_prompt_runs(opt_bridge_compat, unit):
    """OPT caches ``[batch * pos, d]`` entries beside the positional ones."""
    from transformer_lens.tools.analysis import direct_logit_attribution

    model = opt_bridge_compat
    prompts = PROMPTS[:3]
    _, mask = model._to_tokens_and_mask(prompts)
    assert not bool(mask[:, -1].all())
    # Random weights: any fixed token is a valid attribution target.
    ids = torch.tensor([5, 6, 7])
    batched = direct_logit_attribution(model, prompts, answer_tokens=ids, unit=unit)
    for row, prompt in enumerate(prompts):
        alone = direct_logit_attribution(model, prompt, answer_tokens=ids[row : row + 1], unit=unit)
        _assert_row_matches_alone(batched, row, alone)


@pytest.fixture(scope="module")
def jetmoe_bridge_compat():
    import copy

    from transformers import AutoModelForCausalLM, AutoTokenizer, JetMoeConfig

    from transformer_lens.model_bridge.sources._bridge_builder import (
        build_bridge_from_module,
    )

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    cfg = JetMoeConfig(
        vocab_size=len(tokenizer),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_key_value_heads=2,
        kv_channels=16,
        num_local_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=64,
    )
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    hf = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").eval()
    model = build_bridge_from_module(
        hf, "JetMoeForCausalLM", hf_config=copy.deepcopy(hf.config), tokenizer=tokenizer
    )
    model.enable_compatibility_mode()
    model.eval()
    return model


@pytest.mark.parametrize("unit", ["component", "head", "layer"])
def test_jetmoe_rows_match_single_prompt_runs(jetmoe_bridge_compat, unit):
    """JetMoE head results read router logits cached as ``[batch * pos, n_experts]``."""
    from transformer_lens.tools.analysis import direct_logit_attribution

    model = jetmoe_bridge_compat
    prompts = PROMPTS[:3]
    _, mask = model._to_tokens_and_mask(prompts)
    assert not bool(mask[:, -1].all())
    ids = torch.tensor([5, 6, 7])
    batched = direct_logit_attribution(model, prompts, answer_tokens=ids, unit=unit)
    for row, prompt in enumerate(prompts):
        alone = direct_logit_attribution(model, prompt, answer_tokens=ids[row : row + 1], unit=unit)
        _assert_row_matches_alone(batched, row, alone)


# The second pair is one token apart: with GPT-2's shared pad/EOS id the shorter row's EOS
# fills the last column, so the mask shows no padding at all.
@pytest.mark.parametrize("prompts", [PROMPTS, ["Moscow is in", "Moscow is in the"]])
@pytest.mark.parametrize("unit", ["component", "head", "layer"])
def test_appended_eos_is_not_read_as_a_rows_last_token(
    gpt2_bridge_compat, monkeypatch, unit, prompts
):
    """A lone prompt has its appended EOS stripped, but a padded row keeps it."""
    from tokenizers.processors import TemplateProcessing

    from transformer_lens.tools.analysis import direct_logit_attribution

    model = gpt2_bridge_compat
    tokenizer = model.tokenizer
    answers = _answer_ids(model)[: len(prompts)]
    appends_eos = TemplateProcessing(
        single=f"$A {tokenizer.eos_token}",
        special_tokens=[(tokenizer.eos_token, tokenizer.eos_token_id)],
    )
    with monkeypatch.context() as patch:
        patch.setattr(tokenizer.backend_tokenizer, "post_processor", appends_eos)
        patch.setattr(model.cfg, "tokenizer_appends_eos", True)
        tokens, mask = model._to_tokens_and_mask(prompts)
        last_real = tokens.gather(1, (mask.sum(-1) - 1).unsqueeze(-1)).squeeze(-1)
        assert (last_real == tokenizer.eos_token_id).sum() == len(prompts) - 1
        batched = direct_logit_attribution(model, prompts, answer_tokens=answers, unit=unit)
        alone = [
            direct_logit_attribution(model, prompt, answer_tokens=answers[row : row + 1], unit=unit)
            for row, prompt in enumerate(prompts)
        ]
    for row, single in enumerate(alone):
        _assert_row_matches_alone(batched, row, single)
