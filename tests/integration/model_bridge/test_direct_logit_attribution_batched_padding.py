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
@pytest.mark.parametrize("unit", ["component", "head"])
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


def test_negative_pos_counts_from_each_rows_last_real_token(gpt2_bridge_compat):
    from transformer_lens.tools.analysis import direct_logit_attribution

    model = gpt2_bridge_compat
    batched = direct_logit_attribution(model, PROMPTS, answer_tokens=_answer_ids(model), pos=-2)
    for row, (prompt, answer) in enumerate(zip(PROMPTS, ANSWERS)):
        alone = direct_logit_attribution(model, prompt, answer_tokens=answer, pos=-2)
        _assert_row_matches_alone(batched, row, alone)


def test_left_padding_is_unchanged(gpt2_bridge_compat):
    from transformer_lens.tools.analysis import direct_logit_attribution

    model = gpt2_bridge_compat
    tokenizer = model.tokenizer
    original = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        batched = direct_logit_attribution(model, PROMPTS, answer_tokens=_answer_ids(model))
    finally:
        tokenizer.padding_side = original
    for row, (prompt, answer) in enumerate(zip(PROMPTS, ANSWERS)):
        alone = direct_logit_attribution(model, prompt, answer_tokens=answer)
        _assert_row_matches_alone(batched, row, alone)


def test_slice_pos_on_right_padded_batch_is_rejected(gpt2_bridge_compat):
    from transformer_lens.tools.analysis import direct_logit_attribution

    model = gpt2_bridge_compat
    with pytest.raises(ValueError, match="right-padded"):
        direct_logit_attribution(model, PROMPTS, answer_tokens=_answer_ids(model), pos=(-3, 5))


def test_pos_beyond_a_rows_real_tokens_is_rejected(gpt2_bridge_compat):
    from transformer_lens.tools.analysis import direct_logit_attribution

    model = gpt2_bridge_compat
    with pytest.raises(ValueError, match="outside the real tokens"):
        direct_logit_attribution(model, PROMPTS, answer_tokens=_answer_ids(model), pos=9)


@pytest.mark.parametrize("unit", ["component", "head", "layer"])
def test_opt_flattened_cache_entries_do_not_break_row_gather(unit):
    """OPT caches ``[batch * pos, d]`` entries beside the positional ones."""
    from transformer_lens.model_bridge.bridge import TransformerBridge
    from transformer_lens.tools.analysis import direct_logit_attribution

    model = TransformerBridge.boot_transformers("facebook/opt-125m", device="cpu")
    model.enable_compatibility_mode()
    model.eval()
    prompts = PROMPTS[:3]
    answers = ANSWERS[:3]
    ids = torch.tensor([model.to_single_token(a) for a in answers])
    batched = direct_logit_attribution(model, prompts, answer_tokens=ids, unit=unit)
    for row, (prompt, answer) in enumerate(zip(prompts, answers)):
        alone = direct_logit_attribution(model, prompt, answer_tokens=answer, unit=unit)
        _assert_row_matches_alone(batched, row, alone)
