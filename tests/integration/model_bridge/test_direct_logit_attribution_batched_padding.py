"""DLA on a batch of strings of different token lengths.

``direct_logit_attribution`` reads every row at the same position (``pos=-1``).
GPT-2's tokenizer pads shorter rows on the right, so the shorter prompts are
read at a pad token. Each row of a batched call should equal that prompt run
alone; today it does not, hence the strict xfail (it flips when fixed).
GPT-2 BOS and pad share an id, so a fix must use the attention mask.
"""

import pytest
import torch

PROMPTS = ["The Eiffel Tower is located in the city of", "The capital of Italy is"]
ANSWERS = [" Paris", " Rome"]


@pytest.mark.xfail(strict=True, reason="DLA reads pad positions for right-padded batches")
@pytest.mark.parametrize("unit", ["component", "head"])
def test_batched_rows_match_single_prompt_runs(gpt2_bridge_compat, unit):
    from transformer_lens.tools.analysis import direct_logit_attribution

    model = gpt2_bridge_compat
    ids = [model.to_single_token(a) for a in ANSWERS]
    batched = direct_logit_attribution(
        model, PROMPTS, answer_tokens=torch.tensor(ids), unit=unit
    ).attribution.sum(0)
    for row, (prompt, answer) in enumerate(zip(PROMPTS, ANSWERS)):
        alone = direct_logit_attribution(model, prompt, answer_tokens=answer, unit=unit)
        assert batched[row].item() == pytest.approx(alone.attribution.sum().item(), abs=1e-2)
