import numpy as np
import pytest
import torch

from concept_probes.extraction import ActivationExtractor


class _Encoding(dict):
    def to(self, device):
        return self


class _CharTokenizer:
    """One token per character, padded on the configured side."""

    pad_token_id = 0

    def __init__(self, padding_side: str):
        self.padding_side = padding_side

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True):
        ids = [[ord(ch) % 100 + 1 for ch in text] for text in texts]
        width = max(len(row) for row in ids)
        input_ids, attention_mask = [], []
        for row in ids:
            pad = [self.pad_token_id] * (width - len(row))
            mask = [1] * len(row)
            if self.padding_side == "left":
                input_ids.append(pad + row)
                attention_mask.append([0] * len(pad) + mask)
            else:
                input_ids.append(row + pad)
                attention_mask.append(mask + [0] * len(pad))
        return _Encoding(
            input_ids=torch.tensor(input_ids), attention_mask=torch.tensor(attention_mask)
        )


class _Model(torch.nn.Module):
    """Hidden state at each position is the token's own embedding, so a
    pooled vector depends only on which tokens were pooled."""

    device = torch.device("cpu")

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.embed = torch.nn.Embedding(128, 4)

    def forward(self, input_ids, attention_mask, output_hidden_states=True):
        hidden = self.embed(input_ids)

        class _Out:
            hidden_states = (hidden, hidden)

        return _Out()


@pytest.mark.parametrize("padding_side", ["right", "left"])
@pytest.mark.parametrize("token_position", ["final", "mean"])
def test_batched_extraction_matches_one_at_a_time(padding_side, token_position):
    texts = ["a cat", "the quick brown fox", "hi"]
    extractor = ActivationExtractor(
        model=_Model(), tokenizer=_CharTokenizer(padding_side),
        layers=[1], token_position=token_position,
    )
    batched = extractor.extract(texts, batch_size=3)[1]
    single = extractor.extract(texts, batch_size=1)[1]
    np.testing.assert_allclose(batched, single, atol=1e-6)
