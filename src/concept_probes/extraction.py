"""Extract residual-stream activations from a HF causal LM.

`hidden_states` indexing convention used throughout the library:
index 0 is the embeddings, 1..num_hidden_layers are the transformer
layers (the residual stream AFTER each block, i.e. resid_post).
"""

from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SITES = ("resid_post",)
TOKEN_POSITIONS = ("mean", "final")


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(device: str) -> torch.dtype:
    """bfloat16 on capable GPUs (large models don't fit in fp32), float32
    elsewhere."""
    if device.startswith("cuda") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def load_model(model: str, device: str | None = None):
    """(model, tokenizer, device) from a HF repo id."""
    device = device or pick_device()
    tokenizer = AutoTokenizer.from_pretrained(model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    loaded = AutoModelForCausalLM.from_pretrained(
        model, dtype=pick_dtype(device), device_map=device
    )
    loaded.eval()
    return loaded, tokenizer, device


def n_hidden_layers(model) -> int:
    return model.config.get_text_config().num_hidden_layers


def resolve_layers(model, layers: str | list[int]) -> list[int]:
    """"all" -> every transformer layer; otherwise validate explicit indices."""
    n = n_hidden_layers(model)
    if layers == "all":
        return list(range(1, n + 1))
    layers = sorted(set(layers))
    bad = [l for l in layers if not 0 <= l <= n]
    if bad:
        raise ValueError(f"Layers {bad} out of range (hidden_states indices are 0..{n})")
    return layers


@dataclass
class ActivationExtractor:
    """Pools chosen layers' hidden states over non-padding tokens.

    All requested layers are captured from a single forward pass per batch,
    so a full-depth sweep costs the same extraction time as a single layer.
    `token_position="mean"` averages over tokens; `"final"` takes the last
    non-padding token.
    """

    model: object
    tokenizer: object
    layers: list[int]
    site: str = "resid_post"
    token_position: str = "mean"

    def __post_init__(self) -> None:
        if self.site not in SITES:
            raise ValueError(f"Unknown site {self.site!r}. Available: {SITES}")
        if self.token_position not in TOKEN_POSITIONS:
            raise ValueError(
                f"Unknown token_position {self.token_position!r}. Available: {TOKEN_POSITIONS}"
            )

    @torch.no_grad()
    def extract(self, texts: list[str], batch_size: int = 16) -> dict[int, np.ndarray]:
        """{layer: (len(texts), hidden_dim) float32} of pooled activations."""
        per_layer: dict[int, list[np.ndarray]] = {layer: [] for layer in self.layers}
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = self.tokenizer(
                batch, return_tensors="pt", padding=True, truncation=True
            ).to(self.model.device)
            outputs = self.model(**encoded, output_hidden_states=True)
            mask = encoded["attention_mask"].unsqueeze(-1)
            # position of the last non-padding token; correct for both right-
            # and left-padded batches (Gemma and Llama 3 tokenizers pad left)
            positions = torch.arange(mask.shape[1], device=mask.device)
            final_idx = (encoded["attention_mask"] * positions).argmax(1)
            for layer in self.layers:
                # pool in float32: bf16 accumulation is too lossy for probes
                hidden = outputs.hidden_states[layer].float()  # (batch, seq, hidden)
                if self.token_position == "mean":
                    pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
                else:
                    pooled = hidden[torch.arange(len(batch)), final_idx]
                per_layer[layer].append(pooled.cpu().numpy())
        return {layer: np.concatenate(chunks, axis=0) for layer, chunks in per_layer.items()}

    @torch.no_grad()
    def extract_per_token(
        self, texts: list[str], batch_size: int = 8, max_tokens: int = 50
    ) -> dict[int, list[np.ndarray]]:
        """Per-text token activations (no pooling): {layer: [(n_tokens_i, d)]}.
        Keeps the last `max_tokens` non-padding tokens per text.
        """
        per_layer: dict[int, list[np.ndarray]] = {layer: [] for layer in self.layers}
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = self.tokenizer(
                batch, return_tensors="pt", padding=True, truncation=True
            ).to(self.model.device)
            outputs = self.model(**encoded, output_hidden_states=True)
            for i in range(len(batch)):
                keep = encoded["attention_mask"][i].nonzero(as_tuple=True)[0][-max_tokens:]
                for layer in self.layers:
                    per_layer[layer].append(
                        outputs.hidden_states[layer][i, keep, :].float().cpu().numpy()
                    )
        return per_layer
