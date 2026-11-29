"""Frozen CLIP text encoder wrapper.

Model weights are intentionally not downloaded during package import. Call
``from_pretrained`` only after the model artifact is available locally or
network access has been approved.
"""

from __future__ import annotations

import torch
from torch import nn


class FrozenClipTextEncoder(nn.Module):
    def __init__(self, tokenizer: object, model: nn.Module) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.model = model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        local_files_only: bool = False,
    ) -> FrozenClipTextEncoder:
        from transformers import AutoTokenizer, CLIPTextModelWithProjection

        tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            local_files_only=local_files_only,
        )
        model = CLIPTextModelWithProjection.from_pretrained(
            model_name_or_path,
            local_files_only=local_files_only,
        )
        return cls(tokenizer, model)

    @torch.no_grad()
    def forward(self, texts: list[str], device: torch.device) -> torch.Tensor:
        tokens = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        )
        tokens = {key: value.to(device) for key, value in tokens.items()}
        outputs = self.model(**tokens)
        return outputs.text_embeds.float()
