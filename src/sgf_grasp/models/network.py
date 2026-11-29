"""Compact GR-ConvNet-style backbones with language conditioning."""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return F.relu(inputs + self.block(inputs), inplace=True)


class FiLMFusion(nn.Module):
    """Apply feature-wise affine modulation from a global text embedding."""

    def __init__(self, visual_dim: int, text_dim: int) -> None:
        super().__init__()
        self.modulation = nn.Sequential(
            nn.Linear(text_dim, visual_dim),
            nn.GELU(),
            nn.Linear(visual_dim, visual_dim * 2),
        )
        # Start exactly at the visual baseline.
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, visual: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.modulation(text).chunk(2, dim=-1)
        gamma = gamma[:, :, None, None]
        beta = beta[:, :, None, None]
        return visual * (1.0 + gamma) + beta


class SpatialLanguageGate(nn.Module):
    """Residual local visual-text matching used by SGF-Grasp."""

    def __init__(
        self,
        visual_dim: int,
        text_dim: int,
        fusion_dim: int = 64,
        temperature: float = 0.1,
    ) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.visual_projection = nn.Conv2d(visual_dim, fusion_dim, kernel_size=1)
        self.text_projection = nn.Linear(text_dim, fusion_dim)
        self.temperature = temperature
        self.gate_strength = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        visual: torch.Tensor,
        text: torch.Tensor,
        base_fused: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        local = F.normalize(self.visual_projection(visual), dim=1)
        language = F.normalize(self.text_projection(text), dim=1)
        similarity = torch.einsum("bchw,bc->bhw", local, language)
        attention = torch.sigmoid(similarity / self.temperature).unsqueeze(1)
        strength = torch.tanh(self.gate_strength)
        fused = base_fused + strength * visual * attention
        return fused, attention


class DenseGraspNet(nn.Module):
    """Predict dense grasp maps with no, global, or spatial text fusion."""

    def __init__(
        self,
        image_channels: int = 3,
        base_channels: int = 32,
        text_dim: int = 512,
        fusion_dim: int = 64,
        fusion: Literal["none", "film", "spatial"] = "spatial",
        residual_blocks: int = 3,
    ) -> None:
        super().__init__()
        if fusion not in {"none", "film", "spatial"}:
            raise ValueError(f"Unsupported fusion mode: {fusion}")
        self.fusion_mode = fusion
        bottleneck_dim = base_channels * 4

        self.stem = nn.Sequential(
            nn.Conv2d(image_channels, base_channels, kernel_size=9, padding=4, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(base_channels * 2, bottleneck_dim, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(bottleneck_dim),
            nn.ReLU(inplace=True),
        )
        self.residual = nn.Sequential(
            *(ResidualBlock(bottleneck_dim) for _ in range(residual_blocks))
        )

        if fusion in {"film", "spatial"}:
            self.film = FiLMFusion(bottleneck_dim, text_dim)
        else:
            self.film = None
        if fusion == "spatial":
            self.spatial_gate = SpatialLanguageGate(
                bottleneck_dim,
                text_dim,
                fusion_dim=fusion_dim,
            )
        else:
            self.spatial_gate = None

        self.decode1 = nn.Sequential(
            nn.Conv2d(bottleneck_dim, base_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
        )
        self.decode2 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )
        self.heads = nn.ModuleDict(
            {
                name: nn.Conv2d(base_channels, 1, kernel_size=1)
                for name in ("quality", "cos", "sin", "width", "height")
            }
        )

    def forward(
        self,
        image: torch.Tensor,
        text_embedding: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if self.fusion_mode != "none" and text_embedding is None:
            raise ValueError(f"Fusion mode {self.fusion_mode!r} requires text_embedding")
        input_size = image.shape[-2:]
        visual = self.stem(image)
        visual = self.down1(visual)
        visual = self.down2(visual)
        visual = self.residual(visual)

        attention = None
        fused = visual
        if self.film is not None:
            assert text_embedding is not None
            fused = self.film(visual, text_embedding)
        if self.spatial_gate is not None:
            assert text_embedding is not None
            fused, attention = self.spatial_gate(visual, text_embedding, fused)

        decoded = F.interpolate(fused, scale_factor=2.0, mode="bilinear", align_corners=False)
        decoded = self.decode1(decoded)
        decoded = F.interpolate(decoded, size=input_size, mode="bilinear", align_corners=False)
        decoded = self.decode2(decoded)

        outputs = {name: head(decoded) for name, head in self.heads.items()}
        outputs["width"] = torch.sigmoid(outputs["width"])
        outputs["height"] = torch.sigmoid(outputs["height"])
        if attention is not None:
            outputs["attention"] = attention
        return outputs


def build_model(name: str, **kwargs: int | float) -> DenseGraspNet:
    """Build one of the controlled experiment variants."""

    mapping = {
        "vision_only": "none",
        "film_baseline": "film",
        "sgf_grasp": "spatial",
    }
    try:
        fusion = mapping[name]
    except KeyError as error:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted(mapping)}") from error
    return DenseGraspNet(fusion=fusion, **kwargs)
