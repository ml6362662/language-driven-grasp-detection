import torch

from sgf_grasp.losses.dense import dense_grasp_loss, spatial_ranking_loss
from sgf_grasp.models.network import build_model


def test_all_model_variants_preserve_image_resolution() -> None:
    image = torch.randn(2, 3, 64, 64)
    text = torch.randn(2, 32)
    for name in ("vision_only", "film_baseline", "sgf_grasp"):
        model = build_model(name, base_channels=8, text_dim=32, fusion_dim=8)
        outputs = model(image, None if name == "vision_only" else text)
        for key in ("quality", "cos", "sin", "width", "height"):
            assert outputs[key].shape == (2, 1, 64, 64)
        assert ("attention" in outputs) == (name == "sgf_grasp")


def test_dense_loss_backpropagates_through_spatial_model() -> None:
    model = build_model("sgf_grasp", base_channels=8, text_dim=32, fusion_dim=8)
    image = torch.randn(2, 3, 64, 64)
    text = torch.randn(2, 32)
    predictions = model(image, text)
    targets = {
        "quality": torch.zeros(2, 1, 64, 64),
        "cos": torch.zeros(2, 1, 64, 64),
        "sin": torch.zeros(2, 1, 64, 64),
        "width": torch.zeros(2, 1, 64, 64),
        "height": torch.zeros(2, 1, 64, 64),
    }
    targets["quality"][:, :, 24:40, 24:40] = 1.0
    targets["cos"][:, :, 24:40, 24:40] = 1.0
    targets["width"][:, :, 24:40, 24:40] = 0.25
    targets["height"][:, :, 24:40, 24:40] = 0.10
    losses = dense_grasp_loss(predictions, targets)
    losses["loss"].backward()
    assert model.stem[0].weight.grad is not None
    assert model.spatial_gate is not None
    assert model.spatial_gate.gate_strength.grad is not None


def test_spatial_ranking_loss_handles_valid_and_empty_pairs() -> None:
    attention = torch.full((1, 1, 8, 8), 0.5, requires_grad=True)
    positive = torch.zeros(1, 1, 16, 16)
    negative = torch.zeros(1, 1, 16, 16)
    positive[:, :, :8, :8] = 1.0
    negative[:, :, 8:, 8:] = 1.0
    loss = spatial_ranking_loss(attention, positive, negative, margin=0.2)
    assert torch.isclose(loss, torch.tensor(0.2))
    loss.backward()
    assert attention.grad is not None

    empty = spatial_ranking_loss(attention.detach(), positive, torch.zeros_like(negative))
    assert empty.item() == 0.0

    disabled = spatial_ranking_loss(
        attention.detach(),
        positive,
        negative,
        valid_mask=torch.tensor([False]),
    )
    assert disabled.item() == 0.0
