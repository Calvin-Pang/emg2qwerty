import torch
from channel_ablation import FixedChannelMask, SpecifiedChannelMask
#from channel_ablation import FixedChannelMask


def test_mask_preserves_shape_and_keeps_k_per_band():
    x = torch.ones(7, 2, 16)
    transform = FixedChannelMask(keep_channels=4, seed=42)
    y = transform(x)
    assert y.shape == x.shape
    assert torch.all(y.sum(dim=-1) == 4)
    assert torch.all((y == 0) | (y == 1))


def test_mask_is_reproducible_and_nested_for_same_seed():
    masks = {
        k: FixedChannelMask(keep_channels=k, seed=123).selected_channels
        for k in (2, 4, 8, 12, 16)
    }
    for band in range(2):
        assert set(masks[2][band]).issubset(masks[4][band])
        assert set(masks[4][band]).issubset(masks[8][band])
        assert set(masks[8][band]).issubset(masks[12][band])
        assert set(masks[12][band]).issubset(masks[16][band])
    assert masks == {
        k: FixedChannelMask(keep_channels=k, seed=123).selected_channels
        for k in (2, 4, 8, 12, 16)
    }


def test_input_is_not_mutated():
    x = torch.ones(3, 2, 16)
    original = x.clone()
    _ = FixedChannelMask(keep_channels=8, seed=5)(x)
    assert torch.equal(x, original)


def test_specified_mask_zeros_exact_global_channels():
    x = torch.ones(7, 2, 16)
    transform = SpecifiedChannelMask(ablate_channels=[1, 16, 17, 32])
    y = transform(x)

    assert y.shape == x.shape
    assert torch.all(y[:, 0, 0] == 0)   # Channel 1
    assert torch.all(y[:, 0, 15] == 0)  # Channel 16
    assert torch.all(y[:, 1, 0] == 0)   # Channel 17
    assert torch.all(y[:, 1, 15] == 0)  # Channel 32
    assert torch.sum(y == 0).item() == 7 * 4


def test_specified_mask_preserves_unselected_channels():
    x = torch.ones(5, 2, 16)
    y = SpecifiedChannelMask(ablate_channels=[2, 18])(x)

    assert torch.all(y[:, 0, 1] == 0)
    assert torch.all(y[:, 1, 1] == 0)
    assert torch.all(y[:, 0, 0] == 1)
    assert torch.all(y[:, 1, 0] == 1)


def test_specified_mask_does_not_mutate_input():
    x = torch.ones(3, 2, 16)
    original = x.clone()

    _ = SpecifiedChannelMask(ablate_channels=[1, 17])(x)

    assert torch.equal(x, original)


def test_specified_mask_rejects_invalid_channel_indices():
    import pytest

    with pytest.raises(ValueError):
        SpecifiedChannelMask(ablate_channels=[0])

    with pytest.raises(ValueError):
        SpecifiedChannelMask(ablate_channels=[33])
