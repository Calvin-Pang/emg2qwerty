"""Fixed, reproducible channel masking for emg2qwerty channel-ablation runs.

The transform expects the output of emg2qwerty.transforms.ToTensor:
    (time, bands=2, electrode_channels=16)

For each wrist independently, it retains exactly ``keep_channels`` electrode
channels and zeros all remaining channels. The input shape is unchanged, so the
baseline TDS-CTC model and its 528-feature input configuration do not need to
be modified. A seeded permutation makes subsets reproducible and nested across
K when the same seed is used (e.g., K=4 is a subset of K=8).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch


@dataclass
class FixedChannelMask:
    """Keep a fixed number of channels per band and zero the rest.

    Args:
        keep_channels: Number of active electrode channels per wrist (1..16).
        seed: Seed used to create independent but reproducible subsets per band.
        num_bands: Number of bands in the input. The course data use two wrists.
        num_channels: Number of electrode channels per band. The course data use 16.
        band_dim: Dimension containing the bands in the tensor (default: 1).
        channel_dim: Dimension containing electrode channels (default: 2).

    The transform is applied after ToTensor and before band rotation / STFT.
    It does not mutate the input tensor.
    """

    keep_channels: int = 16
    seed: int = 42
    num_bands: int = 2
    num_channels: int = 16
    band_dim: int = 1
    channel_dim: int = 2
    selected_channels: list[list[int]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not 1 <= self.keep_channels <= self.num_channels:
            raise ValueError(
                f"keep_channels must be in [1, {self.num_channels}], "
                f"got {self.keep_channels}"
            )
        if self.num_bands < 1 or self.num_channels < 1:
            raise ValueError("num_bands and num_channels must be positive")
        rng = np.random.default_rng(self.seed)
        self.selected_channels = [
            sorted(int(i) for i in rng.permutation(self.num_channels)[: self.keep_channels])
            for _ in range(self.num_bands)
        ]

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(tensor).__name__}")
        band_dim = self.band_dim % tensor.ndim
        channel_dim = self.channel_dim % tensor.ndim
        if band_dim == channel_dim:
            raise ValueError("band_dim and channel_dim must be different")
        if tensor.shape[band_dim] != self.num_bands:
            raise ValueError(
                f"Expected {self.num_bands} bands at dim {band_dim}, "
                f"got shape {tuple(tensor.shape)}"
            )
        if tensor.shape[channel_dim] != self.num_channels:
            raise ValueError(
                f"Expected {self.num_channels} electrode channels at dim {channel_dim}, "
                f"got shape {tuple(tensor.shape)}"
            )

        # Construct [bands, channels] mask, then reshape it to broadcast over time.
        mask = torch.zeros(
            (self.num_bands, self.num_channels),
            dtype=tensor.dtype,
            device=tensor.device,
        )
        for band, keep in enumerate(self.selected_channels):
            keep_tensor = torch.as_tensor(keep, dtype=torch.long, device=tensor.device)
            mask[band, keep_tensor] = 1

        shape = [1] * tensor.ndim
        shape[band_dim] = self.num_bands
        shape[channel_dim] = self.num_channels
        return tensor * mask.reshape(shape)

    @property
    def total_active_channels(self) -> int:
        return self.keep_channels * self.num_bands

    def describe(self) -> str:
        return (
            f"keep={self.keep_channels}/{self.num_channels} per band; "
            f"total_active={self.total_active_channels}; "
            f"selected={self.selected_channels}"
        )


@dataclass
class SpecifiedChannelMask:
    """Zero specified global electrode channels (1-based, across both wrists).

    Input shape follows ToTensor:
        (time, wrists=2, electrodes_per_wrist=16)

    Global channels 1-16 map to wrist 0.
    Global channels 17-32 map to wrist 1.
    """

    ablate_channels: Sequence[int] = field(default_factory=list)
    num_bands: int = 2
    num_channels: int = 16
    band_dim: int = 1
    channel_dim: int = 2

    def __post_init__(self) -> None:
        self.ablate_channels = sorted(set(int(c) for c in self.ablate_channels))

        total_channels = self.num_bands * self.num_channels
        invalid = [
            c for c in self.ablate_channels
            if c < 1 or c > total_channels
        ]
        if invalid:
            raise ValueError(
                f"Channel indices must be in [1, {total_channels}], "
                f"got {invalid}"
            )

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(tensor):
            raise TypeError(
                f"Expected torch.Tensor, got {type(tensor).__name__}"
            )

        band_dim = self.band_dim % tensor.ndim
        channel_dim = self.channel_dim % tensor.ndim

        if band_dim == channel_dim:
            raise ValueError("band_dim and channel_dim must be different")

        if tensor.shape[band_dim] != self.num_bands:
            raise ValueError(
                f"Expected {self.num_bands} wrists at dim {band_dim}, "
                f"got shape {tuple(tensor.shape)}"
            )

        if tensor.shape[channel_dim] != self.num_channels:
            raise ValueError(
                f"Expected {self.num_channels} electrodes at dim {channel_dim}, "
                f"got shape {tuple(tensor.shape)}"
            )

        mask = torch.ones(
            (self.num_bands, self.num_channels),
            dtype=tensor.dtype,
            device=tensor.device,
        )

        for channel in self.ablate_channels:
            zero_based = channel - 1
            wrist = zero_based // self.num_channels
            electrode = zero_based % self.num_channels
            mask[wrist, electrode] = 0

        shape = [1] * tensor.ndim
        shape[band_dim] = self.num_bands
        shape[channel_dim] = self.num_channels

        return tensor * mask.reshape(shape)

    def describe(self) -> str:
        return (
            f"ablated_channels={self.ablate_channels}; "
            f"total_ablated={len(self.ablate_channels)}"
        )
