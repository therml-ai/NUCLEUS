import torch

from nucleus.physics.poisson import GRID_SPACING


def interface_decay(sdf: torch.Tensor, band_width: float = 4.0 * GRID_SPACING) -> torch.Tensor:
    ramp = (sdf.abs() / band_width).clamp(max=1.0)
    return 1.0 - (1.0 - ramp) ** 2


def temperature_ansatz(
    nn: torch.Tensor,
    sdf: torch.Tensor,
    saturation_temperature,
    band_width: float = 2.0 * GRID_SPACING,
) -> torch.Tensor:
    # The heater's wall temperature is left to the network: Flash-X applies it on the wall
    # face, not at any cell center, and where the interface meets the heater Flash-X's
    # cell sits at saturation, which blending toward the wall temperature would override.
    return saturation_temperature + interface_decay(sdf, band_width) * nn
