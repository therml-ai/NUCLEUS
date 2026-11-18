import torch

from nucleus.physics.ansatz import temperature_ansatz

SPACING = 1.0 / 32


def _sdf_with_a_contact_line(height: int = 8, width: int = 8) -> torch.Tensor:
    """(H, W) sdf of a vertical interface through column 3's centers, down to the heater row."""
    x_centers = (torch.arange(width, dtype=torch.float64) - 3) * SPACING
    return x_centers.expand(height, width).clone()


def test_the_interface_is_at_saturation_on_the_heater_row_too():
    sdf = _sdf_with_a_contact_line()
    temperature = temperature_ansatz(torch.full_like(sdf, 5.0), sdf, 0.25, band_width=2 * SPACING)
    # Flash-X's cell where the interface meets the heater sits at saturation
    torch.testing.assert_close(temperature[:, 3], torch.full((sdf.shape[0],), 0.25, dtype=torch.float64))


def test_the_network_sets_the_temperature_beyond_the_band():
    sdf = _sdf_with_a_contact_line()
    network = torch.rand_like(sdf)
    temperature = temperature_ansatz(network, sdf, 0.25, band_width=2 * SPACING)
    beyond = sdf.abs() >= 2 * SPACING
    # the heater rows included: the network, not the ansatz, sets the wall temperature
    torch.testing.assert_close(temperature[beyond], 0.25 + network[beyond])
