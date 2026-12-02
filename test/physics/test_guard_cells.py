import math

import pytest
import torch

from nucleus.physics.guard_cells import (
    add_halo,
    add_level_set_halo,
    add_temperature_halo,
    crop_halo,
    refill_guard_cells,
)


def test_add_halo_mirrors_the_interior_and_crop_inverts_it():
    field = torch.arange(12, dtype=torch.float64).reshape(3, 4).expand(2, 3, 4)
    padded = add_halo(field, 2)
    assert padded.shape == (2, 7, 8)
    # as Flash-X's regionData(i) = regionData(2*guard+1-i): the i-th guard cell out
    # holds the i-th interior cell in
    assert torch.equal(padded[:, 1, 2:-2], field[:, 0])
    assert torch.equal(padded[:, 0, 2:-2], field[:, 1])
    assert torch.equal(padded[:, -1, 2:-2], field[:, -2])
    assert torch.equal(padded[:, 2:-2, 0], field[:, :, 1])
    assert padded[1, 0, 0] == field[1, 1, 1] and padded[1, -1, -1] == field[1, -2, -2]
    assert torch.equal(crop_halo(padded, 2), field)
    assert add_halo(field, 0) is field


def test_add_halo_rejects_a_halo_wider_than_the_frame():
    with pytest.raises(ValueError, match="wider"):
        add_halo(torch.zeros(3, 4), 4)


def test_temperature_halo_reflects_about_the_wall():
    height, width, halo = 5, 3, 2
    temp = torch.arange(height, dtype=torch.float64).reshape(-1, 1).expand(height, width)
    wall_temp = 10.0

    padded = add_temperature_halo(temp, halo, wall_temp)
    # ghost row halo-1 mirrors interior row 0, ghost row halo-2 mirrors row 1
    assert torch.allclose(padded[halo - 1, halo:-halo], 2 * wall_temp - temp[0])
    assert torch.allclose(padded[halo - 2, halo:-halo], 2 * wall_temp - temp[1])
    assert torch.equal(padded[halo:, halo:-halo], add_halo(temp, halo)[halo:, halo:-halo])
    assert torch.equal(add_temperature_halo(temp, halo, None), add_halo(temp, halo))


def test_level_set_halo_extends_at_the_contact_angle():
    height, width, halo, dy = 4, 3, 3, 0.25
    sdf = torch.full((height, width), 1.0, dtype=torch.float64)

    square = add_level_set_halo(sdf, halo, dy, None)
    assert torch.all(square[:halo] == 1.0)

    angled = add_level_set_halo(sdf, halo, dy, 60.0)
    step = dy * math.cos(math.radians(60.0))
    for ghost_row in range(halo):
        expected = 1.0 - (halo - ghost_row) * step
        assert torch.allclose(angled[ghost_row], torch.full((width + 2 * halo,), expected, dtype=torch.float64))


def test_level_set_halo_broadcasts_batched_contact_angle():
    sdf = torch.ones(2, 1, 4, 3, dtype=torch.float64)
    angles = torch.tensor([90.0, 0.0], dtype=torch.float64)[:, None, None, None]

    padded = add_level_set_halo(sdf, 2, 0.5, angles)
    assert torch.allclose(padded[0, 0, :2], torch.ones(2, 7, dtype=torch.float64))
    assert torch.allclose(padded[1, 0, 1], torch.full((7,), 0.5, dtype=torch.float64))
    assert torch.allclose(padded[1, 0, 0], torch.full((7,), 0.0, dtype=torch.float64))


def test_refill_guard_cells_overwrites_halo_by_mirroring_the_interior():
    field = torch.arange(36, dtype=torch.float64).reshape(6, 6)
    out = refill_guard_cells(field, 2)

    assert torch.equal(out[2:-2, 2:-2], field[2:-2, 2:-2])
    assert torch.equal(out[1, 2:-2], field[2, 2:-2])
    assert torch.equal(out[0, 2:-2], field[3, 2:-2])
    assert out[0, 0] == field[3, 3] and out[-1, -1] == field[-4, -4]
    assert refill_guard_cells(field, 0) is field


def test_a_fixed_top_temperature_reflects_the_top_rows_about_it():
    height, width, halo = 5, 3, 2
    temp = torch.arange(height, dtype=torch.float64).reshape(-1, 1).expand(height, width)

    padded = add_temperature_halo(temp, halo, top_temp=0.0)
    # as PoolBoiling's 2*Tbulk - regionData(i) on its outflow
    assert torch.allclose(padded[-halo, halo:-halo], -temp[-1])
    assert torch.allclose(padded[-1, halo:-halo], -temp[-2])
    assert torch.equal(padded[:-halo], add_halo(temp, halo)[:-halo])


def test_top_fixed_picks_the_samples_with_a_fixed_top_temperature():
    temp = torch.arange(5, dtype=torch.float64).reshape(1, 5, 1).expand(2, 5, 3) + 1.0
    top_fixed = torch.tensor([True, False])[:, None, None]

    padded = add_temperature_halo(temp, 2, top_temp=0.0, top_fixed=top_fixed)
    assert torch.equal(padded[0], add_temperature_halo(temp[0], 2, top_temp=0.0))
    assert torch.equal(padded[1], add_halo(temp[1], 2))


def test_heater_rows_cover_only_the_heater_columns():
    height, width, halo = 4, 5, 2
    temp = torch.arange(height, dtype=torch.float64).reshape(-1, 1).expand(height, width) + 1.0
    heater_mask = torch.tensor([[False, True, True, False, False]])
    on_heater = torch.cat([torch.zeros(halo, dtype=torch.bool), heater_mask[0], torch.zeros(halo, dtype=torch.bool)])

    padded = add_temperature_halo(temp, halo, wall_temp=10.0, heater_mask=heater_mask)
    whole_wall = add_temperature_halo(temp, halo, wall_temp=10.0)
    zero_gradient = add_halo(temp, halo)
    assert torch.equal(padded[:halo, on_heater], whole_wall[:halo, on_heater])
    assert torch.equal(padded[:halo, ~on_heater], zero_gradient[:halo, ~on_heater])
    assert torch.equal(padded[halo:], zero_gradient[halo:])

    sdf = torch.linspace(-1.0, 1.0, height * width, dtype=torch.float64).reshape(height, width)
    level_set = add_level_set_halo(sdf, halo, 0.1, 45.0, heater_mask=heater_mask)
    assert torch.equal(level_set[:halo, on_heater], add_level_set_halo(sdf, halo, 0.1, 45.0)[:halo, on_heater])
    assert torch.equal(level_set[:halo, ~on_heater], add_halo(sdf, halo)[:halo, ~on_heater])
