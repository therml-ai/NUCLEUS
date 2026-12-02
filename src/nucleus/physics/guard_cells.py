import torch

# The Flash-X stencils ported here read neighbours out of guard cells; the ports
# leave a zero ring instead, so frames are grown by a halo before computing and
# cropped after. Row 0 of a (H, W) frame is the heater wall.


def _mirror_along(field: torch.Tensor, halo: int, dim: int) -> torch.Tensor:
    low = field.narrow(dim, 0, halo).flip(dim)
    high = field.narrow(dim, field.shape[dim] - halo, halo).flip(dim)
    return torch.cat([low, field, high], dim=dim)


def _pad_mirror(field: torch.Tensor, halo: int) -> torch.Tensor:
    """``(..., H, W)`` -> ``(..., H + 2*halo, W + 2*halo)``, each guard cell a copy of
    the interior cell mirrored about the boundary face: the i-th guard cell out holds
    the i-th interior cell in. This is the zero-gradient condition Flash-X's
    ``Grid_bcApplyToRegion`` and the PoolBoiling ``Grid_bcApplyToRegionSpecialized``
    apply, ``regionData(i) = regionData(2*guard+1-i)``; replicating the edge cell agrees
    with it only in the first guard cell."""
    if halo > field.shape[-1] or halo > field.shape[-2]:
        raise ValueError(f"a halo of {halo} cells is wider than the {tuple(field.shape[-2:])} frame it mirrors")
    return _mirror_along(_mirror_along(field, halo, -2), halo, -1)


def add_halo(field: torch.Tensor, halo: int) -> torch.Tensor:
    """``(..., H, W)`` -> ``(..., H + 2*halo, W + 2*halo)`` by mirroring the interior."""
    return field if halo == 0 else _pad_mirror(field, halo)


def crop_halo(field: torch.Tensor, halo: int) -> torch.Tensor:
    """Inverse of ``add_halo``: ``(..., H + 2*halo, W + 2*halo)`` -> ``(..., H, W)``."""
    return field if halo == 0 else field[..., halo:-halo, halo:-halo]


def _heater_rows(padded: torch.Tensor, halo: int, heater_rows: torch.Tensor, heater_mask=None) -> torch.Tensor:
    """``padded`` with its bottom ``halo`` rows replaced by ``heater_rows`` over the
    heater's columns. ``heater_mask`` ``(..., 1, W)`` marks them; ``None`` is the whole
    wall. As in Flash-X's ``Heater_applyBCToRegion``, a guard cell is on the heater
    when its x lies strictly within the heater, so the halo's columns past the domain
    edges never are."""
    if heater_mask is not None:
        outside = torch.zeros(*heater_mask.shape[:-1], halo, dtype=torch.bool, device=heater_mask.device)
        on_heater = torch.cat([outside, heater_mask.to(torch.bool), outside], dim=-1)
        heater_rows = torch.where(on_heater, heater_rows, padded[..., :halo, :])
    return torch.cat([heater_rows, padded[..., halo:, :]], dim=-2)


def _fixed_top_rows(padded: torch.Tensor, halo: int, top_temp, top_fixed=None) -> torch.Tensor:
    """``padded`` with its top ``halo`` rows reflected about ``top_temp``, a Dirichlet
    top as PoolBoiling's ``Grid_bcApplyToRegionSpecialized`` sets the temperature on its
    outflow: ``2*Tbulk - regionData(i)``. ``top_fixed`` (broadcastable bool) picks the
    samples it applies to; the others keep their mirrored rows."""
    reflected = 2.0 * top_temp - padded[..., -2 * halo:-halo, :].flip(-2)
    if top_fixed is not None:
        reflected = torch.where(top_fixed, reflected, padded[..., -halo:, :])
    return torch.cat([padded[..., :-halo, :], reflected], dim=-2)


def add_temperature_halo(
    temp: torch.Tensor, halo: int, wall_temp=None, heater_mask=None, top_temp=None, top_fixed=None
) -> torch.Tensor:
    """``add_halo`` for ``temp`` ``(..., H, W)``, with the heater rows reflected about
    ``wall_temp`` (scalar or ``(..., halo, W)``) so stencils see a Dirichlet wall.
    ``None`` keeps the zero-gradient wall mirroring gives, which is also the wall
    off the heater when ``heater_mask`` (see ``_heater_rows``) is given. ``top_temp``
    likewise fixes the temperature on the top boundary (see ``_fixed_top_rows``)."""
    padded = add_halo(temp, halo)
    if halo == 0:
        return padded
    if top_temp is not None:
        padded = _fixed_top_rows(padded, halo, top_temp, top_fixed)
    if wall_temp is None:
        return padded
    reflected = 2.0 * wall_temp - padded[..., halo:2 * halo, :].flip(-2)
    return _heater_rows(padded, halo, reflected, heater_mask)


def add_level_set_halo(
    sdf: torch.Tensor, halo: int, dy: float, contact_angle_degrees=None, heater_mask=None
) -> torch.Tensor:
    """``add_halo`` for ``sdf`` ``(..., H, W)``, with the heater rows extended at the
    contact-angle slope ``d(phi)/dn = cos(theta)``. ``None`` mirrors, which is the
    ``theta = 90`` case, and also the wall off the heater when ``heater_mask`` (see
    ``_heater_rows``) is given."""
    padded = add_halo(sdf, halo)
    if halo == 0 or contact_angle_degrees is None:
        return padded
    angle = torch.as_tensor(contact_angle_degrees, dtype=sdf.dtype, device=sdf.device)
    step = dy * torch.cos(torch.deg2rad(angle))
    rows = torch.arange(halo, 0, -1, dtype=sdf.dtype, device=sdf.device).reshape(-1, 1)
    ghost = padded[..., halo:halo + 1, :] - rows * step
    return _heater_rows(padded, halo, ghost, heater_mask)


def refill_guard_cells(field: torch.Tensor, halo: int) -> torch.Tensor:
    """Stand-in for ``Grid_fillGuardCells``: rewrite the outer ``halo`` ring of
    ``field`` ``(..., H, W)`` from its interior by mirroring, the boundary condition
    Flash-X gives the fields it refills between evaporation steps (``rhoc`` and the
    phase heat fluxes)."""
    return field if halo == 0 else _pad_mirror(crop_halo(field, halo), halo)
