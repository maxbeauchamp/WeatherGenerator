"""Stream options of the sea-ice work: spatial `domain` (lat/lon box) and channel `perturb`."""

import numpy as np
from numpy.typing import NDArray


def domain_indices(domain, lats: NDArray, lons: NDArray) -> NDArray[np.int64] | None:
    """
    Indices of the grid points inside a lat/lon box, or None without a domain.

    domain: {lat_min, lat_max, lon_min, lon_max} (degrees, all optional); lon_min > lon_max is a box
    crossing the dateline. Same convention as the `domain` of the grep reader (readers_extra).
    """
    if not domain:
        return None
    lat_min, lat_max = domain.get("lat_min", -90.0), domain.get("lat_max", 90.0)
    lo0, lo1 = domain.get("lon_min", -180.0), domain.get("lon_max", 180.0)
    inside = (lats >= lat_min) & (lats <= lat_max)
    if lo0 <= lo1:
        inside &= (lons >= lo0) & (lons <= lo1)
    else:
        inside &= (lons >= lo0) | (lons <= lo1)
    idx = np.flatnonzero(inside)
    assert len(idx) > 0, f"domain {dict(domain)} keeps no grid point"
    return idx


def perturb_indices(perturb, variables: list[str]) -> dict[int, float]:
    """
    Stream config `perturb: {channel: delta}` -> {index in `variables`: delta}; {} without it.
    Used for forcing-sensitivity inferences (e.g. 2 m temperature + 5 K).
    """
    if not perturb:
        return {}
    unknown = [ch for ch in perturb if ch not in variables]
    assert not unknown, f"perturb: unknown channels {unknown}"
    return {variables.index(ch): float(d) for ch, d in perturb.items()}


def apply_perturbation(data: NDArray, perturb: dict[int, float]) -> NDArray:
    """data (time, channel, grid) in raw units: adds delta to each perturbed channel, in place."""
    for c, delta in perturb.items():
        data[:, c, :] += delta
    return data
