"""Spatial domain of a stream (stream config `domain`), sea-ice work: keep only a lat/lon box."""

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
