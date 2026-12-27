"""Stream `domain` of the anemoi reader (ERA5 restricted to a latitude band, sea-ice work)."""

import numpy as np
import pytest

from weathergen.datasets.domain import domain_indices


def _grid():
    lats, lons = np.meshgrid(np.linspace(-89.5, 89.5, 180), np.linspace(-179.5, 179.5, 360))
    return lats.ravel().astype(np.float32), lons.ravel().astype(np.float32)


def test_no_domain_is_off():
    lats, lons = _grid()
    assert domain_indices(None, lats, lons) is None
    assert domain_indices({}, lats, lons) is None


def test_latitude_band():
    lats, lons = _grid()
    idx = domain_indices({"lat_min": 40.0}, lats, lons)
    assert np.all(lats[idx] >= 40.0)
    assert len(idx) == int((lats >= 40.0).sum())
    # a cap north of 40N is about (1 - sin 40) / 2 = 18 % of the sphere, but 28 % of a regular grid
    assert 0.25 < len(idx) / len(lats) < 0.30


def test_dateline_box():
    lats, lons = _grid()
    idx = domain_indices({"lon_min": 170.0, "lon_max": -170.0}, lats, lons)
    assert np.all((lons[idx] >= 170.0) | (lons[idx] <= -170.0))
    assert len(idx) == 20 * 180


def test_empty_domain_fails():
    lats, lons = _grid()
    with pytest.raises(AssertionError):
        domain_indices({"lat_min": 95.0}, lats, lons)


def test_perturb_off_and_on():
    from weathergen.datasets.domain import apply_perturbation, perturb_indices

    variables = ["10u", "2t", "2d", "tp"]
    assert perturb_indices(None, variables) == {} and perturb_indices({}, variables) == {}
    idx = perturb_indices({"2t": 5, "2d": 5.0}, variables)
    assert idx == {1: 5.0, 2: 5.0}
    data = np.zeros((3, 4, 6), dtype=np.float32)
    out = apply_perturbation(data, idx)
    np.testing.assert_allclose(out[:, 1:3], 5.0)
    np.testing.assert_allclose(out[:, [0, 3]], 0.0)
    with pytest.raises(AssertionError):
        perturb_indices({"t2m": 5}, variables)
