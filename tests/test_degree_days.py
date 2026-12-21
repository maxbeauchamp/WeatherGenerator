"""Degree-day forcing features (scripts/make_degree_days.py, xp_09)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "make_degree_days", Path(__file__).parents[1] / "scripts" / "make_degree_days.py"
)
mdd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mdd)


def test_degree_days_against_loop():
    rng = np.random.default_rng(0)
    t = (mdd.T0 + 8 * rng.standard_normal((400, 3))).astype(np.float32)
    out = mdd.degree_days(t, windows=(30, 366))
    assert list(out) == ["pdd30", "ndd30", "pdd366", "ndd366"]
    for d in (29, 100, 365, 399):
        for w in (30, 366):
            if d < w - 1:
                assert np.isnan(out[f"pdd{w}"][d]).all()
                continue
            win = t[d - w + 1 : d + 1].astype(np.float64)
            np.testing.assert_allclose(
                out[f"pdd{w}"][d], np.maximum(win - mdd.T0, 0).sum(0), rtol=1e-5
            )
            np.testing.assert_allclose(
                out[f"ndd{w}"][d], np.maximum(mdd.T0 - win, 0).sum(0), rtol=1e-5
            )
    assert np.isnan(out["pdd30"][28]).all() and np.isfinite(out["pdd30"][29]).all()


def test_pdd_minus_ndd_is_sum_of_anomaly():
    t = np.linspace(250, 290, 60, dtype=np.float32)[:, None]
    out = mdd.degree_days(t, windows=(30,))
    d = 45
    np.testing.assert_allclose(
        out["pdd30"][d] - out["ndd30"][d], (t[d - 29 : d + 1] - mdd.T0).sum(0), rtol=1e-5
    )


def test_daily_mean():
    dates = np.arange("2000-01-01T00", "2000-01-03T00", 6, dtype="datetime64[h]")
    vals = np.arange(8, dtype=np.float32)[:, None] * np.ones((1, 2), dtype=np.float32)
    days, m = mdd.daily_mean(vals, dates)
    assert list(days.astype(str)) == ["2000-01-01", "2000-01-02"]
    np.testing.assert_allclose(m[:, 0], [1.5, 5.5])
    with pytest.raises(AssertionError):
        mdd.daily_mean(vals[:-1], dates[:-1])


def test_write_zarr_layout(tmp_path):
    xr = pytest.importorskip("xarray")
    pytest.importorskip("zarr")
    days = np.arange("2000-01-01", "2000-01-11", dtype="datetime64[D]")
    lats, lons = np.array([45.0, 60.0, 80.0]), np.array([-170.0, 0.0, 120.0])
    feats = {
        v: np.full((10, 3), i, dtype=np.float32) + np.arange(10)[:, None]
        for i, v in enumerate(mdd.VARS)
    }
    mask = np.ones(10, dtype=bool)
    mdd.write_zarr(tmp_path / "dd.zarr", days, lats, lons, feats, mask)
    ds = xr.open_zarr(tmp_path / "dd.zarr")
    assert ds["pdd30"].dims == ("time", "y", "x") and ds["pdd30"].shape == (10, 1, 3)
    np.testing.assert_allclose(ds["nav_lat"].values.ravel(), lats)
    np.testing.assert_allclose(float(ds["ndd30"].values[3, 0, 2]), 1 + 3)
    np.testing.assert_allclose(float(ds["pdd30_mean"]), 4.5)


def test_grep_reader_reads_the_zarr(tmp_path):
    """The output zarr is read by the GREP reader of the CICE stream (1 x N curvilinear grid)."""
    grep = pytest.importorskip("weathergen.readers_extra.data_reader_grep")
    from weathergen.datasets.data_reader_base import TimeWindowHandler

    days = np.arange("2000-01-01", "2000-01-11", dtype="datetime64[D]")
    lats, lons = np.array([45.0, 60.0, 80.0]), np.array([-170.0, 0.0, 120.0])
    feats = {v: np.full((10, 3), i, dtype=np.float32) for i, v in enumerate(mdd.VARS)}
    feats["pdd30"] = feats["pdd30"] + np.arange(10, dtype=np.float32)[:, None]
    mdd.write_zarr(tmp_path / "dd.zarr", days, lats, lons, feats, np.ones(10, dtype=bool))

    tw = TimeWindowHandler(
        np.datetime64("2000-01-01T00:00"),
        np.datetime64("2000-01-10T00:00"),
        np.timedelta64(24, "h"),
        np.timedelta64(24, "h"),
    )
    info = {"name": "DD", "type": "grep", "source": mdd.VARS, "target": []}
    reader = grep.DataReaderGREP(tw, tmp_path / "dd.zarr", info, "train")
    rd = reader.get_source(3)
    assert rd.data.shape == (3, 4)
    np.testing.assert_allclose(rd.coords[:, 0], lats)
    # raw values by channel (the reader may reorder the channels); pdd30 = 3 on day 3
    col = {ch: rd.data[:, i] for i, ch in enumerate(reader.source_channels)}
    assert sorted(col) == sorted(mdd.VARS)
    np.testing.assert_allclose(col["pdd30"], 3.0)
    np.testing.assert_allclose(col["ndd366"], float(mdd.VARS.index("ndd366")))
    # statistics read from <var>_mean / <var>_std
    i = reader.source_idx[reader.source_channels.index("pdd30")]
    np.testing.assert_allclose(reader.mean[i], 4.5)
    np.testing.assert_allclose(reader.stdev[i], np.std(np.arange(10)), rtol=1e-5)
