#!/usr/bin/env python
"""
Degree-day forcing features for the sea-ice model (xp_09), as in GenSIM (Finn et al., 2025,
arXiv:2508.14984): positive and negative degree days of the 2 m temperature over the past 30 and
366 days, threshold 271.35 K (sea-water freezing point). They give the model a memory of the
atmospheric forcing (accumulated warming / cooling) that one day of ERA5 does not carry.

    T_d     = daily mean 2 m temperature (mean of the 6-hourly values 00, 06, 12, 18 UTC)
    pdd_w(d) = sum_{j=d-w+1..d} max(T_j - T0, 0)      [K day]
    ndd_w(d) = sum_{j=d-w+1..d} max(T0 - T_j, 0)      [K day]   w = 30, 366

Day d includes day d itself (same window as the ERA5 forcing of that day). Output: a zarr read by
the GREP reader (readers_extra), daily, on the ERA5 points north of LAT_MIN as a 1 x N
"curvilinear" grid (nav_lat / nav_lon), with the <var>_mean / <var>_std statistics of the
training years.

    ERA5=<the anemoi zarr of the ERA5 stream (1 h)>
    uv run --offline python scripts/make_degree_days.py --era5 $ERA5 \
        --out $WORK/shared_work/assets/era5_degree_days_n40_1993_2024.zarr
"""

import argparse
import logging
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numpy.typing import NDArray

T0 = 271.35  # K, threshold of GenSIM (freezing point of sea water)
WINDOWS = (30, 366)
VARS = [f"{s}dd{w}" for w in WINDOWS for s in ("p", "n")]  # pdd30, ndd30, pdd366, ndd366

_logger = logging.getLogger("make_degree_days")


def degree_days(t_daily: NDArray, t0: float = T0, windows=WINDOWS) -> dict[str, NDArray]:
    """
    t_daily: (days, points) daily mean temperature [K]. Returns {name: (days, points)}, NaN for the
    first w - 1 days of a window w (incomplete window).
    """
    out = {}
    for sign, x in (("p", np.maximum(t_daily - t0, 0.0)), ("n", np.maximum(t0 - t_daily, 0.0))):
        c = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0, dtype=np.float64)])
        for w in windows:
            s = np.full(x.shape, np.nan, dtype=np.float32)
            s[w - 1 :] = (c[w:] - c[:-w]).astype(np.float32)
            out[f"{sign}dd{w}"] = s
    return {v: out[v] for v in [f"{s}dd{w}" for w in windows for s in ("p", "n")]}


def daily_mean(values: NDArray, dates: NDArray) -> tuple[NDArray, NDArray]:
    """values (times, points) at sub-daily dates -> (days, points) daily means, complete days."""
    days = dates.astype("datetime64[D]")
    udays, idx, counts = np.unique(days, return_inverse=True, return_counts=True)
    assert np.all(counts == counts[0]), f"incomplete days: {udays[counts != counts[0]][:5]}"
    sums = np.zeros((len(udays), values.shape[1]), dtype=np.float64)
    np.add.at(sums, idx, values)
    return udays, (sums / counts[:, None]).astype(np.float32)


def _read_year(args):
    path, year, var, freq, grid_idx, block = args
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")  # spawned worker
    import anemoi.datasets as anemoi_datasets

    ds = anemoi_datasets.open_dataset(
        path, start=f"{year}-01-01", end=f"{year}-12-31", frequency=freq, select=[var]
    )
    # read by blocks of times: an anemoi selection may still load every variable of the zarr
    # chunks, and a whole year at once ran out of memory (CASSANDRA job 105901)
    blocks = [
        ds[i : i + block][:, 0, 0, :][:, grid_idx].astype(np.float32)  # (t, var, ens, grid)
        for i in range(0, len(ds), block)
    ]
    vals = np.concatenate(blocks)
    days, t_daily = daily_mean(vals, np.asarray(ds.dates))
    _logger.info(f"{year}: {len(ds.dates)} times -> {len(days)} days")
    return days, t_daily


def write_zarr(out, days, lats, lons, feats, stat_mask):
    import xarray as xr

    n = len(lats)
    data_vars = {
        v: (("time", "y", "x"), a[:, None, :], {"units": "K day"}) for v, a in feats.items()
    }
    for v, a in feats.items():  # training-years statistics, read by the GREP reader
        data_vars[f"{v}_mean"] = ((), np.float32(np.nanmean(a[stat_mask])))
        data_vars[f"{v}_std"] = ((), np.float32(np.nanstd(a[stat_mask])))
    ds = xr.Dataset(
        data_vars,
        coords={
            "time": days.astype("datetime64[ns]"),
            "nav_lat": (("y", "x"), lats[None, :].astype(np.float32)),
            "nav_lon": (("y", "x"), lons[None, :].astype(np.float32)),
        },
        attrs={
            "description": "ERA5 2 m temperature degree days (GenSIM features), "
            f"threshold {T0} K, windows {list(WINDOWS)} days, see scripts/make_degree_days.py",
        },
    )
    enc = {v: {"chunks": (1, 1, n)} for v in feats}
    ds.to_zarr(out, mode="w", encoding=enc, consolidated=True)
    return ds


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--era5", required=True, help="anemoi ERA5 zarr (1 h)")
    p.add_argument("--out", required=True, help="output zarr")
    p.add_argument("--var", default="2t")
    p.add_argument("--frequency", default="6h")
    p.add_argument("--lat-min", type=float, default=40.0)
    p.add_argument("--first-year", type=int, default=1993, help="first output year")
    p.add_argument("--last-year", type=int, default=2024)
    p.add_argument("--stats-years", default="1994-2022", help="years of the statistics")
    p.add_argument("--jobs", type=int, default=4, help="years read in parallel")
    p.add_argument("--block", type=int, default=32, help="times read at once per year")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    import anemoi.datasets as anemoi_datasets

    ds0 = anemoi_datasets.open_dataset(a.era5, select=[a.var], frequency=a.frequency)
    lats = np.asarray(ds0.latitudes, dtype=np.float64)
    lons = ((np.asarray(ds0.longitudes, dtype=np.float64) + 180.0) % 360.0) - 180.0
    grid_idx = np.flatnonzero(lats >= a.lat_min)
    _logger.info(f"{len(grid_idx)} / {len(lats)} points north of {a.lat_min}")

    years = range(a.first_year - 1, a.last_year + 1)  # one year before: 366-day window
    tasks = [(a.era5, y, a.var, a.frequency, grid_idx, a.block) for y in years]
    if a.jobs <= 1:  # serial: errors show directly
        parts = [_read_year(t) for t in tasks]
    else:
        # spawn, not fork: the parent has opened the zarr (threads); forked workers died at start
        # (BrokenProcessPool after 12 s, CASSANDRA jobs 105901-105917)
        with ProcessPoolExecutor(a.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
            parts = list(pool.map(_read_year, tasks))
    days = np.concatenate([d for d, _ in parts])
    t_daily = np.concatenate([t for _, t in parts])
    assert np.all(np.diff(days).astype(int) == 1), "missing days"

    feats = degree_days(t_daily)
    keep = days >= np.datetime64(f"{a.first_year}-01-01")
    feats = {v: x[keep] for v, x in feats.items()}
    days = days[keep]
    assert all(np.isfinite(x).all() for x in feats.values())

    y0, y1 = (int(y) for y in a.stats_years.split("-"))
    yrs = days.astype("datetime64[Y]").astype(int) + 1970
    ds = write_zarr(a.out, days, lats[grid_idx], lons[grid_idx], feats, (yrs >= y0) & (yrs <= y1))
    _logger.info(f"wrote {a.out}: {dict(ds.sizes)}")
    for v in feats:
        _logger.info(f"  {v}: mean {float(ds[v + '_mean']):.1f} std {float(ds[v + '_std']):.1f}")


if __name__ == "__main__":
    main()
