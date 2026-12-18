"""
Download coarse (1.5 deg) ERA5 fields from WeatherBench2 (public Google Cloud buckets).

  * fields: IVT, Z500, SLP, T850, U250, V250, TCWV, daily precipitation
    + their anomalies (d<name>) relative to the ERA5 1990-2017 climatology
  * domain: full NH Pacific + full North America
  * season: 15 April - 15 October, 00 UTC, one value per day
  * output: one Zarr store, `coarse_era5_data.zarr`, built by appending one year at a time

The script is restartable: years already in the store are skipped. Years must be added in
increasing order (so the time axis stays sorted).

    pip install xarray zarr gcsfs dask tqdm
    python download_era5_coarse.py              # all years in YEARS
    python download_era5_coarse.py 1979 1980    # only these years, in this order

Open it later with   xr.open_zarr(".../coarse_era5_data.zarr")
Export to NetCDF if needed:   xr.open_zarr(path).to_netcdf("coarse_era5_data.nc")
"""
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

# ============================================================================
# CONFIG
# ============================================================================
OUT_DIR = "/oak/stanford/groups/omramom/group_members/rguilcas/tmax_data"
OUT_ZARR = OUT_DIR + "/coarse_era5_data.zarr"

YEARS = list(range(1979, 2023))          # the WeatherBench2 ERA5 files end on 2023-01-10
SEASON = ((4, 15), (10, 15))             # (month, day) start and end, inclusive (184 days)
LAT = (0, 80)                            # degrees north
LON = (100, 320)                         # degrees east, 0..360 (100E = East Asia, 320E = 40W)
HOUR = 0                                 # UTC hour kept from the 6-hourly data
TIME_CHUNK = 46                          # divides 184, so appended years stay chunk-aligned

BASE = "gs://weatherbench2/datasets"
URLS = dict(
    h6="%s/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr" % BASE,
    clim_h6="%s/era5-hourly-climatology/1990-2017_6h_240x121_equiangular_with_poles_conservative.zarr/" % BASE,
    day="%s/era5_daily/1959-2023_01_10-1h-240x121_equiangular_with_poles_conservative.zarr" % BASE,
    clim_day="%s/era5-daily-climatology/daily_clim_daily_mean_1981_to_2010_7_dw-240x121_equiangular_with_poles_conservative.zarr" % BASE,
)

# name: output name | var: variable in WeatherBench2 | level: pressure level (or None)
# scale: multiplier applied to raw AND climatology | anom: output name of the anomaly
# source: "h6" (6-hourly files) or "day" (daily-accumulated files)
FIELDS = [
    dict(name="ivt",  var="integrated_vapor_transport",  scale=100.0, units="kg m-1 s-1", anom="divt",
         long_name="Integrated vapour transport"),                    # x100 as in your notebook; check units below
    dict(name="z500", var="geopotential", level=500,  units="m2 s-2", anom="dz500", long_name="Geopotential at 500 hPa"),
    dict(name="slp",  var="mean_sea_level_pressure", scale=0.01, units="hPa", anom="dslp", long_name="Mean sea level pressure"),
    dict(name="t850", var="temperature", level=850,   units="K", anom="dt850", long_name="Temperature at 850 hPa"),
    dict(name="u250", var="u_component_of_wind", level=250, units="m s-1", anom="du250", long_name="Zonal wind at 250 hPa"),
    dict(name="v250", var="v_component_of_wind", level=250, units="m s-1", anom="dv250", long_name="Meridional wind at 250 hPa"),
    dict(name="tcwv", var="total_column_water_vapour", units="kg m-2", anom="dtcwv", long_name="Total column water vapour"),
    dict(name="tp",   var="total_precipitation_24hr", scale=1000.0, units="mm day-1", anom="dtp",
         long_name="24-h precipitation", source="day"),
]

GLOBAL_ATTRS = dict(
    title="Coarse (1.5 deg) ERA5 fields over the NH Pacific and North America, 15 Apr - 15 Oct",
    source="WeatherBench2 ERA5 (gs://weatherbench2/datasets), 240x121 equiangular grid",
    anomalies="d<name> = field minus ERA5 1990-2017 daily climatology (WeatherBench2), same day of year",
    domain="lat %s, lon %s (degrees east, 0..360)" % (LAT, LON),
    season="%s to %s, %02d UTC" % (SEASON[0], SEASON[1], HOUR),
)


# ============================================================================
# HELPERS
# ============================================================================
def open_all():
    kw = dict(storage_options=dict(token="anon"))
    return {k: xr.open_zarr(u, **kw) for k, u in URLS.items()}


def _slice(coord, lo, hi):
    """Slice that works for ascending or descending coordinates."""
    return slice(lo, hi) if float(coord[0]) <= float(coord[-1]) else slice(hi, lo)


def pick(da, level=None):
    """Select pressure level and the lat/lon domain."""
    if level is not None and "level" in da.dims:
        da = da.sel(level=level)
    return da.sel(latitude=_slice(da.latitude, *LAT), longitude=_slice(da.longitude, *LON))


def season_times(time_index, year):
    md = time_index.month * 100 + time_index.day
    (m0, d0), (m1, d1) = SEASON
    keep = (time_index.year == year) & (time_index.hour == HOUR) & (md >= m0 * 100 + d0) & (md <= m1 * 100 + d1)
    return time_index[keep]


def anomaly(raw, clim, level, scale, times):
    """raw - climatology for the same day of year (clim has dims dayofyear[, hour][, level])."""
    c = clim
    if "hour" in c.dims:
        c = c.sel(hour=HOUR)
    c = pick(c, level)
    doy = xr.DataArray(times.dayofyear, dims="time", coords={"time": times})
    c = c.sel(dayofyear=doy).drop_vars("dayofyear", errors="ignore").load() * scale
    return raw - c


def years_in_store():
    if not os.path.exists(OUT_ZARR):
        return set()
    ds = xr.open_zarr(OUT_ZARR)
    years = set(int(y) for y in pd.DatetimeIndex(ds.time.values).year)
    ds.close()
    return years


def build_year(year, dsets, times_all):
    """Download one season and return it as an xarray Dataset (time, latitude, longitude)."""
    out = {}
    for spec in FIELDS:
        src = spec.get("source", "h6")
        ds, clim = (dsets["h6"], dsets["clim_h6"]) if src == "h6" else (dsets["day"], dsets["clim_day"])
        times = season_times(times_all[src], year)
        if len(times) == 0:
            print("  %d: no times for %s; skipping" % (year, spec["name"]))
            continue
        if spec["var"] not in ds:
            print("  %s: '%s' not in the %s dataset; skipping" % (spec["name"], spec["var"], src))
            continue
        level, scale = spec.get("level"), spec.get("scale", 1.0)
        raw = pick(ds[spec["var"]], level).sel(time=times).load().astype("float32") * scale
        raw.attrs = dict(units=spec["units"], long_name=spec["long_name"], source_variable=spec["var"])
        out[spec["name"]] = raw
        if spec["var"] in clim:
            try:
                an = anomaly(raw, clim[spec["var"]], level, scale, times).astype("float32")   # raw is already scaled
                an.attrs = dict(units=spec["units"], long_name=spec["long_name"] + " anomaly (vs 1990-2017 climatology)")
                out[spec["anom"]] = an
            except Exception as e:                     # e.g. climatology missing for this variable
                print("  %s: could not compute anomaly (%s: %s)" % (spec["anom"], type(e).__name__, e))
        else:
            print("  %s: no climatology for '%s'; anomaly skipped" % (spec["anom"], spec["var"]))
    ds_year = xr.Dataset({k: v.drop_vars([c for c in v.coords if c not in v.dims], errors="ignore")
                          for k, v in out.items()})
    ds_year = ds_year.transpose("time", "latitude", "longitude")
    ds_year["time"] = ds_year.time.dt.floor("D")
    return ds_year


def append_year(ds_year):
    # the source stores are Zarr v2 (numcodecs Blosc, source chunks, etc.); drop that encoding
    # so zarr 3 uses its own defaults instead of failing with "Expected a BytesBytesCodec"
    for v in ds_year.variables.values():
        v.encoding = {}
    ds_year = ds_year.chunk({"time": TIME_CHUNK, "latitude": -1, "longitude": -1})
    if os.path.exists(OUT_ZARR):
        ds_year.to_zarr(OUT_ZARR, append_dim="time")
    else:
        ds_year.attrs = GLOBAL_ATTRS
        ds_year.to_zarr(OUT_ZARR, mode="w")


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    years = [int(a) for a in sys.argv[1:]] or YEARS

    dsets = open_all()
    for key in ("h6", "day"):
        print("%s: %s -> %s" % (key, str(dsets[key].time.values[0])[:10], str(dsets[key].time.values[-1])[:10]))
    for spec in FIELDS:                                # print units so you can check the scaling
        src = dsets[spec.get("source", "h6")]
        if spec["var"] in src:
            print("  %-32s attrs units: %s  (scale x%s)" % (spec["var"], src[spec["var"]].attrs.get("units"),
                                                             spec.get("scale", 1.0)))
    times_all = {"h6": pd.DatetimeIndex(dsets["h6"].time.values), "day": pd.DatetimeIndex(dsets["day"].time.values)}

    done = years_in_store()
    for year in tqdm(years, desc="years"):
        if year in done:
            continue
        if done and year < max(done):
            print("Skipping %d: store already has later years and appends must be in order. "
                  "Delete %s to rebuild from scratch." % (year, OUT_ZARR))
            continue
        append_year(build_year(year, dsets, times_all))
        done.add(year)

    ds = xr.open_zarr(OUT_ZARR)
    print(ds)
    print("Years in store: %d-%d (%d days)" % (int(ds.time.dt.year.min()), int(ds.time.dt.year.max()), ds.sizes["time"]))