"""
composite_anim.py -- importable helper for IVT / Z500 / Tmax composite animations.

In a notebook
-------------
    import xarray as xr
    from composite_anim import make_composite_animation

    BASE = "/oak/stanford/groups/omramom/group_members/rguilcas/tmax_data"
    ds_tmax = xr.open_zarr(f"{BASE}/tmax_NA_1979-2026.zarr")
    ds_era  = xr.open_zarr(f"{BASE}/coarse_era5_data.zarr/")
    lsm     = xr.open_dataarray(f"{BASE}/land_sea_mask.nc")

    out = make_composite_animation(
        ["2021-06-27", "2015-07-01", "2019-07-12"],
        ds_tmax=ds_tmax, ds_era=ds_era, lsm=lsm,
        lags=(-7, 3), out="comp.gif", n_jobs=8,
    )
    from IPython.display import Image; Image(out)

Data are loaded once (all needed dates in one pass); frames are then rendered
in parallel with `n_jobs` processes (default: all CPUs available to the job).
"""
import io
import os
import shutil
import subprocess
import tempfile
from multiprocessing import get_context

import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.figure import Figure
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from PIL import Image

__all__ = ["make_composite_animation", "composite_frames"]


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _standardize(obj):
    """Rename coords to lat/lon/time and put lon in [0, 360) (continuous across the dateline)."""
    ren = {o: n for o, n in [("latitude", "lat"), ("longitude", "lon"),
                             ("valid_time", "time")]
           if o in obj.dims or o in obj.coords}
    obj = obj.rename(ren)
    if float(obj.lon.min()) < 0:
        obj = obj.assign_coords(lon=(obj.lon % 360))
    return obj.sortby("lon").sortby("lat")


def _to_daily(da):
    """Collapse sub-daily data to daily means (no-op if already daily)."""
    if "time" not in da.dims or da.time.size < 2:
        return da
    dt = np.diff(da.time.values[:2]).astype("timedelta64[h]").astype(int)[0]
    if dt < 24:
        da = da.resample(time="1D").mean()
    return da.assign_coords(time=da.time.dt.floor("D"))


def _composite(da, days, lag):
    times = pd.DatetimeIndex(days) + pd.Timedelta(days=lag)
    times = times[times.isin(da.time.values)]
    if len(times) == 0:
        raise ValueError(f"No data available for lag {lag}")
    return da.sel(time=times).mean("time").compute(), len(times)


def _parse_days(days):
    days = pd.DatetimeIndex(pd.to_datetime(list(days))).floor("D").unique().sort_values()
    if len(days) == 0:
        raise ValueError("`days` is empty")
    return days


def _default_jobs():
    try:
        return len(os.sched_getaffinity(0))   # respects SLURM cpu allocation
    except AttributeError:
        return os.cpu_count() or 1


# ----------------------------------------------------------------------------
# composites only (useful to reuse / inspect / plot your own way)
# ----------------------------------------------------------------------------
def composite_frames(days, ds_tmax, ds_era, lsm, lags=(-7, 3),
                     tmax_var="t2m_anomaly", ivt_var="ivt", z500_var="z500",
                     z500_scale=1.0, land_threshold=0.5,
                     z500_anomaly=True, clim_smooth=15):
    """Return a list of dicts (lag, n, tmax[land only], ivt, dz500), one per lag.

    If z500_anomaly, dz500 = z500 minus a day-of-year climatology over the full record
    (smoothed with a `clim_smooth`-day circular running mean). Set z500_anomaly=False
    if z500_var is already an anomaly field.
    """
    days = _parse_days(days)
    ds_tmax, ds_era, lsm = _standardize(ds_tmax), _standardize(ds_era), _standardize(lsm)
    if "time" in lsm.dims:
        lsm = lsm.isel(time=0, drop=True)
    lsm = lsm.squeeze(drop=True)

    tmax = _to_daily(ds_tmax[tmax_var])
    ivt = _to_daily(ds_era[ivt_var])
    z500 = _to_daily(ds_era[z500_var]) * z500_scale
    land = lsm.interp_like(tmax.isel(time=0, drop=True), method="nearest") > land_threshold

    if z500_anomaly:  # day-of-year climatology (reads the full z500 record once)
        pad = clim_smooth // 2
        clim = z500.groupby("time.dayofyear").mean("time")
        ext = xr.concat([clim.isel(dayofyear=slice(-pad, None)), clim,
                         clim.isel(dayofyear=slice(0, pad))], "dayofyear")
        clim = (ext.rolling(dayofyear=2 * pad + 1, center=True).mean()
                   .isel(dayofyear=slice(pad, -pad)).load())

    # Load everything needed in ONE pass: all (event day + lag) dates, once.
    all_times = pd.DatetimeIndex(
        np.unique((days.values[:, None] +
                   pd.to_timedelta(np.arange(lags[0], lags[1] + 1), unit="D").values[None, :]
                   ).ravel()))

    def _load(da):
        t = all_times[all_times.isin(da.time.values)]
        return da.sel(time=t).load()
    tmax, ivt, z500 = _load(tmax), _load(ivt), _load(z500)
    if z500_anomaly:
        z500 = (z500.groupby("time.dayofyear") - clim).drop_vars("dayofyear", errors="ignore")

    frames = []
    for lag in range(lags[0], lags[1] + 1):
        t, n = _composite(tmax, days, lag)
        i, _ = _composite(ivt, days, lag)
        z, _ = _composite(z500, days, lag)
        frames.append(dict(lag=lag, n=n, tmax=t.where(land), ivt=i, dz500=z))
    return frames


# ----------------------------------------------------------------------------
# frame rendering (runs in worker processes)
# ----------------------------------------------------------------------------
_STATE = {}   # filled before the pool forks, so workers inherit it for free


def _render(k):
    """Render frame k to PNG bytes. Uses Figure directly: no pyplot / backend needed."""
    s = _STATE
    f = s["frames"][k]
    proj = ccrs.PlateCarree()
    fig = Figure(figsize=s["figsize"])
    # PlateCarree axes: data already lat/lon, so no reprojection of contour polygons
    # centred on the dateline so the Pacific is contiguous; data are in lon 0..360
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree(central_longitude=180))
    cax_t = fig.add_axes([0.15, 0.06, 0.32, 0.025])
    cax_i = fig.add_axes([0.55, 0.06, 0.32, 0.025])

    ax.set_extent(list(s["extent"]), crs=proj)
    cf_i = ax.contourf(f["ivt"].lon, f["ivt"].lat, f["ivt"], levels=s["ivt_levels"],
                       cmap=s["ivt_cmap"], extend="max", transform=proj, zorder=1)
    cf_t = ax.contourf(f["tmax"].lon, f["tmax"].lat, f["tmax"], levels=s["tmax_levels"],
                       cmap="RdBu_r", extend="both", transform=proj, zorder=2)
    ax.contour(f["dz500"].lon, f["dz500"].lat, f["dz500"], levels=s["dz_levels"],
               colors="k", linewidths=0.4, transform=proj, zorder=3)  # negative = dashed
    ax.text(0.01, 0.02, f"$\\Delta$Z500: every {s['dz_step']:g} m (dashed < 0)",
            transform=ax.transAxes, fontsize=8, zorder=6,
            bbox=dict(fc="white", ec="none", alpha=0.7, pad=1.5))
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.6, zorder=4)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.4, zorder=4)
    ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.2, zorder=4)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="gray", alpha=0.5)
    gl.top_labels = gl.right_labels = False
    ax.set_title(f"Composite of {s['n_days']} events   lag = {f['lag']:+d} d  (n={f['n']})")
    fig.colorbar(cf_t, cax=cax_t, orientation="horizontal", label="Tmax anomaly (K), land only")
    fig.colorbar(cf_i, cax=cax_i, orientation="horizontal",
                 label="IVT (kg m$^{-1}$ s$^{-1}$)")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=s["dpi"])
    return buf.getvalue()


def _assemble(pngs, out, fps):
    if out.lower().endswith(".gif"):
        imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in pngs]
        imgs[0].save(out, save_all=True, append_images=imgs[1:],
                     duration=int(1000 / fps), loop=0)
        return
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found; use a .gif output or `ml load ffmpeg`")
    tmp = tempfile.mkdtemp()
    try:
        for i, b in enumerate(pngs):
            with open(os.path.join(tmp, f"f{i:04d}.png"), "wb") as fh:
                fh.write(b)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
             "-i", os.path.join(tmp, "f%04d.png"),
             "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", out],
            check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ----------------------------------------------------------------------------
# main function
# ----------------------------------------------------------------------------
def make_composite_animation(
    days, ds_tmax, ds_era, lsm, lags=(-7, 3), out="composite.gif",
    tmax_var="t2m_anomaly", ivt_var="ivt", z500_var="z500",
    z500_scale=1.0, land_threshold=0.5,
    z500_anomaly=True, clim_smooth=15,
    extent=(130, 280, 10, 75),          # lon in 0..360: 130E -> 50W
    ivt_levels=np.arange(250, 501, 50),
    ivt_cmap=None,                       # default: cmocean 'rain'
    tmax_levels=np.arange(-6, 6.1, 0.5),
    dz500_step=100, fps=1.5, dpi=110, figsize=(12, 8.2),
    n_jobs=None, verbose=True,
):
    """
    Animate the lagged composite over `days` (list of 'YYYY-MM-DD' strings / datetimes).

    Fields: IVT (contourf, cmocean rain), dZ500 (thin black contours, dashed negative),
    Tmax anomaly (contourf, land only). `extent` lon values are in 0..360.
    Lags are in days relative to each event day, inclusive: lags=(-7, 3).
    `out` ends in .gif (pillow) or .mp4 (needs ffmpeg).
    `n_jobs`: processes used to render frames (default: all CPUs available to the job).
    Returns `out`.
    """
    days = _parse_days(days)
    if ivt_cmap is None:
        try:
            import cmocean
            ivt_cmap = cmocean.cm.rain
        except ImportError:
            print("cmocean not installed (pip install cmocean); falling back to 'Blues'")
            ivt_cmap = "Blues"
    frames = composite_frames(days, ds_tmax, ds_era, lsm, lags, tmax_var, ivt_var,
                              z500_var, z500_scale, land_threshold,
                              z500_anomaly, clim_smooth)
    n_jobs = max(1, min(n_jobs or _default_jobs(), len(frames)))
    if verbose:
        print(f"{len(days)} event days; {len(frames)} frames (lags {lags[0]}..{lags[1]}); "
              f"rendering with {n_jobs} process(es)")

    # fixed, symmetric dZ500 levels (zero contour omitted), shared by all frames
    z_all = np.concatenate([f["dz500"].values.ravel() for f in frames])
    k = max(1, int(np.ceil(np.nanmax(np.abs(z_all)) / dz500_step)))
    dz_levels = dz500_step * np.arange(-k, k + 1)
    dz_levels = dz_levels[dz_levels != 0]

    _STATE.clear()
    _STATE.update(frames=frames, n_days=len(days), extent=extent, ivt_levels=ivt_levels,
                  tmax_levels=tmax_levels, dz_levels=dz_levels, dz_step=dz500_step,
                  ivt_cmap=ivt_cmap, dpi=dpi, figsize=figsize)

    if n_jobs == 1:
        pngs = [_render(k) for k in range(len(frames))]
    else:
        # 'fork' => workers inherit _STATE (no pickling of the frame data)
        with get_context("fork").Pool(n_jobs) as pool:
            pngs = pool.map(_render, range(len(frames)), chunksize=1)

    _assemble(pngs, out, fps)
    if verbose:
        print("saved", out)
    return out