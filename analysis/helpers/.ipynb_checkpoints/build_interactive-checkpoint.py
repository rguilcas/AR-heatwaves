"""
build_interactive.py -- one self-contained, interactive HTML for the lagged composites.

Pick a region (dropdown) and a lag (slider / play button / arrow keys); every frame is the
same figure that `make_composite_animation` draws (IVT, dZ500 contours, land-only Tmax anomaly).

In the notebook (put this file next to composite_anim.py, e.g. in helpers/)
--------------------------------------------------------------------------
    import os, xarray as xr, numpy as np
    from helpers.build_interactive import build_interactive_html

    BASE = "/oak/stanford/groups/omramom/group_members/rguilcas/tmax_data"
    ds_tmax = xr.open_zarr(f"{BASE}/tmax_NA_1979-2026.zarr")
    ds_era  = xr.open_zarr(f"{BASE}/coarse_era5_data.zarr/")
    lsm     = xr.open_dataarray(f"{BASE}/land_sea_mask.nc")

    out = build_interactive_html(
        "../data/gdf_per_region",                 # folder with gdf_ars_<region>.geojson
        ds_tmax=ds_tmax, ds_era=ds_era, lsm=lsm,
        lags=(-5, 4), out="composites.html",
        tmax_levels=np.arange(-4, 4.1, .5), ivt_levels=np.arange(200, 401, 25),
        dz500_step=200, figsize=(12, 7.5),
        n_jobs=8,
    )

Data are read once for all regions (one z500 climatology, one load of every needed date),
frames are rendered in parallel, then embedded as base64 images -- no server, no internet.
"""
import base64
import html
import io
import json
import os
import re
from multiprocessing import get_context

import numpy as np
import pandas as pd

__all__ = ["build_interactive_html", "region_composites", "write_html"]


# ----------------------------------------------------------------------------
# small helpers (heavy imports are lazy so write_html can be used / tested on its own)
# ----------------------------------------------------------------------------
def _ca():
    try:
        from helpers import composite_anim as ca          # same import as in the notebook
    except ImportError:
        import composite_anim as ca
    return ca


def _pretty(key):
    """'SBritishColumbia' -> 'S British Columbia' (override with region_labels=...)."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", key)


# south -> north; matched against the geojson keys ignoring case, spaces and punctuation
SOUTH_TO_NORTH = [
    "Baja California / Mexico",
    "Southern/Central California",
    "Northern California",
    "N California / S Oregon",
    "N Oregon / Washington",
    "S British Columbia",
    "N British Columbia",
    "SE Alaska",
    "Gulf of Alaska (east)",
    "Gulf of Alaska (north)",
    "Kodiak / Kenai",
    "Alaska Peninsula",
]


def _norm(x):
    return re.sub(r"[^a-z0-9]", "", x.lower())


def _sort_south_north(keys, order=SOUTH_TO_NORTH):
    """Return (sorted keys, {key: canonical label}). Unmatched keys go last, alphabetically."""
    rank = {_norm(n): i for i, n in enumerate(order)}
    names = {_norm(n): n for n in order}
    matched = {k: _norm(k) for k in keys if _norm(k) in rank}
    unmatched = sorted(k for k in keys if k not in matched)
    if unmatched:
        print("regions not in the south->north list (put last):", unmatched)
    srt = sorted(matched, key=lambda k: rank[matched[k]]) + unmatched
    return srt, {k: names[v] for k, v in matched.items()}


def _find_regions(gdf_dir, pattern="gdf_ars_{region}.geojson"):
    pre, post = pattern.split("{region}")
    return sorted(f[len(pre):-len(post)] for f in os.listdir(gdf_dir)
                  if f.startswith(pre) and f.endswith(post))


# ----------------------------------------------------------------------------
# composites for all regions in one pass
# ----------------------------------------------------------------------------
def region_composites(days_by_region, ds_tmax, ds_era, lsm, lags=(-5, 4),
                      tmax_var="t2m_anomaly", ivt_var="ivt", z500_var="z500",
                      z500_scale=1.0, land_threshold=0.5,
                      z500_anomaly=True, clim_smooth=15):
    """{region: [dict(lag, n, tmax, ivt, dz500), ...]} -- same maths as composite_frames,
    but the z500 climatology and the data loading happen ONCE for all regions."""
    import xarray as xr
    ca = _ca()
    days_by_region = {k: ca._parse_days(v) for k, v in days_by_region.items()}
    ds_tmax, ds_era, lsm = ca._standardize(ds_tmax), ca._standardize(ds_era), ca._standardize(lsm)
    if "time" in lsm.dims:
        lsm = lsm.isel(time=0, drop=True)
    lsm = lsm.squeeze(drop=True)

    tmax = ca._to_daily(ds_tmax[tmax_var])
    ivt = ca._to_daily(ds_era[ivt_var])
    z500 = ca._to_daily(ds_era[z500_var]) * z500_scale
    land = lsm.interp_like(tmax.isel(time=0, drop=True), method="nearest") > land_threshold

    if z500_anomaly:
        pad = clim_smooth // 2
        clim = z500.groupby("time.dayofyear").mean("time")
        ext = xr.concat([clim.isel(dayofyear=slice(-pad, None)), clim,
                         clim.isel(dayofyear=slice(0, pad))], "dayofyear")
        clim = (ext.rolling(dayofyear=2 * pad + 1, center=True).mean()
                   .isel(dayofyear=slice(pad, -pad)).load())

    all_days = pd.DatetimeIndex(np.unique(np.concatenate(
        [d.values for d in days_by_region.values()])))
    all_times = pd.DatetimeIndex(np.unique((
        all_days.values[:, None]
        + pd.to_timedelta(np.arange(lags[0], lags[1] + 1), unit="D").values[None, :]).ravel()))

    def _load(da):
        t = all_times[all_times.isin(da.time.values)]
        return da.sel(time=t).load()
    tmax, ivt, z500 = _load(tmax), _load(ivt), _load(z500)
    if z500_anomaly:
        z500 = (z500.groupby("time.dayofyear") - clim).drop_vars("dayofyear", errors="ignore")

    out = {}
    for region, days in days_by_region.items():
        frames = []
        for lag in range(lags[0], lags[1] + 1):
            try:
                t, n = ca._composite(tmax, days, lag)
                i, _ = ca._composite(ivt, days, lag)
                z, _ = ca._composite(z500, days, lag)
            except ValueError:                      # no data at this lag for this region
                continue
            frames.append(dict(lag=lag, n=n, tmax=t.where(land), ivt=i, dz500=z))
        out[region] = frames
    return out


# ----------------------------------------------------------------------------
# frame rendering (worker processes inherit _STATE through fork)
# ----------------------------------------------------------------------------
_STATE = {}


def _render(k):
    """Render item k to image bytes. Same figure as composite_anim._render, with a region title."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from matplotlib.figure import Figure
    from PIL import Image

    s = _STATE
    label, n_days, f = s["items"][k]
    proj = ccrs.PlateCarree()
    fig = Figure(figsize=s["figsize"])
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree(central_longitude=180))
    cax_t = fig.add_axes([0.15, 0.06, 0.32, 0.025])
    cax_i = fig.add_axes([0.55, 0.06, 0.32, 0.025])

    ax.set_extent(list(s["extent"]), crs=proj)
    cf_i = ax.contourf(f["ivt"].lon, f["ivt"].lat, f["ivt"], levels=s["ivt_levels"],
                       cmap=s["ivt_cmap"], extend="max", transform=proj, zorder=1)
    cf_t = ax.contourf(f["tmax"].lon, f["tmax"].lat, f["tmax"], levels=s["tmax_levels"],
                       cmap="RdBu_r", extend="both", transform=proj, zorder=2)
    ax.contour(f["dz500"].lon, f["dz500"].lat, f["dz500"], levels=s["dz_levels"],
               colors="k", linewidths=0.4, transform=proj, zorder=3)
    ax.text(0.01, 0.02, f"$\\Delta$Z500: every {s['dz_step']:g} m (dashed < 0)",
            transform=ax.transAxes, fontsize=8, zorder=6,
            bbox=dict(fc="white", ec="none", alpha=0.7, pad=1.5))
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.6, zorder=4)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.4, zorder=4)
    ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.2, zorder=4)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="gray", alpha=0.5)
    gl.top_labels = gl.right_labels = False
    ax.set_title(f"{label}: composite of {n_days} events   lag = {f['lag']:+d} d  (n={f['n']})")
    fig.colorbar(cf_t, cax=cax_t, orientation="horizontal", label="Tmax anomaly (K), land only")
    fig.colorbar(cf_i, cax=cax_i, orientation="horizontal", label="IVT (kg m$^{-1}$ s$^{-1}$)")

    png = io.BytesIO()
    fig.savefig(png, format="png", dpi=s["dpi"])
    if s["img_format"] == "png":
        return png.getvalue()
    img = Image.open(png).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format=s["img_format"].upper(), quality=s["img_quality"])
    return buf.getvalue()


# ----------------------------------------------------------------------------
# HTML
# ----------------------------------------------------------------------------
_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { --fg:#1d2733; --muted:#5b6876; --line:#d5dbe2; --bg:#f6f8fa; --accent:#1f6feb; }
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.4 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; color:var(--fg); background:var(--bg); }
  main { max-width: 1280px; margin: 0 auto; padding: 16px; }
  h1 { font-size: 18px; margin: 0 0 12px; font-weight: 600; }
  .controls { display:flex; flex-wrap:wrap; gap:14px 22px; align-items:center; background:#fff;
              border:1px solid var(--line); border-radius:8px; padding:10px 14px; margin-bottom:12px; }
  .controls label { font-size:12px; color:var(--muted); display:block; margin-bottom:2px; }
  select, button { font:inherit; padding:5px 9px; border:1px solid var(--line); border-radius:6px; background:#fff; color:var(--fg); }
  button { cursor:pointer; min-width:36px; }
  button:hover, select:hover { border-color:var(--accent); }
  button.on { background:var(--accent); color:#fff; border-color:var(--accent); }
  .lagbox { flex:1 1 360px; min-width:260px; }
  .lagbox .row { display:flex; align-items:center; gap:8px; }
  input[type=range] { flex:1; accent-color:var(--accent); }
  #prev, #next { width:36px; min-width:36px; padding:5px 0; }
  .ticks { position:relative; height:16px; font-size:11px; color:var(--muted); margin:2px 52px 0 52px; }  /* 36px button + 8px gap + 8px thumb radius */
  .ticks span { position:absolute; top:0; transform:translateX(-50%); }
  .ticks span.zero { color:var(--fg); font-weight:600; }
  .readout { font-variant-numeric: tabular-nums; min-width:150px; font-weight:600; }
  .stage { background:#fff; border:1px solid var(--line); border-radius:8px; padding:8px; text-align:center; position:relative; }
  .stage img { max-width:100%; height:auto; display:block; margin:0 auto; }
  .missing { padding:80px 0; color:var(--muted); }
  .foot { font-size:12px; color:var(--muted); margin-top:8px; display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; }
  a { color:var(--accent); }
</style>
</head>
<body>
<main>
  <h1>__TITLE__</h1>
  <div class="controls">
    <div><label for="region">Region</label><select id="region"></select></div>
    <div class="lagbox">
      <label for="lag">Lag relative to event day (days)</label>
      <div class="row">
        <button id="prev" title="previous lag (left arrow)">&#9664;</button>
        <input id="lag" type="range" step="1">
        <button id="next" title="next lag (right arrow)">&#9654;</button>
      </div>
      <div class="ticks" id="ticks"></div>
    </div>
    <div class="readout" id="readout"></div>
    <div><label>&nbsp;</label><button id="play" title="play / pause (space)">&#9654; Play</button></div>
    <div><label for="fps">Speed</label>
      <select id="fps"><option value="0.5">0.5 fps</option><option value="1" selected>1 fps</option>
        <option value="2">2 fps</option><option value="4">4 fps</option></select></div>
  </div>
  <div class="stage" id="stage"><img id="frame" alt="composite"><div class="missing" id="missing" hidden>No data for this region at this lag.</div></div>
  <div class="foot">
    <span>Keys: &larr; &rarr; change lag, &uarr; &darr; change region, space = play/pause. Lag 0 = event day (landfall).</span>
    <a id="dl" href="#" download="composite.__EXT__">Download this frame</a>
  </div>
</main>
<script>
const DATA = __DATA__;
const $ = id => document.getElementById(id);
const regionSel = $("region"), lagIn = $("lag"), img = $("frame"), miss = $("missing");
const lags = DATA.lags, minLag = lags[0], maxLag = lags[lags.length - 1];
let ri = 0, lag = (lags.indexOf(0) >= 0 ? 0 : minLag), timer = null;

DATA.regions.forEach((r, i) => {
  const o = document.createElement("option");
  o.value = i; o.textContent = r.label + "  (N=" + r.n_events + ")"; regionSel.appendChild(o);
});
lagIn.min = minLag; lagIn.max = maxLag;
lags.forEach((l, i) => {
  const s = document.createElement("span"); s.textContent = (l > 0 ? "+" : "") + l;
  s.style.left = (lags.length > 1 ? 100 * (l - minLag) / (maxLag - minLag) : 50) + "%";
  if (l === 0) s.className = "zero"; $("ticks").appendChild(s);
});

function show() {
  const r = DATA.regions[ri];
  const f = r.frames[String(lag)];
  lagIn.value = lag; regionSel.value = ri;
  if (f) {
    img.hidden = false; miss.hidden = true; img.src = f.src;
    $("dl").href = f.src; $("dl").download = r.key + "_lag" + (lag >= 0 ? "+" : "") + lag + ".__EXT__";
    $("readout").textContent = "lag " + (lag > 0 ? "+" : "") + lag + " d  (n=" + f.n + ")";
  } else {
    img.hidden = true; miss.hidden = false;
    $("readout").textContent = "lag " + (lag > 0 ? "+" : "") + lag + " d  (no data)";
  }
}
function setLag(l) { lag = Math.max(minLag, Math.min(maxLag, l)); show(); }
function step(d, wrap) {
  let l = lag + d;
  if (wrap) { if (l > maxLag) l = minLag; if (l < minLag) l = maxLag; }
  setLag(l);
}
function setRegion(i) { ri = (i + DATA.regions.length) % DATA.regions.length; show(); }
function setPlaying(on) {
  if (timer) { clearInterval(timer); timer = null; }
  $("play").classList.toggle("on", on);
  $("play").innerHTML = on ? "&#10074;&#10074; Pause" : "&#9654; Play";
  if (on) timer = setInterval(() => step(1, true), 1000 / parseFloat($("fps").value));
}
regionSel.onchange = () => setRegion(parseInt(regionSel.value));
lagIn.oninput = () => setLag(parseInt(lagIn.value));
$("prev").onclick = () => { setPlaying(false); step(-1, true); };
$("next").onclick = () => { setPlaying(false); step(1, true); };
$("play").onclick = () => setPlaying(!timer);
$("fps").onchange = () => { if (timer) setPlaying(true); };
document.addEventListener("keydown", e => {
  if (e.target.tagName === "SELECT") return;
  if (e.key === "ArrowLeft")  { setPlaying(false); step(-1, true); e.preventDefault(); }
  else if (e.key === "ArrowRight") { setPlaying(false); step(1, true); e.preventDefault(); }
  else if (e.key === "ArrowUp")    { setRegion(ri - 1); e.preventDefault(); }
  else if (e.key === "ArrowDown")  { setRegion(ri + 1); e.preventDefault(); }
  else if (e.key === " ") { setPlaying(!timer); e.preventDefault(); }
});
show();
</script>
</body>
</html>
"""


def write_html(regions, out="composites.html", title="Lagged composites", img_format="webp"):
    """regions: list of dict(key, label, n_events, frames=[dict(lag, n, bytes)]).
    Writes one self-contained HTML (images embedded as base64)."""
    mime = {"png": "image/png", "webp": "image/webp", "jpeg": "image/jpeg"}[img_format]
    lags = sorted({fr["lag"] for r in regions for fr in r["frames"]})
    data = dict(lags=lags, regions=[])
    for r in regions:
        data["regions"].append(dict(
            key=r["key"], label=r["label"], n_events=r["n_events"],
            frames={str(fr["lag"]): dict(
                n=fr["n"],
                src=f"data:{mime};base64," + base64.b64encode(fr["bytes"]).decode("ascii"))
                for fr in r["frames"]}))
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    page = (_TEMPLATE.replace("__TITLE__", html.escape(title))
                     .replace("__EXT__", "jpg" if img_format == "jpeg" else img_format)
                     .replace("__DATA__", payload))
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(page)
    return out


# ----------------------------------------------------------------------------
# main entry point
# ----------------------------------------------------------------------------
def build_interactive_html(
    gdf_dir, ds_tmax, ds_era, lsm, lags=(-5, 4), out="composites.html",
    regions=None, region_labels=None, sort_south_north=True, pattern="gdf_ars_{region}.geojson", date_col="landfall_date",
    title="Lagged composites: IVT, dZ500 and Tmax anomaly",
    tmax_var="t2m_anomaly", ivt_var="ivt", z500_var="z500",
    z500_scale=1.0, land_threshold=0.5, z500_anomaly=True, clim_smooth=15,
    extent=(130, 280, 10, 75),
    ivt_levels=np.arange(250, 501, 50), ivt_cmap=None, tmax_levels=np.arange(-6, 6.1, 0.5),
    dz500_step=100, dpi=100, figsize=(12, 7.5),
    img_format="webp", img_quality=85, n_jobs=None, verbose=True,
):
    """
    Build `out` (a single .html) with a region dropdown and a lag slider.

    regions        list of region keys (the part of the geojson name matching {region});
                   default = every file matching `pattern` in `gdf_dir`, alphabetical.
                   The list order is the dropdown order.
    region_labels  optional {key: "Pretty name"}; default splits CamelCase ('SBritishColumbia'
                   -> 'S British Columbia').
    img_format     'webp' (default, smallest), 'jpeg' or 'png'.
    Everything else is passed through exactly as in make_composite_animation.
    """
    import geopandas as gpd
    ca = _ca()

    gdf_dir = os.fspath(gdf_dir)
    regions = list(regions) if regions is not None else _find_regions(gdf_dir, pattern)
    canon = {}
    if sort_south_north:
        regions, canon = _sort_south_north(regions)
    region_labels = {**canon, **(region_labels or {})}
    if ivt_cmap is None:
        try:
            import cmocean
            ivt_cmap = cmocean.cm.rain
        except ImportError:
            print("cmocean not installed; falling back to 'Blues'")
            ivt_cmap = "Blues"

    days_by_region = {}
    for r in regions:
        g = gpd.read_file(os.path.join(gdf_dir, pattern.format(region=r)))
        days_by_region[r] = g[date_col].values
    if verbose:
        print({r: len(d) for r, d in days_by_region.items()})

    comps = region_composites(days_by_region, ds_tmax, ds_era, lsm, lags, tmax_var, ivt_var,
                              z500_var, z500_scale, land_threshold, z500_anomaly, clim_smooth)

    if verbose:                                  # fingerprint of every region at lag 0
        print(f"{'region':30s} {'dates':>5s}  {'first':10s} {'last':10s}  lag0: IVT max (location)   mean Tmax")
        for r in regions:
            d = ca._parse_days(days_by_region[r])
            try:
                f0 = next(f for f in comps[r] if f["lag"] == 0)
                a = f0["ivt"]; pk = a.isel(a.argmax(dim=("lat", "lon")))
                info = (f"{float(pk):6.1f} ({float(pk.lat):.1f}N, {float(pk.lon):.1f}E)"
                        f"   {float(f0['tmax'].mean()):.3f}")
            except Exception as e:                # never let a diagnostic stop the build
                info = f"n/a ({type(e).__name__})"
            print(f"{r:30s} {len(d):5d}  {str(d[0])[:10]} {str(d[-1])[:10]}  {info}")
        regs = list(regions)
        shared = {(a, b): len(set(ca._parse_days(days_by_region[a])) & set(ca._parse_days(days_by_region[b])))
                  for i, a in enumerate(regs) for b in regs[i + 1:]}
        top = sorted(shared.items(), key=lambda kv: -kv[1])[:3]
        print("most overlapping date sets:", [(a, b, n) for (a, b), n in top])

    # one set of dZ500 contour levels for ALL regions and lags, so frames are comparable
    z_max = max(float(np.nanmax(np.abs(f["dz500"].values)))
                for fr in comps.values() for f in fr)
    k = max(1, int(np.ceil(z_max / dz500_step)))
    dz_levels = dz500_step * np.arange(-k, k + 1)
    dz_levels = dz_levels[dz_levels != 0]

    items, index = [], []                     # flat list of frames to render
    for r in regions:
        n_days = len(ca._parse_days(days_by_region[r]))
        for f in comps[r]:
            items.append((region_labels.get(r, _pretty(r)), n_days, f))
            index.append((r, f["lag"], f["n"]))

    n_jobs = max(1, min(n_jobs or ca._default_jobs(), len(items)))
    if verbose:
        print(f"{len(regions)} regions, {len(items)} frames; rendering with {n_jobs} process(es)")

    _STATE.clear()
    _STATE.update(items=items, extent=extent, ivt_levels=ivt_levels, tmax_levels=tmax_levels,
                  dz_levels=dz_levels, dz_step=dz500_step, ivt_cmap=ivt_cmap, dpi=dpi,
                  figsize=figsize, img_format=img_format, img_quality=img_quality)
    if n_jobs == 1:
        blobs = [_render(i) for i in range(len(items))]
    else:
        with get_context("fork").Pool(n_jobs) as pool:      # workers inherit _STATE
            blobs = pool.map(_render, range(len(items)), chunksize=1)

    by_region = {r: [] for r in regions}
    for (r, lag, n), b in zip(index, blobs):
        by_region[r].append(dict(lag=lag, n=n, bytes=b))
    payload = [dict(key=r, label=region_labels.get(r, _pretty(r)),
                    n_events=len(ca._parse_days(days_by_region[r])), frames=by_region[r])
               for r in regions]
    write_html(payload, out, title=title, img_format=img_format)
    if verbose:
        print(f"saved {out}  ({os.path.getsize(out) / 1e6:.1f} MB)")
    return out