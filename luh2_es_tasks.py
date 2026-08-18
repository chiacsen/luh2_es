"""Custom SEALS ProjectFlow tasks for the Version B resolution demonstration: the projection figures
(Fig 2 global change, Fig 3 region, Fig S2/S3 similarity), the held-out validation (figure of merit,
Fig S4), habitat quality (Fig 4), and the manuscript build.

These are added to the standard SEALS downscaling tree in run_luh2_es.py. Each function is a
ProjectFlow task: it runs when p.run_this is set and writes its outputs to p.cur_dir, reading the 300 m
maps the downscaling produced, so the whole pipeline, downscaling through figures, runs as one project.
Logic is ported from the standalone es_*.py analysis scripts. (The ESA-to-coarse netcdf builder is not
a task -- it runs before scenario init -- so it lives in run_luh2_es.py.)
"""
import os
import glob
import csv

import numpy as np
import rasterio
import hazelbean as hb

RES = 0.0027777777777778           # 300 m in degrees
COARSE = 90                        # 0.25 deg / 300 m
# (label, scenario tag) in SSP order
SCENARIOS = [
    ("SSP1 RCP2.6", "ssp1_rcp26_luh2-image"),
    ("SSP2 RCP4.5", "ssp2_rcp45_luh2-message"),
    ("SSP3 RCP7.0", "ssp3_rcp70_luh2-aim"),
    ("SSP4 RCP3.4", "ssp4_rcp34_luh2-gcam"),
    ("SSP4 RCP6.0", "ssp4_rcp60_luh2-gcam"),
    ("SSP5 RCP8.5", "ssp5_rcp85_luh2-magpie"),
]


# ---- path helpers ----
def _maps_dir(p):
    """The 300 m scenario maps the figures read. Prefer this project's own run output; if the
    projection has not been run, fall back to the released maps in base_data (luh2_300m_global), so the
    figures and carbon can be built from the published maps without re-running the global projection."""
    proj = os.path.join(p.intermediate_dir, "stitched_lulc_simplified_scenarios")
    if glob.glob(os.path.join(proj, "lulc_esa_seals7_*.tif")):
        return proj
    return os.path.join(p.base_data_dir, "luh2_300m_global", "luh2_300m_global", "lulc")


def _map_path(p, tag, year):
    """The 300 m map for a scenario tag and year: prefer this run's stitched output, else the published
    luh2_300m_global maps in base_data (the deposited SEALS-downscaled maps the paper's projection
    figures are built from). Per-tag fallback, so a validation run that produced its own observed maps
    still finds the SSP projection maps in the deposit."""
    for d in (os.path.join(p.intermediate_dir, "stitched_lulc_simplified_scenarios"),
              os.path.join(p.base_data_dir, "luh2_300m_global", "luh2_300m_global", "lulc")):
        hits = glob.glob(os.path.join(d, f"lulc_esa_seals7_{tag}_*_{year}.tif"))
        if hits:
            return hits[0]
    return None


def _projection_present(p):
    """True if the SSP projection maps the projection-side figures and carbon tasks need are available
    (either this run produced them or the published luh2_300m_global maps are staged in base_data). The
    validation-only configuration has no SSP scenario, so those tasks self-skip via this check."""
    return any(_map_path(p, tag, y) for _, tag in SCENARIOS for y in (2030, 2050, 2070, 2100))


# ---- figure tasks ----
def figure_adjacency_s1(p):
    """Figure S1: adjacency effects rebuilt from the released model. Logistic kernel
    K(D)=1/(1+e^{(4/sigma)(D-sigma)}) at sigma 1 and 5 (not Gaussian), with the manuscript-2026
    cropland-response coefficients. Panel a: per-distance effect and 2D kernels; panel b: those
    kernels convolved over Minnesota ESA cropland and urban land. Port of make_fig_s1.py."""
    if not p.run_this:
        return
    from rasterio.windows import from_bounds
    from rasterio.enums import Resampling
    from scipy.signal import fftconvolve
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    L, R, B, T = -97.3, -89.4, 43.4, 49.4          # Minnesota
    sigmas = [1, 5]
    coef = {"cropland": {1: 10.0, 5: 2.0}, "urban": {1: 5.0, 5: 1.0}}
    Kf = lambda D, s: 1.0 / (1.0 + np.exp((4.0 / s) * (D - s)))
    rad = int(max(sigmas) * 9)
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    Dgrid = np.sqrt(xx ** 2 + yy ** 2).astype(float)
    wk = {src: sum(coef[src][s] * Kf(Dgrid, s) for s in sigmas) for src in coef}
    vmax = max(w.max() for w in wk.values()); ci = 8
    cen = lambda w: w[w.shape[0] // 2 - ci:w.shape[0] // 2 + ci + 1, w.shape[0] // 2 - ci:w.shape[0] // 2 + ci + 1]
    dist = np.linspace(0, 12, 300)
    eff = {src: sum(coef[src][s] * Kf(dist, s) for s in sigmas) for src in coef}
    reclass = np.zeros(256, np.uint8)
    for row in csv.DictReader(open(os.path.join(p.base_data_dir, "seals/default_inputs/esa_seals7_correspondence.csv"))):
        if row["src_id"] and row["dst_id"]:
            reclass[int(row["src_id"])] = int(row["dst_id"])
    with rasterio.open(os.path.join(p.base_data_dir, "lulc/esa/lulc_esa_2015.tif")) as s:
        a = s.read(1, window=from_bounds(L, B, R, T, s.transform), out_shape=(720, 950), resampling=Resampling.nearest)
    seals7 = reclass[a]
    fcc = fftconvolve((seals7 == 2).astype(float), wk["cropland"] / wk["cropland"].sum(), mode="same")
    fuc = fftconvolve((seals7 == 1).astype(float), wk["urban"] / wk["urban"].sum(), mode="same")
    fig = plt.figure(figsize=(8.5, 12))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.6, 1.1, 1.1], hspace=0.30, wspace=0.25)
    pa_axes = []; ki = None
    for col, (src, title) in enumerate([("cropland", "Cropland to cropland"), ("urban", "Urban land to cropland")]):
        ax = fig.add_subplot(gs[0, col]); pa_axes.append(ax)
        ax.plot(dist, eff[src], color="#1f4e79", lw=2); ax.axhline(0, color="k", lw=.5)
        ax.set_title(("a. " if col == 0 else "") + title, fontsize=11, loc="left" if col == 0 else "center")
        ax.set_xlabel("distance from grid cell"); ax.set_ylabel("impact on suitability")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_ylim(0, vmax * 1.05); ax.set_xlim(0, 12)
        ai = ax.inset_axes([0.52, 0.55, 0.4, 0.4]); ki = ai.imshow(cen(wk[src]), cmap="YlGnBu", vmin=0, vmax=vmax)
        ai.set_xticks([]); ai.set_yticks([]); ai.set_title("2D kernel", fontsize=7)
    cb = fig.colorbar(ki, ax=pa_axes, location="bottom", fraction=0.05, pad=0.12, aspect=45)
    cb.set_label("kernel value (influence on cropland suitability)", fontsize=9)
    for i, (r, c, fld, title) in enumerate([(1, 0, fcc, "Cropland to cropland"), (1, 1, fuc, "Urban land to cropland"), (2, 0, fcc + fuc, "Urban land + cropland to cropland")]):
        ax = fig.add_subplot(gs[r, c]); im = ax.imshow(fld, cmap="Spectral_r", extent=[L, R, B, T])
        ax.set_title(("b. " if i == 0 else "") + title, fontsize=10, loc="left" if i == 0 else "center")
        ax.set_xticks([]); ax.set_yticks([]); fig.colorbar(im, ax=ax, shrink=.7, label="suitability score")
    fig.add_subplot(gs[2, 1]).axis("off")
    fig.savefig(os.path.join(p.cur_dir, "fig_s1_adjacency.png"), dpi=140, bbox_inches="tight")
    p.L.info("wrote fig_s1_adjacency.png")


def figure_global_change(p):
    """Figure 2: global coarse cropland change (left) vs SEALS 300 m land use (right), SSP3 RCP7.0.
    Port of es_fig4_global.py, reading the project's stitched maps."""
    if not p.run_this:
        return
    if not _projection_present(p):
        p.L.info('figure_global_change: no SSP projection maps; skipping (validation-only run)')
        return
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import xarray as xr
    from rasterio.enums import Resampling
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    bd = p.base_data_dir
    nc = os.path.join(bd, "luh2/raw_data/rcp70_ssp3/multiple-states_input4MIPs_landState_ScenarioMIP_UofMD-AIM-ssp370-2-1-f_gn_2015-2100.nc")
    esa = os.path.join(bd, "lulc/esa/lulc_esa_2015.tif")
    corr = os.path.join(bd, "seals/default_inputs/esa_seals7_correspondence.csv")
    tag = "ssp3_rcp70_luh2-aim"; years = [2030, 2050, 2100]; ti = {2030: 15, 2050: 35, 2100: 85}
    ext = [-180, 180, -90, 90]; ds_shape = (1080, 2160)
    reclass = np.zeros(256, np.uint8)
    for row in csv.DictReader(open(corr)):
        if row["src_id"] and row["dst_id"]:
            reclass[int(row["src_id"])] = int(row["dst_id"])
    ds = xr.open_dataset(nc, decode_times=False); crop = ["c3ann", "c4ann", "c3per", "c4per", "c3nfx"]
    lat = ds.lat.values
    cell_ha = ((111320 * 0.25) * (111320 * 0.25 * np.cos(np.radians(lat)))) / 1e4
    cc = lambda t: sum(ds[v].isel(time=t).values for v in crop)
    c0 = cc(0); coarse = {y: (cc(ti[y]) - c0) * cell_ha[:, None] for y in years}
    def state(path, recl=False):
        with rasterio.open(path) as s:
            a = s.read(1, out_shape=ds_shape, resampling=Resampling.nearest)
        if recl:
            a = reclass[a]
        # water (6) and nodata -> 0 (white background), so ocean matches the coarse column
        return np.where((a >= 1) & (a <= 7), a, 0)
    base = state(esa, recl=True)
    seals = {y: state(_map_path(p, tag, y)) for y in years}
    CN = {1: "Urban", 2: "Cropland", 3: "Grassland", 4: "Forest", 5: "Other natural", 6: "Water", 7: "Barren"}
    CO = {0: "#ffffff", 1: "#b3001b", 2: "#e8c34a", 3: "#bfe06a", 4: "#1a7a35", 5: "#9bba6a", 6: "#7fb2d6", 7: "#d8c9a3"}
    cmap = ListedColormap([CO[i] for i in range(8)]); norm = BoundaryNorm(np.arange(-0.5, 8.5, 1), cmap.N)
    vmax = 10000
    bare = lambda a: (a.set_xticks([]), a.set_yticks([]))
    crop_ax = lambda a: (a.set_xlim(-180, 180), a.set_ylim(-58, 84), a.set_aspect("auto"))
    fig, ax = plt.subplots(4, 2, figsize=(15, 11))
    h = [Patch(facecolor=CO[i], edgecolor="k", linewidth=.3, label=CN[i]) for i in CN]
    ax[0, 0].axis("off"); ax[0, 0].legend(handles=h, loc="center", ncol=2, fontsize=11, frameon=False, title="land use class")
    ax[0, 1].imshow(base, extent=ext, cmap=cmap, norm=norm, interpolation="nearest"); ax[0, 1].set_title("baseline", fontsize=12); bare(ax[0, 1]); crop_ax(ax[0, 1])
    hdr = ["Coarse projected cropland\nchange from base", "SEALS land use (10 arc-seconds)"]
    im = None
    for r, y in enumerate(years):
        im = ax[r + 1, 0].imshow(coarse[y], extent=ext, cmap="RdYlGn", vmin=-vmax, vmax=vmax)
        ax[r + 1, 1].imshow(seals[y], extent=ext, cmap=cmap, norm=norm, interpolation="nearest")
        for c in range(2):
            bare(ax[r + 1, c]); crop_ax(ax[r + 1, c])
        ax[r + 1, 0].annotate(str(y), xy=(-0.04, 0.5), xycoords="axes fraction", fontsize=14, ha="center", va="center", rotation=90, annotation_clip=False)
        if r == 0:
            for c in range(2):
                ax[r + 1, c].set_title(hdr[c], fontsize=12)
    cax = fig.add_axes([0.13, 0.07, 0.33, 0.016])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.set_label("net cropland change (1000 ha)")
    cb.ax.xaxis.set_major_locator(mticker.MaxNLocator(5)); cb.ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}"))
    fig.savefig(os.path.join(p.cur_dir, "fig4_global_change.png"), dpi=140, bbox_inches="tight")
    p.L.info("wrote fig4_global_change.png")


def figure_region(p):
    """Figure 3: downscaling over time in a regional window, SSP3 RCP7.0, Central Africa.
    Port of es_fig5_region.py, reading the project's stitched maps."""
    if not p.run_this:
        return
    if not _projection_present(p):
        p.L.info('figure_region: no SSP projection maps; skipping (validation-only run)')
        return
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import xarray as xr
    from rasterio.windows import from_bounds
    from rasterio.enums import Resampling
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    bd = p.base_data_dir
    nc = os.path.join(bd, "luh2/raw_data/rcp70_ssp3/multiple-states_input4MIPs_landState_ScenarioMIP_UofMD-AIM-ssp370-2-1-f_gn_2015-2100.nc")
    esa = os.path.join(bd, "lulc/esa/lulc_esa_2015.tif")
    corr = os.path.join(bd, "seals/default_inputs/esa_seals7_correspondence.csv")
    tag = "ssp3_rcp70_luh2-aim"
    L, R, B, T = 4, 16, 1, 10
    years = [2030, 2050, 2100]; ti = {2030: 15, 2050: 35, 2100: 85}; os_shape = (900, 1200)
    reclass = np.zeros(256, np.uint8)
    for row in csv.DictReader(open(corr)):
        if row["src_id"] and row["dst_id"]:
            reclass[int(row["src_id"])] = int(row["dst_id"])
    ds = xr.open_dataset(nc, decode_times=False)
    lon = ds.lon.values.copy(); lon = np.where(lon > 180, lon - 360, lon); lat = ds.lat.values
    forest = ["primf", "secdf", "primn", "secdn"]; crop = ["c3ann", "c4ann", "c3per", "c4per", "c3nfx"]
    cstate = lambda vs, t: sum(ds[v].isel(time=t).values for v in vs)
    ja = np.where((lat >= B) & (lat <= T))[0]; ia = np.where((lon >= L) & (lon <= R))[0]; sl = np.ix_(ja, ia)
    extent = [lon[ia].min(), lon[ia].max(), lat[ja].min(), lat[ja].max()]
    cell_ha = ((111320 * 0.25) * (111320 * 0.25 * np.cos(np.radians(lat[ja])))) / 1e4
    F0 = cstate(forest, 0)[sl]; C0 = cstate(crop, 0)[sl]
    def read_lulc(path, recl=False):
        with rasterio.open(path) as s:
            a = s.read(1, window=from_bounds(L, B, R, T, s.transform), out_shape=os_shape, resampling=Resampling.nearest)
        return reclass[a] if recl else np.where((a >= 1) & (a <= 7), a, 0)
    base = read_lulc(esa, True)
    def agg(a, k=4):
        r, c = a.shape; r = (r // k) * k; c = (c // k) * k
        return a[:r, :c].reshape(r // k, k, c // k, k).mean(axis=(1, 3))
    dF = {y: agg((cstate(forest, ti[y])[sl] - F0) * cell_ha[:, None]) for y in years}
    dC = {y: agg((cstate(crop, ti[y])[sl] - C0) * cell_ha[:, None]) for y in years}
    seals = {y: read_lulc(_map_path(p, tag, y)) for y in years}
    # data-driven cap: 98th percentile of the change magnitude (a fixed cap saturated 2100)
    _av = np.abs(np.concatenate([dF[y].ravel() for y in years] + [dC[y].ravel() for y in years]))
    _av = _av[np.isfinite(_av)]
    vmax = float(np.ceil(np.percentile(_av, 98) / 5000) * 5000)
    CN = {1: "Urban", 2: "Cropland", 3: "Grassland", 4: "Forest", 5: "Other natural", 6: "Water", 7: "Barren"}
    CO = {0: "#ffffff", 1: "#b3001b", 2: "#e8c34a", 3: "#bfe06a", 4: "#1a7a35", 5: "#9bba6a", 6: "#7fb2d6", 7: "#d8c9a3"}
    cmap = ListedColormap([CO[i] for i in range(8)]); norm = BoundaryNorm(np.arange(-0.5, 8.5, 1), cmap.N)
    bare = lambda a: (a.set_xticks([]), a.set_yticks([]), a.set_aspect("auto"))
    fig, ax = plt.subplots(4, 3, figsize=(12, 14))
    h = [Patch(facecolor=CO[i], edgecolor="k", linewidth=.3, label=CN[i]) for i in range(1, 8)]
    ax[0, 0].axis("off"); ax[0, 1].axis("off")
    ax[0, 1].legend(handles=h, loc="center", ncol=2, fontsize=10, frameon=False, title="land use class")
    ax[0, 2].imshow(base, extent=[L, R, B, T], origin="upper", cmap=cmap, norm=norm, interpolation="nearest")
    ax[0, 2].set_title("2015 (baseline)", fontsize=11); bare(ax[0, 2])
    chdr = ["Coarse forest + natural\nchange", "Coarse cropland\nchange", "SEALS land use (10 arc-seconds)"]
    im = None
    for r, y in enumerate(years):
        a = ax[r + 1]
        im = a[0].imshow(dF[y], extent=extent, origin="upper", cmap="RdBu", vmin=-vmax, vmax=vmax)
        a[1].imshow(dC[y], extent=extent, origin="upper", cmap="RdBu", vmin=-vmax, vmax=vmax)
        a[2].imshow(seals[y], extent=[L, R, B, T], origin="upper", cmap=cmap, norm=norm, interpolation="nearest")
        for c in range(3):
            bare(a[c])
        a[0].annotate(str(y), xy=(-0.12, 0.5), xycoords="axes fraction", fontsize=14, ha="center", va="center", rotation=90, annotation_clip=False)
        if r == 0:
            for c in range(3):
                a[c].set_title(chdr[c], fontsize=10)
    cax = fig.add_axes([0.13, 0.06, 0.40, 0.012])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("net land-use change (thousand hectares)")
    cb.ax.xaxis.set_major_locator(mticker.MaxNLocator(5)); cb.ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}"))
    fig.savefig(os.path.join(p.cur_dir, "fig5_region.png"), dpi=135, bbox_inches="tight")
    p.L.info("wrote fig5_region.png")
    # Forest cover of the window from the fine maps: observed 2015 baseline vs SEALS 2100. These are the
    # two numbers the Results paragraph and the Fig 3 caption report; 2100 moves with the allocation
    # (so it responds to the coefficient fix), 2015 is observed and does not.
    forest_pct = lambda a: 100.0 * np.count_nonzero(a == 4) / np.count_nonzero(a > 0)
    with open(os.path.join(p.cur_dir, "central_africa_forest.csv"), "w", newline="") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(["forest_2015_pct", "forest_2100_pct"])
        w.writerow(["%.1f" % forest_pct(base), "%.1f" % forest_pct(seals[2100])])
    p.L.info("figure_region: forest cover %.1f%% (2015) -> %.1f%% (2100)"
             % (forest_pct(base), forest_pct(seals[2100])))


# ---- calibration similarity figures (Figures 2 and 3), for a sample region ----
SIM_REGION = (-56.5, -54, -13, -10.5)     # Mato Grosso frontier (L, R, B, T)
SIM_YEARS = (2000, 2015)
_SIM_CID = {"urban":1,"cropland":2,"grassland":3,"forest":4,"othernat":5}

def _sim_project(p, OS, COARSE):
    """Load baseline and observed ESA for SIM_REGION and run a SEALS-style multi-class projection,
    each class favoring its own adjacency. Returns (base, obs, proj) seals7 arrays."""
    from rasterio.windows import from_bounds
    from rasterio.enums import Resampling
    from scipy.signal import fftconvolve
    L, R, B, T = SIM_REGION
    Klog = lambda D, s: 1/(1+np.exp((4/s)*(D-s)))
    def k2d(s):
        r=int(s*9); yy,xx=np.mgrid[-r:r+1,-r:r+1]; return Klog(np.sqrt(xx**2+yy**2).astype(float), s)
    rc = np.zeros(256, np.uint8)
    for row in csv.DictReader(open(os.path.join(p.base_data_dir,"seals/default_inputs/esa_seals7_correspondence.csv"))):
        if row["src_id"] and row["dst_id"]: rc[int(row["src_id"])]=int(row["dst_id"])
    def load(y):
        with rasterio.open(os.path.join(p.base_data_dir,f"lulc/esa/lulc_esa_{y}.tif")) as s:
            a=s.read(1,window=from_bounds(L,B,R,T,s.transform),out_shape=OS,resampling=Resampling.nearest)
        return rc[a]
    base, obs = load(SIM_YEARS[0]), load(SIM_YEARS[1])
    suit={}
    for cl,cid in _SIM_CID.items():
        bn=(base==cid).astype(float)
        suit[cid]=10*fftconvolve(bn,k2d(1)/k2d(1).sum(),mode="same")+2*fftconvolve(bn,k2d(5)/k2d(5).sum(),mode="same")
    proj=base.copy(); nc=OS[0]//COARSE
    for ci in range(nc):
        for cj in range(nc):
            sl=(slice(ci*COARSE,(ci+1)*COARSE), slice(cj*COARSE,(cj+1)*COARSE))
            b=base[sl].ravel().copy()
            net={c:int((obs[sl]==c).sum())-int((base[sl]==c).sum()) for c in _SIM_CID.values()}
            pp=b.copy(); avail=np.array([net.get(int(x),0)<0 for x in b])
            for cid in sorted([c for c in net if net[c]>0], key=lambda c:-net[c]):
                s=suit[cid][sl].ravel().copy(); s[~avail]=-1e9
                top=np.argsort(s)[::-1][:net[cid]]; pp[top]=cid; avail[top]=False
            proj[sl]=pp.reshape(COARSE,COARSE)
    return base, obs, proj


def figure_similarity_overall(p):
    """Figure S2: baseline, observed, SEALS-projected land use, and the similarity metric (Mato Grosso)."""
    if not p.run_this:
        return
    from scipy.ndimage import gaussian_filter
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    OS=(1080,1080); base,obs,proj=_sim_project(p, OS, 45); L,R,B,T=SIM_REGION
    d_obs=(obs==2).astype(float)-(base==2).astype(float); d_proj=(proj==2).astype(float)-(base==2).astype(float)
    diff=np.abs(gaussian_filter(d_proj,3)-gaussian_filter(d_obs,3))
    CN={1:"Urban",2:"Cropland",3:"Grassland",4:"Forest",5:"Other natural",6:"Water",7:"Barren"}
    CO={0:"#fff",1:"#b3001b",2:"#e8c34a",3:"#bfe06a",4:"#1a7a35",5:"#9bba6a",6:"#7fb2d6",7:"#d8c9a3"}
    cmap=ListedColormap([CO[i] for i in range(8)]); norm=BoundaryNorm(np.arange(-0.5,8.5,1),cmap.N)
    fig,ax=plt.subplots(2,2,figsize=(10,10.5))
    for a,arr,title in [(ax[0,0],base,f"Baseline ({SIM_YEARS[0]})"),(ax[0,1],obs,f"Observed ({SIM_YEARS[1]})"),
                        (ax[1,0],proj,f"SEALS projected ({SIM_YEARS[1]})")]:
        a.imshow(arr,cmap=cmap,norm=norm,interpolation="nearest",extent=[L,R,B,T]); a.set_title(title,fontsize=11); a.set_xticks([]); a.set_yticks([])
    im=ax[1,1].imshow(diff,cmap="Reds",extent=[L,R,B,T],vmin=0,vmax=float(diff.max())*0.6)
    ax[1,1].set_title("Similarity metric (projected vs observed)",fontsize=11); ax[1,1].set_xticks([]); ax[1,1].set_yticks([])
    fig.colorbar(im,ax=ax[1,1],shrink=.7,label="local mismatch")
    h=[Patch(facecolor=CO[i],edgecolor="k",linewidth=.3,label=CN[i]) for i in range(1,8)]
    fig.legend(handles=h,loc="lower center",ncol=7,fontsize=8,frameon=False,bbox_to_anchor=(0.5,-0.01))
    fig.savefig(os.path.join(p.cur_dir,"fig2_similarity.png"),dpi=140,bbox_inches="tight")
    p.L.info("wrote fig2_similarity.png")


def figure_similarity_perclass(p):
    """Figure S3: per-class observed-vs-projected expansion confusion plus coarse change and similarity."""
    if not p.run_this:
        return
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    from matplotlib.colors import Normalize
    from scipy.ndimage import gaussian_filter
    import matplotlib as mpl
    OS=(750,750); COARSE=75; base,obs,proj=_sim_project(p, OS, COARSE); nc=OS[0]//COARSE
    agg=lambda a: a[:nc*COARSE,:nc*COARSE].reshape(nc,COARSE,nc,COARSE).sum(axis=(1,3))
    ID2NAME={1:"Urban",2:"Cropland",3:"Grassland",4:"Forest",5:"Natural"}
    CLASSES=[1,2,3,4,5]
    fig, ax = plt.subplots(len(CLASSES), 2, figsize=(8.5, 3.0 * len(CLASSES)))
    data = {}; ccmax = 1e-9; mmax = 1e-9
    for cid in CLASSES:
        d = (obs == cid).astype(float) - (base == cid).astype(float)
        dp = (proj == cid).astype(float) - (base == cid).astype(float)
        net_c = agg(d); mfull = gaussian_filter(np.abs(dp - d), 8)
        data[cid] = (net_c, mfull); ccmax = max(ccmax, float(np.abs(net_c).max())); mmax = max(mmax, float(mfull.max()))
    cm = ListedColormap(["#ffffff", "#c0392b", "#f1c40f", "#27ae60", "#2c3e90"])
    for r, cid in enumerate(CLASSES):
        obs_exp = (obs == cid) & (base != cid); proj_exp = (proj == cid) & (base != cid)
        conf = np.zeros(OS, np.uint8); conf[base == cid] = 1; conf[obs_exp & ~proj_exp] = 2; conf[proj_exp & ~obs_exp] = 3; conf[obs_exp & proj_exp] = 4
        ax[r, 0].imshow(conf, cmap=cm, norm=BoundaryNorm(np.arange(-.5, 5.5, 1), 5), interpolation="nearest")
        ax[r, 0].set_ylabel(ID2NAME[cid], fontsize=12); ax[r, 0].set_xticks([]); ax[r, 0].set_yticks([])
        net_c, mfull = data[cid]
        ax[r, 1].imshow(net_c, cmap="BrBG", vmin=-ccmax, vmax=ccmax, interpolation="nearest", extent=[0, 1, 0, 1])
        rgba = np.zeros((*mfull.shape, 4)); rgba[..., 0] = 0.8; rgba[..., 3] = np.clip(mfull / mmax, 0, 1) * 0.9
        ax[r, 1].imshow(rgba, interpolation="bilinear", extent=[0, 1, 0, 1]); ax[r, 1].set_xticks([]); ax[r, 1].set_yticks([])
        if r == 0:
            ax[r, 0].set_title("Observed vs projected expansions", fontsize=10); ax[r, 1].set_title("Coarse change + similarity", fontsize=10)
    fig.subplots_adjust(bottom=0.09, right=0.86, hspace=0.06, wspace=0.05)
    cax1 = fig.add_axes([0.88, 0.55, 0.016, 0.30]); fig.colorbar(mpl.cm.ScalarMappable(cmap="BrBG", norm=Normalize(-ccmax, ccmax)), cax=cax1).set_label("coarse net change (cells)", fontsize=8)
    cax2 = fig.add_axes([0.88, 0.16, 0.016, 0.30]); fig.colorbar(mpl.cm.ScalarMappable(cmap="Reds", norm=Normalize(0, mmax)), cax=cax2).set_label("similarity mismatch", fontsize=8)
    h = [Patch(facecolor=c, edgecolor="k", linewidth=.3, label=l) for c, l in
         [("#c0392b", "baseline"), ("#f1c40f", "observed only"), ("#27ae60", "projected only"), ("#2c3e90", "both")]]
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.03))
    fig.savefig(os.path.join(p.cur_dir, "fig3_similarity_perclass.png"), dpi=140, bbox_inches="tight")
    p.L.info("wrote fig3_similarity_perclass.png")


# ---- held-out validation (Section 3, S3.3) ----
def _place_changes_within_cells(base, changed, up, mode="random", seed=0):
    """Take the per-coarse-cell change between base and `changed` (the same amount and class composition)
    and re-place it within each up x up cell: 'random' positions (the fair baseline, right amount and
    fine resolution but not the learned clustered placement) or spread 'uniform'ly (the coarse baseline).
    Returns a new fine map. Shared by held_out_validation (FoM) and habitat_quality."""
    rng = np.random.default_rng(seed)
    out = base.copy(); H, W = base.shape
    for r0 in range(0, H, up):
        for c0 in range(0, W, up):
            cb = base[r0:r0 + up, c0:c0 + up]; cc = changed[r0:r0 + up, c0:c0 + up]
            ch = np.flatnonzero((cc != cb).ravel())
            if ch.size == 0:
                continue
            nv = cc.ravel()[ch]; cell = cb.copy().ravel()
            if mode == "uniform":
                cell[np.linspace(0, cb.size - 1, ch.size).astype(int)] = nv
            else:
                # rng.choice BEFORE rng.permutation, matching the original draw order exactly (a single
                # cell[choice]=permutation line would evaluate the RHS permutation first and diverge).
                pos = rng.choice(cb.size, size=ch.size, replace=False)
                cell[pos] = rng.permutation(nv)
            out[r0:r0 + up, c0:c0 + up] = cell.reshape(cb.shape)
    return out


_MT_BBOX = (-57, -13, -55, -11)   # Mato Grosso hindcast window (L, B, R, T); the SI conservation sentence's AOI


def mato_grosso_conservation(p):
    """Supplement conservation check (Section S1, the allocation-equation illustration): on the Mato
    Grosso 2000->2015 hindcast, how closely the allocation met the per-class coarse targets it was
    handed. Reports the cropland-gain mismatch, the total natural-vegetation-loss mismatch, and the
    share of the forest contraction realized, all from the run's own coarse targets, stitched map and
    per-cell fine areas (a cos-latitude area approximation fails the tight bounds; the run's areas are
    the source of truth). Emits mato_grosso_conservation.csv. Runs when a 2000->2015 hindcast stitched
    map is present whose extent covers the Mato Grosso window (which it clips out, so a global run
    produces the published value); skips otherwise. Port of verify_mato_grosso_conservation.py."""
    if not p.run_this:
        return
    from rasterio.windows import from_bounds
    sf = os.path.join(p.intermediate_dir, "stitched_lulc_simplified_scenarios")
    proj_hits = [f for f in glob.glob(os.path.join(sf, "*_2015.tif")) if "clipped" not in os.path.basename(f)]
    ha_path = os.path.join(p.base_data_dir, "pyramids", "ha_per_cell_10sec.tif")   # hazelbean's authoritative per-cell area on the 10" (300 m) fine grid; clipped to the MT window below
    cc = os.path.join(p.intermediate_dir, "coarse_change")
    # per-class 2000->2015 coarse targets the allocation was handed, across pipeline layouts
    targets = (glob.glob(os.path.join(p.intermediate_dir, "coarse_change_from_esa", "*_2000_2015_ha_difference.tif"))
               or glob.glob(os.path.join(cc, "coarse_simplified_ha_difference_from_previous_year",
                                         "**", "2015", "*_2015_2000_ha_diff_*.tif"), recursive=True))
    if not (proj_hits and os.path.exists(ha_path) and targets):
        p.L.info("mato_grosso_conservation: no 2000->2015 hindcast outputs; skipping")
        return
    L, B, R, T = _MT_BBOX                                      # clip the Mato Grosso window from the (global) maps
    with rasterio.open(proj_hits[0]) as s:
        b = s.bounds
    if R <= b.left or L >= b.right or T <= b.bottom or B >= b.top:
        p.L.info("mato_grosso_conservation: Mato Grosso window not in this run's extent; skipping")
        return
    def clip(path, shape=None):
        with rasterio.open(path) as s:
            win = from_bounds(L, B, R, T, s.transform)
            return s.read(1, window=win, out_shape=shape) if shape is not None else s.read(1, window=win)
    proj = clip(proj_hits[0])
    ha = clip(ha_path, proj.shape).astype(float)
    reclass = np.zeros(256, np.uint8)
    for row in csv.DictReader(open(os.path.join(p.base_data_dir, "seals/default_inputs/esa_seals7_correspondence.csv"))):
        if row["src_id"] and row["dst_id"]:
            reclass[int(row["src_id"])] = int(row["dst_id"])
    base = reclass[clip(os.path.join(p.base_data_dir, "lulc/esa/lulc_esa_2000.tif"), proj.shape)]
    import re
    cid = {"urban": 1, "cropland": 2, "grassland": 3, "forest": 4, "othernat": 5}
    target = {}
    for path in targets:                                       # what the allocation was handed, per class (MT window)
        cls = re.match(r"([a-z]+)_\d", os.path.basename(path)).group(1)
        if cls not in cid:
            continue
        with rasterio.open(path) as s:
            win = from_bounds(L, B, R, T, s.transform)
            a, nodata = s.read(1, window=win).astype(float), s.nodata
        target[cls] = float(np.nan_to_num(np.where(a == nodata, 0, a) if nodata is not None else a).sum())
    realized = {c: float((ha * (proj == i)).sum() - (ha * (base == i)).sum()) for c, i in cid.items()}
    crop = abs(realized["cropland"] - target["cropland"]) / abs(target["cropland"]) * 100
    nat_t, nat_r = target["forest"] + target["othernat"], realized["forest"] + realized["othernat"]
    nat = abs(nat_r - nat_t) / abs(nat_t) * 100
    forest = realized["forest"] / target["forest"] * 100
    with open(os.path.join(p.cur_dir, "mato_grosso_conservation.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cropland_off_pct", "natveg_off_pct", "forest_realized_pct"])
        w.writerow(["%.1f" % crop, "%.1f" % nat, "%.1f" % forest])
    p.L.info("mato_grosso_conservation: cropland off %.1f%%, nat-veg off %.1f%%, forest realizes %.1f%%"
             % (crop, nat, forest))


def _simplify_esa_to_aoi(p, year, out_path, match_path):
    """Reclassify the raw ESA map for a year to seals7, clipped to the project AOI and on match_path's
    grid. Used to produce the observed end-year ground-truth map when base-data generation did not cover
    it (the observed end year is a target year, not a base year, so lulc_simplifications skips it)."""
    raw = os.path.join(p.base_data_dir, "lulc", "esa", f"lulc_esa_{year}.tif")
    rules = {}
    corr = os.path.join(p.base_data_dir, "seals", "default_inputs", "esa_seals7_correspondence.csv")
    for row in csv.DictReader(open(corr)):
        if row.get("src_id") and row.get("dst_id"):
            rules[int(row["src_id"])] = int(row["dst_id"])
    hb.create_directories(os.path.dirname(out_path))
    clipped = os.path.join(os.path.dirname(out_path), f"_clip_esa_{year}.tif")
    hb.clip_raster_by_bb(raw, p.bb, clipped)
    hb.reclassify_raster_hb(clipped, rules, output_raster_path=out_path, output_data_type=1,
                            array_threshold=10000, match_path=match_path, verbose=False)
    p.L.info(f"_validation_maps: generated observed seals7 map for {year} at {out_path}")


def _validation_maps(p):
    """Return (base, observed, seals) seals7 map paths for the held-out 2015->2020 period: the base-year
    (2015) and observed end-year (2020) ESA maps on the project's fine grid, and the SEALS-projected 2020
    map from the stitched output. The observed end-year map is generated from the raw ESA map if base-data
    generation did not cover it (2020 is a target year, not a base year). Returns None when the held-out
    projection is absent (e.g. no observed scenario in this run)."""
    fp = os.path.join(p.intermediate_dir, "fine_processed_inputs", "lulc", "esa", "seals7")
    base = os.path.join(fp, "lulc_esa_seals7_2015.tif")
    seals = [s for s in glob.glob(os.path.join(_maps_dir(p), "lulc_esa_seals7_*observed*2020.tif"))
             if not s.endswith("_clipped.tif")]
    if not os.path.exists(base) or not seals:
        return None
    obs = os.path.join(fp, "lulc_esa_seals7_2020.tif")
    if not os.path.exists(obs):
        _simplify_esa_to_aoi(p, 2020, obs, match_path=base)
    return base, obs, seals[0]


def held_out_validation(p):
    """Held-out 2015->2020 placement skill. With the coefficients frozen on 2000-2015, the observed
    2015->2020 coarse change is downscaled and the projected 2020 map compared, pixel by pixel, to
    the observed 2020 map (never seen in calibration). Reports the pooled Figure of Merit of SEALS
    against a random baseline (SEALS's OWN placed change relocated to random positions within
    each coarse cell: same amount and composition, only suitability-based location differs), and,
    for context, against an over-informed baseline (the observed change shuffled). Writes
    held_out_validation.csv (exact FoM) and held_out_validation_proximity.csv (the proximity-aware
    neighborhood FoM across radii: a hit when an observed same-class change is within r pixels, which
    equals the exact FoM at r=0). Runs only for a validation project; skips otherwise.
    Port of fair_validation.py / global_fom_score.py."""
    if not p.run_this:
        return
    maps = _validation_maps(p)
    if maps is None:
        p.L.info("held_out_validation: not a held-out validation run; skipping")
        return
    base_path, obs_path, seals_path = maps
    UP = 90; TILE = UP * 6

    def fom(pred, base, obs):
        oc = obs != base; pc = pred != base
        return int(((oc & pc) & (pred == obs)).sum()), int((oc | pc).sum())

    pp = rasterio.open(seals_path); bb = rasterio.open(base_path); oo = rasterio.open(obs_path)
    assert (pp.width, pp.height) == (bb.width, bb.height) == (oo.width, oo.height), "grid mismatch; align by bounds"
    H, W = pp.height, pp.width
    hs = us = hf = uf = ho = uo = seals_chg = obs_chg = 0
    for r0 in range(0, H, TILE):
        h = min(TILE, H - r0); win = ((r0, r0 + h), (0, W))
        base = bb.read(1, window=win); obs = oo.read(1, window=win); seals = pp.read(1, window=win)
        if int((obs != base).sum()) == 0 and int((seals != base).sum()) == 0:
            continue
        seals_chg += int((seals != base).sum()); obs_chg += int((obs != base).sum())
        a, b = fom(seals, base, obs); hs += a; us += b
        a, b = fom(_place_changes_within_cells(base, seals, UP, "random", 0), base, obs); hf += a; uf += b   # FAIR (SEALS shuffled)
        a, b = fom(_place_changes_within_cells(base, obs, UP, "random", 0), base, obs); ho += a; uo += b     # over-informed (obs shuffled)
    fs = hs / us if us else 0.0; ff = hf / uf if uf else 0.0; fo = ho / uo if uo else 0.0
    out = os.path.join(p.cur_dir, "held_out_validation.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seals_fom", "fair_random_fom", "fair_ratio", "over_informed_fom", "over_informed_ratio", "seals_changed_px", "obs_changed_px"])
        w.writerow([round(fs, 4), round(ff, 4), round(fs / ff, 3) if ff else "",
                    round(fo, 4), round(fs / fo, 3) if fo else "", seals_chg, obs_chg])
    p.L.info("held-out FoM SEALS %.4f vs fair random %.4f (ratio %.2f)" % (fs, ff, fs / ff if ff else 0))

    # Proximity-aware NEIGHBORHOOD figure of merit (the second validation metric): a predicted change
    # counts as a hit when an observed change of the SAME class lies within radius r pixels of it;
    # score = hits / changed-pixel union; reduces to the exact FoM at r=0. SEALS vs the same fair random
    # baseline. A 1-coarse-cell halo per tile keeps the dilation correct across band boundaries.
    import scipy.ndimage
    RADII = [0, 1, 2, 3, 5, 10]; CLASSES = [1, 2, 3, 4, 5]; HALO = UP
    nb_s = {r: 0 for r in RADII}; nb_f = {r: 0 for r in RADII}; un_s = un_f = 0
    for r0 in range(0, H, TILE):
        rlo = max(0, r0 - HALO); rhi = min(H, r0 + TILE + HALO); win = ((rlo, rhi), (0, W))
        base = bb.read(1, window=win); obs = oo.read(1, window=win); seals = pp.read(1, window=win)
        clo = r0 - rlo; chi = clo + (min(r0 + TILE, H) - r0); sl = slice(clo, chi)
        if int((obs[sl] != base[sl]).sum()) == 0 and int((seals[sl] != base[sl]).sum()) == 0:
            continue
        fair = _place_changes_within_cells(base, seals, UP, "random", 0)
        un_s += int(((seals[sl] != base[sl]) | (obs[sl] != base[sl])).sum())
        un_f += int(((fair[sl] != base[sl]) | (obs[sl] != base[sl])).sum())
        for k in CLASSES:
            se = (seals == k) & (base != k); fe = (fair == k) & (base != k); oe = (obs == k) & (base != k)
            for r in RADII:
                oen = oe if r == 0 else scipy.ndimage.binary_dilation(oe, iterations=r)
                nb_s[r] += int((se & oen)[sl].sum()); nb_f[r] += int((fe & oen)[sl].sum())
    outp = os.path.join(p.cur_dir, "held_out_validation_proximity.csv")
    with open(outp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["radius_px", "seals_neighborhood_fom", "fair_random_neighborhood_fom", "ratio"])
        for r in RADII:
            fsr = nb_s[r] / un_s if un_s else 0.0; ffr = nb_f[r] / un_f if un_f else 0.0
            w.writerow([r, round(fsr, 4), round(ffr, 4), round(fsr / ffr, 3) if ffr else ""])
    p.L.info("held-out neighborhood FoM written (r=0 SEALS %.4f vs fair %.4f, should match the exact FoM)"
             % (nb_s[0] / un_s if un_s else 0, nb_f[0] / un_f if un_f else 0))


# ---- habitat quality, the resolution-dependent ecosystem service (Section 3.1, Version B) ----
# Threat reach (max_dist) is in METERS, the unit of the per-region UTM rasters InVEST reads. This is
# the unambiguous value; 5000/8000 m matches the parameter-sensitivity test, which holds across 2-10 km.
_HABQ_WINDOWS = {
    "Kalimantan": (111, -3, 114, 0), "Sumatra": (101, -1, 104, 2), "Rondonia": (-64, -11, -61, -8),
    "Para": (-55, -6, -52, -3), "Congo": (18, 0, 21, 3), "MatoGrosso": (-57, -13, -54, -10),
    "Bolivia": (-63, -17, -60, -14), "Mekong": (104, 12, 107, 15), "WAfrica": (-7, 5, -4, 8),
    "NSumatra": (98, 2, 101, 5),
}


def habitat_quality(p):
    """InVEST habitat quality on the held-out maps, the ecosystem service whose impact depends on
    where conversion falls. In each of ten deforestation windows, habitat quality is computed three
    ways from the held-out period: on the observed 2020 map, the SEALS-downscaled 2020 map, and a
    coarse map that spreads each cell's conversion uniformly within it. Forest and other natural land
    are habitat; cropland and settlement are threats whose influence decays with distance. The total
    quality over natural vegetation is compared to the observed; SEALS closer than coarse means
    resolving the placement improved the estimate. Writes habitat_quality.csv. Needs natcap.invest;
    runs only for a held-out validation project. Port of invest_mw.py (max_dist in meters)."""
    if not p.run_this:
        return
    maps = _validation_maps(p)
    if maps is None:
        p.L.info("habitat_quality: not a held-out validation run; skipping")
        return
    from natcap.invest import habitat_quality as hq
    import shutil
    from rasterio.windows import from_bounds
    from rasterio.warp import calculate_default_transform, reproject, Resampling
    base_path, obs_path, seals_path = maps
    bb = rasterio.open(base_path); oo = rasterio.open(obs_path); pp = rasterio.open(seals_path)
    UP = 90
    CD, UD = 5000, 8000   # cropland, urban threat reach (meters)

    def utm(lon, lat):
        return (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1

    def run_region(name, l, b, r, t):
        win = from_bounds(l, b, r, t, bb.transform); src_t = bb.window_transform(win)
        base = bb.read(1, window=win); obs = oo.read(1, window=win); seals = pp.read(1, window=win)
        coarse = _place_changes_within_cells(base, obs, UP, "uniform")
        random_placed = _place_changes_within_cells(base, obs, UP, "random", 0); H, W = base.shape
        dst = "EPSG:%d" % utm((l + r) / 2, (b + t) / 2)
        tt, w, h = calculate_default_transform("EPSG:4326", dst, W, H, l, b, r, t, resolution=300)

        def reproj(a):
            d = np.full((h, w), -1, "int32")
            reproject(a.astype("int32"), d, src_transform=src_t, src_crs="EPSG:4326",
                      dst_transform=tt, dst_crs=dst, resampling=Resampling.nearest)
            return d

        res = {}
        for mn, m in [("obs", obs), ("seals", seals), ("coarse", coarse), ("random", random_placed)]:
            lr = reproj(m); wd = os.path.join(p.cur_dir, "%s_%s" % (name, mn))
            shutil.rmtree(wd, ignore_errors=True); os.makedirs(wd)

            def wr(path, a):
                with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=1,
                                   dtype="int32", crs=dst, transform=tt, nodata=-1) as d:
                    d.write(a, 1)

            lp = os.path.join(wd, "lulc.tif"); wr(lp, lr)
            for thr, cls in [("cropland", 2), ("urban", 1)]:
                wr(os.path.join(wd, "%s.tif" % thr), (lr == cls).astype("int32"))
            with open(os.path.join(wd, "threats.csv"), "w", newline="") as f:
                cw = csv.writer(f); cw.writerow(["threat", "max_dist", "weight", "decay", "cur_path"])
                cw.writerow(["cropland", CD, 0.7, "linear", os.path.join(wd, "cropland.tif")])
                cw.writerow(["urban", UD, 1.0, "exponential", os.path.join(wd, "urban.tif")])
            with open(os.path.join(wd, "sensitivity.csv"), "w", newline="") as f:
                cw = csv.writer(f); cw.writerow(["lucode", "name", "habitat", "cropland", "urban"])
                for row in [(0, "nd", 0, 0, 0), (-1, "n2", 0, 0, 0), (1, "urb", 0, 0, 0), (2, "crp", 0, 0, 0),
                            (3, "grs", 0.4, 0.3, 0.4), (4, "for", 1.0, 0.8, 0.9), (5, "oth", 0.8, 0.6, 0.7),
                            (6, "wat", 0, 0, 0), (7, "bar", 0, 0, 0)]:
                    cw.writerow(row)
            hq.execute({"workspace_dir": wd, "lulc_cur_path": lp, "threats_table_path": os.path.join(wd, "threats.csv"),
                        "sensitivity_table_path": os.path.join(wd, "sensitivity.csv"),
                        "half_saturation_constant": 0.05, "results_suffix": mn, "n_workers": -1})
            q = rasterio.open(glob.glob(os.path.join(wd, "**", "quality_c_*.tif"), recursive=True)[0]).read(1)
            res[mn] = float(np.nansum(np.where(np.isin(lr, [4, 5]) & (q > 0), q, 0)))
        sc = abs(res["seals"] - res["obs"]); cc = abs(res["coarse"] - res["obs"]); rc = abs(res["random"] - res["obs"])
        return sc, cc, rc

    run_bb = hb.get_bounding_box(base_path)   # [left, bottom, right, top] of the held-out maps
    rows = []; wins_random = 0; wins_coarse = 0; n = 0
    for nm, (l, b, r, t) in _HABQ_WINDOWS.items():
        if not (l < run_bb[2] and r > run_bb[0] and b < run_bb[3] and t > run_bb[1]):   # overlaps the run extent?
            p.L.info("%s: outside the run extent; skipping" % nm)
            continue
        sc, cc, rc = run_region(nm, l, b, r, t); n += 1
        wins_random += int(sc < rc); wins_coarse += int(sc < cc)
        closest = min([("SEALS", sc), ("random", rc), ("coarse", cc)], key=lambda x: x[1])[0]
        rows.append([nm, round(sc), round(rc), round(cc), closest])
        p.L.info("%s: SEALS off %.0f, random off %.0f, coarse off %.0f (closest: %s)" % (nm, sc, rc, cc, closest))
    out = os.path.join(p.cur_dir, "habitat_quality.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["region", "SEALS_off_from_obs", "random_off_from_obs", "coarse_off_from_obs", "closest"])
        for row in rows:
            w.writerow(row)
    p.L.info("habitat quality: SEALS closer than random in %d/%d, closer than coarse in %d/%d"
             % (wins_random, n, wins_coarse, n))


def figure_habitat_quality(p):
    """Figure 4 (Version B): per-region distance of the SEALS, random-fine, and coarse habitat-quality
    estimates from the observed, across the ten deforestation windows (reads habitat_quality.csv).
    The SEALS-vs-random comparison isolates the value of the learned placement over plain resolution."""
    if not p.run_this:
        return
    tdir = p.habitat_quality_task.task_dir
    src = os.path.join(tdir, "habitat_quality.csv")
    if not os.path.exists(src):
        p.L.info("figure_habitat_quality: no habitat_quality.csv; skipping"); return
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(src)))
    if not rows:
        p.L.info("figure_habitat_quality: no regions; skipping"); return
    labels = [r["region"] for r in rows]
    seals = np.array([float(r["SEALS_off_from_obs"]) for r in rows])
    random_arm = np.array([float(r["random_off_from_obs"]) for r in rows])
    coarse = np.array([float(r["coarse_off_from_obs"]) for r in rows])
    wins_random = int((seals < random_arm).sum()); wins_coarse = int((seals < coarse).sum())

    def load_quality(region):   # the three habitat-quality fields for the top map panels, or None
        out = {}
        for mn in ("obs", "seals", "coarse"):
            g = glob.glob(os.path.join(tdir, "%s_%s" % (region, mn), "**", "quality_c_*.tif"), recursive=True)
            if not g:
                return None
            q = rasterio.open(g[0]).read(1).astype(float); q[q < 0] = np.nan
            out[mn] = q
        return out
    qmaps = load_quality("Kalimantan") or load_quality(labels[0])

    if qmaps is not None:
        fig = plt.figure(figsize=(9, 7.6), constrained_layout=True)
        gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.1])
        gtop = gs[0].subgridspec(1, 3, wspace=0.05); axes_top = []; im = None
        for i, (mn, ti) in enumerate([("obs", "Observed 2020 (truth)"), ("seals", "SEALS downscaling"), ("coarse", "Coarse (uniform within cell)")]):
            ax = fig.add_subplot(gtop[0, i]); axes_top.append(ax)
            im = ax.imshow(qmaps[mn], cmap="RdYlGn", vmin=0, vmax=1); ax.set_title(ti, fontsize=9); ax.axis("off")
        fig.colorbar(im, ax=axes_top, location="right", shrink=0.85, pad=0.01, label="habitat quality")
        fig.suptitle("Habitat quality (InVEST)", fontsize=9)
        axb = fig.add_subplot(gs[1])
    else:
        fig, axb = plt.subplots(figsize=(9, 4.5), constrained_layout=True)

    x = np.arange(len(rows)); w = 0.27
    axb.bar(x - w, seals, w, label="SEALS (fine, learned placement)", color="#1f77b4", edgecolor="k", linewidth=.3)
    axb.bar(x, random_arm, w, label="Random (fine, random within cell)", color="#2ca02c", edgecolor="k", linewidth=.3)
    axb.bar(x + w, coarse, w, label="Coarse (uniform within cell)", color="#ff7f0e", edgecolor="k", linewidth=.3)
    axb.set_xticks(x); axb.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    axb.set_ylabel("error vs observed\n(total quality)", fontsize=9)
    axb.set_title("Held-out error by region: SEALS closer than random and coarse in %d of %d" % (min(wins_random, wins_coarse), len(rows)), fontsize=10)
    axb.legend(frameon=False, fontsize=8); axb.grid(axis="y", alpha=.3)
    fig.savefig(os.path.join(p.cur_dir, "fig_habitat_quality.png"), dpi=150)
    p.L.info("wrote fig_habitat_quality.png (maps=%s)" % (qmaps is not None))


# InVEST habitat-quality parameter sets for the Section S5 robustness test. Threat reach (max_dist) is
# in metres; the sensitivity table gives forest and other-natural land their habitat suitability and
# their sensitivity to the cropland and urban threats. "baseline" is the paper's default; the other
# four vary threat distance, decay, weights and sensitivity to show the SEALS-over-coarse gain holds.
_INVEST_SETS = {
    "baseline":     dict(cd=5000,  cw=0.7, cdec="linear",      ud=8000,  uw=1.0, udec="exponential", fsc=0.8, fsu=0.9),
    "short_dist":   dict(cd=2000,  cw=0.7, cdec="linear",      ud=3000,  uw=1.0, udec="exponential", fsc=0.8, fsu=0.9),
    "long_dist":    dict(cd=10000, cw=0.7, cdec="exponential", ud=15000, uw=1.0, udec="exponential", fsc=0.8, fsu=0.9),
    "flip_weights": dict(cd=5000,  cw=1.0, cdec="linear",      ud=8000,  uw=0.4, udec="linear",      fsc=0.6, fsu=0.6),
    "low_sens":     dict(cd=5000,  cw=0.5, cdec="linear",      ud=8000,  uw=0.5, udec="exponential", fsc=0.4, fsu=0.4, hs=0.1),
}


def _invest_quality_sum(workdir, lulc, pr, transform, crs, h, w):
    """Run InVEST habitat quality on a reprojected seals7 map (UTM, 300 m) under parameter set pr and
    return the total quality over the forest and other-natural habitat cells."""
    import shutil
    from natcap.invest import habitat_quality as hq
    shutil.rmtree(workdir, ignore_errors=True); os.makedirs(workdir)
    def wr(path, a):
        with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=1, dtype="int32",
                           crs=crs, transform=transform, nodata=-1) as d:
            d.write(a, 1)
    lp = os.path.join(workdir, "lulc.tif"); wr(lp, lulc)
    wr(os.path.join(workdir, "cropland.tif"), (lulc == 2).astype("int32"))
    wr(os.path.join(workdir, "urban.tif"), (lulc == 1).astype("int32"))
    with open(os.path.join(workdir, "threats.csv"), "w", newline="") as f:
        cw = csv.writer(f); cw.writerow(["threat", "max_dist", "weight", "decay", "cur_path"])
        cw.writerow(["cropland", pr["cd"], pr["cw"], pr["cdec"], os.path.join(workdir, "cropland.tif")])
        cw.writerow(["urban", pr["ud"], pr["uw"], pr["udec"], os.path.join(workdir, "urban.tif")])
    with open(os.path.join(workdir, "sensitivity.csv"), "w", newline="") as f:
        cw = csv.writer(f); cw.writerow(["lucode", "name", "habitat", "cropland", "urban"])
        for row in [(0, "nd", 0, 0, 0), (-1, "n2", 0, 0, 0), (1, "u", 0, 0, 0), (2, "c", 0, 0, 0),
                    (3, "g", 0.4, 0.3, 0.4), (4, "f", 1.0, pr["fsc"], pr["fsu"]),
                    (5, "o", 0.8, pr["fsc"] * 0.75, pr["fsu"] * 0.78), (6, "w", 0, 0, 0), (7, "b", 0, 0, 0)]:
            cw.writerow(row)
    hq.execute({"workspace_dir": workdir, "lulc_cur_path": lp,
                "threats_table_path": os.path.join(workdir, "threats.csv"),
                "sensitivity_table_path": os.path.join(workdir, "sensitivity.csv"),
                "half_saturation_constant": pr.get("hs", 0.05), "results_suffix": "r", "n_workers": -1})
    q = hb.as_array(glob.glob(os.path.join(workdir, "**", "quality_c_*.tif"), recursive=True)[0])
    return float(np.nansum(np.where(np.isin(lulc, [4, 5]) & (q > 0), q, 0)))


def invest_sensitivity(p):
    """Supplement InVEST robustness (Section S5): the resolution-dependent habitat-quality gain SEALS
    delivers over the coarse map holds across the InVEST parameter sets. On the Borneo window, run
    habitat quality under five threat/sensitivity parameter sets and compare each map's summed quality
    error against the observed, for SEALS and for a coarse (upsampled) baseline; also the in-sample
    (2000->2015) error at the base parameters. Clips the Borneo window out of this run's fine inputs
    and stitched maps (so a global run produces the published clipped value); emits
    invest_sensitivity.csv (five parameter sets) and invest_insample.csv. Each branch runs when its
    stitched map is present and its extent covers the Borneo window; skips otherwise. Port of
    invest_paramsens.py / invest_insample.py."""
    if not p.run_this:
        return
    from importlib.util import find_spec
    if find_spec("natcap") is None:
        p.L.info("invest_sensitivity: natcap.invest not installed; skipping")
        return
    from rasterio.warp import calculate_default_transform, reproject, Resampling
    fp = os.path.join(p.intermediate_dir, "fine_processed_inputs", "lulc", "esa", "seals7")
    sf = os.path.join(p.intermediate_dir, "stitched_lulc_simplified_scenarios")
    def stitched(year):                                        # the policy end-year map, whatever the scenario labels
        hits = [f for f in glob.glob(os.path.join(sf, "*_%d.tif" % year)) if "clipped" not in os.path.basename(f)]
        return hits[0] if hits else None
    fine = lambda year: os.path.join(fp, "lulc_esa_seals7_%d.tif" % year)

    from rasterio.windows import from_bounds
    BORNEO = (111, -1, 113, 1)                                 # InVEST / Fig S4 window, clipped from the global maps
    utm = "EPSG:%d" % (32600 + int((sum(BORNEO[0::2]) / 2 + 180) // 6) + 1)   # North; the window straddles the equator

    def clip(path):
        with rasterio.open(path) as s:
            win = from_bounds(*BORNEO, s.transform)
            return s.read(1, window=win), s.window_transform(win), s.crs

    def coarse_uniform(base, obs, up=90):
        # the coarse baseline: within each coarse block, place the observed changes at evenly spaced
        # positions (no suitability), the resolution-only comparator SEALS must beat.
        out = base.copy(); H, W = base.shape
        for r0 in range(0, H, up):
            for c0 in range(0, W, up):
                cb = base[r0:r0 + up, c0:c0 + up]; co = obs[r0:r0 + up, c0:c0 + up]
                ch = np.flatnonzero((co != cb).ravel())
                if ch.size == 0:
                    continue
                nv = co.ravel()[ch]; pos = np.linspace(0, cb.size - 1, ch.size).astype(int)
                cell = cb.copy().ravel(); cell[pos] = nv; out[r0:r0 + up, c0:c0 + up] = cell.reshape(cb.shape)
        return out

    def prepare(base_year, obs_year, seals_year):
        # clip + reproject the Borneo window once; this is parameter-independent, only the InVEST run varies
        base, bt, bcrs = clip(fine(base_year)); obs, _, _ = clip(fine(obs_year)); seals, _, _ = clip(stitched(seals_year))
        t, w, h = calculate_default_transform(bcrs, utm, base.shape[1], base.shape[0], *BORNEO, resolution=300)
        def rp(a):
            d = np.full((h, w), -1, "int32")
            reproject(a.astype("int32"), d, src_transform=bt, src_crs=bcrs, dst_transform=t, dst_crs=utm, resampling=Resampling.nearest)
            return d
        return {"obs": rp(obs), "seals": rp(seals), "coarse": rp(coarse_uniform(base, obs))}, t, h, w

    def invest_errors(maps, t, h, w, pr):
        e = {k: _invest_quality_sum(os.path.join(p.cur_dir, "work", "%s_%s" % (pr["tag"], k)), v, pr, t, utm, h, w)
             for k, v in maps.items()}
        return abs(e["seals"] - e["obs"]), abs(e["coarse"] - e["obs"])

    def in_extent(path):
        with rasterio.open(path) as s:
            b = s.bounds
        return not (BORNEO[2] <= b.left or BORNEO[0] >= b.right or BORNEO[3] <= b.bottom or BORNEO[1] >= b.top)

    if stitched(2020) and os.path.exists(fine(2020)) and in_extent(stitched(2020)):
        maps, t, h, w = prepare(2015, 2020, 2020)
        rows = []
        for tag, pr in _INVEST_SETS.items():
            se, ce = invest_errors(maps, t, h, w, dict(pr, tag=tag))
            rows.append((tag, round(se), round(ce)))
        with open(os.path.join(p.cur_dir, "invest_sensitivity.csv"), "w", newline="") as f:
            cw = csv.writer(f); cw.writerow(["param_set", "seals_error", "coarse_error", "winner"])
            for tag, se, ce in rows:
                cw.writerow([tag, se, ce, "SEALS" if se < ce else "coarse"])
        p.L.info("invest_sensitivity: SEALS beats coarse in %d/%d parameter sets (error %d to %d)"
                 % (sum(se < ce for _, se, ce in rows), len(rows),
                    min(r[1] for r in rows), max(r[1] for r in rows)))
    else:
        p.L.info("invest_sensitivity: no held-out Borneo map; skipping parameter sweep")

    if stitched(2015) and os.path.exists(fine(2000)) and in_extent(stitched(2015)):
        maps, t, h, w = prepare(2000, 2015, 2015)
        se, ce = invest_errors(maps, t, h, w, dict(_INVEST_SETS["baseline"], tag="insample"))
        with open(os.path.join(p.cur_dir, "invest_insample.csv"), "w", newline="") as f:
            cw = csv.writer(f); cw.writerow(["seals_error", "coarse_error", "winner"])
            cw.writerow([round(se), round(ce), "SEALS" if se < ce else "coarse"])
        p.L.info("invest_sensitivity: in-sample SEALS error %d vs coarse %d" % (round(se), round(ce)))
    else:
        p.L.info("invest_sensitivity: no in-sample Borneo map; skipping in-sample")


def figure_validation(p):
    """Figure S4: in-sample (2000->2015) beside held-out (2015->2020) placement for a Borneo window,
    the no-overfitting evidence (the projected map resembles the observed about as well in the held-out
    year as in the training year). Both periods' stitched maps live in the one intermediate, told apart
    by year, so both rows read from the same project root; skips if absent."""
    if not p.run_this:
        return
    hind = valid = p.project_dir

    def find(proj_dir, pattern):
        hits = glob.glob(os.path.join(proj_dir, "intermediate", "**", pattern), recursive=True)
        hits = [h for h in hits if "clipped" not in os.path.basename(h)] or hits
        return sorted(hits, key=len)[0] if hits else None

    def simp(d, y):
        return find(d, "lulc_esa_seals7_%d.tif" % y)

    def proj(d, y):
        # the observed-period stitched projections carry the climate label 'observed' and end in the
        # target year (each period has its own exogenous_label / counterfactual_label, e.g. the
        # stitched name hist2015_observed_esa_esaobs_2015_2020 for the 2015->2020 period)
        return find(d, "lulc_esa_seals7_*observed*%d.tif" % y)

    rows_spec = [("In-sample\n(trained 2000-2015)", hind, 2000, 2015),
                 ("Held-out\n(2020, never seen)", valid, 2015, 2020)]
    for _, d, by, oy in rows_spec:
        if not (os.path.isdir(d) and proj(d, oy) and simp(d, by) and simp(d, oy)):
            p.L.info("figure_validation: maps under %s not present; skipping (run the hindcast and "
                     "validation Borneo scenarios first)" % d)
            return
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    from scipy.ndimage import gaussian_filter
    CHANGING = [1, 2, 3, 4, 5]
    # The maps paint all seven classes, so the legend names all seven. The difference
    # panels still sum over CHANGING only.
    CN = {1: "Urban", 2: "Cropland", 3: "Grassland", 4: "Forest", 5: "Other natural",
          6: "Water", 7: "Barren"}
    CO = {0: "#ffffff", 1: "#b3001b", 2: "#e8c34a", 3: "#bfe06a", 4: "#1a7a35", 5: "#9bba6a", 6: "#7fb2d6", 7: "#d8c9a3"}
    lcm = ListedColormap([CO[i] for i in range(8)]); lnorm = BoundaryNorm(np.arange(-0.5, 8.5, 1), lcm.N)

    from rasterio.windows import from_bounds
    S4_WINDOW = (111, -1, 113, 1)   # Borneo / Kalimantan window (L, B, R, T); clipped from the run's maps
    def aligned(pp, bp, op):
        def clip(path):                                        # clip the S4 window (a global run's maps are global)
            with rasterio.open(path) as s:
                return s.read(1, window=from_bounds(*S4_WINDOW, s.transform))
        a, b, o = clip(pp), clip(bp), clip(op)
        r = min(a.shape[0], b.shape[0], o.shape[0]); c = min(a.shape[1], b.shape[1], o.shape[1])
        return a[:r, :c], b[:r, :c], o[:r, :c]

    def diff_map(pr, ba, ob):
        d = np.zeros(ba.shape, np.float32)
        for c in CHANGING:
            dp = gaussian_filter((pr == c).astype(np.float32) - (ba == c).astype(np.float32), 3)
            do = gaussian_filter((ob == c).astype(np.float32) - (ba == c).astype(np.float32), 3)
            d += np.abs(dp - do)
        return d / (float(d.max()) or 1.0)

    fig, ax = plt.subplots(2, 4, figsize=(13, 6.8))
    im = None
    for r, (rlabel, pdir, by, oy) in enumerate(rows_spec):
        pr, ba, ob = aligned(proj(pdir, oy), simp(pdir, by), simp(pdir, oy))
        for c, (img, title) in enumerate([(ba, "Baseline (%d)" % by), (ob, "Observed (%d)" % oy),
                                          (pr, "SEALS projected (%d)" % oy)]):
            ax[r, c].imshow(img, cmap=lcm, norm=lnorm, interpolation="nearest"); ax[r, c].set_title(title, fontsize=10)
        im = ax[r, 3].imshow(diff_map(pr, ba, ob), cmap="RdPu", vmin=0, vmax=1, interpolation="nearest")
        ax[r, 3].set_title("Difference", fontsize=10); ax[r, 0].set_ylabel(rlabel, fontsize=11)
        for c in range(4):
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
    h = [Patch(facecolor=CO[i], edgecolor="k", linewidth=.3, label=CN[i]) for i in CN]
    fig.legend(handles=h, loc="lower center", ncol=7, fontsize=9, frameon=False, bbox_to_anchor=(0.45, -0.02))
    cax = fig.add_axes([0.92, 0.3, 0.012, 0.4]); fig.colorbar(im, cax=cax, label="difference (0 match, 1 max, per row)")
    fig.subplots_adjust(left=0.06, right=0.9, top=0.93, bottom=0.1, hspace=0.15, wspace=0.06)
    fig.savefig(os.path.join(p.cur_dir, "fig_s4_insample_heldout.png"), dpi=170, bbox_inches="tight")
    p.L.info("wrote fig_s4_insample_heldout.png")


def figure_workflow(p):
    """Figure 1: the SEALS workflow schematic, P_ijk = C(beta.V + alpha K*L), colour-encoding
    parameter provenance (blue data, gold calibrated, gray user-set, green ecosystem service).
    Self-contained matplotlib, no data inputs. Writes fig1_workflow.png to the task dir."""
    if not p.run_this:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    # Single knob for overall text size; all font sizes below are multiples of it.
    FONT_SCALE = 1.25
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9 * FONT_SCALE, "mathtext.default": "regular"})
    C_DATA = ("#dbe9f6", "#4f86bd"); C_CALIB = ("#fdedcf", "#cf9b34"); C_FIXED = ("#e7e7e7", "#8a8a8a")
    C_COMPUTE = ("#f3f4f7", "#9aa0b0"); C_ES = ("#c7e3c3", "#2f7a34"); C_CONTAIN = ("#fbfbfb", "#c2c2c2")
    W, H = 100.0, 56.0
    fig = plt.figure(figsize=(13.33, 7.5), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    class Box:
        def __init__(s, x, y, w, h): s.x, s.y, s.w, s.h = x, y, w, h
        cx = property(lambda s: s.x + s.w / 2)
        cy = property(lambda s: s.y + s.h / 2)
        def pt(s, fx, fy): return (s.x + fx * s.w, s.y + fy * s.h)
        top = property(lambda s: (s.cx, s.y + s.h))
        bottom = property(lambda s: (s.cx, s.y))
        left = property(lambda s: (s.x, s.cy))
        right = property(lambda s: (s.x + s.w, s.cy))

    def panel(x, y, w, h, colors, lw=1.4, rounding=0.10, z=2):
        fc, ec = colors
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}",
                     linewidth=lw, facecolor=fc, edgecolor=ec, zorder=z))
        return Box(x, y, w, h)

    def box(x, y, w, h, title, sub=None, colors=C_DATA, lw=1.4, title_size=10 * FONT_SCALE,
            sub_size=7.2 * FONT_SCALE, bold=True, title_dy=0.16, sub_dy=0.24):
        b = panel(x, y, w, h, colors, lw=lw)
        if sub:
            ax.text(b.cx, b.cy + h * title_dy, title, ha="center", va="center", fontsize=title_size,
                    fontweight="bold" if bold else "normal", color="#1a1a1a", zorder=3)
            ax.text(b.cx, b.cy - h * sub_dy, sub, ha="center", va="center", fontsize=sub_size,
                    color="#444", zorder=3, linespacing=1.18)
        else:
            ax.text(b.cx, b.cy, title, ha="center", va="center", fontsize=title_size,
                    fontweight="bold" if bold else "normal", color="#1a1a1a", zorder=3)
        return b

    def arrow(a, b, color="#555", lw=1.6, style="-|>", rad=0.0, ls="-", mut=14, z=4, cs=None):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=mut, lw=lw, color=color,
                     connectionstyle=cs or f"arc3,rad={rad}", linestyle=ls, zorder=z, shrinkA=2, shrinkB=2))

    def header(x, w, text):
        ax.text(x + w / 2, 53.6, text, ha="center", va="center", fontsize=12 * FONT_SCALE, fontweight="bold",
                color="#222", zorder=3)

    seals = panel(25.0, 4.0, 49.5, 47.0, C_CONTAIN, lw=1.4, rounding=0.6, z=0.5)
    header(1, 21, "INPUTS"); header(seals.x, seals.w, "SEALS   (per coarse cell)"); header(78, 21, "OUTPUTS")
    in_pred = box(1, 40.0, 21, 9.0, "Spatial predictors\n+ land-use map",
                  "soil, climate, above-ground carbon,\ntravel time, protected areas,\npopulation, and the land-use map", C_DATA)
    in_coarse = box(1, 26.5, 21, 8.0, "Coarse land-use change  $Z_{jk}$",
                    "0.25° LUH2, per SSP–RCP scenario\nthe amount of change to allocate", C_DATA)
    in_obs = box(1, 13.0, 21, 8.0, "Observed historical change",
                 "ESA-CCI 2000→2015 for calibration\n(2020 held out for validation)", C_DATA)
    osc = panel(27.0, 24.5, 45.5, 24.5, C_COMPUTE, lw=1.6, rounding=0.18, z=1.2)
    ax.text(osc.cx, osc.y + osc.h - 1.9, "Overall suitability   $P_{ijk}=C\\,(\\,\\beta\\!\\cdot\\!V\\;+\\;\\alpha\\,K\\!*\\!L\\,)$",
            ha="center", va="center", fontsize=10.5 * FONT_SCALE, fontweight="bold", color="#1a1a1a", zorder=3)
    score = panel(28.2, 37.0, 43.4, 8.4, ("#fff8ec", "#d8b566"), lw=1.2, rounding=0.12, z=1.6)
    box(28.9, 38.0, 17.3, 6.6, "Land suitability", "$\\beta\\cdot V$\ncalibrated", C_CALIB,
        title_size=9.5 * FONT_SCALE, sub_size=7.2 * FONT_SCALE, title_dy=0.20, sub_dy=0.26)
    box(53.4, 38.0, 17.3, 6.6, "Adjacency effects", "$\\alpha\\,(K*L)$\ncalibrated", C_CALIB,
        title_size=9.5 * FONT_SCALE, sub_size=7.2 * FONT_SCALE, title_dy=0.20, sub_dy=0.26)
    ax.text(49.75, 41.3, "+", ha="center", va="center", fontsize=20 * FONT_SCALE, fontweight="bold", color="#444", zorder=3)
    mask = box(33.0, 27.0, 33.5, 5.0, "Land constraints  ·  0/1 eligibility mask  $C$",
               "user-set, not calibrated", C_FIXED, title_size=8.8 * FONT_SCALE, sub_size=6.8 * FONT_SCALE, title_dy=0.18, sub_dy=0.28)
    ax.text(49.75, 33.45, "×", ha="center", va="center", fontsize=17 * FONT_SCALE, fontweight="bold", color="#444",
            zorder=5, bbox=dict(boxstyle="circle,pad=0.12", fc="white", ec="#999", lw=0.8))
    rank = box(28.5, 14.5, 42.5, 6.6, "Rank fine 10 arc-second cells by $P$, then allocate $Z_{jk}$",
               "fill the most-suitable cells first, alternating between classes,\nuntil each cell’s coarse total is met",
               C_COMPUTE, title_size=9.5 * FONT_SCALE)
    calib = box(28.5, 5.5, 42.5, 6.3, "Calibration  (hill-climber)",
                "tune $\\alpha,\\beta$ so projected change matches observed 2000→2015 change", C_CALIB, title_size=9.5 * FONT_SCALE)
    out_maps = box(78, 28.0, 21, 9.0, "10 arc-second\nland-use maps", "per SSP–RCP scenario", C_DATA)
    out_es = box(78, 9.5, 21, 11.0, "Ecosystem services", "habitat quality\nand other services",
                 C_ES, lw=2.1, title_size=10.5 * FONT_SCALE)
    arrow(in_pred.right, score.pt(0.0, 0.5), rad=-0.08)
    arrow(in_coarse.right, rank.pt(0.0, 0.55), rad=0.05)
    arrow(in_obs.right, calib.pt(0.0, 0.55), rad=0.05)
    arrow(score.bottom, (mask.cx, mask.y + mask.h))
    arrow((osc.cx, osc.y), rank.top)
    arrow(calib.pt(0.97, 1.0), score.pt(1.0, 0.45), color=C_CALIB[1], lw=1.7, rad=0.30)
    ax.text(75.9, 25.5, "tune $\\alpha,\\beta$", ha="center", va="center", fontsize=7.4 * FONT_SCALE, style="italic",
            color=C_CALIB[1], rotation=90, zorder=5, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
    arrow(rank.pt(1.0, 0.55), out_maps.pt(0.0, 0.5), rad=-0.15)
    arrow(out_maps.bottom, out_es.top)
    lg = panel(1.0, 1.0, 21.0, 7.6, ("#ffffff", "#cccccc"), lw=1.0, rounding=0.10, z=2)
    ax.text(lg.x + 0.8, lg.y + lg.h - 1.0, "Colour key", ha="left", va="center", fontsize=8 * FONT_SCALE,
            fontweight="bold", color="#333", zorder=3)
    for i, (col, lab) in enumerate([(C_DATA, "data (inputs / outputs)"), (C_CALIB, "calibrated from data  ($\\alpha,\\beta$)"),
                                    (C_FIXED, "user-set, fixed  ($C$)"), (C_ES, "ecosystem-service result")]):
        yy = lg.y + lg.h - 2.5 - i * 1.35
        ax.add_patch(FancyBboxPatch((lg.x + 0.9, yy - 0.45), 1.5, 0.9, boxstyle="round,pad=0,rounding_size=0.08",
                     facecolor=col[0], edgecolor=col[1], lw=1.0, zorder=3))
        ax.text(lg.x + 2.9, yy, lab, ha="left", va="center", fontsize=7.2 * FONT_SCALE, color="#333", zorder=3)
    fig.savefig(os.path.join(p.cur_dir, "fig1_workflow.png"), dpi=200, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    p.L.info("wrote fig1_workflow.png")
