"""Map where Chicago TNP trips start and end.

Usage (from a notebook in nb/):
    from trip_maps import plot_trip_flows

    plot_trip_flows(df)                                   # on a Chicago street map
    plot_trip_flows(df, basemap=False)                    # same map, no street map behind it
    plot_trip_flows(df[df["fare"] > 50], title="Trips over $50")   # filter first, then plot

    # Both maps side by side
    fig, (a, b) = plt.subplots(1, 2, figsize=(18, 11))
    plot_trip_flows(df, ax=a); plot_trip_flows(df, ax=b, basemap=False)

Each trip is reduced to its pickup and dropoff centroid. The data only gives census-tract
(or, for privacy, community-area) centroids, never exact addresses, so trips stack onto the
same few hundred points. On the map:
    blue dots    pickups, sized by number of trips starting there
    orange dots  dropoffs, sized by number of trips ending there
    gray arcs    the busiest pickup->dropoff routes, thicker and darker = more trips.
                 Arcs bend clockwise (to the right as they leave the pickup), so A->B and
                 B->A are drawn as separate curves.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

PICKUP_COLOR = "#257de0"
DROPOFF_COLOR = "#f47230"
ROUTE_COLOR = "#3d3d3d"
TEXT2 = "#666666"
SURFACE = "#ffffff"

_COLS = {
    "pickup": ("pickup_centroid_latitude", "pickup_centroid_longitude"),
    "dropoff": ("dropoff_centroid_latitude", "dropoff_centroid_longitude"),
}


def to_mercator(lat, lon):
    """Lat/lon in degrees -> Web Mercator metres (the projection map tiles use)."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    x = lon * 20037508.34 / 180
    y = np.log(np.tan((90 + lat) * np.pi / 360)) * 20037508.34 / np.pi
    return x, y


def trip_flows(df):
    """Count trips per pickup point, per dropoff point, and per pickup->dropoff route.

    Returns (pickups, dropoffs, routes) DataFrames with x/y in Web Mercator and a `trips`
    column. Trips that start or end outside Chicago have no centroid and are dropped.
    """
    (plat, plon), (dlat, dlon) = _COLS["pickup"], _COLS["dropoff"]
    d = df[[plat, plon, dlat, dlon]].dropna()

    def points(lat, lon):
        p = d.groupby([lat, lon]).size().rename("trips").reset_index()
        p["x"], p["y"] = to_mercator(p[lat], p[lon])
        return p.sort_values("trips", ascending=False, ignore_index=True)

    routes = d.groupby([plat, plon, dlat, dlon]).size().rename("trips").reset_index()
    routes["x0"], routes["y0"] = to_mercator(routes[plat], routes[plon])
    routes["x1"], routes["y1"] = to_mercator(routes[dlat], routes[dlon])
    routes = routes.sort_values("trips", ascending=False, ignore_index=True)
    return points(plat, plon), points(dlat, dlon), routes


def _arcs(routes, bend=0.15, n=24):
    """Quadratic Bezier arcs, bowed to the right of the direction of travel."""
    p0 = routes[["x0", "y0"]].to_numpy()
    p1 = routes[["x1", "y1"]].to_numpy()
    v = p1 - p0
    ctrl = (p0 + p1) / 2 + bend * np.column_stack([v[:, 1], -v[:, 0]])
    t = np.linspace(0, 1, n)[None, :, None]
    return (1 - t) ** 2 * p0[:, None] + 2 * (1 - t) * t * ctrl[:, None] + t ** 2 * p1[:, None]


def _add_basemap(ax):
    try:
        import contextily as ctx
    except ImportError:
        print("contextily not installed: drawing without a street map")
        return
    # Esri gray first, OpenStreetMap as a fallback; neither needs an API key.
    # (Avoid CartoDB: it now draws "API KEY REQUIRED" tiles instead of raising an error.)
    for provider in (ctx.providers.Esri.WorldGrayCanvas, ctx.providers.OpenStreetMap.Mapnik):
        try:
            ctx.add_basemap(ax, crs="EPSG:3857", source=provider, zorder=0)
            return
        except Exception as e:  # no internet, tile server down, ...
            print("Basemap failed, trying next:", e)


def add_trip_points(ax, df, which="pickup", color=None, max_size=300, keep_limits=None,
                    label=None):
    """Draw trip pickup (or dropoff) locations as dots on an existing map Axes.

    Trips are counted per centroid; dot area = number of trips at that point.
    which        "pickup" or "dropoff".
    color        dot color (default blue for pickups, orange for dropoffs).
    max_size     marker area (pt^2) of the busiest point.
    keep_limits  keep the map's current extent so points outside it are cut off instead
                 of zooming out. Default: True if the Axes already has something on it.
    Returns the per-point counts (DataFrame with lat, lon, trips, x, y).
    """
    lat, lon = _COLS[which]
    d = df[[lat, lon]].dropna()
    skipped = len(df) - len(d)
    pts = (d.groupby([lat, lon]).size().rename("trips").reset_index()
             .rename(columns={lat: "lat", lon: "lon"})
             .sort_values("trips", ignore_index=True))          # biggest drawn last
    pts["x"], pts["y"] = to_mercator(pts["lat"], pts["lon"])

    if keep_limits is None:
        keep_limits = ax.has_data()
    lims = (ax.get_xlim(), ax.get_ylim())
    color = color or (PICKUP_COLOR if which == "pickup" else DROPOFF_COLOR)
    ax.scatter(pts["x"], pts["y"], s=4 + max_size * pts["trips"] / pts["trips"].max(),
               color=color, alpha=0.75, edgecolor=SURFACE, linewidth=0.5, zorder=4.5,
               label=label or f"{which.title()}s ({len(d):,} trips, size = trips at point)")
    if keep_limits:
        ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1])
    ax.legend(loc="lower left", framealpha=0.9, edgecolor="none", labelcolor=TEXT2)

    if skipped:
        print(f"{skipped:,} trips ({skipped / len(df):.1%}) have no {which} location "
              "(outside Chicago) and aren't shown.")
    return pts


# ---------------------------------------------------------------- census areas

REFERENCE_DIR = Path(__file__).resolve().parent.parent / "dataset" / "reference"

# Same Chicago Data Portal datasets (and file names) as notebooks/02_reference_tables.ipynb.
# name -> (dataset id, id column)
BOUNDARIES = {
    "community_areas": ("igwz-8jzy", "area_numbe"),
    "tracts_2010": ("74p9-q2aq", "geoid10"),   # the trips use 2010 tract IDs (~98% match)
    "tracts_2020": ("7qjk-677h", "tract_full"),
}
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def load_boundaries(name):
    """GeoDataFrame of `name` ("community_areas", "tracts_2010", "tracts_2020") in Web Mercator,
    with an `id` column (community-area number as int, or tract ID as str).
    Downloads from the Chicago Data Portal into dataset/reference/ the first time."""
    import geopandas as gpd
    import requests

    dataset_id, id_col = BOUNDARIES[name]
    path = REFERENCE_DIR / f"{name}.geojson"
    if not path.exists():
        REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
        r = requests.get(f"https://data.cityofchicago.org/api/geospatial/{dataset_id}",
                         params={"method": "export", "format": "GeoJSON"}, timeout=300)
        r.raise_for_status()
        path.write_bytes(r.content)
        print(f"Downloaded {path.name}")
    g = gpd.read_file(path)
    g["id"] = g[id_col].astype(str).str.strip()
    if name == "community_areas":
        g["id"] = g["id"].astype(int)
        g["name"] = g["community"].str.title()
    return g.to_crs("EPSG:3857")


def plot_census_areas(level="both", basemap=True, values=None, value_label=None,
                      log_scale=False, highlight=None, label_areas=True, vintage="2010",
                      trips=None, which="pickup", point_color=None,
                      ax=None, title=None, save_as=None):
    """Draw Chicago's census tracts and/or community areas.

    level        "both" (tracts thin, community areas bold), "tracts" or "community".
    basemap      True = street map behind, False = plain background.
    values       optional Series to shade areas by, e.g. trip counts. Indexed by tract ID
                 (str) to shade tracts, or by community-area number to shade community areas:
                     values=df["pickup_census_tract"].value_counts()
                     values=df["pickup_community_area"].value_counts()
    value_label  colorbar label for `values`.
    log_scale    shade on a log scale. Use it for trip counts: a few areas (O'Hare, the
                 Loop) have 100x the trips of the rest, so on a linear scale everything
                 else looks the same.
    highlight    community-area numbers or tract IDs to outline in orange, e.g. [76, 56].
    label_areas  write the community-area numbers on the map.
    vintage      tract boundaries to use: "2010" (matches the trips) or "2020".
    trips        optional trips DataFrame: draws its pickup locations on top as dots
                 (see add_trip_points). Filter it first to show certain trips.
    which        "pickup" or "dropoff" locations for `trips`.
    point_color  dot color; pass e.g. "#191919" if you also shade with `values` (blue).

    Returns the Axes.
    """
    from matplotlib.colors import LinearSegmentedColormap

    ca = load_boundaries("community_areas") if level in ("both", "community") else None
    tr = load_boundaries(f"tracts_{vintage}") if level in ("both", "tracts") else None
    if ca is None and tr is None:
        raise ValueError('level must be "both", "tracts" or "community"')

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 12))
    fig = ax.figure

    # Shading: tract IDs are strings, community-area numbers are numbers
    if values is not None:
        values = pd.Series(values).dropna()
        by_tract = not pd.api.types.is_numeric_dtype(values.index)
        shade = (tr if by_tract else ca)
        if shade is None:
            shade = load_boundaries(f"tracts_{vintage}" if by_tract else "community_areas")
        key = values.index.astype(str) if by_tract else values.index.astype(int)
        shade = shade.assign(value=shade["id"].map(pd.Series(values.to_numpy(), index=key)))
        unmatched = values[~pd.Index(key).isin(shade["id"])]
        if len(unmatched):
            print(f"{len(unmatched)} of {values.size} areas ({unmatched.sum() / values.sum():.1%} of the "
                  "total) have no boundary and aren't shown. For tracts these are usually "
                  "suburban Cook County tracts just outside the city limits.")
        cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
        norm = None
        if log_scale:
            from matplotlib.colors import LogNorm
            pos = shade["value"][shade["value"] > 0]
            norm = LogNorm(vmin=pos.min(), vmax=pos.max())
        shade.plot(ax=ax, column="value", cmap=cmap, norm=norm, alpha=0.85 if basemap else 1,
                   edgecolor="none", zorder=1, legend=True,
                   missing_kwds={"color": "none"},
                   legend_kwds={"shrink": 0.5, "label": value_label or values.name or ""})

    if tr is not None:
        tr.boundary.plot(ax=ax, color="#8c8c8c", linewidth=0.3, zorder=2)
    if ca is not None:
        ca.boundary.plot(ax=ax, color="#3d3d3d", linewidth=1.1, zorder=3)
        if label_areas:
            for _, row in ca.iterrows():
                p = row.geometry.representative_point()
                ax.annotate(str(row["id"]), (p.x, p.y), ha="center", va="center", fontsize=7,
                            color="#191919", zorder=5,
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))

    if highlight is not None:
        
        hl = pd.Series(list(highlight))
        if ca is not None or not all(isinstance(h, str) for h in hl):
            src = ca if ca is not None else load_boundaries("community_areas")
            src[src["id"].isin(pd.to_numeric(hl, errors="coerce"))].boundary.plot(
                ax=ax, color=DROPOFF_COLOR, linewidth=2.5, zorder=4)
        if any(isinstance(h, str) for h in hl):
            src = tr if tr is not None else load_boundaries(f"tracts_{vintage}")
            src[src["id"].isin(hl.astype(str))].boundary.plot(
                ax=ax, color=DROPOFF_COLOR, linewidth=2.5, zorder=4)

    if trips is not None:  # before the basemap, so suburban points just outside the city fit
        add_trip_points(ax, trips, which=which, color=point_color, keep_limits=False)

    ax.set_aspect("equal")
    if basemap:
        _add_basemap(ax)
    ax.set_axis_off()

    if title is None:
        title = {"both": f"Chicago census tracts ({vintage}) and community areas",
                 "tracts": f"Chicago census tracts ({vintage})",
                 "community": "Chicago community areas"}[level]
    ax.set_title(title, loc="left", fontsize=13)

    if save_as:
        fig.savefig(save_as, dpi=150, bbox_inches="tight")
        print(f"Saved {save_as}")
    return ax


# ---------------------------------------------------------------- trip flows

def plot_trip_flows(df, basemap=True, top_routes=300, min_route_trips=1, ax=None,
                    title=None, show_points=True, save_as=None):
    """Map pickups, dropoffs and the busiest routes for the trips in `df`.

    df              trips DataFrame with the *_centroid_latitude/longitude columns.
                    Filter it before calling to look at "certain trips".
    basemap         True = Chicago street map behind the data, False = plain background.
    top_routes      draw only this many of the busiest routes (None = all; slow and
                    unreadable past a few thousand).
    min_route_trips hide routes with fewer trips than this.
    ax              matplotlib Axes to draw on (for side-by-side maps); None = new figure.
    show_points     draw the pickup/dropoff dots.
    save_as         file path to save the figure, e.g. "../images/flows.png".

    Returns the Axes.
    """
    pickups, dropoffs, routes = trip_flows(df)
    if pickups.empty:
        raise ValueError("No trips with pickup and dropoff centroids in this DataFrame.")
    n_trips = int(pickups["trips"].sum())

    # Routes: skip trips that start and end at the same centroid (no line to draw)
    r = routes[(routes["trips"] >= min_route_trips)
               & ((routes["x0"] != routes["x1"]) | (routes["y0"] != routes["y1"]))]
    if top_routes is not None:
        r = r.head(top_routes)
    r = r.iloc[::-1]  # draw the busiest routes last so they sit on top

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 12))
    fig = ax.figure

    if len(r):
        share = r["trips"].to_numpy() / r["trips"].max()
        widths = 0.4 + 5.6 * np.sqrt(share)
        rgba = np.tile(plt.matplotlib.colors.to_rgba(ROUTE_COLOR), (len(r), 1))
        rgba[:, 3] = 0.15 + 0.6 * np.sqrt(share)
        ax.add_collection(LineCollection(_arcs(r), colors=rgba, linewidths=widths,
                                         capstyle="round", zorder=2))

    if show_points:
        # Pickups and dropoffs share the same centroids. Dropoffs are orange rings drawn
        # under the blue pickup dots, so at one point: a thin orange edge = about as many
        # dropoffs as pickups, a wide orange ring = mostly dropoffs, blue past the ring =
        # mostly pickups.
        biggest = max(pickups["trips"].max(), dropoffs["trips"].max())
        size = lambda pts: 4 + 300 * pts["trips"] / biggest
        ax.scatter(dropoffs["x"], dropoffs["y"], s=size(dropoffs), facecolor="none",
                   edgecolor=DROPOFF_COLOR, linewidth=1.4, zorder=3)
        ax.scatter(pickups["x"], pickups["y"], s=size(pickups), color=PICKUP_COLOR,
                   alpha=0.8, linewidth=0, zorder=4)

    # Frame the map around where the trips are (all points, with a margin)
    xs = np.concatenate([pickups["x"], dropoffs["x"]])
    ys = np.concatenate([pickups["y"], dropoffs["y"]])
    pad = 0.05 * max(np.ptp(xs), np.ptp(ys), 2000)
    ax.set_xlim(xs.min() - pad, xs.max() + pad)
    ax.set_ylim(ys.min() - pad, ys.max() + pad)
    ax.set_aspect("equal")

    if basemap:
        _add_basemap(ax)
    else:
        ax.set_facecolor(SURFACE)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(not basemap)
        side.set_color("#e6e6e6")

    handles = []
    if show_points:
        handles += [Line2D([], [], marker="o", ls="", color=PICKUP_COLOR, ms=9, label="Pickups"),
                    Line2D([], [], marker="o", ls="", markerfacecolor="none", mew=1.6,
                           color=DROPOFF_COLOR, ms=9, label="Dropoffs")]
    if len(r):
        handles.append(Line2D([], [], color=ROUTE_COLOR, lw=3, alpha=0.7,
                              label=f"Top {len(r):,} routes"))
    ax.legend(handles=handles, loc="lower left", frameon=True, framealpha=0.9,
              labelcolor=TEXT2, edgecolor="none")

    ax.set_title(title or "Where trips start and end", loc="left", fontsize=13, pad=20)
    ax.text(0, 1.008, f"{n_trips:,} trips  ·  size = trips at that point  ·  "
            "arcs bend clockwise from pickup", transform=ax.transAxes, fontsize=9,
            color=TEXT2, va="bottom")

    if save_as:
        fig.savefig(save_as, dpi=150, bbox_inches="tight")
        print(f"Saved {save_as}")
    return ax
