#!/usr/bin/env python3
"""
Interactive polygon digitizer over a Cartopy map centered on Ukraine.

Usage:
  python digitize_polygons.py --csv shapes.csv

Controls:
  - Left click: add polygon vertex
  - Right click: remove last vertex
  - "Clear": clear current in-progress vertices
  - Choose Source/Station with radio buttons
  - "Create": finalize polygon, draw it, append to CSV
"""

import argparse
import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons
import numpy as np
import pandas as pd

import cartopy.crs as ccrs
import cartopy.feature as cfeature


# -----------------------------
# Geometry helpers (GeoJSON)
# -----------------------------
def polygon_geojson(lon_lat: List[Tuple[float, float]]) -> str:
    """
    Build a GeoJSON Polygon string from a list of (lon, lat).
    Ensures closed ring.
    """
    if len(lon_lat) < 3:
        raise ValueError("Need at least 3 points to form a polygon.")
    ring = lon_lat[:]
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    gj = {"type": "Polygon", "coordinates": [[list(p) for p in ring]]}
    return json.dumps(gj)


def parse_geojson_polygon(geojson_str: str) -> List[Tuple[float, float]]:
    """
    Parse a GeoJSON Polygon string into list of (lon, lat) ring coordinates.
    Returns the outer ring (closed).
    """
    obj = json.loads(geojson_str)
    if obj.get("type") != "Polygon":
        raise ValueError("Only Polygon GeoJSON supported.")
    ring = obj["coordinates"][0]
    return [(float(x), float(y)) for x, y in ring]


def rgba_from_matplotlib_cycle(i: int, alpha: float = 0.35):
    """Return an RGBA color from Matplotlib default cycle with custom alpha."""
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    base = cycle[i % len(cycle)]
    rgb = plt.matplotlib.colors.to_rgb(base)
    return (*rgb, alpha)


# -----------------------------
# App state
# -----------------------------
@dataclass
class ShapeRecord:
    shape_id: str
    kind: str  # "source" or "station"
    created_utc: str
    geometry: str  # GeoJSON polygon string


# -----------------------------
# Main digitizer class
# -----------------------------
class PolygonDigitizer:
    def __init__(self, csv_path: str):
        self.csv_path = csv_path

        # DataFrame holding all shapes (loaded + new)
        self.df = self._load_or_init_df()

        # Current in-progress vertices in lon/lat
        self.current_points: List[Tuple[float, float]] = []

        # Matplotlib artists for current points/line
        self._current_scatter = None
        self._current_line = None

        # Figure / axes / widgets
        self.fig = None
        self.ax = None
        self.radio = None
        self.btn_create = None
        self.btn_clear = None

        # Keep references to polygon artists so they persist
        self._poly_artists = []

        # A counter for coloring polygons deterministically
        self._color_index = 0

        self._setup_figure()
        self._draw_existing_shapes()

        self._update_current_artists()
        self._update_status_text("Left-click to add points. Choose type, then Create.")

        plt.show()

    # -----------------------------
    # Data handling
    # -----------------------------
    def _load_or_init_df(self) -> pd.DataFrame:
        cols = ["shape_id", "kind", "created_utc", "geometry"]
        if os.path.exists(self.csv_path) and os.path.getsize(self.csv_path) > 0:
            df = pd.read_csv(self.csv_path)
            # Basic schema enforcement
            missing = [c for c in cols if c not in df.columns]
            if missing:
                raise ValueError(
                    f"CSV exists but missing columns: {missing}. "
                    f"Expected columns: {cols}"
                )
            return df[cols].copy()
        return pd.DataFrame(columns=cols)

    def _append_record(self, rec: ShapeRecord) -> None:
        row = {
            "shape_id": rec.shape_id,
            "kind": rec.kind,
            "created_utc": rec.created_utc,
            "geometry": rec.geometry,
        }
        self.df = pd.concat([self.df, pd.DataFrame([row])], ignore_index=True)
        # Persist immediately (append-safe)
        self.df.to_csv(self.csv_path, index=False)

    # -----------------------------
    # UI setup
    # -----------------------------
    def _setup_figure(self):
        self.fig = plt.figure(figsize=(12.5, 7.5))

        # Main map axis (leave room at right for widgets)
        self.ax = plt.axes([0.05, 0.05, 0.72, 0.9], projection=ccrs.PlateCarree())
        self.ax.set_title("Polygon Digitizer (Ukraine-centered)")

        # Center on Ukraine-ish region
        # Lon: 22..41, Lat: 43..53 covers Ukraine and surroundings
        self.ax.set_extent([22, 41, 43, 53], crs=ccrs.PlateCarree())

        # Add map features
        self.ax.add_feature(cfeature.LAND, zorder=0)
        self.ax.add_feature(cfeature.OCEAN, zorder=0)
        self.ax.add_feature(cfeature.BORDERS, linewidth=0.6)
        self.ax.add_feature(cfeature.COASTLINE, linewidth=0.6)
        self.ax.add_feature(cfeature.LAKES, alpha=0.3)
        self.ax.add_feature(cfeature.RIVERS, alpha=0.3)

        gl = self.ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
        gl.top_labels = False
        gl.right_labels = False

        # Widgets on the right
        ax_radio = plt.axes([0.80, 0.62, 0.18, 0.25])
        self.radio = RadioButtons(ax_radio, ("source", "station"), active=0)
        ax_radio.set_title("Shape type")

        ax_create = plt.axes([0.80, 0.52, 0.18, 0.07])
        self.btn_create = Button(ax_create, "Create")

        ax_clear = plt.axes([0.80, 0.43, 0.18, 0.07])
        self.btn_clear = Button(ax_clear, "Clear")

        # Status text
        self._status_ax = plt.axes([0.80, 0.05, 0.18, 0.34])
        self._status_ax.axis("off")
        self._status_text = self._status_ax.text(
            0.0, 1.0, "", va="top", ha="left", wrap=True, fontsize=10
        )

        # Wire callbacks
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.btn_create.on_clicked(self._on_create)
        self.btn_clear.on_clicked(self._on_clear)

    def _update_status_text(self, msg: str):
        self._status_text.set_text(msg)
        self.fig.canvas.draw_idle()

    # -----------------------------
    # Drawing existing shapes
    # -----------------------------
    def _draw_existing_shapes(self):
        if self.df.empty:
            return
        # Draw in file order so colors are stable
        for _, row in self.df.iterrows():
            self._draw_polygon_row(row, increment_color=True)
        self._update_status_text(f"Loaded {len(self.df)} shapes from CSV.")

    def _draw_polygon_row(self, row: pd.Series, increment_color: bool = True):
        ring = parse_geojson_polygon(row["geometry"])
        # Convert to arrays for plotting
        lons = [p[0] for p in ring]
        lats = [p[1] for p in ring]

        color = rgba_from_matplotlib_cycle(self._color_index, alpha=0.35)

        # Make station shapes a bit less transparent (optional visual cue)
        if str(row["kind"]).lower() == "station":
            color = (*color[:3], 0.25)

        patch = self.ax.fill(
            lons,
            lats,
            facecolor=color,
            edgecolor="black",
            linewidth=1.2,
            transform=ccrs.PlateCarree(),
            zorder=4,
        )[0]

        # Label (optional): tiny id prefix
        centroid_lon = float(np.mean(lons[:-1]))
        centroid_lat = float(np.mean(lats[:-1]))
        txt = self.ax.text(
            centroid_lon,
            centroid_lat,
            str(row["kind"])[0].upper(),
            transform=ccrs.PlateCarree(),
            fontsize=9,
            weight="bold",
            ha="center",
            va="center",
            zorder=5,
        )

        self._poly_artists.append((patch, txt))

        if increment_color:
            self._color_index += 1

    # -----------------------------
    # Current in-progress polygon artists
    # -----------------------------
    def _update_current_artists(self):
        # Remove old artists
        if self._current_scatter is not None:
            self._current_scatter.remove()
            self._current_scatter = None
        if self._current_line is not None:
            self._current_line.remove()
            self._current_line = None

        if len(self.current_points) == 0:
            self.fig.canvas.draw_idle()
            return

        lons = [p[0] for p in self.current_points]
        lats = [p[1] for p in self.current_points]

        self._current_scatter = self.ax.scatter(
            lons,
            lats,
            s=28,
            marker="o",
            edgecolor="black",
            linewidth=0.8,
            transform=ccrs.PlateCarree(),
            zorder=6,
        )

        self._current_line = self.ax.plot(
            lons,
            lats,
            "-",
            linewidth=1.4,
            transform=ccrs.PlateCarree(),
            zorder=6,
        )[0]

        self.fig.canvas.draw_idle()

    # -----------------------------
    # Event handlers
    # -----------------------------
    def _on_click(self, event):
        # Only respond to clicks inside the map axis
        if event.inaxes != self.ax:
            return

        # Need valid data coords
        if event.xdata is None or event.ydata is None:
            return

        lon, lat = float(event.xdata), float(event.ydata)

        # Left click: add point
        if event.button == 1:
            self.current_points.append((lon, lat))
            self._update_current_artists()
            self._update_status_text(
                f"Points: {len(self.current_points)}\n"
                f"Last: ({lon:.3f}, {lat:.3f})\n"
                f"Type: {self.radio.value_selected}\n"
                f"Right-click to undo last point."
            )

        # Right click: remove last point
        elif event.button == 3:
            if self.current_points:
                removed = self.current_points.pop()
                self._update_current_artists()
                self._update_status_text(
                    f"Removed last point: ({removed[0]:.3f}, {removed[1]:.3f})\n"
                    f"Points: {len(self.current_points)}"
                )

    def _on_clear(self, _event):
        self.current_points = []
        self._update_current_artists()
        self._update_status_text("Cleared current points. Start a new shape.")

    def _on_create(self, _event):
        kind = self.radio.value_selected

        if len(self.current_points) < 3:
            self._update_status_text("Need at least 3 points to create a polygon.")
            return

        try:
            geom = polygon_geojson(self.current_points)
        except Exception as e:
            self._update_status_text(f"Failed to create polygon: {e}")
            return

        rec = ShapeRecord(
            shape_id=str(uuid.uuid4()),
            kind=str(kind).lower(),
            created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            geometry=geom,
        )

        # Append to df + csv
        self._append_record(rec)

        # Draw it
        row = pd.Series(
            {
                "shape_id": rec.shape_id,
                "kind": rec.kind,
                "created_utc": rec.created_utc,
                "geometry": rec.geometry,
            }
        )
        self._draw_polygon_row(row, increment_color=True)

        # Reset current points for new polygon
        n_points = len(self.current_points)
        self.current_points = []
        self._update_current_artists()
        self._update_status_text(
            f"Created {kind} polygon with {n_points} points.\n"
            f"Saved to: {self.csv_path}\n"
            f"Total shapes: {len(self.df)}\n"
            f"Start clicking to create a new shape."
        )

######################################################

import json
import numpy as np
import pandas as pd
from shapely.geometry import shape, Point
from pyproj import CRS, Transformer


def km_to_deg_lat(km: float) -> float:
    # 1 deg latitude ~ 110.574 km
    return km / 110.574


def km_to_deg_lon(km: float, lat_deg: float) -> float:
    # 1 deg longitude ~ 111.320*cos(lat) km
    return km / (111.320 * np.cos(np.deg2rad(lat_deg)))


def polygon_from_geojson_str(geojson_str: str):
    return shape(json.loads(geojson_str))


def make_local_transformer(ref_lon: float, ref_lat: float):
    """
    Build a local tangent-plane-like projection centered at ref lon/lat.
    Uses Azimuthal Equidistant (AEQD): distances from center are meaningful.
    """
    crs_geod = CRS.from_epsg(4326)
    crs_local = CRS.from_proj4(
        f"+proj=aeqd +lat_0={ref_lat} +lon_0={ref_lon} +datum=WGS84 +units=m +no_defs"
    )
    to_local = Transformer.from_crs(crs_geod, crs_local, always_xy=True)
    return to_local


def sample_points_in_polygon_grid(
    polygon,
    dx_km: float,
    dy_km: float,
    ref_lon: float,
    ref_lat: float,
    include_boundary: bool = True,
):
    """
    Sample points inside polygon on an approx-regular lon/lat grid:
      - dy_km sets latitude step
      - dx_km sets longitude step evaluated at each latitude row

    Returns DataFrame with lon, lat, x_m, y_m (x/y relative to reference point).
    """
    minx, miny, maxx, maxy = polygon.bounds  # lon/lat bounds

    # latitude step in degrees is constant
    dlat = km_to_deg_lat(dy_km)
    lats = np.arange(miny, maxy + 0.5 * dlat, dlat)

    to_local = make_local_transformer(ref_lon, ref_lat)

    rows = []
    for lat in lats:
        dlon = km_to_deg_lon(dx_km, lat)
        if not np.isfinite(dlon) or dlon <= 0:
            continue
        lons = np.arange(minx, maxx + 0.5 * dlon, dlon)

        for lon in lons:
            pt = Point(lon, lat)
            ok = polygon.covers(pt) if include_boundary else polygon.contains(pt)
            if not ok:
                continue

            x_m, y_m = to_local.transform(lon, lat)
            rows.append((lon, lat, x_m, y_m))

    return pd.DataFrame(rows, columns=["lon", "lat", "x_m", "y_m"])


def sample_points_for_all_shapes(
    shapes_df: pd.DataFrame,
    ref_lon: float,
    ref_lat: float,
    kind: str | None = None,   # "source" / "station" or None for all
    resolution = [50, 50],
):
    """
    shapes_df expected columns: shape_id, kind, geometry (GeoJSON Polygon string)
    Returns one DataFrame with one row per sampled point, including shape metadata.
    """
    out = []
    for _, r in shapes_df.iterrows():
        if kind is not None and str(r["kind"]).lower() != str(kind).lower():
            continue

        poly = polygon_from_geojson_str(r["geometry"])
        if isinstance(resolution, list) :
            pts = sample_points_in_polygon_grid(poly, resolution[0], resolution[1], ref_lon, ref_lat)
        elif isinstance(resolution, dict):
            pts = sample_points_in_polygon_grid(poly, resolution[r.shape_id][0], resolution[r.shape_id][1], ref_lon, ref_lat)

        pts.insert(0, "shape_id", r["shape_id"])
        pts.insert(1, "kind", r["kind"])
        out.append(pts)

    if not out:
        return pd.DataFrame(columns=["shape_id", "kind", "lon", "lat", "x_m", "y_m"])

    return pd.concat(out, ignore_index=True)