from __future__ import annotations

from pathlib import Path
from typing import Optional

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def add_map_elements(ax, title: str) -> None:
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_axis_off()
    _add_north_arrow(ax)
    _add_scale_bar(ax)


def _add_north_arrow(ax) -> None:
    ax.annotate(
        "N",
        xy=(0.94, 0.88),
        xytext=(0.94, 0.77),
        arrowprops=dict(facecolor="black", width=3, headwidth=10),
        ha="center",
        va="center",
        fontsize=12,
        xycoords="axes fraction",
    )


def _add_scale_bar(ax) -> None:
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    length = (xmax - xmin) * 0.2
    x0 = xmin + (xmax - xmin) * 0.05
    y0 = ymin + (ymax - ymin) * 0.05
    ax.plot([x0, x0 + length], [y0, y0], color="black", linewidth=3)
    ax.text(x0, y0, "0", va="top", ha="center", fontsize=9)
    ax.text(x0 + length, y0, "Scale", va="top", ha="center", fontsize=9)


def plot_raster_map(
    raster: np.ndarray,
    transform,
    output_path: Path,
    title: str,
    cmap: str,
    legend_label: str,
    boundary: Optional[gpd.GeoDataFrame] = None,
) -> None:
    data = raster[0] if raster.ndim == 3 else raster
    fig, ax = plt.subplots(figsize=(10, 10))
    xmin = transform.c
    xmax = transform.c + transform.a * data.shape[1]
    ymax = transform.f
    ymin = transform.f + transform.e * data.shape[0]
    image = ax.imshow(data, cmap=cmap, extent=[xmin, xmax, ymin, ymax], origin="upper")
    if boundary is not None and not boundary.empty:
        try:
            boundary.boundary.plot(ax=ax, color="black", linewidth=0.8)
            # Override automatic aspect ratio for geographic data
            ax.set_aspect('equal')
        except:
            # If boundary plotting fails, skip it
            pass
    cbar = fig.colorbar(image, ax=ax, shrink=0.7)
    cbar.set_label(legend_label)
    add_map_elements(ax, title)
    _save_figure(fig, output_path)


def plot_categorical_raster(
    raster: np.ndarray,
    transform,
    output_path: Path,
    title: str,
    boundary: Optional[gpd.GeoDataFrame] = None,
    class_labels: Optional[dict] = None,
) -> None:
    data = raster[0] if raster.ndim == 3 else raster
    fig, ax = plt.subplots(figsize=(10, 10))
    xmin = transform.c
    xmax = transform.c + transform.a * data.shape[1]
    ymax = transform.f
    ymin = transform.f + transform.e * data.shape[0]
    image = ax.imshow(data, cmap="tab20", extent=[xmin, xmax, ymin, ymax], origin="upper")
    if boundary is not None and not boundary.empty:
        boundary.boundary.plot(ax=ax, color="black", linewidth=0.8)
    labels = class_labels or {}
    valid = data[~np.isnan(data)] if np.issubdtype(data.dtype, np.floating) else data.reshape(-1)
    values = sorted(int(v) for v in np.unique(valid))
    handles = []
    cmap = image.get_cmap()
    norm = image.norm
    for value in values[:12]:
        handles.append(Patch(color=cmap(norm(value)), label=labels.get(value, f"Class {value}")))
    if handles:
        ax.legend(handles=handles, title="Legend", loc="lower left", frameon=True)
    add_map_elements(ax, title)
    _save_figure(fig, output_path)


def plot_vector_map(
    vector: gpd.GeoDataFrame,
    output_path: Path,
    title: str,
    boundary: Optional[gpd.GeoDataFrame] = None,
    category_field: Optional[str] = None,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 10))
    legend_handles = []
    if vector is None or vector.empty:
        if boundary is not None and not boundary.empty:
            boundary.boundary.plot(ax=ax, color="black")
    elif category_field and category_field in vector.columns:
        categories = vector[category_field].astype(str).fillna("Unknown")
        unique_categories = list(categories.unique())[:12]
        cmap = plt.get_cmap("tab20")
        for idx, category in enumerate(unique_categories):
            subset = vector.loc[categories == category]
            color = cmap(idx)
            subset.plot(ax=ax, color=color, edgecolor="black", linewidth=0.4)
            legend_handles.append(Patch(facecolor=color, edgecolor="black", label=category))
    else:
        geom_type = vector.geometry.geom_type.iloc[0]
        if "Line" in geom_type:
            vector.plot(ax=ax, color="steelblue", linewidth=1.0)
            legend_handles.append(Line2D([0], [0], color="steelblue", lw=2, label="Feature"))
        else:
            vector.plot(ax=ax, color="#d8b365", edgecolor="black", linewidth=0.4)
            legend_handles.append(Patch(facecolor="#d8b365", edgecolor="black", label="Feature"))

    if boundary is not None and not boundary.empty:
        boundary.boundary.plot(ax=ax, color="black", linewidth=0.8)
    if legend_handles:
        ax.legend(handles=legend_handles, title="Legend", loc="lower left", frameon=True)
    add_map_elements(ax, title)
    _save_figure(fig, output_path)


def _save_figure(fig, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)
