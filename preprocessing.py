from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Tuple

import geopandas as gpd
import numpy as np
import rasterio
from rasterio import features
from rasterio.mask import mask
from rasterio.transform import from_origin


def align_boundary_to_raster(
    boundary: gpd.GeoDataFrame, raster_dataset: rasterio.io.DatasetReader
) -> gpd.GeoDataFrame:
    if boundary.crs != raster_dataset.crs:
        return boundary.to_crs(raster_dataset.crs)
    return boundary


def clip_raster_to_boundary(
    raster_path: Path, boundary: gpd.GeoDataFrame, output_path: Path
) -> Tuple[np.ndarray, dict]:
    with rasterio.open(raster_path) as src:
        boundary_aligned = align_boundary_to_raster(boundary, src)
        clipped, transform = mask(src, boundary_aligned.geometry, crop=True)
        meta = src.meta.copy()
        meta.update(
            {
                "driver": "GTiff",
                "height": clipped.shape[1],
                "width": clipped.shape[2],
                "transform": transform,
            }
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(output_path, "w", **meta) as dst:
            dst.write(clipped)
    return clipped, meta


def clip_vector_to_boundary(
    vector: Optional[gpd.GeoDataFrame], boundary: gpd.GeoDataFrame, output_path: Path
) -> Optional[gpd.GeoDataFrame]:
    if vector is None or vector.empty:
        return None
    aligned = vector.to_crs(boundary.crs) if vector.crs != boundary.crs else vector
    clipped = gpd.overlay(aligned, boundary[["geometry"]], how="intersection")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not clipped.empty:
        clipped.to_file(output_path)
    return clipped


def save_raster(
    array: np.ndarray,
    reference_meta: dict,
    output_path: Path,
    dtype: Optional[str] = None,
    nodata: Optional[float] = None,
) -> Path:
    meta = reference_meta.copy()
    count = array.shape[0] if array.ndim == 3 else 1
    height = array.shape[-2]
    width = array.shape[-1]
    meta.update({"driver": "GTiff", "count": count, "height": height, "width": width})
    if dtype:
        meta["dtype"] = dtype
    if nodata is not None:
        meta["nodata"] = nodata
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_array = array if array.ndim == 3 else np.expand_dims(array, axis=0)
    with rasterio.open(output_path, "w", **meta) as dst:
        dst.write(write_array.astype(meta["dtype"]))
    return output_path


def rasterize_streams(
    streams: gpd.GeoDataFrame,
    reference_meta: dict,
    output_path: Path,
    burn_value: int = 1,
) -> np.ndarray:
    transform = reference_meta["transform"]
    out_shape = (reference_meta["height"], reference_meta["width"])
    raster = features.rasterize(
        ((geom, burn_value) for geom in streams.geometry if geom is not None),
        out_shape=out_shape,
        transform=transform,
        fill=0,
        dtype="uint8",
    )
    save_raster(raster, reference_meta, output_path, dtype="uint8", nodata=0)
    return raster


def rasterize_categorical_vector(
    vector: Optional[gpd.GeoDataFrame],
    reference_meta: dict,
    output_path: Path,
    category_field: Optional[str] = None,
) -> tuple[Optional[np.ndarray], dict]:
    if vector is None or vector.empty:
        return None, {}

    if category_field and category_field in vector.columns:
        categories = vector[category_field].astype(str).fillna("Unknown")
    else:
        categories = np.array(["Feature"] * len(vector))

    unique_categories = list(dict.fromkeys(categories))
    value_map = {category: idx + 1 for idx, category in enumerate(unique_categories)}
    burned = features.rasterize(
        (
            (geom, value_map[category])
            for geom, category in zip(vector.geometry, categories)
            if geom is not None
        ),
        out_shape=(reference_meta["height"], reference_meta["width"]),
        transform=reference_meta["transform"],
        fill=0,
        dtype="int16",
    )
    save_raster(burned, reference_meta, output_path, dtype="int16", nodata=0)
    reverse_map = {value: category for category, value in value_map.items()}
    return burned, reverse_map


def interpolate_points_to_raster(
    points: gpd.GeoDataFrame,
    value_field: str,
    boundary: gpd.GeoDataFrame,
    reference_meta: dict,
    output_path: Path,
    power: float = 2.0,
) -> np.ndarray:
    if value_field not in points.columns:
        raise ValueError(f"Rainfall point field '{value_field}' not found.")
    aligned_points = points.to_crs(boundary.crs) if points.crs != boundary.crs else points
    xmin, ymin, xmax, ymax = boundary.total_bounds
    transform = reference_meta["transform"]
    cell_width = transform.a
    cell_height = abs(transform.e)
    width = reference_meta["width"]
    height = reference_meta["height"]

    xs = xmin + cell_width * (0.5 + np.arange(width))
    ys = ymax - cell_height * (0.5 + np.arange(height))
    grid_x, grid_y = np.meshgrid(xs, ys)

    point_x = aligned_points.geometry.x.to_numpy()
    point_y = aligned_points.geometry.y.to_numpy()
    values = aligned_points[value_field].astype(float).to_numpy()

    interpolated = np.zeros((height, width), dtype=np.float32)
    for row in range(height):
        dx = grid_x[row, :][None, :] - point_x[:, None]
        dy = grid_y[row, :][None, :] - point_y[:, None]
        distances = np.sqrt(dx * dx + dy * dy)
        exact_match = distances == 0
        if exact_match.any():
            exact_indices = exact_match.argmax(axis=0)
            interpolated[row, :] = values[exact_indices]
            zero_mask = exact_match.any(axis=0)
        else:
            zero_mask = np.zeros(width, dtype=bool)
        safe_distances = np.where(distances == 0, 1e-9, distances)
        weights = 1.0 / np.power(safe_distances, power)
        weighted = np.sum(weights * values[:, None], axis=0) / np.sum(weights, axis=0)
        interpolated[row, ~zero_mask] = weighted[~zero_mask]

    boundary_mask = geometry_mask(boundary.geometry, transform, height, width)
    interpolated = np.where(boundary_mask, interpolated, np.nan)
    save_raster(interpolated, reference_meta, output_path, dtype="float32", nodata=np.nan)
    return interpolated


def geometry_mask(geometries: Iterable, transform, height: int, width: int) -> np.ndarray:
    inside = features.rasterize(
        ((geom, 1) for geom in geometries if geom is not None),
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype="uint8",
    )
    return inside.astype(bool)


def build_reference_meta_from_boundary(boundary: gpd.GeoDataFrame, resolution: float) -> dict:
    xmin, ymin, xmax, ymax = boundary.total_bounds
    width = int(np.ceil((xmax - xmin) / resolution))
    height = int(np.ceil((ymax - ymin) / resolution))
    transform = from_origin(xmin, ymax, resolution, resolution)
    return {
        "driver": "GTiff",
        "dtype": "float32",
        "count": 1,
        "width": width,
        "height": height,
        "crs": boundary.crs,
        "transform": transform,
    }
