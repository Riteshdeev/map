from __future__ import annotations

from pathlib import Path
from typing import Tuple

import geopandas as gpd
import numpy as np
from rasterio import features
from shapely.geometry import shape


def extract_stream_raster(flow_accumulation: np.ndarray, threshold: float) -> np.ndarray:
    return (flow_accumulation >= threshold).astype(np.uint8)


def stream_raster_to_lines(
    stream_raster: np.ndarray, reference_meta: dict, output_path: Path
) -> gpd.GeoDataFrame:
    shapes = features.shapes(
        stream_raster.astype(np.int16),
        mask=stream_raster.astype(bool),
        transform=reference_meta["transform"],
    )
    polygons = [shape(geom) for geom, value in shapes if value == 1]
    if not polygons:
        streams = gpd.GeoDataFrame({"stream": []}, geometry=[], crs=reference_meta["crs"])
    else:
        boundaries = [poly.boundary for poly in polygons]
        streams = gpd.GeoDataFrame({"stream": [1] * len(boundaries)}, geometry=boundaries, crs=reference_meta["crs"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not streams.empty:
        streams.to_file(output_path)
    return streams


def compute_drainage_density(
    streams: gpd.GeoDataFrame, boundary: gpd.GeoDataFrame
) -> Tuple[float, str]:
    projected_boundary = boundary
    projected_streams = streams
    if boundary.crs and boundary.crs.is_geographic:
        try:
            utm_crs = boundary.estimate_utm_crs()
            projected_boundary = boundary.to_crs(utm_crs)
            projected_streams = streams.to_crs(utm_crs)
        except (RuntimeError, IndexError, ValueError):
            # If UTM estimation fails, use Web Mercator as fallback
            local_crs = "EPSG:3857"  # Web Mercator
            projected_boundary = boundary.to_crs(local_crs)
            projected_streams = streams.to_crs(local_crs)

    total_stream_length_m = float(projected_streams.length.sum()) if not projected_streams.empty else 0.0
    area_sq_km = float(projected_boundary.area.sum()) / 1_000_000.0
    density = 0.0 if area_sq_km == 0 else (total_stream_length_m / 1000.0) / area_sq_km
    summary = (
        f"Total stream length (km): {total_stream_length_m / 1000.0:.3f}\n"
        f"District area (sq km): {area_sq_km:.3f}\n"
        f"Drainage density (km/sq km): {density:.6f}\n"
    )
    return density, summary
