from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import geopandas as gpd
import rasterio


@dataclass
class InputPaths:
    dem: Path
    district: Path
    lulc: Path
    rainfall_raster: Optional[Path] = None
    rainfall_points: Optional[Path] = None
    geology: Optional[Path] = None
    geomorphology: Optional[Path] = None


def _ensure_path(path: Optional[str], label: str, required: bool = True) -> Optional[Path]:
    if not path:
        if required:
            raise FileNotFoundError(f"Missing required path for '{label}'.")
        return None
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    return resolved


def build_input_paths(args) -> InputPaths:
    rainfall_raster = _ensure_path(args.rainfall_raster, "rainfall_raster", required=False)
    rainfall_points = _ensure_path(args.rainfall_points, "rainfall_points", required=False)

    if rainfall_raster is None and rainfall_points is None:
        raise FileNotFoundError(
            "Provide either --rainfall-raster or --rainfall-points for rainfall mapping."
        )

    return InputPaths(
        dem=_ensure_path(args.dem, "dem"),
        district=_ensure_path(args.district_boundary, "district_boundary"),
        lulc=_ensure_path(args.lulc, "lulc"),
        rainfall_raster=rainfall_raster,
        rainfall_points=rainfall_points,
        geology=_ensure_path(args.geology, "geology", required=False),
        geomorphology=_ensure_path(args.geomorphology, "geomorphology", required=False),
    )


def load_boundary(boundary_path: Path) -> gpd.GeoDataFrame:
    boundary = gpd.read_file(boundary_path)
    if boundary.empty:
        raise ValueError(f"Boundary layer is empty: {boundary_path}")
    if boundary.crs is None:
        raise ValueError(f"Boundary layer has no CRS: {boundary_path}")
    return boundary


def open_raster(raster_path: Path) -> rasterio.io.DatasetReader:
    return rasterio.open(raster_path)


def load_vector(vector_path: Optional[Path], target_crs=None) -> Optional[gpd.GeoDataFrame]:
    if vector_path is None:
        return None
    data = gpd.read_file(vector_path)
    if data.empty:
        return None
    if data.crs is None:
        raise ValueError(f"Vector layer has no CRS: {vector_path}")
    if target_crs is not None and data.crs != target_crs:
        data = data.to_crs(target_crs)
    return data
