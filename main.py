from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np

from data_loading import build_input_paths, load_boundary, load_vector
from hydrology import compute_drainage_density, extract_stream_raster, stream_raster_to_lines
from preprocessing import (
    build_reference_meta_from_boundary,
    clip_raster_to_boundary,
    clip_vector_to_boundary,
    interpolate_points_to_raster,
    rasterize_categorical_vector,
    rasterize_streams,
    save_raster,
)
from terrain_analysis import (
    compute_flow_accumulation,
    compute_flow_direction_d8,
    compute_slope_degrees,
    extract_dem_band,
)
from visualization import plot_categorical_raster, plot_raster_map, plot_vector_map


WORLD_COVER_LABELS = {
    10: "Tree cover",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Built-up",
    60: "Bare / sparse vegetation",
    70: "Snow and ice",
    80: "Permanent water bodies",
    90: "Herbaceous wetland",
    95: "Mangroves",
    100: "Moss and lichen",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Automated GIS map generation pipeline")
    parser.add_argument("--district", dest="district_name", default="nalanda", help="District name label for the output")
    parser.add_argument("--dem", required=True, help="Path to DEM raster")
    parser.add_argument("--district-boundary", dest="district_boundary", required=True, help="Path to district boundary shapefile")
    parser.add_argument("--lulc", required=True, help="Path to LULC raster")
    parser.add_argument("--rainfall-raster", help="Path to rainfall raster")
    parser.add_argument("--rainfall-points", help="Path to rainfall station shapefile/GeoJSON")
    parser.add_argument(
        "--rainfall-field",
        default="rainfall",
        help="Attribute field to use when rainfall station points are supplied",
    )
    parser.add_argument("--geology", help="Path to geology shapefile")
    parser.add_argument("--geomorphology", help="Path to geomorphology shapefile")
    parser.add_argument("--stream-threshold", type=float, default=500.0, help="Flow accumulation threshold for stream extraction")
    parser.add_argument("--output-dir", default="output", help="Directory for outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_paths = build_input_paths(args)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    boundary = load_boundary(input_paths.district)

    dem_clip, dem_meta = clip_raster_to_boundary(input_paths.dem, boundary, output_dir / "dem_clipped.tif")
    dem = extract_dem_band(dem_clip).astype(np.float32)
    transform = dem_meta["transform"]
    xres = transform.a
    yres = abs(transform.e)

    slope = compute_slope_degrees(dem, xres, yres)
    flow_direction = compute_flow_direction_d8(dem, xres, yres)
    flow_accumulation = compute_flow_accumulation(flow_direction)
    stream_raster = extract_stream_raster(flow_accumulation, args.stream_threshold)

    save_raster(slope, dem_meta, output_dir / "slope_map.tif", dtype="float32", nodata=np.nan)
    save_raster(flow_direction, dem_meta, output_dir / "flow_direction.tif", dtype="int16", nodata=0)
    save_raster(flow_accumulation, dem_meta, output_dir / "flow_accumulation.tif", dtype="float32", nodata=np.nan)
    save_raster(stream_raster, dem_meta, output_dir / "drainage.tif", dtype="uint8", nodata=0)

    streams = stream_raster_to_lines(stream_raster, dem_meta, output_dir / "drainage_network.shp")
    drainage_density, density_summary = compute_drainage_density(streams, boundary.to_crs(dem_meta["crs"]))
    (output_dir / "drainage_density.txt").write_text(density_summary, encoding="utf-8")

    rasterize_streams(streams, dem_meta, output_dir / "drainage_network_raster.tif")

    lulc_clip, lulc_meta = clip_raster_to_boundary(input_paths.lulc, boundary, output_dir / "lulc_clipped.tif")
    rainfall_png = output_dir / "rainfall_map.png"

    if input_paths.rainfall_raster:
        rainfall_clip, rainfall_meta = clip_raster_to_boundary(
            input_paths.rainfall_raster,
            boundary,
            output_dir / "rainfall_clipped.tif",
        )
        rainfall_data = rainfall_clip[0] if rainfall_clip.ndim == 3 else rainfall_clip
        rainfall_transform = rainfall_meta["transform"]
    else:
        rainfall_points = load_vector(input_paths.rainfall_points, target_crs=boundary.crs)
        rainfall_meta = build_reference_meta_from_boundary(boundary, max(xres, yres))
        rainfall_data = interpolate_points_to_raster(
            rainfall_points,
            args.rainfall_field,
            boundary,
            rainfall_meta,
            output_dir / "rainfall_interpolated.tif",
        )
        rainfall_transform = rainfall_meta["transform"]

    geology = load_vector(input_paths.geology, target_crs=boundary.crs)
    geomorphology = load_vector(input_paths.geomorphology, target_crs=boundary.crs)

    clipped_geology = clip_vector_to_boundary(geology, boundary, output_dir / "geology_clipped.shp")
    clipped_geomorphology = clip_vector_to_boundary(
        geomorphology, boundary, output_dir / "geomorphology_clipped.shp"
    )

    plot_raster_map(
        slope,
        dem_meta["transform"],
        output_dir / "slope_map.png",
        f"Slope Map - {args.district_name.title()}",
        "terrain",
        "Slope (degrees)",
        boundary=boundary.to_crs(dem_meta["crs"]),
    )
    plot_raster_map(
        flow_direction,
        dem_meta["transform"],
        output_dir / "flow_direction_map.png",
        f"Flow Direction - {args.district_name.title()}",
        "viridis",
        "D8 Direction",
        boundary=boundary.to_crs(dem_meta["crs"]),
    )
    plot_raster_map(
        flow_accumulation,
        dem_meta["transform"],
        output_dir / "flow_accumulation_map.png",
        f"Flow Accumulation - {args.district_name.title()}",
        "Blues",
        "Accumulation",
        boundary=boundary.to_crs(dem_meta["crs"]),
    )
    plot_raster_map(
        stream_raster,
        dem_meta["transform"],
        output_dir / "drainage_map.png",
        f"Drainage Network - {args.district_name.title()}",
        "Blues",
        "Stream Raster",
        boundary=boundary.to_crs(dem_meta["crs"]),
    )
    plot_categorical_raster(
        lulc_clip,
        lulc_meta["transform"],
        output_dir / "lulc_map.png",
        f"LULC Map - {args.district_name.title()}",
        boundary=boundary.to_crs(lulc_meta["crs"]),
        class_labels=WORLD_COVER_LABELS,
    )
    plot_raster_map(
        rainfall_data,
        rainfall_transform,
        rainfall_png,
        f"Rainfall Map - {args.district_name.title()}",
        "YlGnBu",
        "Rainfall",
        boundary=boundary.to_crs(rainfall_meta["crs"]),
    )

    if clipped_geology is not None:
        geology_field = _choose_category_field(clipped_geology)
        _, geology_lookup = rasterize_categorical_vector(
            clipped_geology,
            dem_meta,
            output_dir / "geology_map.tif",
            category_field=geology_field,
        )
        if geology_lookup:
            geology_legend = "\n".join(f"{key}: {value}" for key, value in geology_lookup.items())
            (output_dir / "geology_map_legend.txt").write_text(geology_legend, encoding="utf-8")
        plot_vector_map(
            clipped_geology,
            output_dir / "geology_map.png",
            f"Geology Map - {args.district_name.title()}",
            boundary=boundary,
            category_field=geology_field,
        )

    if clipped_geomorphology is not None:
        geomorphology_field = _choose_category_field(clipped_geomorphology)
        _, geomorphology_lookup = rasterize_categorical_vector(
            clipped_geomorphology,
            dem_meta,
            output_dir / "geomorphology_map.tif",
            category_field=geomorphology_field,
        )
        if geomorphology_lookup:
            geomorphology_legend = "\n".join(
                f"{key}: {value}" for key, value in geomorphology_lookup.items()
            )
            (output_dir / "geomorphology_map_legend.txt").write_text(
                geomorphology_legend,
                encoding="utf-8",
            )
        plot_vector_map(
            clipped_geomorphology,
            output_dir / "geomorphology_map.png",
            f"Geomorphology Map - {args.district_name.title()}",
            boundary=boundary,
            category_field=geomorphology_field,
        )

    print(f"Outputs written to: {output_dir}")
    print(f"Drainage density (km/sq km): {drainage_density:.6f}")


def _choose_category_field(frame: gpd.GeoDataFrame) -> str | None:
    preferred = ["class", "type", "lithology", "geology", "geomorph", "unit_name", "name"]
    columns_lower = {column.lower(): column for column in frame.columns}
    for candidate in preferred:
        if candidate in columns_lower:
            return columns_lower[candidate]
    object_columns = [column for column in frame.columns if frame[column].dtype == "object"]
    return object_columns[0] if object_columns else None


if __name__ == "__main__":
    main()
