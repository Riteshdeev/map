# Automated GIS Map Generation for Nalanda District

This project provides a modular Python workflow for generating automated thematic and terrain-based GIS maps for Nalanda district, Bihar.

## Features

- Clips all input datasets to the district boundary.
- Generates slope, flow direction, flow accumulation, drainage network, and drainage density from DEM data.
- Produces LULC, rainfall, geology, and geomorphology maps.
- Exports analysis rasters as GeoTIFF and presentation maps as PNG/PDF.
- Runs from a single CLI entrypoint.

## Project Structure

- `main.py` - CLI entrypoint and orchestration
- `data_loading.py` - input validation and loading helpers
- `preprocessing.py` - clipping, raster saving, rasterization, interpolation
- `terrain_analysis.py` - slope and D8 terrain processing
- `hydrology.py` - stream extraction and drainage density
- `visualization.py` - map export with title, legend, scale bar, and north arrow

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py ^
  --district nalanda ^
  --dem data/dem.tif ^
  --district-boundary data/nalanda_boundary.shp ^
  --lulc data/lulc.tif ^
  --rainfall-raster data/rainfall.tif ^
  --geology data/geology.shp ^
  --geomorphology data/geomorphology.shp
```

If rainfall is available as station points instead of a raster:

```bash
python main.py ^
  --district nalanda ^
  --dem data/dem.tif ^
  --district-boundary data/nalanda_boundary.shp ^
  --lulc data/lulc.tif ^
  --rainfall-points data/rainfall_points.shp ^
  --rainfall-field rainfall ^
  --geology data/geology.shp ^
  --geomorphology data/geomorphology.shp
```

## Expected Outputs

Generated files are written into `output/`, including:

- `slope_map.tif`
- `flow_direction.tif`
- `flow_accumulation.tif`
- `drainage.tif`
- `drainage_density.txt`
- `geology_map.tif`
- `geomorphology_map.tif`
- `lulc_map.png`
- `lulc_map.pdf`
- `rainfall_map.png`
- `rainfall_map.pdf`
- `geology_map.png`
- `geology_map.pdf`
- `geomorphology_map.png`
- `geomorphology_map.pdf`

Additional clipped layers and diagnostic outputs are also written for traceability.

## Notes

- The terrain workflow uses pure Python/Numpy logic for portability.
- `whitebox` and `richdem` are included in `requirements.txt` for future enhancement or environment-specific substitution.
- Geology and geomorphology legends are derived from the first suitable text attribute when an explicit category field is not provided.
