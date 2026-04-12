# DDM Perception Analysis Tools

This repository contains two command-line Python tools:

1. `datasynth.py`: generate synthetic geospatial polygon/point datasets from a real or fictional map.
2. `crop_pngs.py`: batch-crop PNG images in a directory.

## Requirements

- Python 3.13 (or compatible 3.x)
- A virtual environment is recommended

Install dependencies in the project virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install numpy pandas geopandas shapely pyogrio Pillow
```

## Quick Start

From the repository root:

```powershell
Set-Location C:\Users\Matthew\Desktop\Diss\ddm-perception-analysis
```

### 1. Generate point datasets from a fictional map

```powershell
.\.venv\Scripts\python.exe .\datasynth.py ignored .\output --fictional-map --mode points --format both --copies 5 --cluster-domain map --cluster-intensity-min 0 --cluster-intensity-max 70 --random-seed
```

Note: the first positional argument (`shapefile`) is still required by the parser, so use `ignored` when `--fictional-map` is enabled.

### 2. Generate datasets from a real shapefile

```powershell
.\.venv\Scripts\python.exe .\datasynth.py .\shapefile\Boundary-line-historic-counties_region.shp .\output --mode points --format both --copies 5 --cluster-domain regions --seed 42
```

### 3. Batch crop PNG files

```powershell
.\.venv\Scripts\python.exe .\crop_pngs.py "C:\path\to\png_folder"
```

## datasynth.py

### Usage

```powershell
.\.venv\Scripts\python.exe .\datasynth.py <shapefile> <output_dir> [options]
```

### Positional arguments

- `shapefile`: path to base shapefile (use `ignored` when using `--fictional-map`)
- `output_dir`: output directory for generated files

### Optional arguments

- `--copies INT` (default: `5`)
  - Number of synthetic datasets (map copies) to generate.

- `--mode {polygons,points}` (default: `polygons`)
  - `polygons`: synthetic attribute polygon layers.
  - `points`: dot/point datasets and truth metadata.

- `--format {shapefile,geojson,both}` (default: `shapefile`)
  - Output format.

- `--total-points INT` (default: `20000`)
  - Total points per output file when `--mode points`.

- `--primary-clusters INT` (default: `2`)
  - Number of primary clusters per map.

- `--secondary-clusters INT` (default: `2`)
  - Number of secondary clusters per map.

- `--cluster-domain {regions,map}` (default: `regions`)
  - `regions`: cluster allocation constrained by region polygons.
  - `map`: clusters generated over the full map geometry.

- `--cluster-intensity-min FLOAT` (default: `0.0`)
  - Minimum cluster intensity percent per copy.

- `--cluster-intensity-max FLOAT` (default: `70.0`)
  - Maximum cluster intensity percent per copy.

- `--seed INT` (default: `42`)
  - Base seed for deterministic generation.

- `--random-seed`
  - Use a random base seed for non-deterministic runs.

- `--fictional-map`
  - Build a fictional map and use it as input.

- `--fictional-map-only`
  - Generate only the fictional map, then exit.

- `--fictional-map-name TEXT` (default: `fictional_counties`)
  - Output base name for fictional map files.

- `--fictional-rows INT` (default: `6`)
  - Fictional map lattice rows before masking.

- `--fictional-cols INT` (default: `8`)
  - Fictional map lattice columns before masking.

- `--fictional-seed INT` (default: `None`)
  - Seed for fictional map generation; falls back to run seed.

### Output files

Depending on mode/format, outputs include:

- Polygon outputs: `synth_<i>.shp` and/or `synth_<i>.geojson`
- Point outputs: `<i>_<method>_points.shp` and/or `.geojson`
  - Methods: `random`, `grid`, `poisson`, `spectral`, `hybrid`
  - `hybrid`: grid-guided Poisson sampling with soft jitter to keep the contrast of a structured layout without the rigid look of a pure grid
- Truth metadata: `<i>_truth.json`
  - Includes `base_seed`, per-copy `seed`, cluster parameters, and centers.

## crop_pngs.py

### Usage

```powershell
.\.venv\Scripts\python.exe .\crop_pngs.py <directory>
```

### Behavior

- Reads all `*.png` files in the specified directory.
- Crops each image by:
  - `100 px` from the left
  - `380 px` from the right
- Saves as: `NAME(1).png` in the same directory.
- Skips files too narrow for the crop and reports them.

## Notes

- ESRI Shapefile limits field names to 10 characters, so long names may be truncated (for example `region_name` to `region_nam`).
- For reproducible experiments, use `--seed` and avoid `--random-seed`.
- For varied runs, use `--random-seed`.
