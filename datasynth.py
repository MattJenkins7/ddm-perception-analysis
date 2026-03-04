import os
import geopandas as gpd
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# .\.venv\Scripts\python.exe datasynth.py
# >>   ".\shapefile\Boundary-line-historic-counties_region.shp"
# >>   ".\output"
# >>   --format both --mode points --method METHOD --copies N
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# utilities for creating synthetic geospatial attribute datasets and
# point‑sampling methods for dot‑density visualisations
# ---------------------------------------------------------------------------

def _random_series(length, low=0, high=1, dtype=float, seed=None):
    """helper: generate reproducible random series"""
    if seed is not None:
        rng = np.random.default_rng(seed)
        if dtype == int:
            # for integers, use integers() to avoid float-to-int coercion issues
            result = rng.integers(low, high + 1, size=length)
        else:
            result = rng.uniform(low, high, size=length)
    else:
        if dtype == int:
            result = np.random.integers(low, high + 1, size=length)
        else:
            result = np.random.uniform(low, high, size=length)
    return pd.Series(result, dtype=dtype)


def _synth_attributes(num_rows, seed=None):
    """Create a DataFrame with 7-8 synthetic attributes."""
    # use seed to get reproducibility
    attrs = pd.DataFrame()
    attrs["population"] = _random_series(num_rows, low=50, high=5000, dtype=int, seed=seed)
    attrs["median_age"] = _random_series(num_rows, low=18, high=80, dtype=float, seed=None if seed is None else seed+1)
    attrs["income"] = _random_series(num_rows, low=15000, high=60000, dtype=float, seed=None if seed is None else seed+2)
    attrs["unemployment_rate"] = _random_series(num_rows, low=0, high=0.2, dtype=float, seed=None if seed is None else seed+3)
    attrs["education_level"] = _random_series(num_rows, low=0, high=1, dtype=float, seed=None if seed is None else seed+4)
    attrs["households"] = _random_series(num_rows, low=20, high=2000, dtype=int, seed=None if seed is None else seed+5)
    attrs["car_ownership"] = _random_series(num_rows, low=0, high=3, dtype=float, seed=None if seed is None else seed+6)
    attrs["green_space_pct"] = _random_series(num_rows, low=0, high=0.5, dtype=float, seed=None if seed is None else seed+7)
    # round where appropriate
    attrs["population"] = attrs["population"].round().astype(int)
    attrs["median_age"] = attrs["median_age"].round(1)
    attrs["income"] = attrs["income"].round(2)
    attrs["households"] = attrs["households"].round().astype(int)
    attrs["car_ownership"] = attrs["car_ownership"].round(2)
    attrs["green_space_pct"] = attrs["green_space_pct"].round(3)
    return attrs


# ---------------------------------------------------------------------------
# dataset generation functions
# ---------------------------------------------------------------------------

def create_synthetic_datasets(shapefile_path: str, output_dir: str, num_copies: int = 5, file_format: str = "shapefile"):
    """Read a shapefile and write out num_copies polygon datasets with random
    attributes.
    
    file_format: 'shapefile', 'geojson', or 'both'
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # read the base geometry
    gdf = gpd.read_file(shapefile_path)
    length = len(gdf)
    if length == 0:
        raise ValueError("Shapefile contains no features")

    for i in range(1, num_copies + 1):
        seed = 42 + i
        attrs = _synth_attributes(length, seed=seed)
        out = gdf.copy()
        # drop any existing non-geometry columns to avoid collisions
        drop_cols = [c for c in out.columns if c != out.geometry.name]
        out = out.drop(columns=drop_cols)
        # attach synthetic attributes
        out = out.join(attrs)
        
        if file_format in ("shapefile", "both"):
            filename = f"synth_{i}.shp"
            out_path = os.path.join(output_dir, filename)
            out.to_file(out_path)
            print(f"wrote {out_path}")
        
        if file_format in ("geojson", "both"):
            filename = f"synth_{i}.geojson"
            out_path = os.path.join(output_dir, filename)
            out.to_file(out_path, driver="GeoJSON")
            print(f"wrote {out_path}")


# ---------------------------------------------------------------------------
# point‑sampling helpers
# ---------------------------------------------------------------------------

def _random_points_in_polygon(poly, count, seed=None):
    """Uniform random points inside a polygon."""
    rng = np.random.default_rng(seed)
    minx, miny, maxx, maxy = poly.bounds
    points = []
    attempts = 0
    while len(points) < count and attempts < count * 50:
        x = rng.uniform(minx, maxx)
        y = rng.uniform(miny, maxy)
        pt = gpd.points_from_xy([x], [y])[0]
        if poly.contains(pt):
            points.append(pt)
        attempts += 1
    return points


def _grid_points_in_polygon(poly, count, seed=None):
    """Regular grid of approximately `count` points; trim or pad with random
    points if necessary."""
    area = poly.area
    if count <= 0:
        return []
    # approximate spacing so that ~count cells cover the area
    spacing = np.sqrt(area / count)
    minx, miny, maxx, maxy = poly.bounds
    xs = np.arange(minx, maxx, spacing)
    ys = np.arange(miny, maxy, spacing)
    pts = []
    for x in xs:
        for y in ys:
            pt = gpd.points_from_xy([x + spacing / 2], [y + spacing / 2])[0]
            if poly.contains(pt):
                pts.append(pt)
    rng = np.random.default_rng(seed)
    if len(pts) > count:
        pts = list(rng.choice(pts, size=count, replace=False))
    elif len(pts) < count:
        extra = _random_points_in_polygon(poly, count - len(pts), seed=seed)
        pts.extend(extra)
    return pts


def _poisson_points_in_polygon(poly, count, seed=None):
    """Simple Poisson-disk sampling approximation inside polygon.  The
    minimal distance is derived from the area and target count; the generator
    is naive but sufficient for moderate sizes."""
    rng = np.random.default_rng(seed)
    area = poly.area
    if count <= 0:
        return []
    # approximate min distance so that circles of radius r fill the area
    min_dist = np.sqrt(area / (count * np.pi))
    minx, miny, maxx, maxy = poly.bounds
    pts = []
    attempts = 0
    while len(pts) < count and attempts < count * 200:
        x = rng.uniform(minx, maxx)
        y = rng.uniform(miny, maxy)
        pt = gpd.points_from_xy([x], [y])[0]
        if not poly.contains(pt):
            attempts += 1
            continue
        too_close = False
        for other in pts:
            if pt.distance(other) < min_dist:
                too_close = True
                break
        if not too_close:
            pts.append(pt)
        attempts += 1
    # if we failed to generate enough, fall back to random fill
    if len(pts) < count:
        pts.extend(_random_points_in_polygon(poly, count - len(pts), seed=seed))
    return pts


def _spectral_points_in_polygon(poly, count, seed=None):
    """Jittered grid (spectral) sampling: start with a grid then add a small
    random offset inside each cell."""
    area = poly.area
    if count <= 0:
        return []
    spacing = np.sqrt(area / count)
    minx, miny, maxx, maxy = poly.bounds
    xs = np.arange(minx, maxx, spacing)
    ys = np.arange(miny, maxy, spacing)
    rng = np.random.default_rng(seed)
    pts = []
    for x in xs:
        for y in ys:
            dx = rng.uniform(-spacing / 2, spacing / 2)
            dy = rng.uniform(-spacing / 2, spacing / 2)
            pt = gpd.points_from_xy([x + spacing / 2 + dx], [y + spacing / 2 + dy])[0]
            if poly.contains(pt):
                pts.append(pt)
    if len(pts) > count:
        pts = list(rng.choice(pts, size=count, replace=False))
    elif len(pts) < count:
        pts.extend(_random_points_in_polygon(poly, count - len(pts), seed=seed))
    return pts


def create_point_datasets(
    shapefile_path: str,
    output_dir: str,
    num_copies: int = 5,
    file_format: str = "shapefile",
    total_points: int = 10000,
):
    """
    For each synthetic map, generate attributes once, then create point datasets for each method (random, grid, poisson, spectral) using the same attributes. Each output has total_points points.
    """
    methods = ["random", "grid", "poisson", "spectral"]
    samplers = {
        "random": _random_points_in_polygon,
        "grid": _grid_points_in_polygon,
        "poisson": _poisson_points_in_polygon,
        "spectral": _spectral_points_in_polygon,
    }
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    gdf = gpd.read_file(shapefile_path)
    n = len(gdf)
    if n == 0:
        raise ValueError("Shapefile contains no features")

    for i in range(1, num_copies + 1):
        seed = 42 + i
        attrs = _synth_attributes(n, seed=seed)
        g = gdf.copy()
        g = g.drop(columns=[c for c in g.columns if c != g.geometry.name])
        g = g.join(attrs)
        total_population = g["population"].sum()
        for method in methods:
            sampler = samplers[method]
            pts = []
            for idx, row in g.iterrows():
                pop = int(row["population"])
                if total_population > 0:
                    count = int(round(pop / total_population * total_points))
                else:
                    count = 0
                poly = row.geometry
                samples = sampler(poly, count, seed=seed + idx)
                for pt in samples:
                    pts.append({"geometry": pt, "poly_id": idx})
            # Adjust for rounding errors
            if len(pts) < total_points:
                rng = np.random.default_rng(seed)
                extra_needed = total_points - len(pts)
                poly_indices = rng.choice(g.index, size=extra_needed)
                for idx in poly_indices:
                    poly = g.loc[idx].geometry
                    samples = sampler(poly, 1, seed=seed + idx + 10000)
                    for pt in samples:
                        pts.append({"geometry": pt, "poly_id": idx})
            elif len(pts) > total_points:
                rng = np.random.default_rng(seed)
                pts = list(rng.choice(pts, size=total_points, replace=False))
            point_gdf = gpd.GeoDataFrame(pts, crs=gdf.crs)
            if file_format in ("shapefile", "both"):
                outname = f"{i}_{method}_points.shp"
                outpath = os.path.join(output_dir, outname)
                point_gdf.to_file(outpath)
                print(f"wrote {outpath} ({len(point_gdf)} points)")
            if file_format in ("geojson", "both"):
                outname = f"{i}_{method}_points.geojson"
                outpath = os.path.join(output_dir, outname)
                point_gdf.to_file(outpath, driver="GeoJSON")
                print(f"wrote {outpath} ({len(point_gdf)} points)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate synthetic geospatial datasets based on an input shapefile."
    )
    parser.add_argument("shapefile", help="path to the base shapefile (e.g. Sheffield boundary)")
    parser.add_argument(
        "output_dir", help="directory where synthetic datasets should be written"
    )
    parser.add_argument(
        "--copies",
        type=int,
        default=5,
        help="number of synthetic datasets to produce (default 5)",
    )
    parser.add_argument(
        "--mode",
        choices=["polygons", "points"],
        default="polygons",
        help="whether to create attribute polygons (the original behaviour) or point datasets",
    )
    # Method argument is now ignored for points mode; all four are generated
    parser.add_argument(
        "--format",
        choices=["shapefile", "geojson", "both"],
        default="shapefile",
        help="output file format: shapefile, geojson, or both",
    )
    parser.add_argument(
        "--total-points",
        type=int,
        default=10000,
        help="total number of points per output file when --mode=points (default 10000)",
    )
    args = parser.parse_args()

    if args.mode == "polygons":
        create_synthetic_datasets(args.shapefile, args.output_dir, args.copies, args.format)
    else:
        create_point_datasets(
            args.shapefile,
            args.output_dir,
            num_copies=args.copies,
            file_format=args.format,
            total_points=args.total_points,
        )
