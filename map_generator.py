import os

import geopandas as gpd
import numpy as np
from shapely.geometry import Polygon


class FictionalMapGenerator:
    """Create fictional county-like polygon maps."""

    def create_map(
        self,
        output_dir,
        map_name="fictional_counties",
        rows=6,
        cols=8,
        seed=42,
        file_format="both",
    ):
        """Create a fictional map as irregular county-like polygons."""
        if rows < 2 or cols < 2:
            raise ValueError("rows and cols must both be at least 2")

        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        rng = np.random.default_rng(seed)

        width = 100000.0
        height = 80000.0
        cell_w = width / cols
        cell_h = height / rows

        nodes = np.zeros((rows + 1, cols + 1, 2), dtype=float)
        for r in range(rows + 1):
            for c in range(cols + 1):
                x = c * cell_w
                y = r * cell_h
                if 0 < r < rows and 0 < c < cols:
                    x += rng.uniform(-0.2 * cell_w, 0.2 * cell_w)
                    y += rng.uniform(-0.2 * cell_h, 0.2 * cell_h)
                nodes[r, c] = [x, y]

        def _keep_cell(cx, cy):
            ux = (cx - width / 2.0) / (width / 2.0)
            uy = (cy - height / 2.0) / (height / 2.0)
            noise = rng.uniform(-0.08, 0.08)
            return (abs(ux) ** 1.9 + abs(uy) ** 1.9) <= (1.0 + noise)

        records = []
        rid = 1
        for r in range(rows):
            for c in range(cols):
                corners = [
                    tuple(nodes[r, c]),
                    tuple(nodes[r, c + 1]),
                    tuple(nodes[r + 1, c + 1]),
                    tuple(nodes[r + 1, c]),
                ]
                poly = Polygon(corners)
                if poly.is_empty or (not poly.is_valid):
                    poly = poly.buffer(0)
                if poly.is_empty:
                    continue

                cx, cy = poly.centroid.x, poly.centroid.y
                if not _keep_cell(cx, cy):
                    continue

                records.append(
                    {
                        "region_id": rid,
                        "region_name": f"Region_{rid:02d}",
                        "geometry": poly,
                    }
                )
                rid += 1

        if not records:
            raise RuntimeError("Fictional map generation failed to create any polygons")

        gdf = gpd.GeoDataFrame(records, crs="EPSG:3857")

        shp_path = os.path.join(output_dir, f"{map_name}.shp")
        geojson_path = os.path.join(output_dir, f"{map_name}.geojson")

        if file_format in ("shapefile", "both"):
            gdf.to_file(shp_path)
            print(f"wrote {shp_path} ({len(gdf)} polygons)")

        if file_format in ("geojson", "both"):
            gdf.to_file(geojson_path, driver="GeoJSON")
            print(f"wrote {geojson_path} ({len(gdf)} polygons)")

        if file_format == "geojson":
            return geojson_path
        return shp_path
