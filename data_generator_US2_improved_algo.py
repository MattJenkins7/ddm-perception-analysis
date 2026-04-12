import json
import os
import csv

import geopandas as gpd
import numpy as np
import pandas as pd


class SyntheticDataGenerator:
    """Create synthetic polygon attributes and point datasets from a base map."""

    DEFAULT_OUTPUT_DIR = "output_US2"

    def _random_series(self, length, low=0, high=1, dtype=float, seed=None):
        """Generate reproducible random series."""
        if seed is not None:
            rng = np.random.default_rng(seed)
            if dtype == int:
                result = rng.integers(low, high + 1, size=length)
            else:
                result = rng.uniform(low, high, size=length)
        else:
            if dtype == int:
                result = np.random.integers(low, high + 1, size=length)
            else:
                result = np.random.uniform(low, high, size=length)
        return pd.Series(result, dtype=dtype)

    def _synth_attributes(self, num_rows, seed=None):
        """Create a DataFrame with synthetic attributes."""
        attrs = pd.DataFrame()
        attrs["population"] = self._random_series(num_rows, low=50, high=5000, dtype=int, seed=seed)
        attrs["median_age"] = self._random_series(num_rows, low=18, high=80, dtype=float, seed=None if seed is None else seed + 1)
        attrs["income"] = self._random_series(num_rows, low=15000, high=60000, dtype=float, seed=None if seed is None else seed + 2)
        attrs["unemployment_rate"] = self._random_series(num_rows, low=0, high=0.2, dtype=float, seed=None if seed is None else seed + 3)
        attrs["education_level"] = self._random_series(num_rows, low=0, high=1, dtype=float, seed=None if seed is None else seed + 4)
        attrs["households"] = self._random_series(num_rows, low=20, high=2000, dtype=int, seed=None if seed is None else seed + 5)
        attrs["car_ownership"] = self._random_series(num_rows, low=0, high=3, dtype=float, seed=None if seed is None else seed + 6)
        attrs["green_space_pct"] = self._random_series(num_rows, low=0, high=0.5, dtype=float, seed=None if seed is None else seed + 7)

        attrs["population"] = attrs["population"].round().astype(int)
        attrs["median_age"] = attrs["median_age"].round(1)
        attrs["income"] = attrs["income"].round(2)
        attrs["households"] = attrs["households"].round().astype(int)
        attrs["car_ownership"] = attrs["car_ownership"].round(2)
        attrs["green_space_pct"] = attrs["green_space_pct"].round(3)
        return attrs

    def create_synthetic_datasets(self, shapefile_path, output_dir=None, num_copies=5, file_format="shapefile", base_seed=42):
        """Write polygon datasets with synthetic attributes."""
        output_dir = output_dir or self.DEFAULT_OUTPUT_DIR
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        gdf = gpd.read_file(shapefile_path)
        length = len(gdf)
        if length == 0:
            raise ValueError("Shapefile contains no features")

        base_seed = int(base_seed)
        for i in range(1, num_copies + 1):
            seed = base_seed + i
            attrs = self._synth_attributes(length, seed=seed)
            out = gdf.copy()
            drop_cols = [c for c in out.columns if c != out.geometry.name]
            out = out.drop(columns=drop_cols)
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

    def _random_points_in_polygon(self, poly, count, seed=None):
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

    def _grid_points_in_polygon(self, poly, count, seed=None):
        """Regular grid of approximately count points."""
        area = poly.area
        if count <= 0:
            return []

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
            extra = self._random_points_in_polygon(poly, count - len(pts), seed=seed)
            pts.extend(extra)
        return pts

    def _poisson_points_in_polygon(self, poly, count, seed=None):
        """Simple Poisson-disk sampling approximation inside a polygon."""
        rng = np.random.default_rng(seed)
        area = poly.area
        if count <= 0:
            return []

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

        if len(pts) < count:
            pts.extend(self._random_points_in_polygon(poly, count - len(pts), seed=seed))
        return pts

    def _spectral_points_in_polygon(self, poly, count, seed=None):
        """Jittered grid sampling."""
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
            pts.extend(self._random_points_in_polygon(poly, count - len(pts), seed=seed))
        return pts

    def _hybrid_points_in_polygon(self, geom, count, seed=None, max_deviation=None):
        """Grid-guided sampling with bounded displacement from true sampled points."""
        area = geom.area
        if count <= 0 or area <= 0:
            return []

        rng = np.random.default_rng(seed)
        minx, miny, maxx, maxy = geom.bounds
        width = max(maxx - minx, 1e-9)
        height = max(maxy - miny, 1e-9)

        spacing = np.sqrt(area / count)
        cols = max(1, int(np.ceil(width / spacing)))
        rows = max(1, int(np.ceil(height / spacing)))
        cell_w = width / cols
        cell_h = height / rows
        min_sep = 0.28 * min(cell_w, cell_h)
        jitter_x = 0.28 * cell_w
        jitter_y = 0.28 * cell_h
        max_dev = float(max_deviation) if max_deviation is not None else (0.45 * spacing)
        max_dev = max(0.0, max_dev)

        true_points = self._random_points_in_polygon(geom, count, seed=seed)
        if len(true_points) < count:
            true_points.extend(
                [geom.representative_point()] * (count - len(true_points))
            )

        points = []
        bin_size = max(min_sep, 1e-9)
        bins = {}

        def _bin_key(x, y):
            return (int(np.floor((x - minx) / bin_size)), int(np.floor((y - miny) / bin_size)))

        def _can_place(x, y):
            bx, by = _bin_key(x, y)
            for nx in range(bx - 1, bx + 2):
                for ny in range(by - 1, by + 2):
                    for ox, oy in bins.get((nx, ny), []):
                        if np.hypot(x - ox, y - oy) < min_sep:
                            return False
            return True

        def _store_point(x, y):
            key = _bin_key(x, y)
            bins.setdefault(key, []).append((x, y))

        for true_pt in true_points[:count]:
            tx, ty = float(true_pt.x), float(true_pt.y)
            col = int(np.clip(np.floor((tx - minx) / cell_w), 0, cols - 1))
            row = int(np.clip(np.floor((ty - miny) / cell_h), 0, rows - 1))

            center_x = minx + (col + 0.5) * cell_w
            center_y = miny + (row + 0.5) * cell_h

            accepted = None
            for _ in range(8):
                target_x = center_x + rng.uniform(-jitter_x, jitter_x)
                target_y = center_y + rng.uniform(-jitter_y, jitter_y)

                dx = target_x - tx
                dy = target_y - ty
                d = float(np.hypot(dx, dy))
                if d > max_dev and d > 0:
                    scale = max_dev / d
                    target_x = tx + dx * scale
                    target_y = ty + dy * scale

                candidate = gpd.points_from_xy([target_x], [target_y])[0]
                if not geom.contains(candidate):
                    continue
                if not _can_place(target_x, target_y):
                    continue
                accepted = candidate
                break

            if accepted is None:
                accepted = true_pt if geom.contains(true_pt) else geom.representative_point()

            points.append(accepted)
            _store_point(float(accepted.x), float(accepted.y))

        if len(points) > count:
            keep = rng.choice(np.arange(len(points)), size=count, replace=False)
            points = [points[int(k)] for k in keep]
        elif len(points) < count:
            points.extend(
                self._random_points_in_polygon(
                    geom,
                    count - len(points),
                    seed=int(rng.integers(0, 1_000_000_000)),
                )
            )

        return points

    def _allocate_integer_counts(self, weights, total):
        """Allocate total integers proportionally to weights (largest remainder)."""
        total = int(total)
        if total <= 0:
            return np.zeros(len(weights), dtype=int)

        w = np.asarray(weights, dtype=float)
        if len(w) == 0:
            return np.array([], dtype=int)
        if not np.isfinite(w).all() or w.sum() <= 0:
            w = np.ones(len(w), dtype=float)

        raw = (w / w.sum()) * total
        base = np.floor(raw).astype(int)
        remainder = total - int(base.sum())

        if remainder > 0:
            frac = raw - base
            order = np.argsort(frac)[::-1]
            base[order[:remainder]] += 1

        return base

    def _points_to_xy_array(self, points):
        if not points:
            return np.empty((0, 2), dtype=float)

        first = points[0]
        if isinstance(first, dict):
            arr = np.array([[float(p["geometry"].x), float(p["geometry"].y)] for p in points], dtype=float)
        else:
            arr = np.array([[float(p.x), float(p.y)] for p in points], dtype=float)
        return arr

    def _mean_nearest_distance(self, src_xy, dst_xy, chunk_size=256):
        if len(src_xy) == 0 or len(dst_xy) == 0:
            return float("inf")

        mins = np.empty(len(src_xy), dtype=float)
        for start in range(0, len(src_xy), chunk_size):
            chunk = src_xy[start:start + chunk_size]
            diff = chunk[:, None, :] - dst_xy[None, :, :]
            dist2 = np.sum(diff * diff, axis=2)
            mins[start:start + len(chunk)] = np.sqrt(np.min(dist2, axis=1))
        return float(np.mean(mins))

    def _transform_truth_points(
        self,
        truth_points,
        geom,
        method,
        seed=42,
        max_deviation=None,
        poly_lookup=None,
        cluster_domain="map",
    ):
        """Apply a method-specific displacement to the same truth points.

        This preserves point IDs so fidelity can be computed as true per-point displacement.
        """
        if not truth_points:
            return []

        rng = np.random.default_rng(seed)
        minx, miny, maxx, maxy = geom.bounds
        width = max(maxx - minx, 1e-9)
        height = max(maxy - miny, 1e-9)
        area = max(float(geom.area), 1e-9)
        spacing = np.sqrt(area / max(1, len(truth_points)))

        cols = max(1, int(np.ceil(width / spacing)))
        rows = max(1, int(np.ceil(height / spacing)))
        cell_w = width / cols
        cell_h = height / rows

        transformed = []
        if method == "grid":
            if cluster_domain == "map":
                # Map-wide grid transform closer to original behavior:
                # keep clustered points as clustered, apply grid regularization to background.
                for rec in truth_points:
                    src_geom = rec["geometry"]
                    x = float(src_geom.x)
                    y = float(src_geom.y)

                    if rec.get("source") == "background":
                        col = int(np.clip(np.floor((x - minx) / cell_w), 0, cols - 1))
                        row = int(np.clip(np.floor((y - miny) / cell_h), 0, rows - 1))
                        tx = minx + (col + 0.5) * cell_w
                        ty = miny + (row + 0.5) * cell_h
                    else:
                        tx, ty = x, y

                    candidate = gpd.points_from_xy([tx], [ty])[0]
                    if not geom.contains(candidate):
                        candidate = src_geom

                    transformed.append(
                        {
                            "point_id": int(rec["point_id"]),
                            "poly_id": int(rec["poly_id"]),
                            "source": rec.get("source", "clustered"),
                            "geometry": candidate,
                        }
                    )
                return transformed

            # Regions mode: preserve clustered structure per polygon using original grid sampler.
            by_poly = {}
            leftovers = []
            for rec in truth_points:
                pid = int(rec["poly_id"])
                if poly_lookup is not None and pid in poly_lookup and pid >= 0:
                    by_poly.setdefault(pid, []).append(rec)
                else:
                    leftovers.append(rec)

            for pid, recs in by_poly.items():
                poly = poly_lookup[pid]
                count = len(recs)
                grid_points = self._grid_points_in_polygon(poly, count, seed=seed + (pid * 9973))
                if len(grid_points) < count:
                    grid_points.extend(
                        self._random_points_in_polygon(
                            poly,
                            count - len(grid_points),
                            seed=int(rng.integers(0, 1_000_000_000)),
                        )
                    )
                elif len(grid_points) > count:
                    keep = rng.choice(np.arange(len(grid_points)), size=count, replace=False)
                    grid_points = [grid_points[int(k)] for k in keep]

                recs_sorted = sorted(
                    recs,
                    key=lambda rec: (float(rec["geometry"].x), float(rec["geometry"].y)),
                )
                grid_sorted = sorted(
                    grid_points,
                    key=lambda pt: (float(pt.x), float(pt.y)),
                )

                for rec, pt in zip(recs_sorted, grid_sorted):
                    transformed.append(
                        {
                            "point_id": int(rec["point_id"]),
                            "poly_id": int(rec["poly_id"]),
                            "source": rec.get("source", "clustered"),
                            "geometry": pt,
                        }
                    )

            for rec in leftovers:
                transformed.append(
                    {
                        "point_id": int(rec["point_id"]),
                        "poly_id": int(rec["poly_id"]),
                        "source": rec.get("source", "clustered"),
                        "geometry": rec["geometry"],
                    }
                )

            transformed.sort(key=lambda rec: rec["point_id"])
            return transformed

        for rec in truth_points:
            src_geom = rec["geometry"]
            x = float(src_geom.x)
            y = float(src_geom.y)

            tx, ty = x, y
            if method == "poisson":
                # Medium displacement: random move with a larger cap than hybrid.
                sigma = 0.22 * spacing
                dx = float(rng.normal(0.0, sigma))
                dy = float(rng.normal(0.0, sigma))
                cap = 0.45 * spacing
                d = float(np.hypot(dx, dy))
                if d > cap and d > 0:
                    scale = cap / d
                    dx *= scale
                    dy *= scale
                tx = x + dx
                ty = y + dy

            elif method == "hybrid":
                # Small bounded displacement: stays closest to truth.
                auto_cap = 0.18 * spacing
                cap = float(max_deviation) if max_deviation is not None else auto_cap
                cap = max(0.0, cap)
                dx = float(rng.uniform(-cap, cap))
                dy = float(rng.uniform(-cap, cap))
                d = float(np.hypot(dx, dy))
                if d > cap and d > 0:
                    scale = cap / d
                    dx *= scale
                    dy *= scale
                tx = x + dx
                ty = y + dy

            candidate = gpd.points_from_xy([tx], [ty])[0]
            if not geom.contains(candidate):
                candidate = src_geom

            transformed.append(
                {
                    "point_id": int(rec["point_id"]),
                    "poly_id": int(rec["poly_id"]),
                    "source": rec.get("source", "clustered"),
                    "geometry": candidate,
                }
            )

        return transformed

    def _compute_fidelity_score(self, method_points, truth_points, seed=42, max_sample=3000):
        """Compute fidelity from direct point-to-point displacement using point_id."""
        if not method_points or not truth_points:
            return {
                "fidelity_score": 0.0,
                "mean_nearest_distance": float("inf"),
                "normalization_distance": 1.0,
                "points_compared": 0,
            }

        truth_by_id = {int(p["point_id"]): p for p in truth_points}
        paired = []
        for p in method_points:
            pid = int(p.get("point_id", -1))
            if pid in truth_by_id:
                paired.append((p, truth_by_id[pid]))

        if not paired:
            return {
                "fidelity_score": 0.0,
                "mean_nearest_distance": float("inf"),
                "normalization_distance": 1.0,
                "points_compared": 0,
            }

        rng = np.random.default_rng(seed)
        if len(paired) > max_sample:
            keep_idx = rng.choice(np.arange(len(paired)), size=max_sample, replace=False)
            paired = [paired[int(k)] for k in keep_idx]

        method_xy = np.array([[float(p[0]["geometry"].x), float(p[0]["geometry"].y)] for p in paired], dtype=float)
        truth_xy = np.array([[float(p[1]["geometry"].x), float(p[1]["geometry"].y)] for p in paired], dtype=float)
        disp = method_xy - truth_xy
        dists = np.sqrt(np.sum(disp * disp, axis=1))
        mean_displacement = float(np.mean(dists))

        min_xy = np.min(truth_xy, axis=0)
        max_xy = np.max(truth_xy, axis=0)
        diag = float(np.hypot(max_xy[0] - min_xy[0], max_xy[1] - min_xy[1]))
        if diag <= 0:
            diag = 1.0

        # Use a tighter normalization so method differences are easier to see.
        norm_dist = 0.02 * diag
        score = max(0.0, 100.0 * (1.0 - (mean_displacement / norm_dist)))

        return {
            "fidelity_score": round(score, 3),
            "mean_nearest_distance": round(mean_displacement, 6),
            "normalization_distance": round(norm_dist, 6),
            "points_compared": int(len(paired)),
        }

    def _sample_one_point_in_polygon(self, poly, seed=None):
        pts = self._random_points_in_polygon(poly, 1, seed=seed)
        if pts:
            return pts[0]
        return poly.representative_point()

    def _sample_one_point_in_geometry(self, geom, seed=None):
        """Sample one point inside any Polygon or MultiPolygon geometry."""
        pts = self._random_points_in_polygon(geom, 1, seed=seed)
        if pts:
            return pts[0]
        return geom.representative_point()

    def _build_cluster_spec(self, g, primary_clusters=2, secondary_clusters=2, seed=42):
        """Create cluster centers (ground truth) from polygon geometries."""
        rng = np.random.default_rng(seed)
        total_clusters = int(primary_clusters) + int(secondary_clusters)

        if total_clusters <= 0:
            return []

        bounds = g.total_bounds
        diag = float(np.hypot(bounds[2] - bounds[0], bounds[3] - bounds[1]))
        if diag <= 0:
            diag = 1.0

        pop = g["population"].to_numpy(dtype=float)
        if pop.sum() <= 0:
            probs = np.ones(len(g), dtype=float) / len(g)
        else:
            probs = pop / pop.sum()

        replace = total_clusters > len(g)
        chosen = rng.choice(np.arange(len(g)), size=total_clusters, replace=replace, p=probs)

        clusters = []
        for c_idx, p_idx in enumerate(chosen):
            level = "primary" if c_idx < primary_clusters else "secondary"
            poly = g.iloc[int(p_idx)].geometry
            center = self._sample_one_point_in_polygon(poly, seed=int(rng.integers(0, 1_000_000_000)))

            sigma = diag * (0.07 if level == "primary" else 0.12)
            strength = 1.0 if level == "primary" else 0.65

            clusters.append(
                {
                    "cluster_id": c_idx + 1,
                    "level": level,
                    "poly_id": int(p_idx),
                    "center_geom": center,
                    "center_x": float(center.x),
                    "center_y": float(center.y),
                    "sigma": float(sigma),
                    "strength": float(strength),
                }
            )
        return clusters

    def _build_cluster_spec_map(self, g, primary_clusters=2, secondary_clusters=2, seed=42):
        """Create map-wide cluster centers that are not tied to one region."""
        rng = np.random.default_rng(seed)
        total_clusters = int(primary_clusters) + int(secondary_clusters)

        if total_clusters <= 0:
            return []

        bounds = g.total_bounds
        diag = float(np.hypot(bounds[2] - bounds[0], bounds[3] - bounds[1]))
        if diag <= 0:
            diag = 1.0

        map_geom = g.geometry.union_all()
        clusters = []
        for c_idx in range(total_clusters):
            level = "primary" if c_idx < primary_clusters else "secondary"
            center = self._sample_one_point_in_geometry(
                map_geom,
                seed=int(rng.integers(0, 1_000_000_000)),
            )
            sigma = diag * (0.06 if level == "primary" else 0.10)
            strength = 1.0 if level == "primary" else 0.65

            clusters.append(
                {
                    "cluster_id": c_idx + 1,
                    "level": level,
                    "poly_id": None,
                    "center_geom": center,
                    "center_x": float(center.x),
                    "center_y": float(center.y),
                    "sigma": float(sigma),
                    "strength": float(strength),
                }
            )
        return clusters

    def _sample_clustered_points_in_geometry(self, geom, clusters, total, seed=42):
        """Sample clustered points over full map geometry from Gaussian kernels."""
        total = int(total)
        if total <= 0 or not clusters:
            return []

        rng = np.random.default_rng(seed)
        weights = np.array([c["strength"] for c in clusters], dtype=float)
        quotas = self._allocate_integer_counts(weights, total)

        points = []
        for cluster, quota in zip(clusters, quotas):
            if quota <= 0:
                continue

            cx = float(cluster["center_x"])
            cy = float(cluster["center_y"])
            sigma = max(1e-9, float(cluster["sigma"]))
            accepted = 0
            attempts = 0
            max_attempts = max(500, quota * 120)

            while accepted < quota and attempts < max_attempts:
                x = rng.normal(cx, sigma)
                y = rng.normal(cy, sigma)
                pt = gpd.points_from_xy([x], [y])[0]
                if geom.contains(pt):
                    points.append(pt)
                    accepted += 1
                attempts += 1

            if accepted < quota:
                fallback = self._random_points_in_polygon(
                    geom,
                    quota - accepted,
                    seed=int(rng.integers(0, 1_000_000_000)),
                )
                points.extend(fallback)

        if len(points) > total:
            keep = rng.choice(np.arange(len(points)), size=total, replace=False)
            points = [points[int(k)] for k in keep]
        elif len(points) < total:
            points.extend(
                self._random_points_in_polygon(
                    geom,
                    total - len(points),
                    seed=int(rng.integers(0, 1_000_000_000)),
                )
            )

        return points

    def _attach_poly_ids(self, points, g):
        """Attach source polygon IDs to map-wide sampled points using spatial join."""
        if not points:
            return []

        point_gdf = gpd.GeoDataFrame({"geometry": points}, crs=g.crs)
        polys = g[["geometry"]].copy().reset_index().rename(columns={"index": "poly_id"})
        joined = gpd.sjoin(point_gdf, polys, how="left", predicate="within")
        joined["poly_id"] = joined["poly_id"].fillna(-1).astype(int)

        return [
            {"geometry": geom, "poly_id": int(pid)}
            for geom, pid in zip(joined.geometry, joined["poly_id"])
        ]

    def _compute_clustered_polygon_counts(
        self,
        g,
        clusters,
        total_points,
        cluster_intensity=0.70,
        primary_split=0.7058823529,
    ):
        """Build one shared per-polygon allocation using distance-decay clusters."""
        n = len(g)
        total_points = int(total_points)
        if n == 0 or total_points <= 0:
            return np.zeros(n, dtype=int)

        cluster_intensity = float(np.clip(cluster_intensity, 0.0, 1.0))
        primary_split = float(np.clip(primary_split, 0.0, 1.0))
        q_clustered = int(round(total_points * cluster_intensity))
        q_primary = int(round(q_clustered * primary_split))
        q_secondary = q_clustered - q_primary
        q_background = total_points - q_clustered

        pop = g["population"].to_numpy(dtype=float)
        if pop.sum() <= 0:
            pop = np.ones(n, dtype=float)

        refs = g.geometry.representative_point()
        counts = np.zeros(n, dtype=int)

        counts += self._allocate_integer_counts(pop, q_background)

        primary_clusters_data = [c for c in clusters if c["level"] == "primary"]
        secondary_clusters_data = [c for c in clusters if c["level"] == "secondary"]

        def _add_cluster_group(group, group_quota):
            nonlocal counts
            if not group or group_quota <= 0:
                return

            per_cluster = self._allocate_integer_counts(
                np.array([c["strength"] for c in group], dtype=float),
                group_quota,
            )

            for c, cluster_quota in zip(group, per_cluster):
                if cluster_quota <= 0:
                    continue

                d = refs.distance(c["center_geom"]).to_numpy(dtype=float)
                sigma = float(c["sigma"])
                kernel = np.exp(-0.5 * (d / sigma) ** 2)
                weights = kernel * pop
                counts += self._allocate_integer_counts(weights, int(cluster_quota))

        _add_cluster_group(primary_clusters_data, q_primary)
        _add_cluster_group(secondary_clusters_data, q_secondary)

        diff = total_points - int(counts.sum())
        if diff != 0:
            fix_weights = pop if pop.sum() > 0 else np.ones(n, dtype=float)
            adj = self._allocate_integer_counts(fix_weights, abs(diff))
            if diff > 0:
                counts += adj
            else:
                counts = np.maximum(0, counts - adj)

        final_diff = total_points - int(counts.sum())
        if final_diff > 0:
            counts[0] += final_diff
        elif final_diff < 0:
            counts[0] = max(0, counts[0] + final_diff)

        return counts

    def create_point_datasets(
        self,
        shapefile_path,
        output_dir=None,
        num_copies=5,
        file_format="shapefile",
        total_points=50000,
        primary_clusters=2,
        secondary_clusters=2,
        cluster_domain="regions",
        cluster_intensity_min_pct=0.0,
        cluster_intensity_max_pct=70.0,
        hybrid_max_deviation=None,
        methods=None,
        base_seed=42,
    ):
        """Create clustered point datasets using shared polygon allocations."""
        output_dir = output_dir or self.DEFAULT_OUTPUT_DIR
        available_methods = ["random", "grid", "poisson", "spectral", "hybrid"]
        selected_methods = list(methods) if methods else available_methods
        invalid_methods = [method for method in selected_methods if method not in available_methods]
        if invalid_methods:
            raise ValueError(f"Unknown method(s): {', '.join(invalid_methods)}")

        samplers = {
            "random": self._random_points_in_polygon,
            "grid": self._grid_points_in_polygon,
            "poisson": self._poisson_points_in_polygon,
            "spectral": self._spectral_points_in_polygon,
            "hybrid": lambda geom, count, seed=None: self._hybrid_points_in_polygon(
                geom,
                count,
                seed=seed,
                max_deviation=hybrid_max_deviation,
            ),
        }
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        gdf = gpd.read_file(shapefile_path)
        n = len(gdf)
        if n == 0:
            raise ValueError("Shapefile contains no features")

        cmin = float(cluster_intensity_min_pct)
        cmax = float(cluster_intensity_max_pct)
        if cmin > cmax:
            cmin, cmax = cmax, cmin
        cmin = float(np.clip(cmin, 0.0, 100.0))
        cmax = float(np.clip(cmax, 0.0, 100.0))
        base_seed = int(base_seed)
        fidelity_summary_rows = []

        for i in range(1, num_copies + 1):
            seed = base_seed + i
            intensity_rng = np.random.default_rng(seed + 5555)
            if np.isclose(cmin, cmax):
                cluster_intensity_pct = cmin
            else:
                cluster_intensity_pct = float(intensity_rng.uniform(cmin, cmax))
            cluster_intensity = cluster_intensity_pct / 100.0

            attrs = self._synth_attributes(n, seed=seed)
            g = gdf.copy()
            g = g.drop(columns=[c for c in g.columns if c != g.geometry.name])
            g = g.join(attrs).reset_index(drop=True)

            if cluster_domain == "map":
                clusters = self._build_cluster_spec_map(
                    g,
                    primary_clusters=primary_clusters,
                    secondary_clusters=secondary_clusters,
                    seed=seed,
                )
                counts_per_poly = None
            else:
                clusters = self._build_cluster_spec(
                    g,
                    primary_clusters=primary_clusters,
                    secondary_clusters=secondary_clusters,
                    seed=seed,
                )
                counts_per_poly = self._compute_clustered_polygon_counts(
                    g,
                    clusters,
                    total_points=total_points,
                    cluster_intensity=cluster_intensity,
                    primary_split=0.7058823529,
                )

            # Build one shared truth point set per copy and preserve point IDs.
            # Keep primary/secondary hotspot structure in map mode.
            if cluster_domain == "map":
                map_geom = g.geometry.union_all()
                clustered_quota = int(round(total_points * cluster_intensity))
                background_quota = int(total_points - clustered_quota)

                truth_clustered = self._sample_clustered_points_in_geometry(
                    map_geom,
                    clusters,
                    clustered_quota,
                    seed=seed + 909090,
                )
                truth_background = self._random_points_in_polygon(
                    map_geom,
                    background_quota,
                    seed=seed + 909091,
                )
                truth_clustered_records = self._attach_poly_ids(truth_clustered, g)
                truth_background_records = self._attach_poly_ids(truth_background, g)
                for rec in truth_clustered_records:
                    rec["source"] = "clustered"
                for rec in truth_background_records:
                    rec["source"] = "background"
                truth_points = truth_clustered_records + truth_background_records
            else:
                truth_points = []
                for idx, row in g.iterrows():
                    count = int(counts_per_poly[idx])
                    if count <= 0:
                        continue
                    poly = row.geometry
                    samples = self._random_points_in_polygon(poly, count, seed=seed + 909090 + idx)
                    for pt in samples:
                        truth_points.append({"geometry": pt, "poly_id": int(idx), "source": "clustered"})

            truth_points = [
                {
                    "point_id": int(point_idx),
                    "poly_id": int(rec["poly_id"]),
                    "source": rec.get("source", "clustered"),
                    "geometry": rec["geometry"],
                }
                for point_idx, rec in enumerate(truth_points)
            ]

            # Save true points as GeoJSON
            truth_gdf = gpd.GeoDataFrame(truth_points, crs=gdf.crs)
            truth_geojson_path = os.path.join(output_dir, f"{i}_truth.geojson")
            truth_gdf.to_file(truth_geojson_path, driver="GeoJSON")
            print(f"wrote {truth_geojson_path}")


            fidelity_rows = []
            poly_lookup = {int(idx): row.geometry for idx, row in g.iterrows()}

            for method_idx, method in enumerate(selected_methods):
                map_geom = g.geometry.union_all()
                pts = self._transform_truth_points(
                    truth_points,
                    map_geom,
                    method=method,
                    seed=seed + (method_idx * 10000),
                    max_deviation=hybrid_max_deviation,
                    poly_lookup=poly_lookup,
                    cluster_domain=cluster_domain,
                )

                point_gdf = gpd.GeoDataFrame(pts, crs=gdf.crs)

                fidelity = self._compute_fidelity_score(
                    pts,
                    truth_points,
                    seed=seed + (method_idx * 10000) + 333,
                )

                fidelity_row = {
                    "map_id": int(i),
                    "method": method,
                    "fidelity_score": fidelity["fidelity_score"],
                    "mean_nearest_distance": fidelity["mean_nearest_distance"],
                    "normalization_distance": fidelity["normalization_distance"],
                    "points_compared": fidelity["points_compared"],
                }
                fidelity_rows.append(fidelity_row)
                fidelity_summary_rows.append(fidelity_row)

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

            fidelity_csv_path = os.path.join(output_dir, f"{i}_fidelity_scores.csv")
            with open(fidelity_csv_path, "w", newline="", encoding="utf-8") as fp:
                writer = csv.DictWriter(
                    fp,
                    fieldnames=[
                        "map_id",
                        "method",
                        "fidelity_score",
                        "mean_nearest_distance",
                        "normalization_distance",
                        "points_compared",
                    ],
                )
                writer.writeheader()
                writer.writerows(fidelity_rows)
            print(f"wrote {fidelity_csv_path}")

        summary_csv_path = os.path.join(output_dir, "fidelity_scores_summary.csv")
        with open(summary_csv_path, "w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(
                fp,
                fieldnames=[
                    "map_id",
                    "method",
                    "fidelity_score",
                    "mean_nearest_distance",
                    "normalization_distance",
                    "points_compared",
                ],
            )
            writer.writeheader()
            writer.writerows(fidelity_summary_rows)
        print(f"wrote {summary_csv_path}")
