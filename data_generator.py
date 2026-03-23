import json
import os

import geopandas as gpd
import numpy as np
import pandas as pd


class SyntheticDataGenerator:
    """Create synthetic polygon attributes and point datasets from a base map."""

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

    def create_synthetic_datasets(self, shapefile_path, output_dir, num_copies=5, file_format="shapefile", base_seed=42):
        """Write polygon datasets with synthetic attributes."""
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
        output_dir,
        num_copies=5,
        file_format="shapefile",
        total_points=50000,
        primary_clusters=2,
        secondary_clusters=2,
        cluster_domain="regions",
        cluster_intensity_min_pct=0.0,
        cluster_intensity_max_pct=70.0,
        base_seed=42,
    ):
        """Create clustered point datasets using shared polygon allocations."""
        methods = ["random", "grid", "poisson", "spectral"]
        samplers = {
            "random": self._random_points_in_polygon,
            "grid": self._grid_points_in_polygon,
            "poisson": self._poisson_points_in_polygon,
            "spectral": self._spectral_points_in_polygon,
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

            truth = {
                "map_id": i,
                "base_seed": base_seed,
                "seed": seed,
                "total_points": int(total_points),
                "cluster_intensity_pct": round(cluster_intensity_pct, 3),
                "primary_clusters": int(primary_clusters),
                "secondary_clusters": int(secondary_clusters),
                "cluster_domain": cluster_domain,
                "clusters": [
                    {
                        "cluster_id": c["cluster_id"],
                        "level": c["level"],
                        "poly_id": c["poly_id"],
                        "center_x": c["center_x"],
                        "center_y": c["center_y"],
                        "sigma": c["sigma"],
                        "strength": c["strength"],
                    }
                    for c in clusters
                ],
            }
            truth_path = os.path.join(output_dir, f"{i}_truth.json")
            with open(truth_path, "w", encoding="utf-8") as f:
                json.dump(truth, f, indent=2)
            print(f"wrote {truth_path}")

            for method_idx, method in enumerate(methods):
                sampler = samplers[method]
                pts = []

                if cluster_domain == "map":
                    map_geom = g.geometry.union_all()
                    clustered_quota = int(round(total_points * cluster_intensity))
                    background_quota = int(total_points - clustered_quota)

                    clustered_pts = self._sample_clustered_points_in_geometry(
                        map_geom,
                        clusters,
                        clustered_quota,
                        seed=seed + (method_idx * 10000),
                    )
                    # Poisson is expensive at large n over full-map geometry;
                    # keep map-wide runs responsive with a uniform fallback.
                    if method == "poisson":
                        background_pts = self._random_points_in_polygon(
                            map_geom,
                            background_quota,
                            seed=seed + (method_idx * 10000) + 777,
                        )
                    else:
                        background_pts = sampler(
                            map_geom,
                            background_quota,
                            seed=seed + (method_idx * 10000) + 777,
                        )

                    all_points = clustered_pts + background_pts
                    rng = np.random.default_rng(seed + method_idx)
                    if len(all_points) > total_points:
                        keep = rng.choice(np.arange(len(all_points)), size=total_points, replace=False)
                        all_points = [all_points[int(k)] for k in keep]
                    elif len(all_points) < total_points:
                        all_points.extend(
                            self._random_points_in_polygon(
                                map_geom,
                                total_points - len(all_points),
                                seed=seed + (method_idx * 10000) + 999,
                            )
                        )

                    pts = self._attach_poly_ids(all_points, g)

                else:
                    for idx, row in g.iterrows():
                        count = int(counts_per_poly[idx])
                        if count <= 0:
                            continue

                        poly = row.geometry
                        samples = sampler(poly, count, seed=seed + (method_idx * 10000) + idx)

                        if len(samples) < count:
                            fallback = self._random_points_in_polygon(
                                poly,
                                count - len(samples),
                                seed=seed + (method_idx * 10000) + idx + 999,
                            )
                            samples.extend(fallback)

                        if len(samples) < count:
                            samples.extend([poly.representative_point()] * (count - len(samples)))
                        elif len(samples) > count:
                            samples = samples[:count]

                        for pt in samples:
                            pts.append({"geometry": pt, "poly_id": int(idx)})

                if len(pts) > total_points:
                    rng = np.random.default_rng(seed + method_idx)
                    keep = rng.choice(np.arange(len(pts)), size=total_points, replace=False)
                    pts = [pts[int(k)] for k in keep]
                elif len(pts) < total_points:
                    rng = np.random.default_rng(seed + method_idx)
                    deficit = total_points - len(pts)
                    if cluster_domain == "map":
                        map_geom = g.geometry.union_all()
                        extra_points = self._random_points_in_polygon(
                            map_geom,
                            deficit,
                            seed=int(rng.integers(0, 1_000_000_000)),
                        )
                        pts.extend(self._attach_poly_ids(extra_points, g))
                    else:
                        pick_idx = rng.choice(np.arange(len(g)), size=deficit, replace=True)
                        for idx in pick_idx:
                            poly = g.iloc[int(idx)].geometry
                            extra = self._random_points_in_polygon(poly, 1, seed=int(rng.integers(0, 1_000_000_000)))
                            if extra:
                                pts.append({"geometry": extra[0], "poly_id": int(idx)})
                            else:
                                pts.append({"geometry": poly.representative_point(), "poly_id": int(idx)})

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
