import argparse
import secrets

from data_generator_US2_improved_algo import SyntheticDataGenerator
from map_generator import FictionalMapGenerator


class DataSynthUS2Application:
    """Orchestrates map creation and synthetic data generation for the US2 generator."""

    def __init__(self):
        self.data_generator = SyntheticDataGenerator()
        self.map_generator = FictionalMapGenerator()

    def build_parser(self):
        parser = argparse.ArgumentParser(
            description="Generate synthetic geospatial datasets using the US2 improved generator."
        )
        parser.add_argument("shapefile", help="path to the base shapefile (e.g. Sheffield boundary)")
        parser.add_argument(
            "output_dir",
            nargs="?",
            default="output_US2",
            help="directory where synthetic datasets should be written (default: output_US2)",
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
            help="whether to create attribute polygons or point datasets",
        )
        parser.add_argument(
            "--format",
            choices=["shapefile", "geojson", "both"],
            default="shapefile",
            help="output file format: shapefile, geojson, or both",
        )
        parser.add_argument(
            "--methods",
            nargs="+",
            choices=["random", "grid", "poisson", "spectral", "hybrid"],
            default=["random", "grid", "poisson", "spectral", "hybrid"],
            help="point generation methods to create (default: all methods)",
        )
        parser.add_argument(
            "--total-points",
            type=int,
            default=20000,
            help="total number of points per output file when --mode=points (default 50000)",
        )
        parser.add_argument(
            "--primary-clusters",
            type=int,
            default=2,
            help="number of primary ground-truth clusters per map (default 2)",
        )
        parser.add_argument(
            "--secondary-clusters",
            type=int,
            default=2,
            help="number of secondary ground-truth clusters per map (default 2)",
        )
        parser.add_argument(
            "--cluster-domain",
            choices=["regions", "map"],
            default="map",
            help="where clusters are generated: per-region allocation or map-wide hotspots (default: map)",
        )
        parser.add_argument(
            "--cluster-intensity-min",
            type=float,
            default=0.0,
            help="minimum clustering intensity percentage (0 means near-even spread)",
        )
        parser.add_argument(
            "--cluster-intensity-max",
            type=float,
            default=70.0,
            help="maximum clustering intensity percentage (70 means strong clustering)",
        )
        parser.add_argument(
            "--hybrid-max-deviation",
            type=float,
            default=None,
            help=(
                "maximum per-point displacement for hybrid method from its true sampled position "
                "(map units; default is auto from spacing)"
            ),
        )
        parser.add_argument(
            "--seed",
            type=int,
            default=42,
            help="base seed for deterministic generation (default 42)",
        )
        parser.add_argument(
            "--random-seed",
            action="store_true",
            help="use a random base seed each run (overrides --seed)",
        )
        parser.add_argument(
            "--fictional-map",
            action="store_true",
            help="generate a fictional map polygon file in output_dir and use it as the data source",
        )
        parser.add_argument(
            "--fictional-map-only",
            action="store_true",
            help="generate only the fictional map file and exit",
        )
        parser.add_argument(
            "--fictional-map-name",
            default="fictional_counties",
            help="base filename for the fictional map (default fictional_counties)",
        )
        parser.add_argument(
            "--fictional-rows",
            type=int,
            default=6,
            help="rows in the fictional map lattice before coastline masking (default 6)",
        )
        parser.add_argument(
            "--fictional-cols",
            type=int,
            default=8,
            help="columns in the fictional map lattice before coastline masking (default 8)",
        )
        parser.add_argument(
            "--fictional-seed",
            type=int,
            default=None,
            help="seed for fictional map generation (defaults to run seed)",
        )
        return parser

    def run(self, args):
        if args.random_seed:
            run_seed = secrets.randbelow(2_147_483_647) + 1
        else:
            run_seed = int(args.seed)

        print(f"using base seed: {run_seed}")

        shapefile_path = args.shapefile
        if args.fictional_map:
            map_seed = run_seed if args.fictional_seed is None else int(args.fictional_seed)
            shapefile_path = self.map_generator.create_map(
                output_dir=args.output_dir,
                map_name=args.fictional_map_name,
                rows=args.fictional_rows,
                cols=args.fictional_cols,
                seed=map_seed,
                file_format=args.format,
            )
            if args.fictional_map_only:
                return

        if not shapefile_path:
            raise ValueError("shapefile is required unless --fictional-map is enabled")

        if args.mode == "polygons":
            self.data_generator.create_synthetic_datasets(
                shapefile_path,
                args.output_dir,
                args.copies,
                args.format,
                base_seed=run_seed,
            )
        else:
            self.data_generator.create_point_datasets(
                shapefile_path,
                args.output_dir,
                num_copies=args.copies,
                file_format=args.format,
                total_points=args.total_points,
                primary_clusters=args.primary_clusters,
                secondary_clusters=args.secondary_clusters,
                cluster_domain=args.cluster_domain,
                cluster_intensity_min_pct=args.cluster_intensity_min,
                cluster_intensity_max_pct=args.cluster_intensity_max,
                hybrid_max_deviation=args.hybrid_max_deviation,
                methods=args.methods,
                base_seed=run_seed,
            )


def main():
    app = DataSynthUS2Application()
    parser = app.build_parser()
    args = parser.parse_args()
    app.run(args)


if __name__ == "__main__":
    main()
