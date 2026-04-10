#!/usr/bin/env python3
"""
Analyse annotated PNG guesses against known primary/secondary epicentres.

Scoring criteria per image:
1) Primary cluster guess distance from primary epicentre.
2) Secondary cluster guess distance from secondary epicentre.
3) Whether more than one secondary cluster was marked.

Usage example:
python ddm-perception-analysis/analyse_png_guesses.py \
  "User Study 1/US1 Images/A1.png" \
  "User Study 1/PNG_Results" \
  --primary 640 380 \
  --secondary 920 520

Batch example:
python ddm-perception-analysis/analyse_png_guesses.py \
    --batch-results-root "User Study 1/Result_Eval" \
    --maps-dir "User Study 1/US1 Images" \
    --coords-csv "User Study 1/map_epicentres.csv"
"""

from __future__ import annotations

import argparse
import csv
import math
from io import StringIO
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyse guessed cluster locations from annotated PNG files."
    )
    parser.add_argument("reference_png", type=Path, nargs="?", default=None, help="Reference/base PNG path")
    parser.add_argument(
        "results_dir",
        type=Path,
        nargs="?",
        default=None,
        help="Directory of annotated PNG results",
    )
    parser.add_argument(
        "--primary",
        type=int,
        nargs=2,
        metavar=("X", "Y"),
        required=False,
        help="Primary cluster epicentre pixel coordinates",
    )
    parser.add_argument(
        "--secondary",
        type=int,
        nargs=2,
        metavar=("X", "Y"),
        required=False,
        help="Secondary cluster epicentre pixel coordinates",
    )
    parser.add_argument(
        "--primary-threshold",
        type=float,
        default=120.0,
        help="Maximum distance in pixels for primary guess to count as correct",
    )
    parser.add_argument(
        "--secondary-threshold",
        type=float,
        default=120.0,
        help="Maximum distance in pixels for secondary guess to count as correct",
    )
    parser.add_argument(
        "--min-area",
        type=float,
        default=40.0,
        help="Minimum contour area retained as a meaningful marked region",
    )
    parser.add_argument(
        "--line-thickness",
        type=int,
        default=4,
        help="Fallback stroke thickness if a contour is not closed",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional output CSV path. Default: <results_dir>/guess_analysis.csv",
    )
    parser.add_argument(
        "--batch-results-root",
        type=Path,
        default=None,
        help="Batch mode: root directory whose subfolders are map result folders (e.g. A1, A2...)",
    )
    parser.add_argument(
        "--maps-dir",
        type=Path,
        default=None,
        help="Batch mode: directory containing base map PNGs (e.g. A1.png ... D5.png)",
    )
    parser.add_argument(
        "--coords-csv",
        type=Path,
        default=None,
        help=(
            "Batch mode: CSV with columns map_id,primary_x,primary_y,secondary_x,secondary_y"
        ),
    )
    parser.add_argument(
        "--batch-output-dir",
        type=Path,
        default=None,
        help="Batch mode: output directory for per-map CSVs and summary CSV",
    )
    parser.add_argument(
        "--batch-in-place",
        action="store_true",
        help="Batch mode: write each map CSV inside that map subdirectory",
    )
    return parser.parse_args()


def map_key(name: str) -> str:
    return name.strip().upper()


def load_coords_table(csv_path: Path) -> dict[str, tuple[tuple[float, float], tuple[float, float]]]:
    if not csv_path.exists():
        raise SystemExit(f"Coordinates CSV not found: {csv_path}")

    out: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
    required = {"map_id", "primary_x", "primary_y", "secondary_x", "secondary_y"}

    def parse_csv_text(text: str) -> None:
        reader = csv.DictReader(StringIO(text))
        if not reader.fieldnames or not required.issubset({name.strip().lower() for name in reader.fieldnames}):
            raise ValueError

        field_lookup = {name.strip().lower(): name for name in reader.fieldnames}
        for row in reader:
            key = map_key(row[field_lookup["map_id"]])
            out[key] = (
                (float(row[field_lookup["primary_x"]]), float(row[field_lookup["primary_y"]])),
                (float(row[field_lookup["secondary_x"]]), float(row[field_lookup["secondary_y"]])),
            )

    raw = csv_path.read_bytes()
    if raw.startswith(b"PK"):
        try:
            import openpyxl  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            raise SystemExit(
                "Coordinates file looks like an Excel workbook. Install openpyxl or save it as a real CSV."
            ) from exc

        workbook = openpyxl.load_workbook(csv_path, data_only=True, read_only=True)
        sheet = workbook.active
        rows = list(sheet.iter_rows(values_only=True))
        if not rows:
            raise SystemExit(f"Coordinates file is empty: {csv_path}")
        headers = [str(value).strip().lower() if value is not None else "" for value in rows[0]]
        if not required.issubset(set(headers)):
            raise SystemExit(
                "coords CSV/XLSX must contain columns: map_id,primary_x,primary_y,secondary_x,secondary_y"
            )
        index_lookup = {name: headers.index(name) for name in required}
        for row in rows[1:]:
            if row is None or all(value is None for value in row):
                continue
            key = map_key(str(row[index_lookup["map_id"]]))
            out[key] = (
                (float(row[index_lookup["primary_x"]]), float(row[index_lookup["primary_y"]])),
                (float(row[index_lookup["secondary_x"]]), float(row[index_lookup["secondary_y"]])),
            )
        return out

    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            parse_csv_text(raw.decode(encoding))
            return out
        except UnicodeDecodeError:
            continue
        except ValueError:
            continue

    raise SystemExit(
        "Could not read coordinates file as UTF-8/Windows text or Excel workbook. Save it as a normal CSV."
    )

    return out


def ensure_same_size(img: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    h, w = target_shape
    if img.shape[:2] == (h, w):
        return img
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)


def read_image(path: Path) -> np.ndarray | None:
    """Read image robustly on Windows for non-ASCII/BOM paths."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def color_masks_hsv(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Black strokes (primary cluster guesses).
    black = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 80, 80]))

    # Blue/green strokes (secondary cluster guesses).
    blue = cv2.inRange(hsv, np.array([90, 70, 50]), np.array([140, 255, 255]))
    green = cv2.inRange(hsv, np.array([35, 50, 40]), np.array([89, 255, 255]))
    secondary = cv2.bitwise_or(blue, green)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    black = cv2.morphologyEx(black, cv2.MORPH_OPEN, kernel)
    secondary = cv2.morphologyEx(secondary, cv2.MORPH_OPEN, kernel)
    return black, secondary


def contour_fill_or_stroke(mask: np.ndarray, line_thickness: int, min_area: float) -> np.ndarray:
    out = np.zeros_like(mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        perimeter = cv2.arcLength(contour, True)
        circularity = (4.0 * np.pi * area / (perimeter * perimeter)) if perimeter > 0 else 0.0

        if circularity > 0.2:
            cv2.drawContours(out, [contour], -1, 255, thickness=cv2.FILLED)
        else:
            cv2.drawContours(out, [contour], -1, 255, thickness=line_thickness)

    return out


def extract_components(mask: np.ndarray, min_area: float) -> list[tuple[float, float, float]]:
    """Return list of components as (area, cx, cy)."""
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    components: list[tuple[float, float, float]] = []

    for label in range(1, num_labels):
        area = float(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        cx, cy = centroids[label]
        components.append((area, float(cx), float(cy)))

    components.sort(key=lambda t: t[0], reverse=True)
    return components


def distance(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def analyse_one(
    image_path: Path,
    target_shape: tuple[int, int],
    primary_epicentre: tuple[float, float],
    secondary_epicentre: tuple[float, float],
    line_thickness: int,
    min_area: float,
    primary_threshold: float,
    secondary_threshold: float,
) -> dict[str, str | int | float | bool]:
    bgr = read_image(image_path)
    if bgr is None:
        return {
            "file": image_path.name,
            "status": "failed_to_read",
        }

    bgr = ensure_same_size(bgr, target_shape)
    black_mask, secondary_mask = color_masks_hsv(bgr)

    black_filled = contour_fill_or_stroke(black_mask, line_thickness, min_area)
    secondary_filled = contour_fill_or_stroke(secondary_mask, line_thickness, min_area)

    black_components = extract_components(black_filled, min_area)
    secondary_components = extract_components(secondary_filled, min_area)

    primary_found = len(black_components) > 0
    secondary_found = len(secondary_components) > 0

    primary_cx = primary_cy = float("nan")
    secondary_cx = secondary_cy = float("nan")

    if primary_found:
        _, primary_cx, primary_cy = black_components[0]
    if secondary_found:
        _, secondary_cx, secondary_cy = secondary_components[0]

    primary_distance = (
        distance((primary_cx, primary_cy), primary_epicentre) if primary_found else float("inf")
    )
    secondary_distance = (
        distance((secondary_cx, secondary_cy), secondary_epicentre) if secondary_found else float("inf")
    )

    primary_correct = primary_found and (primary_distance <= primary_threshold)
    secondary_correct = secondary_found and (secondary_distance <= secondary_threshold)
    false_multi_secondary = len(secondary_components) > 1

    overall_correct = primary_correct and secondary_correct and (not false_multi_secondary)

    return {
        "file": image_path.name,
        "status": "ok",
        "primary_found": primary_found,
        "secondary_found": secondary_found,
        "primary_guess_x": primary_cx,
        "primary_guess_y": primary_cy,
        "secondary_guess_x": secondary_cx,
        "secondary_guess_y": secondary_cy,
        "primary_distance_px": primary_distance,
        "secondary_distance_px": secondary_distance,
        "primary_correct": primary_correct,
        "secondary_correct": secondary_correct,
        "secondary_cluster_count": len(secondary_components),
        "false_multiple_secondary": false_multi_secondary,
        "overall_correct": overall_correct,
    }


def analyse_directory(
    reference_png: Path,
    results_dir: Path,
    primary_epicentre: tuple[float, float],
    secondary_epicentre: tuple[float, float],
    line_thickness: int,
    min_area: float,
    primary_threshold: float,
    secondary_threshold: float,
    output_csv: Path,
) -> dict[str, int | Path]:
    if not reference_png.exists():
        raise SystemExit(f"Reference PNG not found: {reference_png}")
    if not results_dir.exists():
        raise SystemExit(f"Results directory not found: {results_dir}")

    ref = read_image(reference_png)
    if ref is None:
        raise SystemExit(f"Failed to read reference image: {reference_png}")

    target_shape = ref.shape[:2]
    png_files = sorted(results_dir.rglob("*.png"))
    if not png_files:
        raise SystemExit(f"No PNG files found in: {results_dir}")

    rows: list[dict[str, str | int | float | bool]] = []
    for img_path in png_files:
        rows.append(
            analyse_one(
                image_path=img_path,
                target_shape=target_shape,
                primary_epicentre=primary_epicentre,
                secondary_epicentre=secondary_epicentre,
                line_thickness=line_thickness,
                min_area=min_area,
                primary_threshold=primary_threshold,
                secondary_threshold=secondary_threshold,
            )
        )

    fieldnames = [
        "file",
        "status",
        "primary_found",
        "secondary_found",
        "primary_guess_x",
        "primary_guess_y",
        "secondary_guess_x",
        "secondary_guess_y",
        "primary_distance_px",
        "secondary_distance_px",
        "primary_correct",
        "secondary_correct",
        "secondary_cluster_count",
        "false_multiple_secondary",
        "overall_correct",
    ]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    valid_rows = [r for r in rows if r.get("status") == "ok"]
    n = len(valid_rows)
    overall_correct = sum(1 for r in valid_rows if bool(r.get("overall_correct")))
    primary_correct = sum(1 for r in valid_rows if bool(r.get("primary_correct")))
    secondary_correct = sum(1 for r in valid_rows if bool(r.get("secondary_correct")))
    false_multi = sum(1 for r in valid_rows if bool(r.get("false_multiple_secondary")))

    return {
        "analysed": len(rows),
        "readable": n,
        "primary_correct": primary_correct,
        "secondary_correct": secondary_correct,
        "false_multiple_secondary": false_multi,
        "overall_correct": overall_correct,
        "output_csv": output_csv,
    }


def run_batch(args: argparse.Namespace) -> None:
    if args.batch_results_root is None or args.maps_dir is None or args.coords_csv is None:
        raise SystemExit(
            "Batch mode requires: --batch-results-root, --maps-dir, --coords-csv"
        )

    if not args.batch_results_root.exists():
        raise SystemExit(f"Batch results root not found: {args.batch_results_root}")
    if not args.maps_dir.exists():
        raise SystemExit(f"Maps directory not found: {args.maps_dir}")

    coords = load_coords_table(args.coords_csv)
    batch_output_dir = args.batch_output_dir or (args.batch_results_root / "analysis_all")
    batch_output_dir.mkdir(parents=True, exist_ok=True)

    subdirs = sorted(
        [p for p in args.batch_results_root.iterdir() if p.is_dir() and map_key(p.name) in coords]
    )
    if not subdirs:
        raise SystemExit(f"No subdirectories found in: {args.batch_results_root}")

    summary_rows: list[dict[str, str | int]] = []
    all_results_rows: list[dict[str, str]] = []
    all_results_fieldnames: list[str] | None = None

    for subdir in subdirs:
        key = map_key(subdir.name)
        reference_png = args.maps_dir / f"{key}.png"
        if not reference_png.exists():
            print(f"[SKIP] Missing base image for {key}: {reference_png}")
            continue

        primary_epicentre, secondary_epicentre = coords[key]
        if args.batch_in_place:
            per_map_csv = subdir / f"{key}_guess_analysis.csv"
        else:
            per_map_csv = batch_output_dir / f"{key}_guess_analysis.csv"

        try:
            result = analyse_directory(
                reference_png=reference_png,
                results_dir=subdir,
                primary_epicentre=primary_epicentre,
                secondary_epicentre=secondary_epicentre,
                line_thickness=args.line_thickness,
                min_area=args.min_area,
                primary_threshold=args.primary_threshold,
                secondary_threshold=args.secondary_threshold,
                output_csv=per_map_csv,
            )
        except SystemExit as exc:
            print(f"[SKIP] {key}: {exc}")
            continue

        summary_rows.append(
            {
                "map_id": key,
                "analysed": int(result["analysed"]),
                "readable": int(result["readable"]),
                "primary_correct": int(result["primary_correct"]),
                "secondary_correct": int(result["secondary_correct"]),
                "false_multiple_secondary": int(result["false_multiple_secondary"]),
                "overall_correct": int(result["overall_correct"]),
                "output_csv": str(result["output_csv"]),
            }
        )

        with per_map_csv.open("r", newline="", encoding="utf-8") as fp:
            reader = csv.DictReader(fp)
            if not reader.fieldnames:
                raise SystemExit(f"Per-map CSV has no header: {per_map_csv}")

            if all_results_fieldnames is None:
                all_results_fieldnames = ["map_id", *reader.fieldnames]

            for row in reader:
                combined_row = {"map_id": key}
                combined_row.update({name: row.get(name, "") for name in reader.fieldnames})
                all_results_rows.append(combined_row)

        print(
            f"[{key}] Analysed {result['analysed']} ({result['readable']} readable), "
            f"overall {result['overall_correct']}/{result['readable']}"
        )

    if not summary_rows:
        raise SystemExit("No subdirectories were processed in batch mode.")

    if all_results_fieldnames is None:
        raise SystemExit("No per-map result rows were available to concatenate.")

    summary_csv = batch_output_dir / "batch_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=[
                "map_id",
                "analysed",
                "readable",
                "primary_correct",
                "secondary_correct",
                "false_multiple_secondary",
                "overall_correct",
                "output_csv",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    all_results_csv = batch_output_dir / "all_results.csv"
    with all_results_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=all_results_fieldnames)
        writer.writeheader()
        writer.writerows(all_results_rows)

    print(f"Batch summary written to: {summary_csv}")
    print(f"Concatenated results written to: {all_results_csv}")


def main() -> None:
    args = parse_args()

    if args.batch_results_root or args.maps_dir or args.coords_csv:
        run_batch(args)
        return

    if args.reference_png is None or args.results_dir is None:
        raise SystemExit(
            "Single-run mode requires positional arguments: reference_png results_dir"
        )
    if args.primary is None or args.secondary is None:
        raise SystemExit("Single-run mode requires: --primary X Y --secondary X Y")

    primary_epicentre = (float(args.primary[0]), float(args.primary[1]))
    secondary_epicentre = (float(args.secondary[0]), float(args.secondary[1]))
    output_csv = args.output_csv or (args.results_dir / "guess_analysis.csv")
    result = analyse_directory(
        reference_png=args.reference_png,
        results_dir=args.results_dir,
        primary_epicentre=primary_epicentre,
        secondary_epicentre=secondary_epicentre,
        line_thickness=args.line_thickness,
        min_area=args.min_area,
        primary_threshold=args.primary_threshold,
        secondary_threshold=args.secondary_threshold,
        output_csv=output_csv,
    )

    n = int(result["readable"])
    print(f"Analysed {result['analysed']} PNG files ({n} readable).")
    print(f"Primary correct: {result['primary_correct']}/{n}")
    print(f"Secondary correct: {result['secondary_correct']}/{n}")
    print(f"False multiple secondary: {result['false_multiple_secondary']}/{n}")
    print(f"Overall correct: {result['overall_correct']}/{n}")
    print(f"CSV written to: {result['output_csv']}")


if __name__ == "__main__":
    main()
