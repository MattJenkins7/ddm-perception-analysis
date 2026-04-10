import argparse
import re
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build blue/black annotation heatmaps over base maps A1-D5."
    )
    parser.add_argument("input_dir", type=Path, help="Folder containing annotated PNG files")
    parser.add_argument("output_dir", type=Path, help="Folder for heatmap outputs")
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("../User Study 1/US1 Images"),
        help="Folder containing base map PNGs named A1.png through D5.png",
    )
    parser.add_argument(
        "--line-thickness",
        type=int,
        default=4,
        help="Fallback stroke thickness when a circle is not closed",
    )
    parser.add_argument(
        "--min-area",
        type=float,
        default=40.0,
        help="Minimum contour area to keep",
    )
    return parser.parse_args()


def ensure_same_size(img: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    h, w = target_shape
    if img.shape[:2] == (h, w):
        return img
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)


def color_masks_hsv(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Black marker strokes.
    black = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 80, 80]))

    # Blue/green marker strokes.
    blue = cv2.inRange(hsv, np.array([90, 70, 50]), np.array([140, 255, 255]))
    green = cv2.inRange(hsv, np.array([35, 50, 40]), np.array([89, 255, 255]))
    blue = cv2.bitwise_or(blue, green)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    black = cv2.morphologyEx(black, cv2.MORPH_OPEN, kernel)
    blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, kernel)

    return black, blue, hsv[:, :, 2]


def contour_fill_or_stroke(
    binary_mask: np.ndarray,
    line_thickness: int,
    min_area: float,
) -> np.ndarray:
    out = np.zeros_like(binary_mask)
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        perimeter = cv2.arcLength(contour, True)
        circularity = (4.0 * np.pi * area / (perimeter * perimeter)) if perimeter > 0 else 0.0

        # If likely enclosed shape, fill it; otherwise preserve stroke-like shape.
        if circularity > 0.2:
            cv2.drawContours(out, [contour], -1, 255, thickness=cv2.FILLED)
        else:
            cv2.drawContours(out, [contour], -1, 255, thickness=line_thickness)

    return out


def normalize_heat(accum: np.ndarray) -> np.ndarray:
    if np.max(accum) <= 0:
        return np.zeros_like(accum, dtype=np.uint8)
    norm = accum.astype(np.float32) / np.max(accum)
    return np.clip(norm * 255.0, 0, 255).astype(np.uint8)


def save_heatmap_png(accum: np.ndarray, out_path: Path) -> None:
    gray = normalize_heat(accum)
    color = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    cv2.imwrite(str(out_path), color)


def overlay_heatmap(base_bgr: np.ndarray, accum: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    heat_gray = normalize_heat(accum)
    heat_color = cv2.applyColorMap(heat_gray, cv2.COLORMAP_TURBO)
    return cv2.addWeighted(base_bgr, 1.0 - alpha, heat_color, alpha, 0.0)


def group_key(stem: str) -> str | None:
    for token in re.split(r"[^A-Za-z0-9]+", stem):
        t = token.upper()
        if re.fullmatch(r"[A-D][1-5]", t):
            return t

    fallback = re.search(r"([A-D][1-5])", stem, flags=re.IGNORECASE)
    if fallback:
        return fallback.group(1).upper()
    return None


def find_base_image(base_dir: Path, key: str) -> Path | None:
    candidate = base_dir / f"{key}.png"
    if candidate.exists():
        return candidate

    for p in base_dir.glob("*.png"):
        if p.stem.upper() == key:
            return p
    return None


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.base_dir.exists():
        raise SystemExit(f"Base map directory not found: {args.base_dir}")

    pngs = sorted(args.input_dir.glob("*.png"))
    if not pngs:
        raise SystemExit(f"No PNG files found in: {args.input_dir}")

    groups: dict[str, list[Path]] = {}
    for img_path in pngs:
        key = group_key(img_path.stem)
        if key is None:
            continue
        groups.setdefault(key, []).append(img_path)

    if not groups:
        raise SystemExit("No map IDs A1-D5 found in input filenames.")

    summary_lines = ["map_id,base_image,n_images,black_pixels_sum,blue_pixels_sum"]

    for key, files in groups.items():
        base_path = find_base_image(args.base_dir, key)
        if base_path is None:
            print(f"[WARN] No base image found for {key} in {args.base_dir}")
            continue

        base = cv2.imread(str(base_path), cv2.IMREAD_COLOR)
        if base is None:
            print(f"[WARN] Failed to read base image for {key}: {base_path}")
            continue

        h, w = base.shape[:2]
        accum_black = np.zeros((h, w), dtype=np.float32)
        accum_blue = np.zeros((h, w), dtype=np.float32)
        used_images = 0

        for f in files:
            bgr = cv2.imread(str(f), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            bgr = ensure_same_size(bgr, (h, w))

            black_mask, blue_mask, _ = color_masks_hsv(bgr)
            black_filled = contour_fill_or_stroke(black_mask, args.line_thickness, args.min_area)
            blue_filled = contour_fill_or_stroke(blue_mask, args.line_thickness, args.min_area)

            accum_black += (black_filled > 0).astype(np.float32)
            accum_blue += (blue_filled > 0).astype(np.float32)
            used_images += 1

        group_dir = args.output_dir / key
        group_dir.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(group_dir / "base_map.png"), base)
        save_heatmap_png(accum_black, group_dir / "black_heatmap.png")
        save_heatmap_png(accum_blue, group_dir / "blue_heatmap.png")
        cv2.imwrite(str(group_dir / "black_overlay_on_base.png"), overlay_heatmap(base, accum_black))
        cv2.imwrite(str(group_dir / "blue_overlay_on_base.png"), overlay_heatmap(base, accum_blue))

        summary_lines.append(
            f"{key},{base_path.name},{used_images},{int(np.sum(accum_black))},{int(np.sum(accum_blue))}"
        )

    with open(args.output_dir / "summary.csv", "w", encoding="utf-8") as fp:
        fp.write("\n".join(summary_lines) + "\n")

    print(f"Processed {len(pngs)} images across {len(groups)} groups.")
    print(f"Outputs written to: {args.output_dir}")


if __name__ == "__main__":
    main()
