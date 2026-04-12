from pathlib import Path
import argparse

from PIL import Image


def crop_pngs_in_directory(directory: Path) -> None:
    png_files = sorted(directory.glob("*.png"))
    if not png_files:
        print(f"No PNG files found in: {directory}")
        return

    for png_path in png_files:
        with Image.open(png_path) as img:
            width, height = img.size

            left_crop = 135
            right_crop = 390
            min_required_width = left_crop + right_crop + 1

            if width < min_required_width:
                print(
                    f"Skipped {png_path.name}: width {width}px is too small "
                    f"for {left_crop}px left and {right_crop}px right crop"
                )
                continue

            cropped = img.crop((left_crop, 0, width - right_crop, height))

            output_name = f"{png_path.stem}(1).png"
            output_path = png_path.with_name(output_name)
            cropped.save(output_path, format="PNG")
            print(f"Saved: {output_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Crop all PNG files in a directory by removing 100px from the left "
            "and 350px from the right, then save as NAME(1).png"
        )
    )
    parser.add_argument(
        "directory",
        help="Directory containing PNG files",
    )
    args = parser.parse_args()

    target_dir = Path(args.directory).expanduser().resolve()
    if not target_dir.exists() or not target_dir.is_dir():
        raise FileNotFoundError(f"Directory not found: {target_dir}")

    crop_pngs_in_directory(target_dir)


if __name__ == "__main__":
    main()
