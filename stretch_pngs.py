#!/usr/bin/env python3
"""
PNG Stretcher: Resize a group of PNGs to a target resolution without whitespace.

Stretches images to fill the target dimensions without letterboxing or pillarboxing.
Useful for standardizing PNG dimensions while maximizing content.

Usage:
    python stretch_pngs.py input_dir output_dir --width 1024 --height 768
    python stretch_pngs.py input_dir --width 1024 --height 768 --inplace
"""

import argparse
import sys
from pathlib import Path
import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed


def read_image(image_path):
    """
    Unicode-safe image reading using numpy.fromfile() + cv2.imdecode().
    Handles filenames with BOM characters and other non-ASCII encodings on Windows.
    """
    try:
        with open(image_path, 'rb') as f:
            file_bytes = np.fromfile(f, dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img is None:
            return None
        return img
    except Exception as e:
        print(f"Error reading {image_path}: {e}", file=sys.stderr)
        return None


def write_image(image_path, img):
    """Write image to file, creating parent directory if needed."""
    image_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(image_path), img):
        raise RuntimeError(f"Failed to write {image_path}")


def stretch_image(img, width, height, interpolation=cv2.INTER_LINEAR):
    """
    Stretch image to target dimensions without whitespace.
    Simply resizes to exact target dimensions (no letterboxing).
    
    Args:
        img: Input image
        width: Target width
        height: Target height
        interpolation: OpenCV interpolation method
    
    Returns:
        Stretched image
    """
    if img is None:
        return None
    
    # Resize directly to target dimensions (stretches to fill)
    stretched = cv2.resize(img, (width, height), interpolation=interpolation)
    return stretched


def process_image(input_path, output_path, width, height, interpolation):
    """Process single image."""
    try:
        img = read_image(input_path)
        if img is None:
            return input_path.name, False, "Could not read image"
        
        stretched = stretch_image(img, width, height, interpolation)
        if stretched is None:
            return input_path.name, False, "Could not stretch image"
        
        write_image(output_path, stretched)
        return input_path.name, True, "OK"
    except Exception as e:
        return input_path.name, False, str(e)


def stretch_pngs(
    input_dir,
    output_dir=None,
    width=1024,
    height=768,
    inplace=False,
    interpolation_method="linear",
    num_workers=4
):
    """
    Stretch all PNG files in input_dir to target resolution.
    
    Args:
        input_dir: Directory containing PNG files
        output_dir: Output directory (if None and not inplace, uses input_dir + "_stretched")
        width: Target width in pixels
        height: Target height in pixels
        inplace: If True, overwrite input files instead of writing to output_dir
        interpolation_method: "linear", "cubic", "nearest"
        num_workers: Number of parallel workers
    """
    input_path = Path(input_dir)
    if not input_path.exists():
        print(f"Error: Input directory does not exist: {input_path}", file=sys.stderr)
        return False
    
    # Collect PNG files
    png_files = sorted(input_path.glob("*.png"))
    if not png_files:
        print(f"Warning: No PNG files found in {input_path}", file=sys.stderr)
        return True
    
    # Set up output directory
    if inplace:
        output_path = input_path
    else:
        if output_dir is None:
            output_path = input_path.parent / f"{input_path.name}_stretched"
        else:
            output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
    
    # Map interpolation method
    interp_map = {
        "linear": cv2.INTER_LINEAR,
        "cubic": cv2.INTER_CUBIC,
        "nearest": cv2.INTER_NEAREST,
    }
    interpolation = interp_map.get(interpolation_method, cv2.INTER_LINEAR)
    
    print(f"Stretching {len(png_files)} PNG files to {width}x{height}...")
    if inplace:
        print(f"  Mode: In-place (overwriting input files)")
    else:
        print(f"  Output: {output_path}")
    print(f"  Interpolation: {interpolation_method}")
    print()
    
    # Process in parallel
    failed_files = []
    success_count = 0
    
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {}
        for input_file in png_files:
            output_file = output_path / input_file.name
            future = executor.submit(
                process_image,
                input_file,
                output_file,
                width,
                height,
                interpolation
            )
            futures[future] = input_file.name
        
        # Collect results
        for i, future in enumerate(as_completed(futures), 1):
            filename, success, message = future.result()
            if success:
                success_count += 1
                status = "✓"
            else:
                failed_files.append((filename, message))
                status = "✗"
            
            print(f"[{i:3d}/{len(png_files)}] {status} {filename}: {message}")
    
    print()
    print(f"Processed: {success_count}/{len(png_files)} successful")
    
    if failed_files:
        print(f"\nFailed files ({len(failed_files)}):")
        for filename, message in failed_files:
            print(f"  - {filename}: {message}")
        return False
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Stretch PNG files to a target resolution without whitespace.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Stretch all PNGs in a directory to 1024x768, save to output folder
  python stretch_pngs.py "path/to/pngs" "path/to/output" --width 1024 --height 768
  
  # Stretch in-place (overwrite original files)
  python stretch_pngs.py "path/to/pngs" --width 800 --height 600 --inplace
  
  # Use cubic interpolation for better quality
  python stretch_pngs.py "path/to/pngs" --width 2048 --height 2048 --interpolation cubic
        """
    )
    parser.add_argument(
        "input_dir",
        help="Directory containing PNG files to stretch"
    )
    parser.add_argument(
        "output_dir",
        nargs="?",
        default=None,
        help="Output directory (default: input_dir_stretched)"
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1024,
        help="Target width in pixels (default: 1024)"
    )
    parser.add_argument(
        "--height",
        type=int,
        default=768,
        help="Target height in pixels (default: 768)"
    )
    parser.add_argument(
        "--inplace",
        action="store_true",
        help="Overwrite input files instead of creating output directory"
    )
    parser.add_argument(
        "--interpolation",
        choices=["linear", "cubic", "nearest"],
        default="linear",
        help="Interpolation method (default: linear)"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel workers (default: 4)"
    )
    
    args = parser.parse_args()
    
    success = stretch_pngs(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        width=args.width,
        height=args.height,
        inplace=args.inplace,
        interpolation_method=args.interpolation,
        num_workers=args.workers
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
