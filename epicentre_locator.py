import os
import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter, label, center_of_mass

# Parameters
RADIUS = 50  # px (square window)
MIN_DIST = 100  # Minimum distance between epicentres in px


def find_epicentres(img_arr, radius=RADIUS, n=2, min_dist=MIN_DIST):
    # Convert to grayscale if needed
    if img_arr.ndim == 3:
        img_arr = img_arr.mean(axis=2)
    # Invert if white dots on black background
    if img_arr.max() > 128:
        img_arr = 255 - img_arr
    # Local max filter
    max_filt = maximum_filter(img_arr, size=radius, mode='constant')
    peaks = (img_arr == max_filt)
    # Remove low values (background)
    threshold = np.percentile(img_arr, 99)  # Only consider top 1% as possible peaks
    peaks &= (img_arr >= threshold)
    # Label connected regions
    labeled, num = label(peaks)
    if num == 0:
        return []
    # Find centers of mass (epicentres)
    centers = center_of_mass(img_arr, labeled, range(1, num+1))
    # Sort by local sum in window
    scores = []
    for c in centers:
        x, y = int(round(c[0])), int(round(c[1]))
        x0, x1 = max(0, x-radius//2), min(img_arr.shape[0], x+radius//2)
        y0, y1 = max(0, y-radius//2), min(img_arr.shape[1], y+radius//2)
        local_sum = img_arr[x0:x1, y0:y1].sum()
        scores.append((local_sum, (y, x)))  # (col, row)
    scores.sort(reverse=True)
    # Enforce minimum distance between epicentres
    selected = []
    for _, coord in scores:
        if not selected:
            selected.append(coord)
        else:
            too_close = False
            for prev in selected:
                dist = np.sqrt((coord[0] - prev[0])**2 + (coord[1] - prev[1])**2)
                if dist < min_dist:
                    too_close = True
                    break
            if not too_close:
                selected.append(coord)
        if len(selected) == n:
            break
    return selected


def process_directory(png_dir, output_csv, min_dist=MIN_DIST):
    results = []
    for fname in os.listdir(png_dir):
        if not fname.lower().endswith('.png'):
            continue
        path = os.path.join(png_dir, fname)
        img = Image.open(path).convert('L')
        arr = np.array(img)
        epicentres = find_epicentres(arr, min_dist=min_dist)
        row = {'file': fname}
        for i, (x, y) in enumerate(epicentres):
            row[f'epicentre_{i+1}_x'] = x
            row[f'epicentre_{i+1}_y'] = y
        results.append(row)
    import pandas as pd
    pd.DataFrame(results).to_csv(output_csv, index=False)
    print(f"Saved: {output_csv}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Find two highest-density epicentres in PNGs.")
    parser.add_argument('png_dir', help='Directory of PNG files')
    parser.add_argument('--output', default='epicentres.csv', help='Output CSV file')
    parser.add_argument('--min-dist', type=int, default=MIN_DIST, help='Minimum distance between epicentres in px (default: 100)')
    args = parser.parse_args()
    process_directory(args.png_dir, args.output, min_dist=args.min_dist)
