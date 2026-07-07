#!/usr/bin/env python3
"""
Vertical Line Profile Analyzer  (step-by-step, with visual output)
--------------------------------------------------------------------
WHAT THIS DOES (in order):
  1. Load the ORIGINAL image.
  2. Run Hough Line Detection to find the vertical line (your tuned params).
     -> If no line is found, it prints "No vertical line detected" and stops.
     -> If found, the line is drawn on a SEPARATE copy of the image, only
        for you to visually confirm it. It never touches the real pixels
        used for the math below.
  3. Crop the ROI strip: center_x - 10  to  center_x + 10  (21 px wide),
     taken from the ORIGINAL grayscale image (untouched pixels).
  4. Print how many rows (height) are in that strip.
  5. Sum pixel values across the strip, for every row -> one signal.
  6. Compute 1st and 2nd order differences of that signal.
  7. Save an image + a plot for every remaining step, so you can inspect each stage.

All output files are saved into the folder set by OUTPUT_DIR below.
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# SETTINGS  (your tuned Hough parameters)
# ============================================================
IMAGE_PATH   = "your_image.png"     # <-- change this to your real image file
OUTPUT_DIR   = "output_steps"       # all step images/plots get saved here

CANNY_LOW    = 76
CANNY_HIGH   = 17                   # note: normally low < high; yours is reversed
RHO          = 2
THETA_DEG    = 29
HOUGH_THRESH = 80
MIN_LINE_LEN = 107
MAX_LINE_GAP = 29

STRIP_HALF_WIDTH = 10               # -10 to +10 pixels around center


# ============================================================
# STEP 1: Load original image
# ============================================================
def load_image(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Image not found: {path}")

    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"OpenCV could not read image (bad format?): {path}")

    print(f"[Step 1] Loaded image: {path}")
    print(f"          Size (H x W x Channels): {img.shape}")
    return img


# ============================================================
# STEP 2: Grayscale + Canny edges (internal only, nothing saved)
# ============================================================
def to_edges(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)
    return gray, edges


# ============================================================
# STEP 3: Hough line detection -> find the vertical line
#         (used ONLY for display of the detected line;
#          does not alter the real pixel data)
# ============================================================
def find_vertical_line(edges, img_shape):
    h, w = img_shape[:2]
    theta = THETA_DEG * np.pi / 180.0
    lines = cv2.HoughLinesP(edges, RHO, theta, HOUGH_THRESH,
                             minLineLength=MIN_LINE_LEN,
                             maxLineGap=MAX_LINE_GAP)

    if lines is None:
        print("[Step 3] No vertical line detected.")
        return None, None

    best_line = None
    best_verticality = -1
    for line in lines:
        x1, y1, x2, y2 = line[0]
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        verticality = dy - dx     # higher = more vertical
        if verticality > best_verticality:
            best_verticality = verticality
            best_line = (x1, y1, x2, y2)

    x1, y1, x2, y2 = best_line
    center_x = int(round((x1 + x2) / 2))
    # Keep center_x safely inside the image bounds
    center_x = max(0, min(w - 1, center_x))

    print(f"[Step 3] Detected vertical line: ({x1},{y1}) -> ({x2},{y2})")
    print(f"          Using center_x = {center_x}")
    return center_x, best_line


# ============================================================
# STEP 4: Crop the ROI strip from the ORIGINAL grayscale image
# ============================================================
def crop_strip(gray, center_x, half_width=STRIP_HALF_WIDTH):
    h, w = gray.shape[:2]
    x_start = max(0, center_x - half_width)
    x_end   = min(w, center_x + half_width + 1)   # +1 so +10 column is included

    strip = gray[:, x_start:x_end].copy()          # untouched real pixels
    print(f"[Step 4] Cropped ROI strip: columns [{x_start}:{x_end}] "
          f"(width = {strip.shape[1]} px)")
    print(f"          Number of rows in this strip: {strip.shape[0]}")
    return strip, x_start, x_end


# ============================================================
# STEP 5: Sum pixels across the strip, per row
# ============================================================
def row_sums_of_strip(strip):
    # Cast to signed 64-bit BEFORE summing. Without this, pixel values (uint8)
    # sum into an unsigned type, and np.diff() on unsigned numbers wraps
    # around to huge numbers (e.g. 18446744073709551605) instead of showing
    # a normal negative difference. This bug was caught during testing.
    row_sums = strip.astype(np.int64).sum(axis=1)
    print(f"[Step 5] Computed row sums. Total rows summed: {len(row_sums)}")
    return row_sums


# ============================================================
# STEP 6: 1st and 2nd order differences
# ============================================================
def order_differences(row_sums):
    diff1 = np.diff(row_sums, n=1)
    diff2 = np.diff(row_sums, n=2)
    print(f"[Step 6] Computed 1st order difference (length {len(diff1)}) "
          f"and 2nd order difference (length {len(diff2)}).")
    return diff1, diff2


# ============================================================
# SAVE HELPERS (for visual inspection of every step)
# ============================================================
def save_image(path, arr):
    cv2.imwrite(path, arr)
    print(f"          Saved: {path}")


def save_plot(path, data, title, xlabel="Row index (top to bottom)"):
    plt.figure(figsize=(8, 3))
    plt.plot(data)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f"          Saved: {path}")


# ============================================================
# MAIN
# ============================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Step 1: load
    img = load_image(IMAGE_PATH)
    save_image(os.path.join(OUTPUT_DIR, "01_original.png"), img)

    # Step 2: grayscale + edges (internal, not saved)
    gray, edges = to_edges(img)

    # Step 3: detect vertical line (display only)
    center_x, best_line = find_vertical_line(edges, img.shape)
    if center_x is None:
        print("\nNo vertical line detected. Stopping here — "
              "try adjusting the Hough parameters and re-run.")
        return

    display_img = img.copy()
    x1, y1, x2, y2 = best_line
    cv2.line(display_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
    save_image(os.path.join(OUTPUT_DIR, "02_detected_line_display_only.png"), display_img)

    # Step 4: crop ROI strip from the REAL (untouched) grayscale image
    strip, x_start, x_end = crop_strip(gray, center_x)
    save_image(os.path.join(OUTPUT_DIR, "03_roi_strip.png"), strip)

    # Step 5: row sums
    row_sums = row_sums_of_strip(strip)
    save_plot(os.path.join(OUTPUT_DIR, "04_row_sums.png"), row_sums,
              "Row sums (raw signal)")

    # Step 6: order differences
    diff1, diff2 = order_differences(row_sums)
    save_plot(os.path.join(OUTPUT_DIR, "05_diff1.png"), diff1, "1st order difference")
    save_plot(os.path.join(OUTPUT_DIR, "06_diff2.png"), diff2, "2nd order difference")

    # Console preview of numbers
    print("\n--- Preview of numbers (first 10 values) ---")
    print("Row sums:", row_sums[:10])
    print("1st diff:", diff1[:10])
    print("2nd diff:", diff2[:10])

    print(f"\nAll step images and plots saved inside: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
