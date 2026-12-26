"""Lighter copies of the heavy pictures, so that the file for the download link stays below 25 MB (the limit of the GitHub site).

    python map/generator16/slim18.py

Reads the pictures of QA16 and QA17 in map/textures and writes qa18_* beside them; the old files are not touched. Size in pixels stays the
same, only the compression is stronger. Normal maps keep their full colour resolution (4:4:4)."""
from pathlib import Path

import cv2

T = Path(__file__).resolve().parents[1] / "textures"
C420, C444 = cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444
JOBS = {"qa16_concrete.jpg": ("qa18_concrete.jpg", 80, C420), "qa16_concrete_n.jpg": ("qa18_concrete_n.jpg", 78, C444),
        "qa16_concrete_r.png": ("qa18_concrete_r.jpg", 86, C420), "qa16_court.jpg": ("qa18_court.jpg", 80, C420),
        "qa16_path_n.jpg": ("qa18_path_n.jpg", 80, C444), "qa16_path_r.jpg": ("qa18_path_r.jpg", 82, C420), "qa16_path.jpg": ("qa18_path.jpg", 88, C420),
        "qa16_yellow.jpg": ("qa18_yellow.jpg", 84, C420), "qa16_yellow_worn.jpg": ("qa18_yellow_worn.jpg", 84, C420),
        "qa16_gravel.jpg": ("qa18_gravel.jpg", 78, C420), "qa17_wall_n.jpg": ("qa18_wall_n.jpg", 80, C444), "qa17_wall.jpg": ("qa18_wall.jpg", 90, C420)}

if __name__ == "__main__":
    a = b = 0
    for src, (dst, q, sub) in JOBS.items():
        im = cv2.imread(str(T / src))
        cv2.imwrite(str(T / dst), im, [cv2.IMWRITE_JPEG_QUALITY, q, cv2.IMWRITE_JPEG_OPTIMIZE, 1, cv2.IMWRITE_JPEG_PROGRESSIVE, 0,
                                       cv2.IMWRITE_JPEG_SAMPLING_FACTOR, sub])
        x, y = (T / src).stat().st_size, (T / dst).stat().st_size
        a, b = a + x, b + y
        print(f"{src:24s} {x // 1024:5d} -> {dst:24s} {y // 1024:5d} KB")
    print(f"together {a / 1e6:.2f} -> {b / 1e6:.2f} MB")
