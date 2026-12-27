"""QA21: the firs of the ring were almost black in the shade. Same pictures, brighter and greener needles -> qa21_spruce.png, qa21_forest.png."""
from pathlib import Path

import cv2
import numpy as np

import nature18

TEX = Path(__file__).resolve().parent.parent / "textures"
GAIN = np.array((1.25, 1.50, 1.42), np.float32)                  # blue, green, red


def main():
    a = cv2.imread(str(TEX / "qa18_spruce.png"), -1).astype(np.float32)
    a[..., :3] = np.minimum(a[..., :3] * GAIN, 235)
    nature18.save_rgba("qa21_spruce.png", a.astype(np.uint8), 48, 3)
    f = cv2.imread(str(TEX / "qa18_forest.png"), -1).astype(np.float32)
    w = f.shape[1] // 8
    f[:, 5 * w:7 * w, :3] = np.minimum(f[:, 5 * w:7 * w, :3] * GAIN * 1.08, 235)      # columns of the firs, see trees18.CELLS
    nature18.save_rgba("qa21_forest.png", f.astype(np.uint8), 48, 3)


if __name__ == "__main__":
    main()
