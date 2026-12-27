"""Grey board on top of the ledges by the court (K1..K4) -> map/textures/qa22_ktop.jpg.

Up to QA21 the boards were nearly half as bright as the concrete round them. On the photographs of the figures (fk-ramps.ru: fk_sajt_27, fk_sajt_29,
fk_sajt_05) and on the aerial photo fk_01 the ratio board : ground is 0.61 on the slope, 0.68 from above and 0.87 at a glancing angle.

    python map/generator16/textures22.py"""
from pathlib import Path

import cv2
import numpy as np

TEX = Path(__file__).resolve().parents[1] / "textures"


def main():
    a = cv2.imread(str(TEX / "qa16_ktop.jpg")).astype(np.float32)
    m = a.reshape(-1, 3).mean(axis=0)
    out = (a - m) * 0.9 + np.array([134, 128, 125], np.float32)
    cv2.imwrite(str(TEX / "qa22_ktop.jpg"), np.clip(out, 0, 255).astype(np.uint8), [1, 90])
    print("qa22_ktop.jpg", a.shape, out.reshape(-1, 3).mean(axis=0).round(0))


if __name__ == "__main__":
    main()
