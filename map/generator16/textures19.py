"""Tiles of QA19 made from our own older ones: weathered grey boards of the benches (v1_086, v1_092, v1_100), dark boards of the bench on the
upper deck (v1_118, v2_045) and the steel of the ledges with little yellow left on it (v1_114, v1_086, v2_015)."""
from pathlib import Path

import cv2
import numpy as np

TEX = Path(__file__).resolve().parent.parent / "textures"


def save(nm, im):
    im = np.clip(im, 0, 255).astype(np.uint8)
    cv2.imwrite(str(TEX / nm), im, [cv2.IMWRITE_JPEG_QUALITY, 84, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
    print(nm, im.shape, "mean RGB", im.reshape(-1, 3).mean(axis=0)[::-1].round(), (TEX / nm).stat().st_size)


def main():
    w = cv2.resize(cv2.imread(str(TEX / "qa16_wood.jpg")), (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32)
    g = w.mean(axis=2, keepdims=True)
    k = g / g.mean()
    hue = (w - g) / g.mean()
    for nm, tone, con, col in (("qa19_wood_grey.jpg", (139, 137, 132), 0.9, 0.22), ("qa19_wood_deck.jpg", (92, 83, 78), 1.0, 0.30)):
        t = np.array(tone[::-1], np.float32)
        save(nm, t * (1 + con * (k - 1)) + hue * col * t.mean())
    e = cv2.resize(cv2.imread(str(TEX / "qa18_yellow_worn.jpg")), (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32)
    s = cv2.GaussianBlur(e, (0, 0), 1.0)
    yel = np.clip((s[..., 1] - s[..., 0] - 25) / 40, 0, 1)                          # where the old tile is yellow
    n = np.random.default_rng(19).normal(0, 1, (512, 512)).astype(np.float32)
    n = cv2.GaussianBlur(np.tile(n, (3, 3)), (0, 0), 14)[512:1024, 512:1024]
    n = n / n.std()
    keep = yel * np.clip((n - 0.75) / 0.35, 0, 1)                                    # only the largest patches stay
    f = cv2.GaussianBlur(np.tile(np.random.default_rng(7).normal(0, 1, (512, 512)).astype(np.float32), (3, 3)), (0, 0), 1.3)[512:1024, 512:1024]
    steel = np.array([92, 95, 97], np.float32) * (1 + 0.10 * f / f.std() + 0.06 * n)[..., None]
    save("qa19_edge.jpg", steel * (1 - keep[..., None]) + e * keep[..., None])


if __name__ == "__main__":
    main()
