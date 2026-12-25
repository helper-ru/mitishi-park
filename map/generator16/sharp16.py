"""Sharpened copies of the painted parts of the photographs, x4: map/generator16/sharp/NAME.jpg and sharp.json.

    python map/generator16/sharp16.py MODEL_DIR [NAME ...]

The enlargement uses the open Real-ESRGAN x4plus network (BSD-3, weights in the PyPI package realesrgan-ncnn-py) on the CPU
through the package ncnn. MODEL_DIR holds realesrgan-x4plus.param and .bin. The weights are not stored here and are only needed
to make these copies again; the murals are baked from the stored copies. The colours are taken from the original photograph."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
FOTO = HERE.parents[1] / "foto_parka"
OUT = HERE / "sharp"
K = 4
HD = "youtube_kadry_2/A0AGcscCXD8_"
# name: file, painted part x0, y0, x1, y1
PARTS = {
    "hd_052": (HD + "kadr1.jpg", (0, 130, 1280, 720)), "hd_150": (HD + "kadr2.jpg", (230, 60, 660, 620)),
    "thumb": ("youtube_kadry_2/W-Kjjj8rotg_thumb.jpg", (50, 0, 925, 720)), "v2_144": ("foto_druga/v2_144.jpg", (0, 170, 660, 480)),
    "v1_100": ("foto_druga/v1_100.jpg", (0, 245, 900, 476)), "v2_000": ("foto_druga/v2_000.jpg", (0, 300, 900, 502)),
    "v1_026": ("foto_druga/v1_026.jpg", (130, 230, 520, 476)), "v1_240": ("foto_druga/v1_240.jpg", (0, 290, 900, 476)),
    "night1": ("youtube_kadry_2/Ru1NlkSUI88_kadr1.jpg", (0, 260, 1280, 400)), "v1_016": ("foto_druga/v1_016.jpg", (0, 0, 330, 476)),
    "v1_086": ("foto_druga/v1_086.jpg", (0, 260, 470, 476)), "v1_006": ("foto_druga/v1_006.jpg", (0, 180, 900, 476)),
    "hd_188": (HD + "kadr3.jpg", (180, 330, 760, 720)),
    "v1_014": ("foto_druga/v1_014.jpg", (650, 10, 900, 330)), "v1_112": ("foto_druga/v1_112.jpg", (0, 370, 560, 476)),
    "v2_129": ("foto_druga/v2_129.jpg", (370, 380, 660, 502)), "v1_078": ("foto_druga/v1_078.jpg", (230, 90, 740, 260)),
    "v1_050": ("foto_druga/v1_050.jpg", (140, 250, 900, 460)), "v1_118": ("foto_druga/v1_118.jpg", (500, 360, 790, 476)),
    "t009": ("kadry_video/trukovaya/tr_t009s.jpg", (8, 150, 450, 276)),
    "t012": ("kadry_video/trukovaya/tr_t012s.jpg", (8, 150, 450, 276)),
    "y1_120": ("kadry_video/youtube/yt_01_latte03_1m20s.jpg", (380, 155, 903, 400)),
    "y2_014": ("kadry_video/youtube/yt_01_latte03_2m14s.jpg", (13, 215, 903, 400)),
}


def enlarge(net, im, tile=128, pad=10):
    import ncnn
    h, w = im.shape[:2]
    out = np.zeros((h * K, w * K, 3), np.float32)
    x = cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_REFLECT)[:, :, ::-1].astype(np.float32) / 255
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            h1, w1 = min(tile, h - y0), min(tile, w - x0)
            t = x[y0:y0 + h1 + 2 * pad, x0:x0 + w1 + 2 * pad].transpose(2, 0, 1).copy(order="C")
            e = net.create_extractor()
            e.input("data", ncnn.Mat(t).clone())
            o = np.array(e.extract("output")[1])
            out[y0 * K:(y0 + h1) * K, x0 * K:(x0 + w1) * K] = o[:, pad * K:(pad + h1) * K, pad * K:(pad + w1) * K].transpose(1, 2, 0)
    out = out[:, :, ::-1] * 255
    low = lambda a: cv2.GaussianBlur(a, (0, 0), 4 * K)               # the broad colours stay those of the photograph
    big = cv2.resize(im, (w * K, h * K), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    sat = lambda a: a - a.mean(axis=2, keepdims=True)
    g = np.sqrt(low((sat(big) ** 2).mean(axis=2)) + 4) / np.sqrt(low((sat(out) ** 2).mean(axis=2)) + 4)
    out = out.mean(axis=2, keepdims=True) + sat(out) * np.clip(g, 0.9, 1.35)[..., None]
    return np.clip(out + low(big) - low(out), 0, 255).astype(np.uint8)


def main():
    import ncnn
    d = Path(sys.argv[1])
    net = ncnn.Net()
    net.opt.use_vulkan_compute = False
    net.opt.num_threads = 2
    net.load_param(str(d / "realesrgan-x4plus.param"))
    net.load_model(str(d / "realesrgan-x4plus.bin"))
    OUT.mkdir(exist_ok=True)
    for n in sys.argv[2:] or PARTS:
        f, (x0, y0, x1, y1) = PARTS[n]
        im = cv2.imread(str(FOTO / f))[y0:y1, x0:x1]
        if n == "thumb":                                           # the contact line under the stencil is personal data: painted over
            k = np.zeros(im.shape[:2], np.uint8)
            cv2.fillPoly(k, [np.array([[98, 678], [246, 622], [252, 642], [104, 706]], np.int32) - [x0, y0]], 255)
            im = cv2.inpaint(im, k, 7, cv2.INPAINT_TELEA)
        cv2.imwrite(str(OUT / f"{n}.jpg"), enlarge(net, im), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(n, im.shape, flush=True)


def load(name):
    """The whole photograph enlarged x4, with the sharpened part laid in, or None."""
    p = OUT / f"{name}.jpg"
    if not p.exists():
        return None
    f, (x0, y0, x1, y1) = PARTS[name]
    big = cv2.resize(cv2.imread(str(FOTO / f)), None, fx=K, fy=K, interpolation=cv2.INTER_CUBIC)
    big[y0 * K:y1 * K, x0 * K:x1 * K] = cv2.imread(str(p))
    return big


if __name__ == "__main__":
    main()
