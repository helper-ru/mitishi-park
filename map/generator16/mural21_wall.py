"""Court wall for QA21: sharp paint -> map/textures/qa21_mural_F1.jpg (from qa19_mural_F1.jpg). Wish of the owner of 27.12.2026: the graffiti were blurred.

1. letters МЫТИЩИ and the graphic wall above the lower street part drawn anew (mural21_letters.py, mural21_street.py);
2. rectangular patches between photographs on the bird under the basket, the arm and the purple creature painted over in the shapes around them;
3. the remaining pictures get sharp edges by a coherence-enhancing shock filter (Weickert), no new detail is invented;
4. the edge of the coping slab gets one dark paint, parts of the photographs that no face uses are blank."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import mural21_letters
import mural21_street
import vector21 as v21

HERE = Path(__file__).resolve().parent
TEX = HERE.parent / "textures"
ROW, STEP = 672, 3210


def crisp(img, steps=12, up=2, blend=.6):
    """Light and dark areas grow along the painted edges until they meet in a line."""
    a = cv2.bilateralFilter(np.clip(img, 0, 255).astype(np.uint8), 7, 22, 4)
    a = cv2.resize(a, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    h, w = a.shape[:2]
    for _ in range(steps):
        g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        e = cv2.cornerEigenValsAndVecs(g, 17, 3).reshape(h, w, 3, 2)
        x, y = e[:, :, 1, 0], e[:, :, 1, 1]
        gvv = x * x * cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=7) + 2 * x * y * cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=7) + y * y * cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=7)
        q, di = cv2.erode(a, None), cv2.dilate(a, None)
        m = gvv < 0
        q[m] = di[m]
        a = (a * (1 - blend) + q * blend).astype(np.uint8)
    a = cv2.bilateralFilter(a, 9, 24, 5)
    r = cv2.resize(a, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)
    n = cv2.GaussianBlur(np.random.default_rng(5).normal(0, 1, r.shape[:2]).astype(np.float32), (0, 0), .9)
    return r + (n / n.std() * 1.5)[..., None]


def crop(im, r, x0, x1, fn, seed=1):
    a = im[r * ROW:(r + 1) * ROW, x0:x1]
    W = v21.Wall(a, seed)
    keep = W.c.copy()
    touched = np.zeros(W.c.shape[:2], np.uint8)
    put = W.put

    def track(m, col, k=1.0):
        nonlocal touched
        touched = cv2.max(touched, m)
        put(m, col, k)
    W.put = track
    fn(W, lambda P: [(x - x0, y) for x, y in P])
    q = cv2.resize(touched, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
    q = np.minimum(q * 4, 1)
    del keep
    a[:] = a * (1 - q) + W.done(1.4) * q


INK, WHITE = (30, 24, 28), (222, 218, 222)


def bird(W, D):
    """Bird under the basket (row 1): one dark hood instead of two halves, a round yellow head, clean ground above the arm."""
    maroon = W.ramp([(150, (48, 20, 88)), (260, (58, 24, 104)), (400, (70, 30, 120))])
    W.fill(D([(2030, 140), (2760, 140), (2760, 150), (2600, 156), (2600, 176), (2520, 176), (2560, 205), (2600, 236), (2560, 270), (2480, 306), (2400, 342), (2312, 372), (2296, 340), (2292, 300), (2280, 268), (2254, 240), (2214, 224),
              (2170, 230), (2130, 248), (2090, 252), (2030, 236)]), maroon)
    blob = [(2304, 222), (2352, 207), (2396, 220), (2440, 221), (2490, 206), (2550, 216), (2596, 240), (2556, 268), (2480, 303), (2400, 338), (2310, 366), (2300, 300)]
    W.fill(D(blob), W.ramp([(205, (52, 18, 40)), (370, (24, 10, 24))]))
    W.line(D([(2306, 372), (2294, 300), (2300, 220), (2352, 200), (2396, 212), (2440, 213), (2490, 198), (2552, 208), (2606, 232)]), WHITE, 13, 15)
    W.line(D([(2306, 372), (2400, 338), (2480, 303), (2556, 266), (2610, 236)]), WHITE, 13, 15)
    m = np.zeros(W.c.shape[:2], np.uint8)
    x, y = D([(2366, 250)])[0]
    cv2.circle(m, (int(x * v21.SS), int(y * v21.SS)), 23 * v21.SS, 255, -1, cv2.LINE_AA)
    W.put(m, WHITE)
    hood = [(1752, 500), (1757, 440), (1782, 398), (1830, 368), (1900, 352), (1990, 340), (2020, 344), (2046, 372), (2062, 410), (2072, 455), (2086, 496), (2106, 526), (2040, 548), (2020, 566), (1986, 570), (1970, 570), (1925, 570), (1905, 566), (1886, 580), (1884, 690),
            (1806, 690), (1784, 640), (1764, 590), (1753, 545)]
    W.fill(D(hood), W.ramp([(340, (92, 58, 48)), (460, (70, 42, 34)), (672, (56, 34, 28))]))
    k = W.mask(D(hood))
    W.soft(D([(2016, 372), (2044, 410), (2056, 470), (2036, 450), (2018, 410)]), (124, 88, 92), 6, .9, k)
    head = [(1962, 366), (1978, 392), (2004, 422), (2026, 456), (2034, 490), (2020, 524), (1990, 545), (1950, 552), (1912, 541), (1890, 516), (1886, 476), (1898, 438), (1926, 404), (1948, 384)]
    W.fill(D(head), W.ramp([(370, (44, 92, 206)), (430, (30, 160, 226)), (490, (24, 198, 236)), (552, (20, 150, 206))]))
    W.soft(D([(1912, 450), (1936, 432), (1944, 470), (1920, 496)]), (120, 228, 246), 8, .8, W.mask(D(head)))
    W.line(D(head + [head[0]]), INK, 9, 9)
    pink = [(2186, 348), (2228, 360), (2258, 392), (2276, 440), (2272, 482), (2252, 530), (2234, 584), (2204, 562), (2168, 530), (2166, 512), (2166, 470), (2180, 420)]
    W.fill(D(pink), W.ramp([(348, (148, 112, 214)), (580, (150, 100, 196))]))
    W.fill(D([(2256, 366), (2300, 366), (2306, 450), (2294, 520), (2272, 600), (2236, 600), (2256, 532), (2278, 484), (2282, 440)]), (212, 208, 212))
    W.line(D([(2186, 348), (2186, 384), (2176, 440), (2168, 480), (2167, 520)]), WHITE, 6, 6)
    W.line(D([(2186, 346), (2229, 358), (2262, 392), (2280, 440), (2276, 484), (2256, 532), (2236, 586)]), WHITE, 7, 7)
    seg = [(2312, 448), (2386, 398), (2487, 458), (2452, 492), (2394, 540), (2330, 602), (2282, 640), (2270, 616), (2284, 560), (2296, 500)]
    W.fill(D(seg), W.ramp([(400, (34, 170, 226)), (470, (46, 128, 226)), (540, (30, 158, 222)), (640, (60, 190, 232))]))
    W.line(D([(2306, 452), (2296, 500), (2283, 560), (2264, 624)]), WHITE, 9, 9)


def creature(W, D):
    """Back of the blue-violet creature (row 2): one light band with a colour ramp instead of three patches, the scraped place closed."""
    W.fill(D([(884, 140), (1240, 140), (1240, 152), (1130, 163), (1030, 178), (960, 193), (884, 214)]), W.ramp([(140, (44, 24, 96)), (215, (58, 30, 142))]))
    band = [(1002, 212), (1036, 200), (1130, 183), (1230, 172), (1330, 160), (1440, 148), (1560, 128), (1690, 96), (1690, 128), (1636, 162), (1570, 196), (1500, 214), (1440, 214), (1372, 208), (1310, 223), (1250, 242), (1200, 258), (1178, 246), (1157, 226),
            (1130, 243), (1100, 262), (1060, 272), (1018, 281), (1008, 262)]
    x0 = D([(0, 0)])[0][0]
    W.fill(D(band), W.ramp([(1000 + x0, (206, 160, 110)), (1080 + x0, (214, 186, 172)), (1240 + x0, (212, 184, 176)), (1370 + x0, (208, 166, 96)), (1480 + x0, (200, 158, 60)), (1690 + x0, (196, 156, 66))], "x"))
    W.soft(D([(1540, 176), (1610, 150), (1680, 116), (1690, 128), (1636, 160), (1560, 194)]), (236, 216, 180), 5, .8, W.mask(D(band)))
    W.line(D([(884, 220), (930, 206), (960, 196), (1030, 180), (1130, 165), (1240, 152), (1330, 142)]), WHITE, 13, 7)
    W.line(D([(884, 232), (930, 215), (964, 205), (1000, 207), (1036, 194), (1130, 177), (1230, 166), (1330, 154), (1440, 143), (1560, 124), (1690, 92)]), INK, 9, 8)
    worn = [(1330, 246), (1376, 226), (1440, 230), (1500, 230), (1532, 214), (1546, 214), (1530, 256), (1510, 290), (1494, 320), (1440, 316), (1380, 306), (1290, 314), (1226, 330), (1240, 296)]
    W.fill(D(worn), W.ramp([(215, (150, 92, 128)), (330, (128, 74, 104))]))
    W.line(D([(1232, 334), (1290, 314), (1360, 303), (1430, 304), (1494, 316)]), INK, 5, 5, 9)
    W.line(D([(1157, 230), (1180, 251), (1202, 264), (1250, 249), (1310, 230), (1372, 214), (1440, 221), (1500, 221), (1570, 203), (1636, 169), (1690, 136)]), INK, 8, 9)
    W.line(D([(1018, 284), (1060, 276), (1102, 267), (1132, 248), (1157, 228)]), INK, 6, 9)
    W.soft(D([(1444, 430), (1490, 414), (1530, 386), (1560, 350), (1566, 384), (1556, 414), (1500, 432)]), (56, 26, 186), 3, 1)


def slab(im):
    """Dark painted front edge of the coping slab; blank where no face of the wall uses the texture."""
    cap = json.loads((HERE / "cap21.json").read_text())
    rng = np.random.default_rng(9)
    dark = np.array((44, 41, 40), np.float32)
    for r, L in cap.items():
        r, L = int(r), np.array(L)
        a = im[r * ROW:(r + 1) * ROW]
        x = np.arange(L[0, 0], L[-1, 0] + 1)
        y0, y1 = np.interp(x, L[:, 0], L[:, 1]), np.interp(x, L[:, 0], L[:, 2])
        yy = np.arange(ROW)[:, None]
        g = cv2.GaussianBlur(rng.normal(0, 1, (ROW, len(x))).astype(np.float32), (0, 0), 1.2)
        b = cv2.GaussianBlur(rng.normal(0, 1, (ROW, len(x))).astype(np.float32), (0, 0), 20)
        col = dark + (g / g.std() * 2 + b / b.std() * 2)[..., None]
        k = np.clip(y1 + 2 - yy, 0, 1)[..., None]
        a[:, x[0]:x[-1] + 1] = a[:, x[0]:x[-1] + 1] * (1 - k) + col * k
        a[:max(int(y0.min()) - 24, 0), x[0]:x[-1] + 1] = dark
    for r, y in ((2, None), (3, 410), (4, 410)):                    # quarter pipe and people below the street wall
        if y:
            im[r * ROW + y:(r + 1) * ROW] = dark


def main():
    im = cv2.imread(str(TEX / "qa19_mural_F1.jpg")).astype(np.float32)
    J = ((0, 590, 1640, 5), (1, 700, 2400, 12), (1, 2360, 4096, 12), (2, 0, 1960, 12))       # the panda and the stencil keep their fine lines
    with ThreadPoolExecutor(4) as ex:
        R = list(ex.map(lambda j: crisp(im[j[0] * ROW:(j[0] + 1) * ROW, j[1]:j[2]].copy(), j[3]), J))
    for (r, x0, x1, _), c in zip(J, R):
        q = im[r * ROW:(r + 1) * ROW, x0:x1]
        k = np.clip(np.minimum(np.arange(x1 - x0), np.arange(x1 - x0)[::-1]) / 20, 0, 1)[None, :, None]
        q[:] = q * (1 - k) + c * k
    crop(im, 1, 1700, 2800, bird, 2)
    crop(im, 2, 860, 1720, creature, 3)
    mural21_letters.paint(im)
    im, _ = mural21_street.paint(im)
    for r in (1, 2, 3, 4):                                        # a row begins with the end of the row before
        a, b = im[(r - 1) * ROW:r * ROW, STEP:].copy(), im[r * ROW:(r + 1) * ROW, :4096 - STEP]
        t = np.clip((np.arange(4096 - STEP) - 440) / 8, 0, 1)[None, :, None] if r in (1, 2) else 0
        b[:] = a * (1 - t) + b * t
    slab(im)
    dst = TEX / "qa21_mural_F1.jpg"
    cv2.imwrite(str(dst), np.clip(im, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
    print(dst.name, dst.stat().st_size)
    from PIL import Image                                         # the scene since QA23 takes this copy: the same picture, a third lighter
    Image.open(dst).save(TEX / "qa23_mural_F1.jpg", quality=82, subsampling=2, optimize=True)


if __name__ == "__main__":
    main()
