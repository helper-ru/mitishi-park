"""Big pieces of the bowl, refreshed -> map/textures/qa19_mural_bowl.jpg (the owner's wish of 26.12.2026: the large graffiti stay, brighter
and cleaner; scribbles, puddles and dirt go).

The drawing is not changed. Source: qa16_mural_bowl.jpg, the pieces of 2023 baked from the friend's photos. For every piece
 1. what is not paint is thrown out: the photographed pipe, dried puddles, loose specks,
 2. places worn down to the concrete inside a piece take the colour of the nearest paint left there,
 3. soft edges are drawn together, colours and contrast come back to fresh paint.
Q1 (the pink scribble on the quarter) is left out. Layout of the atlas and murals.json stay the same."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import shapely
from scipy.ndimage import binary_fill_holes, distance_transform_edt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import murals16 as mu  # noqa: E402
import terrain16 as t16  # noqa: E402

W, H = 4096, 4237
A = json.loads((HERE / "murals.json").read_text())["bowl"]
# lip: pipe line of the piece; bare: width under the pipe that shows the photographed pipe, m; reach: the paint runs up to the pipe, m
# erase: polygons in plan that hold no paint; hull: closing radius of the piece, m; vib: how much of the lost colour comes back
P = {
    "L": {"lip": "L", "bare": 0.10, "reach": True, "hull": 0.12, "vib": 0.35, "shock": 1, "flat": (4, 10)},
    "Q3W": {"lip": "Q3", "bare": 0.05, "hull": 0.30, "vib": 0.70, "shock": 1, "flat": (6, 18), "pale": 18},
    "Q3E": {"lip": "Q3", "bare": 0.10, "hull": 0.42, "vib": 0.70, "shock": 1, "flat": (5, 14), "pale": 34},
    "S2": {"lip": "S2", "bare": 0.07, "reach": True, "hull": 0.16, "vib": 0.45, "shock": 2, "flat": (6, 16), "pale": 12},
}
# in pixels of the finished atlas
ERASE = {
    "Q3W": [[(1318, 1264), (1480, 1120), (1855, 1070), (1855, 1411), (1498, 1411), (1440, 1441), (1400, 1438), (1364, 1418), (1339, 1384)]],
    "L": [[(2380, 640), (2700, 640), (2795, 850), (2795, 985), (2560, 985), (2380, 850)],
          [(3270, 1905), (3490, 1905), (3490, 2160), (3270, 2160)]],          # the grey ball beside the piece reads as a puddle from afar
    "Q3E": [[(2540, 2840), (2830, 2840), (2830, 3065), (2700, 3075), (2540, 3010)], [(790, 2950), (900, 2950), (900, 3065), (840, 3065), (790, 3030)]],
    "S2": [[(3396, 2749), (3560, 2749), (3560, 3130), (3396, 3130)], [(3237, 3886), (3264, 3906), (3295, 3964), (3307, 4057), (3237, 4057)], [(3000, 2700), (3113, 2700), (3113, 2768), (3000, 2768)]],
}
FADE = {"L": [[(2380, 440), (2600, 440), (2625, 560), (2585, 680), (2380, 680)]]}          # shade of the photograph beside the paint: a soft edge
PALE_IN = {"Q3E": [[(1230, 3080), (1600, 2980), (2830, 2980), (2830, 3340), (1230, 3340)]]}     # pale places count as worn only here
ADD = {"Q3E": [[(1500, 3180), (1740, 3180), (1740, 3330), (1500, 3330)], [(2380, 3280), (2580, 3280), (2580, 3335), (2380, 3335)]]}
# rubbed white by the wheels: no drawing left, the paint beside it is carried over
RUBBED = {"Q3E": [[(2240, 3205), (2600, 3205), (2600, 3320), (2240, 3300)]]}


def soft(d, a, b):
    return np.clip((d - a) / (b - a), 0, 1)


def restore(nm, im, T):
    p, v = P[nm], A[nm]
    x0, y0, w, h = v["rect"]
    au, av, aw, ah = v["atlas"]
    c0, r0, c1, r1 = [int(round(q)) for q in (au * W, (1 - av - ah) * H, (au + aw) * W, (1 - av) * H)]
    c = im[r0:r1, c0:c1].astype(np.float32)
    n, m = c.shape[:2]
    px = w / m                                                                     # metres per pixel
    X, Y = np.meshgrid(x0 + (np.arange(m) + 0.5) * px, y0 + h - (np.arange(n) + 0.5) * h / n)
    st = T.shape[1] / mu.TILE
    base = cv2.remap(T, ((X * st) % T.shape[1]).astype(np.float32), ((T.shape[0] - Y * st) % T.shape[0]).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    g_ = base.mean(axis=2)
    grain = np.clip(g_ / cv2.GaussianBlur(g_, (0, 0), 5), 0.85, 1.15)
    lip = shapely.LineString(np.array(t16.M["top"][p["lip"]])[:, :2])
    f = 4
    q = shapely.distance(shapely.points(X[::f, ::f], Y[::f, ::f]), lip).astype(np.float32)
    q = cv2.resize(q, (m, n), interpolation=cv2.INTER_LINEAR)
    # paint: far from the bare concrete in colour or in brightness
    sm = cv2.GaussianBlur(c, (0, 0), 1.6)
    sat, lum = sm.max(axis=2) - sm.min(axis=2), sm.mean(axis=2)
    lb = np.median(lum[sat < 9])
    paint = np.maximum(soft(sat, 13, 26), soft(np.abs(lum - lb), 20, 34))
    paint *= q > p["bare"]
    keep = np.ones((n, m), np.uint8)
    for e in ERASE.get(nm, ()):
        cv2.fillPoly(keep, [np.array(e, np.int32) - [c0, r0]], 0)
    away = np.ones((n, m), np.uint8)
    for e in FADE.get(nm, ()):
        cv2.fillPoly(away, [np.array(e, np.int32) - [c0, r0]], 0)
    away = cv2.GaussianBlur(away.astype(np.float32), (0, 0), 14)
    paint *= cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 1.5)
    # loose grey specks go, sprayed coloured drops stay
    k, lab, stat, _ = cv2.connectedComponentsWithStats((paint > 0.4).astype(np.uint8), connectivity=8)
    ms = np.bincount(lab.ravel(), sat.ravel(), k) / np.maximum(stat[:, 4], 1)
    good = (stat[:, 4] > 0.35 / px ** 2 * 0.2) | ((ms > 45) & (stat[:, 4] > 40))
    good[0] = False
    paint *= cv2.GaussianBlur(good[lab].astype(np.float32), (0, 0), 1.2)
    solid = paint > 0.6
    # the body of the piece: large parts closed over the worn places
    r = int(p["hull"] / px / 4) | 1
    s4 = cv2.resize(solid.astype(np.float32), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    s4 = (s4 > 0.45).astype(np.uint8)
    s4 = cv2.copyMakeBorder(s4, r, r, r, r, cv2.BORDER_CONSTANT)
    s4 = cv2.morphologyEx(s4, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
    k, lab, stat, _ = cv2.connectedComponentsWithStats(s4)
    s4 = ((stat[:, 4] > 0.6 / (4 * px) ** 2) & (np.arange(k) > 0))[lab][r:-r, r:-r]
    s4 = s4.astype(np.uint8)
    for e in ADD.get(nm, ()):
        cv2.fillPoly(s4, [((np.array(e) - [c0, r0]) / 4).astype(np.int32)], 1)
    s4 = binary_fill_holes(s4)
    body = cv2.resize(s4.astype(np.float32), (m, n), interpolation=cv2.INTER_LINEAR)
    body = soft(cv2.GaussianBlur(body, (0, 0), 3), 0.35, 0.65) * cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 1.5)
    if p.get("reach"):
        near = distance_transform_edt(~(body > 0.5)) * px
        body = np.maximum(body, ((q <= p["bare"] + 0.02) & (near < 0.13) & (q > 0.012)).astype(np.float32))
    else:
        body *= soft(q, p["bare"] - 0.01, p["bare"] + 0.01)
    # worn spots: inside the body, close to the concrete in colour
    rub = np.zeros((n, m), np.uint8)
    for e in RUBBED.get(nm, ()):
        cv2.fillPoly(rub, [np.array(e, np.int32) - [c0, r0]], 1)
    sm = cv2.GaussianBlur(c, (0, 0), 2.5)
    sat, lum = sm.max(axis=2) - sm.min(axis=2), sm.mean(axis=2)
    pin = np.ones((n, m), np.uint8)
    if nm in PALE_IN:
        pin[:] = 0
        for e in PALE_IN[nm]:
            cv2.fillPoly(pin, [np.array(e, np.int32) - [c0, r0]], 1)
    solid &= ~((pin > 0) & (sat < p.get("pale", 0)) & (lum > lb - 45) & (lum < lb + 45)) & (rub == 0)
    solid = cv2.morphologyEx(solid.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    worn = (body > 0.05) & (~solid) | (body > 0.05) & (q <= p["bare"])
    src = solid & (cv2.erode(solid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    d, i = distance_transform_edt(~src, return_indices=True)
    fill = cv2.medianBlur(np.clip(c[i[0], i[1]], 0, 255).astype(np.uint8), 11).astype(np.float32)
    w_ = src.astype(np.float32)                                                     # farther than a few centimetres: a sprayed fade
    for sg in (6, 12, 24, 48):
        a_ = cv2.resize(np.dstack([c * w_[..., None], w_]), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        a_ = cv2.resize(cv2.GaussianBlur(a_, (0, 0), sg / 4), (m, n), interpolation=cv2.INTER_LINEAR)
        lev = soft(d, sg * 0.7, sg * 1.4)[..., None].astype(np.float32)
        fill = fill * (1 - lev) + a_[..., :3] / np.maximum(a_[..., 3:], 1e-4) * lev
    t = cv2.GaussianBlur(worn.astype(np.float32), (0, 0), 1.2)[..., None]
    o = c * (1 - t) + fill * t
    alpha = np.maximum(paint, body) * away
    # colour of fresh paint
    o = cv2.pyrMeanShiftFiltering(np.clip(o, 0, 255).astype(np.uint8), *p["flat"], maxLevel=1).astype(np.float32) * 0.8 + o * 0.2
    o = mu.shock(o, n=p["shock"], sigma=1.6, st=2.5, k=0.4)
    o = cv2.bilateralFilter(o.astype(np.float32), 5, 14, 2)
    hsv = cv2.cvtColor(np.clip(o / 255, 0, 1).astype(np.float32), cv2.COLOR_BGR2HSV)
    S, V = hsv[..., 1], hsv[..., 2]
    chroma = soft(S, 0.07, 0.17)                                                    # greys, black and white stay neutral
    S1 = np.clip(S * 1.22, 0, 1)
    S1 = S1 * (1 - p["vib"]) + p["vib"] * np.maximum(S1, 1 - (1 - S1) ** 1.9)
    hsv[..., 1] = S * (1 - chroma) * 0.8 + S1 * chroma
    lo, hi = np.percentile(V[alpha > 0.8], [2, 98])
    V = np.clip((V - lo * 0.9) / (hi - lo * 0.9), 0, 1.03)
    V = V + 0.35 * (V * V * (3 - 2 * V) - V)
    V = np.where(chroma > 0, V ** (1 - 0.18 * chroma), V)                           # paint a little lighter than the blacks around it
    hsv[..., 2] = 0.055 + 0.90 * np.clip(V, 0, 1)
    o = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR) * 255
    o = o + 0.55 * (o - cv2.GaussianBlur(o, (0, 0), 1.4))
    o = np.clip(o, 4, 250) * (0.55 + 0.45 * grain[..., None])
    alpha = soft(cv2.GaussianBlur(alpha, (0, 0), 0.8), 0.15, 0.8)[..., None]
    out = base * (1 - alpha) + o * alpha
    print(f"{nm}: {px * 1000:.1f} mm/px, paint {alpha.sum() * px * px:.1f} m2 in plan, refilled {float((worn & (body > .5)).sum()) * px * px:.1f} m2", flush=True)
    return (r0, r1, c0, c1), out


def main(show=None):
    from concurrent.futures import ProcessPoolExecutor
    cv2.setNumThreads(1)
    im = cv2.imread(str(mu.TEX / "qa16_mural_bowl.jpg"))
    T = mu.tile()
    out = np.zeros((H, W, 3), np.float32) + T.reshape(-1, 3).mean(axis=0)
    with ProcessPoolExecutor(4) as ex:
        for (r0, r1, c0, c1), o in ex.map(restore, P, [im] * len(P), [T] * len(P)):
            out[r0:r1, c0:c1] = o
    out = np.clip(out, 0, 255).astype(np.uint8)
    dst = mu.TEX / "qa19_mural_bowl.jpg"
    cv2.imwrite(str(dst), out, [cv2.IMWRITE_JPEG_QUALITY, 91, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
    print(dst.name, dst.stat().st_size)


if __name__ == "__main__":
    main()
