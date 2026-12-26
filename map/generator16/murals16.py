"""Bake the painted murals of the bowl from the later video frames onto the measured surface.

Every texel of a patch (planar XY, 5 mm) gets its height from the terrain, is projected into the solved frames, colour matched
to the concrete tile and mixed over it. Output: map/textures/qa16_mural_bowl.jpg and murals.json."""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path

import cv2
import numpy as np
import shapely
from scipy.ndimage import map_coordinates
from shapely.geometry import Polygon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sharp16 as sh16  # noqa: E402
import terrain16 as t16  # noqa: E402
import views16 as v16  # noqa: E402

ROOT = HERE.parents[1]
TEX = ROOT / "map" / "textures"
MM = 0.005
TILE = 8.0
# name: outline of the painted zone, atlas position in px, sources in the order of priority with excluded image polygons
# (and the largest y up to which the source is used: the spots of sun on the mound in v1_026 are not paint)
PATCH = {
    "Q3W": {"wash": [[22.8, 3.9], [24.0, 3.3], [26.5, 3.6], [28.0, 4.5], [28.0, 5.9], [25.4, 5.7], [24.6, 5.3], [23.9, 5.0], [23.0, 4.7]], "out": [[17.2, 9.4], [18.2, 13.2], [21.5, 13.4], [24.6, 9.2], [27.9, 7.7], [28.1, 3.7], [26.3, 3.2], [24, 3.2], [18, 8.6]], "at": [0, 0], "lip": 0.26, "graze": True, "fill": 0.25, "over": {"v1_240": [[19.3, 9.0], [20.45, 9.0], [20.7, 8.2], [20.7, 7.75], [20.2, 7.75], [19.3, 8.4]]},
            "src": [["y2_014", []], ["hd_150", []], ["v1_016", []], ["v1_006", [[[345, 280], [420, 280], [420, 362], [345, 362]]]], ["v1_240", [[[0, 440], [900, 440], [900, 476], [0, 476]]]], ["v1_014", [[[262, 345], [285, 310], [380, 300], [380, 430], [285, 430], [268, 385]], [[180, 460], [275, 460], [275, 476], [180, 476]]]],
                    ["v1_070", [[[370, 275], [500, 275], [500, 400], [370, 400]], [[180, 440], [510, 440], [510, 476], [180, 476]]]],
                    ["v1_150", [[[345, 262], [470, 255], [470, 315], [345, 330]]]],
                    ["v2_051", []]]},
    "L": {"wash": [[32.9, 26.3], [34.2, 25.1], [35.2, 24.5], [35.9, 23.4], [36.0, 21.4], [36.5, 20.0], [36.7, 17.4], [38.2, 16.9], [39.2, 21.0], [38.9, 24.0], [36.9, 27.6], [32.9, 27.9]], "dl": 17, "lip": 0.30, "lip_of": "L", "lip_y": 21.3, "out": [[32.6, 23.8], [32.6, 28.9], [36.5, 29.2], [41.4, 24.5], [41.6, 16.9], [36.4, 16.9], [36.2, 18.4], [35.6, 22.3]], "at": [2640, 0],
          "src": [["v1_100", [[[180, 436], [510, 436], [510, 476], [180, 476]]]], ["y1_120", []], ["v1_086", []], ["v1_078", []], ["v2_129", []], ["v1_154", [[[405, 60], [448, 60], [448, 110], [405, 110]]]]]},
    "Q3E": {"out": [[32.0, 2.3], [31.6, 5.6], [32.0, 7.7], [38, 6.2], [45.6, 5.75], [47.1, 4.9], [47.1, 2.2]], "at": [0, 2700], "lip": 0.07, "fill": 0.9, "fill_in": [[32, 2.3], [32, 7.7], [38, 6.2], [44.5, 5.0], [47.1, 4.75], [47.1, 2.2]],
            "src": [["hd_052", []], ["y2_014", []], ["v1_006", [[[345, 280], [420, 280], [420, 362], [345, 362]]]], ["v1_052", [[[180, 440], [270, 440], [270, 476], [180, 476]]]], ["v1_050", []], ["v1_134", []]]},
    "S2": {"out": [[20.0, 25.6], [20.0, 26.9], [22.6, 27.2], [23.6, 26.4], [23.2, 20.6], [24.6, 19.0], [23.6, 17.9], [22.4, 17.7], [20.9, 18.1], [20.2, 19.7]], "at": [3210, 2645], "xmin": 20.5,
           "cut": [[20.0, 25.12], [20.86, 25.12], [20.86, 25.75], [20.0, 25.75]], "cloud": [[20.66, 25.2], [20.66, 25.9], [21.0, 26.5], [22.0, 26.6], [22.5, 26.1], [22.4, 25.2]],
           "graze": True, "over": {"hd_188": [[20.0, 21.4], [23.3, 21.4], [24.6, 20.0], [24.6, 17.5], [20.0, 17.5]]},
           "src": [["v1_026", [[[180, 436], [290, 436], [290, 476], [180, 476]]], 25.45], ["hd_188", []], ["v1_014", [], 25.45], ["v1_112", [], 25.0], ["v2_126", []], ["v1_092", []], ["v2_060", []]]},
    "Q1": {"out": [[9.3, 32.2], [9.3, 35.1], [11.3, 35.1], [11.3, 32.2]], "at": [4050, 2700], "xmin": 9.57, "sat": 1.1,
           "src": [["v1_118", []]]},
}
SHOCK = {"v1_154": 1, "v1_118": 0, "v1_240": 0}      # more turns the coarse frames into worm patterns (v1_240 against v1_006)
GRAZE = {"hd_150": 0.10, "hd_188": 0.13}                       # sharp frames stay the best source even at a flat angle (cosine limit, default 0.30)
ATLAS = (4640, 4800)


def tile():
    im = cv2.imread(str(TEX / "qa16_concrete.jpg"))
    return cv2.resize(im, (int(TILE / MM),) * 2, interpolation=cv2.INTER_AREA).astype(np.float32)


def shock(im, n=5, sigma=2.2, st=3.5, k=0.5):
    """Coherence enhancing shock filter: turns the soft edges of an enlarged frame into clean paint edges."""
    im = im.astype(np.float32)
    for _ in range(n):
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        e = cv2.cornerEigenValsAndVecs(g, int(st * 4) | 1, 3).reshape(*g.shape, 3, 2)
        x, y = e[:, :, 1, 0], e[:, :, 1, 1]
        gx, gy = cv2.GaussianBlur(g, (0, 0), sigma), None
        gxx, gxy, gyy = cv2.Sobel(gx, cv2.CV_32F, 2, 0, ksize=5), cv2.Sobel(gx, cv2.CV_32F, 1, 1, ksize=5), cv2.Sobel(gx, cv2.CV_32F, 0, 2, ksize=5)
        gvv = x * x * gxx + 2 * x * y * gxy + y * y * gyy
        ker = np.ones((3, 3), np.uint8)
        im = im * (1 - k) + k * np.where((gvv < 0)[..., None], cv2.dilate(im, ker), cv2.erode(im, ker))
    return im


def surface(res, name, out):
    """Bowl surface z on the texel grid of a patch, with the mask of the bowl side."""
    pg = Polygon(out)
    x0, y0, x1, y1 = pg.bounds
    x0, y0, x1, y1 = x0 - 0.45, y0 - 0.45, x1 + 0.45, y1 + 0.45
    W, H = int(round((x1 - x0) / MM)), int(round((y1 - y0) / MM))
    st = 8
    gx, gy = np.arange(0, W + st, st), np.arange(0, H + st, st)
    P = np.array(np.meshgrid(x0 + gx * MM, y0 + gy * MM)).reshape(2, -1).T
    regs = [n for n in ("bowl", "bowlS", "bowlE", "hump") if n in res["polys"]]
    near = np.argmin([shapely.distance(res["polys"][n], shapely.points(P)) for n in regs], axis=0)
    zz = np.choose(near, [res["fn"][n](P) for n in regs]).reshape(len(gy), len(gx))
    X, Y = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    z = map_coordinates(zz, [Y / st, X / st], order=1, mode="nearest")
    XY = np.stack([x0 + X * MM, y0 + Y * MM], -1)                  # row 0 is the south edge
    bowl = shapely.contains_xy(shapely.union_all([res["polys"][n] for n in regs]).buffer(0.02), XY[..., 0], XY[..., 1])
    d = shapely.distance(shapely.points(P), pg.exterior) * np.where(shapely.contains_xy(pg, P[:, 0], P[:, 1]), 1, -1)
    d = map_coordinates(d.reshape(len(gy), len(gx)), [Y / st, X / st], order=1, mode="nearest")
    return (x0, y0, W, H), np.dstack([XY, z]), bowl, np.clip(d / 0.30, 0, 1)


def sample(name, cam, X, bans, up=4):
    fr = v16.FRAMES[name]
    im = cv2.imread(str(ROOT / "foto_parka" / fr["file"]))
    big = sh16.load(name)                                      # the sharpened copy, when there is one
    if big is None:
        big = cv2.resize(cv2.fastNlMeansDenoisingColored(im, None, 3, 5, 5, 15), None, fx=up, fy=up, interpolation=cv2.INTER_LANCZOS4)
    up = big.shape[1] / im.shape[1]
    q, w = v16.proj(cam, X.reshape(-1, 3))
    q = q.reshape(*X.shape[:2], 2)
    H, W = im.shape[:2]
    ok = np.isfinite(q).all(axis=2) & (w.reshape(X.shape[:2]) > 0.3)
    q = np.where(ok[..., None], q, -99).astype(np.float32)
    ok &= (q[..., 0] > 3) & (q[..., 0] < W - 3) & (q[..., 1] > 3) & (q[..., 1] < H - 3)
    m = np.ones((H, W), np.uint8) * 255
    cv2.rectangle(m, (0, 0), (W - 1, H - 1), 0, 14)
    if "clip" in fr:                                           # a screen shot: only the picture of the video inside it
        x0, y0, x1, y1 = fr["clip"]
        m[:y0 + 6], m[y1 - 6:], m[:, :x0 + 6], m[:, x1 - 6:] = 0, 0, 0, 0
    for b in bans:
        cv2.fillPoly(m, [np.array(b, np.int32)], 0)
    m = cv2.GaussianBlur(cv2.erode(m, np.ones((9, 9), np.uint8)), (0, 0), 5)
    c = cv2.remap(big, (q[..., 0] + 0.5) * up - 0.5, (q[..., 1] + 0.5) * up - 0.5, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    a = cv2.remap(m, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderValue=0).astype(np.float32) / 255
    return c.astype(np.float32), np.where(ok, a, 0)


def register(ref, wr, c, a, st=4, limit=0.45):
    """Shift of a second photo onto the first one in the overlap (removes the last centimetres of pose error)."""
    g = [cv2.resize(cv2.cvtColor(np.clip(v, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), None, fx=1 / st, fy=1 / st,
                    interpolation=cv2.INTER_AREA) for v in (ref, c)]
    mk = [(cv2.resize(v, g[0].shape[::-1]) > 0.6).astype(np.uint8) * 255 for v in (wr, a)]
    sift = cv2.SIFT_create(4000, contrastThreshold=0.02)
    (k0, d0), (k1, d1) = [sift.detectAndCompute(x, m) for x, m in zip(g, mk)]
    if d0 is None or d1 is None or len(k0) < 20 or len(k1) < 20:
        return c, a, "no texture"
    lim = limit / MM / st
    p0, p1 = np.array([k.pt for k in k0]), np.array([k.pt for k in k1])
    A, B = [], []
    for i in range(len(p1)):                                       # the pose is known: search only close by
        j = np.nonzero(np.hypot(*(p0 - p1[i]).T) < lim)[0]
        if len(j) < 2:
            continue
        e = np.linalg.norm(d0[j] - d1[i], axis=1)
        o = np.argsort(e)
        if e[o[0]] < 0.8 * e[o[1]]:
            A.append(p1[i])
            B.append(p0[j[o[0]]])
    if len(A) < 15:
        return c, a, f"{len(A)} matches"
    A, B = np.array(A), np.array(B)
    H, ok = cv2.estimateAffine2D(A, B, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    if H is None or ok.sum() < 15:
        return c, a, "no fit"
    k = ok.ravel() > 0
    A, B = A[k], B[k]
    h, w = c.shape[:2]                                             # local shift, fading out away from the matches
    g = 8
    X, Y = np.meshgrid(np.arange(0, w // st + g, g), np.arange(0, h // st + g, g))
    Q = np.exp(-((X[..., None] - B[:, 0]) ** 2 + (Y[..., None] - B[:, 1]) ** 2) / (2 * (0.45 / MM / st) ** 2))
    den = Q.sum(-1) + 0.6
    up = lambda v: cv2.resize((v / den).astype(np.float32), None, fx=g * st, fy=g * st, interpolation=cv2.INTER_LINEAR)[:h, :w] * st
    dx, dy = up((Q * (A - B)[:, 0]).sum(-1)), up((Q * (A - B)[:, 1]).sum(-1))
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mv = np.median(np.hypot(*(A - B).T)) * st * MM
    return (cv2.remap(c, X + dx, Y + dy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), cv2.remap(a, X + dx, Y + dy, cv2.INTER_LINEAR),
            f"{int(k.sum())} matches, moved {mv * 100:.0f} cm")


def concrete_level(c, m):
    """Colour of bare concrete in a sampled patch: median of the light unsaturated texels."""
    p = c[m][::37]
    s = p.max(axis=1) - p.min(axis=1)
    g = p.mean(axis=1)
    k = (s < 16) & (g > 105) & (g < 225)
    return np.median(p[k], axis=0) if k.sum() > 200 else np.array([150, 152, 154.0])


def main(only=None, raw=None):
    """All patches, three at a time in separate processes."""
    names = [n for n in PATCH if not only or n in only]
    atlas, J = None, {}
    with ProcessPoolExecutor(3) as ex:
        for at, j in ex.map(bake, names, [raw] * len(names)):
            for k, v in j.items():
                ax, ay = PATCH[k]["at"]
                W, H = [int(round(q / MM)) for q in v["rect"][2:]]
                if atlas is None:
                    atlas = at
                atlas[ay:ay + H, ax:ax + W] = at[ay:ay + H, ax:ax + W]
                J[k] = v
    if not only:
        im = cv2.resize(np.clip(atlas, 0, 255).astype(np.uint8), (4096, 4237), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(TEX / "qa16_mural_bowl.jpg"), im, [1, 90])
        (HERE / "murals.json").write_text(json.dumps({"bowl": J}, indent=1))
    return atlas


def bake(only, raw=None):
    cv2.setNumThreads(1)
    only = [only]
    t16.measured()                                             # the photographs are laid on the surface they show
    res = t16.build(verbose=False)
    T = tile()
    tgt = T.reshape(-1, 3).mean(axis=0)
    low = cv2.GaussianBlur(np.tile(T, (1, 1, 1)), (0, 0), 6)
    grain = np.clip(T.mean(axis=2) / low.mean(axis=2), 0.8, 1.2)
    atlas = np.zeros((ATLAS[1], ATLAS[0], 3), np.float32) + tgt
    J = {}
    for nm, p in PATCH.items():
        if only and nm not in only:
            continue
        (x0, y0, W, H), X, bowl, edge = surface(res, nm, p["out"])
        ix = (np.floor(X[..., 0] / MM).astype(int)) % T.shape[1]
        iy = (T.shape[0] - 1 - np.floor(X[..., 1] / MM).astype(int)) % T.shape[0]
        base, gr = T[iy, ix], grain[iy, ix]
        acc, wa = np.zeros_like(base), np.zeros(base.shape[:2], np.float32)
        ref, wr = acc.copy(), wa.copy()                          # everything seen so far, only to line up the next frame
        nrm = np.dstack([-np.gradient(cv2.GaussianBlur(X[..., 2], (0, 0), 8), axis=1) / MM, -np.gradient(cv2.GaussianBlur(X[..., 2], (0, 0), 8), axis=0) / MM, np.ones(X.shape[:2])])
        nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
        spare = []                                               # paint seen only at a grazing angle: the last choice
        for sname, bans, *ymax in p["src"]:
            cam = v16.load(sname)
            c, a = sample(sname, cam, X, bans)
            lv = concrete_level(c, (a > 0.9) & bowl & (edge > 0.1))
            c = c * (tgt / lv)
            if wa.max() > 0:
                c, a, msg = register(ref / np.maximum(wr, 1e-3)[..., None], wr, c, a)
                print(nm, sname, "aligned:", msg)
            if raw:
                cv2.imwrite(f"{raw}/raw_{nm}_{sname}.jpg", np.clip(c * a[..., None], 0, 255).astype(np.uint8)[::-2, ::2])
            c = shock(c, n=SHOCK.get(sname, 0 if (sh16.OUT / f"{sname}.jpg").exists() else 2))
            k = a * (1 - wr)
            ref += c * k[..., None]
            wr += k
            if ymax:
                a = a * np.clip((ymax[0] - X[..., 1]) / 0.2, 0, 1).astype(np.float32)
            if p.get("graze"):
                v = cam[2] - X
                g = np.clip(((v * nrm).sum(axis=2) / np.linalg.norm(v, axis=2) - GRAZE.get(sname, 0.30)) / 0.15, 0, 1).astype(np.float32)
                spare.append((c, a))
                a = a * g
            if sname in p.get("over", ()):                       # inside its polygon this view replaces what the first frame gave
                q = shapely.distance(shapely.points(X[::8, ::8, 0], X[::8, ::8, 1]), Polygon(p["over"][sname]))
                b_ = a * cv2.resize(np.clip(1 - q / 0.12, 0, 1).astype(np.float32), a.shape[::-1], interpolation=cv2.INTER_LINEAR)
                k = a * (1 - wa) * (1 - b_)
                acc, wa = acc + c * k[..., None], wa + k
                a = b_
                acc = acc * (1 - a[..., None]) + c * a[..., None]
                wa = wa * (1 - a) + a
            else:
                k = a * (1 - wa)
                acc += c * k[..., None]
                wa += k
            print(nm, sname, "concrete", lv.round(0), "cover", round(float((a * bowl).sum() / bowl.sum()), 2), flush=True)
        for c, a in spare:
            k = a * (1 - wa)
            acc += c * k[..., None]
            wa += k
        c = acc / np.maximum(wa, 1e-3)[..., None]
        # paint = saturated, or clearly darker / lighter than concrete at a coarse scale
        sm = cv2.GaussianBlur(c, (0, 0), 3)
        sat = sm.max(axis=2) - sm.min(axis=2)
        dl = np.abs(sm.mean(axis=2) - tgt.mean())
        m = np.clip(np.maximum((sat - p.get("thr", 20)) / (1.1 * p.get("thr", 20)), (dl - p.get("dl", 26)) / 22), 0, 1)
        if nm == "Q1":                                       # thin spray lines, pink to violet: darker than the concrete beside them
            gr_ = c[..., 1]
            ln = cv2.GaussianBlur(gr_, (0, 0), 13) - cv2.GaussianBlur(gr_, (0, 0), 1.3)
            hue = np.maximum(sm[..., 2], sm[..., 0]) - sm[..., 1]
            hue = cv2.GaussianBlur(np.clip((hue - 3) / 4, 0, 1).astype(np.float32), (0, 0), 7)
            m = np.clip((ln - 0.6) / 4.5, 0, 1) * np.clip(hue * 2.5, 0, 1) * np.clip((X[..., 1] - 32.28) / 0.05, 0, 1) * 0.72
        if "wash" in p:                                      # pale paint worn or sprayed thin, and hairline cracks: a low threshold, only here
            q = shapely.distance(shapely.points(X[::4, ::4, 0], X[::4, ::4, 1]), Polygon(p["wash"]))
            q = cv2.resize(np.clip(1 - q / 0.15, 0, 1).astype(np.float32), m.shape[::-1], interpolation=cv2.INTER_LINEAR)
            g_ = c.mean(axis=2)
            ln = cv2.GaussianBlur(g_, (0, 0), 9) - cv2.GaussianBlur(g_, (0, 0), 1.2)
            m = np.maximum(m, q * np.clip(np.maximum((sat - 10) / 9, np.maximum((dl - 12) / 12, (ln - 9) / 12)), 0, 1))
        if "lip" in p:                                       # the photographed pipe and the lettering under it are real geometry here
            q = shapely.distance(shapely.points(X[::4, ::4, 0], X[::4, ::4, 1]), shapely.LineString(np.array(t16.M["top"][p.get("lip_of", "Q3")])[:, :2]))
            q = cv2.resize(q.astype(np.float32), m.shape[::-1], interpolation=cv2.INTER_LINEAR)
            k = np.maximum(np.clip((q - p["lip"]) / 0.04, 0, 1), np.clip((sat - 45) / 20, 0, 1) * (q > 0.05))
            m = m * np.maximum(k, np.clip((X[..., 1] - p["lip_y"]) / 0.1, 0, 1) if "lip_y" in p else 0)
        if "cut" in p:                                       # end faces and pipe ends caught by the photograph
            q = shapely.distance(shapely.points(X[::4, ::4, 0], X[::4, ::4, 1]), Polygon(p["cut"]))
            m = m * cv2.resize(np.clip(q / 0.03, 0, 1).astype(np.float32), m.shape[::-1], interpolation=cv2.INTER_LINEAR)
        if "xmin" in p:                                      # nothing on the pipe and beyond it
            m = m * np.clip((X[..., 0] - p["xmin"]) / 0.03, 0, 1)
        if "cloud" in p:                                     # thin sprayed cloud on the mound: only here, with a low threshold
            q = shapely.distance(shapely.points(X[::4, ::4, 0], X[::4, ::4, 1]), Polygon(p["cloud"]))
            q = cv2.resize(np.clip(1 - q / 0.12, 0, 1).astype(np.float32), m.shape[::-1], interpolation=cv2.INTER_LINEAR)
            n_ = np.clip((X[..., 1] - 25.22) / 0.05, 0, 1)
            m = m * (1 - n_) + n_ * q * np.clip(np.maximum((sat - 9) / 9, (dl - 9) / 12), 0, 1)
        if "fill" in p:                                      # worn places between the painted ones: keep the photo, not clean concrete
            q = (cv2.resize(m, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA) > 0.45).astype(np.uint8)
            q = cv2.morphologyEx(q, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n_ = int(p["fill"] / MM / 4) | 1
            q = cv2.copyMakeBorder(q, n_, n_, n_, n_, cv2.BORDER_CONSTANT)
            q = cv2.morphologyEx(q, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n_, n_)))[n_:-n_, n_:-n_]
            q = cv2.GaussianBlur(q.astype(np.float32), (0, 0), 3)
            if "fill_in" in p:
                Y_, X_ = [cv2.resize(X[..., j].astype(np.float32), q.shape[::-1], interpolation=cv2.INTER_AREA) for j in (1, 0)]
                q *= np.clip(1 - shapely.distance(shapely.points(X_, Y_), Polygon(p["fill_in"])) / 0.1, 0, 1).astype(np.float32)
            m = np.maximum(m, 0.95 * cv2.resize(q, m.shape[::-1], interpolation=cv2.INTER_LINEAR))
        if nm != "Q1":
            m = np.maximum(m, 0.92 * np.clip(cv2.GaussianBlur(m, (0, 0), 36) * 2.8 - 0.5, 0, 1))   # keep pale strokes inside the picture
        m = cv2.GaussianBlur(m, (0, 0), 1.2 if nm == "Q1" else 2.0) * np.clip(wa * 1.3, 0, 1) * edge * bowl
        g = c.mean(axis=2, keepdims=True)
        c0 = c
        if nm == "Q1":                                       # the frame has washed the colour of the thin strokes out: pink to violet
            t = cv2.GaussianBlur(c[..., 2] - c[..., 0], (0, 0), 7)
            q = np.percentile(t[m > 0.3], [15, 80])
            t = np.clip((t - q[0]) / (q[1] - q[0]), 0, 1)[..., None]
            c = (np.array([142, 78, 116.0]) * (1 - t) + np.array([118, 84, 182.0]) * t).astype(np.float32)
            g = c.mean(axis=2, keepdims=True)
        paint = np.clip(g + (c - g) * p.get("sat", 1.15), 0, 255) * (0.35 + 0.65 * gr[..., None])
        if nm == "Q1":                                       # washed out lilac and blue haze around the tag (v1_118, v1_034, v2_135)
            hz = cv2.GaussianBlur(c0, (0, 0), 16)
            hz = (hz - hz.mean(axis=2, keepdims=True)) / tgt.mean()
            hz = np.clip(hz - np.median(hz[(wa > 0.9) & (X[..., 1] < 32.9)], axis=0), -0.12, 0.12)
            base = base * (1 + 1.5 * hz * (edge * bowl * np.clip(wa, 0, 1) * np.clip((X[..., 0] - p["xmin"]) / 0.1, 0, 1))[..., None])
        o = base * (1 - m[..., None]) + paint * m[..., None]
        ax, ay = p["at"]
        assert ax + W <= ATLAS[0] and ay + H <= ATLAS[1], (nm, W, H)
        atlas[ay:ay + H, ax:ax + W] = o[::-1]
        J[nm] = {"outline": p["out"], "rect": [x0, y0, W * MM, H * MM],
                 "atlas": [ax / ATLAS[0], 1 - (ay + H) / ATLAS[1], W / ATLAS[0], H / ATLAS[1]]}
        print(nm, W, H, "painted", round(float((m > 0.5).sum() * MM * MM), 1), "m2 in plan")
    return atlas.astype(np.float32), J


if __name__ == "__main__":
    a = main(sys.argv[2].split(",") if len(sys.argv) > 2 else None, sys.argv[1] if len(sys.argv) > 1 else None)
    if len(sys.argv) > 1:
        cv2.imwrite(sys.argv[1] + "/atlas.jpg", cv2.resize(np.clip(a, 0, 255).astype(np.uint8), None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA))
