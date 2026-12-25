"""Camera pose of a frame from the frames that are already solved.

    python map/generator16/autopose16.py NAME=file REF,REF ... [x0,y0,x1,y1]     file is relative to foto_parka

The box is the picture of the video inside a screen shot. Feature points shared with the solved frames are cast onto the measured surface and used as control points. Traced lines of
the frame ("lines" in frames16.json, if any) are used as well. Writes poses/NAME.json and the file entry of frames16.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import views16 as v16  # noqa: E402

FOTO = HERE.parents[1] / "foto_parka"


def feat(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    s = 2.0 if im.shape[1] < 1000 else 1.4
    g = cv2.createCLAHE(3, (8, 8)).apply(cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC))
    k, d = cv2.SIFT_create(12000, contrastThreshold=0.01).detectAndCompute(g, None)
    return np.array([p.pt for p in k]) / s, d


def match(a, b):
    (p, d), (q, e) = a, b
    m = [x for x, y in cv2.BFMatcher().knnMatch(d, e, k=2) if x.distance < 0.78 * y.distance]
    A, B = np.array([p[x.queryIdx] for x in m]), np.array([q[x.trainIdx] for x in m])
    if len(A) < 12:
        return A[:0], B[:0]
    _, ok = cv2.findFundamentalMat(A, B, cv2.USAC_MAGSAC, 2.0, 0.999, 20000)
    return (A[:0], B[:0]) if ok is None else (A[ok.ravel() > 0], B[ok.ravel() > 0])


def cast(cam, Q):
    """Points of the bowl surface seen at the pixels Q (nan where there is none)."""
    f, R, C, c = cam
    D = np.column_stack([(Q[:, 0] - c[0]) / f, (Q[:, 1] - c[1]) / f, np.ones(len(Q))]) @ R
    t = np.linspace(0.5, 45, 90)
    P = C + t[None, :, None] * D[:, None]
    e = P[..., 2] - v16.surf_z(P[..., :2].reshape(-1, 2)).reshape(len(Q), -1)
    s = (e[:, :-1] > 0) & (e[:, 1:] <= 0)
    j = s.argmax(axis=1)
    lo, hi = t[j], t[j + 1]
    for _ in range(9):                                          # bisection between the two samples
        m = (lo + hi) / 2
        Y = C + m[:, None] * D
        up = Y[:, 2] - v16.surf_z(Y[:, :2]) > 0
        lo, hi = np.where(up, m, lo), np.where(up, hi, m)
    X = C + ((lo + hi) / 2)[:, None] * D
    X[~s.any(axis=1)] = np.nan
    return X


def solve(X, q, size, lines=(), f0=None, box=None):
    """PnP with an unknown focal length: a grid of focal lengths, then a robust fit of everything."""
    x0, y0, x1, y1 = box or (0, 0, *size)
    W, c = x1 - x0, ((x0 + x1) / 2, (y0 + y1) / 2)
    best = None
    for f in ([f0] if f0 else np.array([0.6, 0.7, 0.8, 0.9, 1.05, 1.2]) * W):
        K = np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1.0]])
        ok, rv, tv, inl = cv2.solvePnPRansac(X, q, K, None, iterationsCount=1500, reprojectionError=W / 200, flags=cv2.SOLVEPNP_SQPNP)
        if ok and (best is None or len(inl) > len(best[3])):
            best = (f, rv, tv, inl.ravel())
    f, rv, tv, inl = best
    R0 = cv2.Rodrigues(rv)[0]
    x0 = np.r_[(-R0.T @ tv).ravel(), 0, 0, 0, 0]
    L = [(v16.CURVES[k], v16.dens(np.array(v, float), 6.0)) for k, v in lines]
    cam_of = lambda x: (np.exp(x[6]) * f, v16.rot(x[3:6]) @ R0, x[:3], c)

    def res(x):
        cam = cam_of(x)
        p, _ = v16.proj(cam, X[inl])
        r = [np.nan_to_num(p - q[inl], nan=200).ravel() / max(len(inl), 1) ** 0.5 * 4]
        for k, l in L:
            p, _ = v16.proj(cam, k)
            p = p[np.isfinite(p).all(axis=1) & (np.abs(p) < 5000).all(axis=1)]
            r.append(np.minimum(cKDTree(p).query(l)[0], 100) / len(l) ** 0.5 * 4 if len(p) > 3 else np.full(len(l), 50.0))
        return np.concatenate(r + [[x[6] / 0.35]])
    s = least_squares(res, x0, loss="soft_l1", f_scale=0.6, max_nfev=200)
    cam = cam_of(s.x)
    e = np.linalg.norm(v16.proj(cam, X)[0] - q, axis=1)
    return cam, e, inl


def main():
    name, file = sys.argv[1].split("=")
    refs = sys.argv[2].split(",")
    im = cv2.imread(str(FOTO / file))
    box = [int(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else None
    x0, y0, x1, y1 = box or (0, 0, *im.shape[1::-1])
    a = feat(im[y0:y1, x0:x1])
    a = a[0] + [x0, y0], a[1]
    X, q, src = [], [], []
    for r in refs:
        A, B = match(a, feat(cv2.imread(str(FOTO / v16.FRAMES[r]["file"]))))
        if len(A) > 300:
            k = np.random.default_rng(1).permutation(len(A))[:300]
            A, B = A[k], B[k]
        if len(A):
            Y = cast(v16.load(r), B)
            k = np.isfinite(Y).all(axis=1)
            X.append(Y[k])
            q.append(A[k])
            src += [r] * int(k.sum())
    X, q, src = np.vstack(X), np.vstack(q), np.array(src)
    fr = v16.FRAMES.get(name, {})
    cam, e, inl = solve(X, q, im.shape[1::-1], fr.get("lines", []), box=box)
    print(f"{name}: {len(X)} points, {len(inl)} agree, median {np.nanmedian(e[inl]):.2f} px, f {cam[0]:.0f} ({cam[0] / (x1 - x0):.2f} W), C {cam[2].round(2)}")
    for r in refs:
        k = src == r
        if k.any():
            print("  ", r, int(k.sum()), "median", round(float(np.nanmedian(e[k])), 1), "px")
    fr.update({"file": file, "size": list(im.shape[1::-1]), "auto": refs})
    if box:
        fr.update({"clip": box, "c": list(cam[3])})
    fj = json.loads((HERE / "frames16.json").read_text(encoding="utf-8"))
    fj[name] = {**fj.get(name, {}), **fr}
    (HERE / "frames16.json").write_text(json.dumps(fj, ensure_ascii=False, indent=1), encoding="utf-8")
    (HERE / "poses" / f"{name}.json").write_text(json.dumps({"f": cam[0], "R": cam[1].tolist(), "C": list(cam[2]), "c": list(cam[3])}))
    return cam


if __name__ == "__main__":
    main()
