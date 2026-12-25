"""Camera poses of the later video frames, solved against the measured lines of the park (measure.json).

Each frame lists traced image lines of known 3D curves and single points. pose() finds focal length and position."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import terrain16 as t16  # noqa: E402

M = t16.M
T = M["top"]
t16.smooth_lips(T)                       # the lips as built, not the raw tracing


def dens(P, step=0.1):
    P = np.asarray(P, float)
    out = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(np.linalg.norm(b - a) / step))
        out += [a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:]]
    return np.array(out)


def ring(c, r, z, n=60):
    a = np.linspace(0, 2 * np.pi, n)
    return np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(n, z)])


CURVES = {"Q3": dens(T["Q3"]), "S1": dens(T["S1"]), "L": dens(T["L"]), "Lout": dens(T["L_out"]), "S2": dens(T["S2"]), "B": dens(T["B"]),
          "Q2": dens(T["Q2"]), "Q1": dens(T["Q1"]), "vol": ring(M["volcano"]["c"], M["volcano"]["r0"], M["volcano"]["h"]),
          "F1": dens(M["F1"]), "courtB": dens(np.array(M["court"])[[2, 3]]), "court": dens(np.array(M["court"])[[0, 1, 2, 3, 0]])}

_c = np.array(M["court"])[:, :2]
_uB, _uD = _c[3] - _c[2], _c[1] - _c[2]
_uB, _uD = _uB / np.linalg.norm(_uB), _uD / np.linalg.norm(_uD)


def crt(u, v):
    """Point of the court: u along the F1 wall, v away from it, metres."""
    return [*(_c[2] + _uB * u + _uD * v), 0.0]


_f = np.array(M["F1"], float)
_t = [(np.array(T["S1"][-1]) + np.array(T["S2"][0]))[i] / 2 for i in (0, 1)]
CURVES["W"] = np.vstack([dens(T["Q2"]), dens(T["S1"])])               # the whole west lip up to the spine
CURVES["hump"] = ring([_t[0], _t[1] + 1.05], 2.26, 0.0)             # slab joint round the mound at the spine
CURVES.update({
    "F1b": dens([[*p[:2], 0.0] for p in _f if p[0] < 19.2 and p[1] < 27]), "Q4": dens(T["Q4"]),
    "cbase": dens([crt(2.57, 2.08), crt(17.67, 2.08)]), "cside1": dens([crt(17.67, 2.08), crt(17.67, 13.58)]),
    "cedge": dens([crt(0, 0), crt(20.24, 0)]), "mast2": dens([[18.7, 5.8, 0], [18.7, 5.8, 8.5]]),
    "corner": dens([[-0.23, 26.33, 0.0], [-0.23, 26.33, 1.8]]),
    "mast1": dens([[1.55, 22.4, 0], [1.55, 22.4, 8.5]])})
_SURF = []


def surf_z(P):
    if not _SURF:
        res = t16.build(verbose=False)
        _SURF.append((res, [n for n in ("bowl", "bowlS", "bowlE", "hump") if n in res["polys"]]))
    import shapely
    res, regs = _SURF[0]
    near = np.argmin([shapely.distance(res["polys"][n], shapely.points(P)) for n in regs], axis=0)
    return np.choose(near, [res["fn"][n](P) for n in regs])


def hit(cam, q):
    """Point of the bowl surface seen at pixel q."""
    f, R, C, c = cam
    d = np.array([(q[0] - c[0]) / f, (q[1] - c[1]) / f, 1.0]) @ R
    t = np.linspace(0.5, 45, 2500)
    P = C + t[:, None] * d
    e = P[:, 2] - surf_z(P[:, :2])
    k = np.nonzero((e[:-1] > 0) & (e[1:] <= 0))[0][0]
    w = e[k] / (e[k] - e[k + 1])
    return P[k] + w * (P[k + 1] - P[k])


FRAMES = json.loads((HERE / "frames16.json").read_text(encoding="utf-8"))


def rot(rv):
    a = np.linalg.norm(rv)
    if a < 1e-12:
        return np.eye(3)
    k = rv / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def look(C, tgt, roll=0.0):
    z = np.asarray(tgt, float) - C
    z /= np.linalg.norm(z)
    up = np.array([0, 0, 1.0]) if abs(z[2]) < 0.98 else np.array([0, 1.0, 0])
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c, s = np.cos(roll), np.sin(roll)
    return np.array([c * x + s * y, -s * x + c * y, z])


def proj(cam, X):
    f, R, C, (cx, cy) = cam
    p = (np.asarray(X, float) - C) @ R.T
    w = p[..., 2]
    s = np.where(w > 0.05, w, np.nan)
    return np.stack([cx + f * p[..., 0] / s, cy + f * p[..., 1] / s], -1), w


def pose(name, f0=None, verbose=True, tries=14):
    fr = FRAMES[name]
    W, H = fr["size"]
    cc = tuple(fr.get("c", (W / 2, H / 2)))
    pts = [(np.array(p, float), np.array(q, float)) for p, q in fr.get("points", [])]
    pts += [(hit(load(n), a), np.array(b, float)) for n, a, b in fr.get("match", [])]
    lines = [(k, dens(np.array(v, float), 6.0)) for k, v in fr.get("lines", [])]
    rng = np.random.default_rng(1)
    best = None
    fg = f0 or fr.get("f", 720.0)

    def cam_of(x, R0):
        return (np.exp(x[6]) * fg, rot(x[3:6]) @ R0, x[:3], cc)

    def res(x, R0, soft):
        cam = cam_of(x, R0)
        r = []
        for X, q in pts:
            p, w = proj(cam, X)
            r += list((p - q) * 1.5 if np.isfinite(p).all() else [200, 200])
        for k, L in lines:
            p, w = proj(cam, CURVES[k])
            ok = np.isfinite(p).all(axis=1) & (np.abs(p) < 5000).all(axis=1)
            if ok.sum() < 4:
                r += [200] * len(L)
                continue
            d, j = cKDTree(p[ok]).query(L)
            r += list(np.minimum(d, 200) * (8.0 / max(len(L), 8)) ** 0.5)
        r.append((x[6]) / (0.02 if f0 or fr.get("fix_f") else 0.35) * 3)
        return np.array(r)
    for k in range(tries):
        C0 = np.array(fr["cam"], float) + (rng.normal(0, 1.6, 3) if k else 0)
        C0[2] = max(C0[2], 2.0)
        R0 = look(C0, fr["target"], fr.get("roll", 0.0))
        x = np.concatenate([C0, np.zeros(4)])
        try:
            for loss, sc in (("soft_l1", 30.0), ("soft_l1", 6.0), ("soft_l1", 2.0)):
                s = least_squares(res, x, args=(R0, sc), loss=loss, f_scale=sc, max_nfev=60)
                x = s.x
        except ValueError:
            continue
        e = np.median(np.abs(res(x, R0, 1)[:-1]))
        q = s.cost
        if best is None or q < best[0]:
            best = (q, x, R0, e)
    q, x, R0, e = best
    cam = cam_of(x, R0)
    if verbose:
        print(f"{name}: cost {q:.1f} median {e:.2f} px  f {cam[0]:.0f}  C {cam[2].round(2)}")
        for X, qq in pts:
            print("   point", X.round(2), qq, "->", proj(cam, X)[0].round(1))
    return cam


def load(name):
    d = json.loads((HERE / "poses" / f"{name}.json").read_text())
    return d["f"], np.array(d["R"]), np.array(d["C"]), tuple(d["c"])


def draw(name, cam, out, scale=1.6):
    import cv2
    fr = FRAMES[name]
    im = cv2.imread(str(t16.HERE.parents[1] / "foto_parka" / fr["file"]))
    im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    col = {"Q3": (0, 0, 255), "L": (0, 160, 255), "Lout": (0, 255, 255), "S2": (255, 0, 255), "B": (255, 0, 160), "Q2": (0, 0, 255),
           "Q1": (0, 100, 255), "S1": (0, 200, 200), "vol": (0, 255, 0), "Q4": (255, 0, 0), "F1b": (0, 255, 0), "cbase": (0, 128, 255), "cside1": (0, 128, 255), "mast2": (255, 0, 255), "mast1": (255, 0, 255), "F1": (255, 120, 0), "court": (255, 255, 0)}
    for k, c in col.items():
        p, w = proj(cam, CURVES[k])
        for a, b in zip(p[:-1], p[1:]):
            if np.isfinite(a).all() and np.isfinite(b).all() and np.abs(np.r_[a, b]).max() < 4000:
                cv2.line(im, tuple(int(v * scale) for v in a), tuple(int(v * scale) for v in b), c, 1, cv2.LINE_AA)
    cv2.imwrite(str(out), im, [1, 90])


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for n in sys.argv[2:]:
        c = pose(n)
        draw(n, c, out / f"pose_{n}.jpg")
        (HERE / "poses").mkdir(exist_ok=True)
        (HERE / "poses" / f"{n}.json").write_text(json.dumps({"f": c[0], "R": c[1].tolist(), "C": c[2].tolist(), "c": list(c[3])}))
