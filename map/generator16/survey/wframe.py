"""Frame W of the survey: real metres, X along the plan, Y up the plan, Z up, origin at F1, z = 0 on the local floor.

frame.json holds the ten aerial cameras of 2021 from the photogrammetry (COLMAP, scale from the court markings) and the
smooth surface of the floor in the coordinates of that model.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
_f = json.loads((HERE / "frame.json").read_text())
cB = {n: {k: (np.array(v) if isinstance(v, list) else v) for k, v in c.items()} for n, c in _f["cameras"].items()}
_g = np.array(_f["floor"])


def g(U, V):
    X, Y = (np.asarray(U, float) - 640) / 300, (np.asarray(V, float) - 426) / 300
    return np.stack([X * 0 + 1, X, Y, X * X, X * Y, Y * Y, X ** 3, X * X * Y, X * Y * Y, Y ** 3], -1) @ _g


def proj(c, X):
    q = X @ c["R"].T + c["t"]
    z = q[..., 2]
    x, y = q[..., 0] / z, q[..., 1] / z
    r2 = x * x + y * y
    k = 1 + c["k"] * r2
    return c["f"] * x * k + c["cx"], c["f"] * y * k + c["cy"], z, r2


def ray(c, u, v):
    x, y = (np.asarray(u, float) - c["cx"]) / c["f"], (np.asarray(v, float) - c["cy"]) / c["f"]
    X, Y = x, y
    for _ in range(20):
        k = 1 + c["k"] * (X * X + Y * Y)
        X, Y = x / k, y / k
    d = np.stack([X, Y, np.ones_like(X)], -1) @ c["R"]
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def hit(c, u, v, z):
    o, d = -c["R"].T @ c["t"], ray(c, u, v)
    return o + d * ((z - o[2]) / d[..., 2])[..., None]


S107 = 1.07
T = cB["dron/fk_01_drone_topdown.jpg"]
Z0 = -45.055
_o = hit(T, 452.8, 506.1, Z0)[:2]
_th = np.radians(.35)
_R = np.array([[np.cos(_th), -np.sin(_th)], [np.sin(_th), np.cos(_th)]])


def b2w(X):
    X = np.asarray(X, float)
    a = -(X[..., :2] - _o) * S107 @ _R.T
    u, v, _, _ = proj(T, X)
    return np.concatenate([a, (S107 * (X[..., 2] - Z0 - g(u, v)))[..., None]], -1)


def W(u, v, hB=0.):
    """Top-down pixel + height in the model."""
    return b2w(hit(T, u, v, Z0 + hB))


def w2b(P):
    P = np.asarray(P, float)
    xy = -(P[..., :2] @ _R) / S107 + _o
    z = np.full(P.shape[:-1], Z0) + P[..., 2] / S107
    for _ in range(3):
        X = np.concatenate([xy, z[..., None]], -1)
        u, v, _a, _b = proj(T, X)
        z = Z0 + P[..., 2] / S107 + g(u, v)
    return np.concatenate([xy, z[..., None]], -1)


def Wz(u, v, zw):
    """Top-down pixel + height above the local floor."""
    return b2w(hit(T, u, v, Z0 + g(u, v) + zw / S107))


def px(P, cam=None):
    u, v, _a, _b = proj(cam or T, w2b(P))
    return u, v
