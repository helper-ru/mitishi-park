"""QA16 terrain: a height field measured from the real photographs, not from the old plan.

All lines come from measure.json (metres, origin at the corner F1, X along the long side, Y up the plan, Z up;
the street, the court, the bowl floor and the path share the level 0, as in the park). A transition is defined by its lip line
with heights and one radius. The point cloud gave about 3 m for all of them; the end of the spine, seen square on in one frame, and the foot
of Q2 give 2.4 m, as the riders of the park remember them. plan0() leads from the built surface back to the measured one:
the paint sampled from the photographs keeps its place along the arc. QA20 compares every radius with the photographs once more
(rays through the pixels of the pipe, nine frames for the south wall): the crest of the funbox B, the low part of Q3, the volcano.
The heights along the lips are level runs and straight ramps with a sharp bend between them (M["lips"][..]["zp"], solved on the frame
youtube_kadry_2/A0AGcscCXD8_kadr3 and seen on v1_064, v1_112, v2_126, v2_153); the traced heights stay in the file for the paint.

surface(P) of each region gives the height; build() triangulates all regions together and puts vertical walls
where two regions meet at different heights.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import contourpy
import shapely
import triangle as tr
from scipy import sparse
from scipy.interpolate import CubicSpline
from scipy.sparse.linalg import splu
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union

import border26

HERE = Path(__file__).resolve().parent
COURT_TO_WALL = 0.9
EAST_EDGE = 47.45                 # x of the concrete edge along the east path
CURB = 0.37                       # width of the light border of the paths
M = json.loads((HERE / "measure.json").read_text(encoding="utf-8"))
R0 = 3.0                                    # radius measured on the photographs, m
R, R_STREET, R_VOLCANO = 2.4, 2.4, 2.6      # radii as built, m: 2.4 read off the end of the spine (hd_188) and the foot of Q2 (v1_064)
W_ROLL = {"A": (3.35, 3.10), "B": (3.0, 3.24)}                # length of the concrete roll-ins: traced, as built
NOSE = {"A": 0.35, "B": 0.35}                # radius of the crest of a roll-in: a short clear bend (v1_112, v1_014, v2_123)
Z0 = {}                                     # heights of the lips before they were levelled (smooth_lips)
LEVEL = True
SURROUND = False                            # the street, the alley and the paths to them (build_scene16.py --env full)


def measured():
    """The surface exactly as the photographs gave it: murals16.py and stains16.py sample their pictures on it."""
    global R, R_STREET, R_VOLCANO, LEVEL
    M["F1"] = M["F1_old"]
    R, R_STREET, R_VOLCANO, LEVEL = R0, R0, 2.75, False
    NOSE.update(A=1.0, B=1.0)
    for k, (a, _) in list(W_ROLL.items()):
        W_ROLL[k] = (a, a)


def arr(name, src=None):
    return np.array((src or M)[name], float)


def quarter(d, H, r=R):
    """Height of a circular transition at the distance d from its lip."""
    w = np.sqrt(np.maximum(2 * r * H - H * H, 1e-9))
    t = np.clip(w - d, 0, None)
    return np.where(d <= 0, H, r - np.sqrt(np.maximum(r * r - np.minimum(t, r) ** 2, 0)))


def width(H, r=R):
    """Length of a circular transition in plan."""
    return np.sqrt(np.maximum(2 * r * H - H * H, 1e-9))


def rows_at(H, r, n):
    """Distances from the lip of n rows of points at equal steps of the angle."""
    a = np.arccos(np.clip(1 - H / r, -1, 1))
    return [np.maximum(width(H, r) - r * np.sin(a * (1 - k / n)), 0) + (0.05 if k == n else 0) for k in range(1, n + 1)]


def nose(H, w, r):
    """Length in plan of the crest of a roll-in."""
    th = 2 * np.arctan(H / w)
    return np.minimum(r, 0.45 * w / np.sin(th)) * np.sin(th)


def rolled(d, H, w, r=1.0):
    """Two tangent arcs: a rounded crest and a concave foot (no lip, no coping)."""
    th = 2 * np.arctan(H / w)
    rs = w / np.sin(th)
    r1 = np.minimum(r, 0.45 * rs)
    r2 = rs - r1
    x1 = r1 * np.sin(th)
    top = H - (r1 - np.sqrt(np.maximum(r1 ** 2 - np.clip(d, 0, x1) ** 2, 0)))
    bot = r2 - np.sqrt(np.maximum(r2 ** 2 - np.clip(w - d, 0, r2) ** 2, 0))
    return np.where(d <= x1, top, np.where(d >= w, 0.0, bot))


def bank(d, H, w, r=1.2):
    """Straight slope of width w with a rounded foot."""
    w = np.asarray(w, float)
    z = H * (1 - d / w)
    k = H / w
    foot = r * (np.sqrt(1 + k * k) - 1) / np.maximum(k, 1e-6)          # tangent length at the foot
    x = w + foot - d
    arc = r - np.sqrt(np.maximum(r * r - np.clip(x, 0, r) ** 2, 0))
    lim = foot * (1 + 1 / np.sqrt(1 + k * k))
    return np.where(d <= 0, H, np.where(x <= 0, 0.0, np.where(x < lim, arc, np.clip(z, 0, None))))


class Lip:
    """Polyline with heights; nearest point, side and interpolated value."""

    def __init__(self, pts):
        self.p = np.asarray(pts, float)
        self.a = self.p[:-1]
        self.b = self.p[1:]
        self.L = np.linalg.norm(self.b[:, :2] - self.a[:, :2], axis=1)
        self.s0 = np.concatenate([[0], np.cumsum(self.L)])

    def near(self, P):
        """Distance, length along the line, height and side of the nearest point. Many points are taken in fields of 1.5 m: only the parts of
        the line that can be the nearest for some point of the field are looked at, the result is the same."""
        P = np.asarray(P, float)
        n = len(self.a)
        if len(P) < 1500 or n < 24 or not np.isfinite(P).all():
            return self._near(P, range(n))
        _, inv = np.unique(np.floor(P / 1.5).astype(np.int64), axis=0, return_inverse=True)
        inv = np.asarray(inv).ravel()
        order = np.argsort(inv, kind="stable")
        out = [np.zeros(len(P)) for _ in range(4)]
        a, d = self.a[:, :2], self.b[:, :2] - self.a[:, :2]
        q = np.maximum((d * d).sum(1), 1e-18)
        for ix in np.split(order, np.cumsum(np.bincount(inv))[:-1]):
            lo, hi = P[ix].min(0), P[ix].max(0)
            c, r = (lo + hi) / 2, np.hypot(*(hi - lo)) / 2
            t = np.clip(((c - a) * d).sum(1) / q, 0, 1)
            e = np.hypot(*(a + t[:, None] * d - c).T)
            for o, v in zip(out, self._near(P[ix], np.nonzero(e <= e.min() + 2 * r + 1e-6)[0])):
                o[ix] = v
        return tuple(out)

    def _near(self, P, segments):
        best = np.full(len(P), np.inf)
        s = np.zeros(len(P))
        z = np.zeros(len(P))
        side = np.zeros(len(P))
        for i in segments:
            d = (self.b[i, :2] - self.a[i, :2]) / max(self.L[i], 1e-9)
            r = P - self.a[i, :2]
            t = np.clip(r @ d, 0, self.L[i])
            q = r - t[:, None] * d
            e = np.hypot(q[:, 0], q[:, 1])
            m = e < best - 1e-12
            best[m] = e[m]
            s[m] = self.s0[i] + t[m]
            z[m] = self.a[i, 2] + (self.b[i, 2] - self.a[i, 2]) * t[m] / max(self.L[i], 1e-9)
            side[m] = (d[0] * r[:, 1] - d[1] * r[:, 0])[m]
        return best, s, z, side

    @property
    def xy(self):
        return self.p[:, :2]


def lip_foot(lip, p):
    """Nearest point of a lip in plan."""
    v = lip.b[:, :2] - lip.a[:, :2]
    t = np.clip(((p - lip.a[:, :2]) * v).sum(1) / np.maximum((v * v).sum(1), 1e-12), 0, 1)
    q = lip.a[:, :2] + v * t[:, None]
    return q[np.argmin(((q - p) ** 2).sum(1))]


RAMP_K = 0.35
Q4_END = 1.06                                   # width in plan of the steep west end of the street radius, m (edge on the photograph of the wall)
VOLCANO_K = 0.12                                # soft valley between the ridge and the volcano (hd_150t, v1_016)


def tilt(P, z):
    """The bowl floor drains to the open east side: +12 cm at the funbox, -9 cm at the path (measured, about 1 %)."""
    X, Y = P[:, 0], P[:, 1]
    t = np.interp(X, [20, 24, 30, 36, 42, 50], [0.13, 0.095, 0.035, -0.025, -0.065, -0.095])
    k = np.clip((21 - Y) / 6, 0, 1) * np.clip((Y + 1) / 4, 0, 1)
    return z + t * k * k * (3 - 2 * k) * np.clip(1 - z, 0, 1)


def fair(P, hold=None, step=0.12, lam_xy=0.0008, lam_z=0.008):
    """Traced lip -> the bent pipe of the park: straight pieces and round arcs. Least squares against the tracing with the
    sum of the jumps of curvature as the penalty in plan (so the curvature is constant piece by piece) and with the
    squared curvature in height. hold: weight per input point.
    Returns the points and the positions of the input points among them."""
    P = np.asarray(P, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]
    n = max(8, int(np.ceil(s[-1] / 0.04)) + 1)
    S = np.linspace(0, s[-1], n)
    X = np.column_stack([np.interp(S, s, P[:, k]) for k in range(3)])
    w = np.ones(n) if hold is None else np.interp(S, s, hold)
    w[:2] = w[-2:] = 1e6
    out = X.copy()
    h = S[1]
    d3 = sparse.diags([-1.0, 3.0, -3.0, 1.0], [0, 1, 2, 3], shape=(n - 3, n)) / h ** 3
    d2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n)) / h ** 2
    q = np.ones(n - 3)
    for _ in range(60):                                                        # reweighting: |jump| instead of jump squared
        lu = splu((sparse.diags(w) + lam_xy * D3W(d3, q)).tocsc())
        for k in (0, 1):
            out[:, k] = lu.solve(w * X[:, k])
        q = 1 / np.sqrt(((d3 @ out[:, :2]) ** 2).sum(axis=1) + 0.02 ** 2)
    out[:, 2] = splu((sparse.diags(w) + lam_z * d2.T @ d2).tocsc()).solve(w * X[:, 2])
    m = max(2, int(round(s[-1] / step)) + 1)
    T = np.linspace(0, s[-1], m)
    Q = np.column_stack([np.interp(T, S, out[:, k]) for k in range(3)])
    Q[0], Q[-1] = P[0], P[-1]
    return Q, np.round(s / s[-1] * (m - 1)).astype(int)


def D3W(d, q):
    return d.T @ sparse.diags(q) @ d


def bent(V, h=0.12):
    """Pipe of straight pieces: V = corners x, y, bend radius (0 = mitre) -> points in plan."""
    V = np.asarray(V, float)
    out = [V[0, :2]]
    for a, (b, r), c in zip(V[:-2, :2], [(v[:2], v[2]) for v in V[1:-1]], V[2:, :2]):
        u, w = (a - b) / np.linalg.norm(a - b), (c - b) / np.linalg.norm(c - b)
        th = np.arccos(np.clip(u @ w, -1, 1))
        if r < 1e-3 or np.pi - th < 1e-3:
            out.append(b)
            continue
        tl = r / np.tan(th / 2)
        p, q = b + u * tl, b + w * tl
        o = b + (u + w) / np.linalg.norm(u + w) * r / np.sin(th / 2)
        a0, a1 = [np.arctan2(*(x - o)[::-1]) for x in (p, q)]
        d = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        for t in np.linspace(0, 1, max(2, int(np.ceil(abs(d) * r / h))) + 1):
            out.append(o + r * np.array([np.cos(a0 + d * t), np.sin(a0 + d * t)]))
    out.append(V[-1, :2])
    keep, res = np.array(out), []
    for a, b in zip(keep[:-1], keep[1:]):                                      # straight runs in steps for the heights
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / 0.25)))
        res += [a + (b - a) * k / n for k in range(n)]
    return np.array(res + [keep[-1]])


def knots(xy, zp):
    """Heights along a line in plan from a few knots x, y, z, straight between them -> points x, y, z with every knot as a vertex, their places s."""
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    ln, K = LineString(xy), np.array(zp, float)
    ks = np.array([ln.project(Point(k[:2])) for k in K])
    ks[ks < 0.05], ks[ks > s[-1] - 0.05] = 0.0, s[-1]
    t = np.unique(np.r_[s[np.abs(s[:, None] - ks[None]).min(1) > 0.06], ks, s[[0, -1]]])
    return np.column_stack([np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1]), np.interp(t, ks, K[:, 2])]), t, s


def smooth_lips(T):
    """The lips as they are built (M["lips"], survey/mklips.py): mitred and bent pipe for Q2, S1, S2, Q3, Q4 and L, a smooth curve
    for the concrete roll-in A and the top of the funbox B. The heights are level runs and straight ramps (knots); the traced ones
    go to Z0 for the paint. T["ix"][name][i] is the new index of the traced point i."""
    if "ix" in T:
        return
    T["ix"] = {}

    def near(Q, P):
        return np.maximum.accumulate([int(np.argmin(np.hypot(*(Q[:, :2] - p[:2]).T))) for p in P])
    for spec in M["lips"].values():
        keys = spec["keys"]
        P = np.vstack([arr(keys[0], T)] + [arr(k, T)[1:] for k in keys[1:]])
        xy = bent(spec["v"])
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
        z = Lip(P).near(xy)[2]
        if spec["dz"]:
            z = z + np.interp(s, *np.array(spec["dz"], float).T)
        z = np.convolve(np.pad(z, 3, mode="edge"), np.array([1, 2, 3, 4, 3, 2, 1]) / 16.0, mode="valid")
        Q, t, _ = knots(xy, spec["zp"])
        z = np.interp(t, s, z)
        if not LEVEL:
            Q[:, 2] = z
        ix = near(Q, P)
        ix[0], ix[-1] = 0, len(Q) - 1
        i = 0
        for k in keys:
            n = len(T[k])
            j = ix[i:i + n]
            T[k] = Q[j[0]:j[-1] + 1].tolist()
            Z0[k] = z[j[0]:j[-1] + 1]
            T["ix"][k] = [int(v) for v in j - j[0]]
            i += n - 1
    T["N4"][0] = T["Q4"][-1]
    for k, a, b in (("A", "Q1", "Q2"), ("B", "S2", "Q3")):                      # poured concrete between the pipes
        P = arr(k, T)
        P[0], P[-1] = [*T[a][-1][:2], Z0[a][-1] if a in Z0 else T[a][-1][2]], [*T[b][0][:2], Z0[b][0]]
        if LEVEL and k == "B":                                                  # the clear edge read off v1_014, v1_016 and hd_150t
            c = arr("crest_B")
            P = np.column_stack([c, Lip(P).near(c)[2]])
            P[0], P[-1] = [*T[a][-1][:2], Z0[a][-1]], [*T[b][0][:2], Z0[b][0]]
        Q, ix = fair(P)
        Z0[k] = Q[:, 2].copy()
        if LEVEL and k == "A":                                                  # the traced bank ends at the level of the deck
            z0 = P[0, 2]
            Q[:, 2] = z0 + (M["deck_z"] - z0) * np.clip((Q[:, 2] - z0) / (1.795 - z0), 0, 1)
            Q[-1, 2] = M["deck_z"]
        elif LEVEL:
            zp = [[*Q[0, :2], T["S2"][-1][2]], *M["roll_B"], [*Q[-1, :2], T["Q3"][0][2]]]
            q, t, s = knots(Q[:, :2], zp)
            w = np.minimum(0.45, np.minimum(t, t[-1] - t))                        # poured by hand: the bends of its height are rounded
            q[:, 2] = np.mean([np.interp(t + w * k, t, q[:, 2]) for k in np.linspace(-1, 1, 9)], axis=0)
            Z0[k] = np.interp(t, s, Z0[k])
            Q, ix = q, near(q, arr(k, T))
            ix[0], ix[-1] = 0, len(Q) - 1
        T[k], T["ix"][k] = Q.tolist(), [int(v) for v in ix]


def smax(a, b, k=0.06):
    """Smooth maximum: soft valley where two slopes meet."""
    k = np.maximum(k * np.clip(np.minimum(a, b) / 0.08, 0, 1), 1e-6)      # no lift on the flat floor
    h = np.clip(0.5 + 0.5 * (a - b) / k, 0, 1)
    return b + (a - b) * h + k * h * (1 - h)


class Model:
    def __init__(self):
        T = M["top"]
        T["Q1"][0] = [*M["deckD"][1][:2], T["Q1"][0][2]]          # the lip runs up to the north wall
        smooth_lips(T)
        if len(M["Q3_end"]) == 3:                                 # QA30: pipe and slope run on to the end wall (v1_050), before there was a twisted piece of 31 cm
            x, y = M["Q3_end"][2][0], M["Q3_end"][1][1]               # exactly in the plane of the end wall, else a gap of 1 cm swallows it
            T["Q3"][-1] = [x, y, T["Q3"][-1][2]]
            M["Q3_end"] = [[x, y, M["Q3_end"][1][2]], M["Q3_end"][2]]
        self.ix = T["ix"]
        self.L = {k: Lip(v) for k, v in T.items() if k != "ix"}
        self.f1 = arr("F1")
        W = np.vstack([arr("Q1", T), arr("A", T)[1:], arr("Q2", T)[1:], arr("S1", T)[1:]])
        E = np.vstack([arr("S2", T), arr("B", T)[1:], arr("Q3", T)[1:]])
        self.lipW, self.lipE = Lip(W), Lip(E)
        z0 = {k: Z0[k] if k in Z0 and len(Z0[k]) == len(T[k]) else np.array(T[k], float)[:, 2] for k in T if k != "ix"}
        self.hW = np.r_[z0["Q1"], z0["A"][1:], z0["Q2"][1:], z0["S1"][1:]]
        self.hE = np.r_[z0["S2"], z0["B"][1:], z0["Q3"][1:]]
        self.hL, self.hQ4 = z0["L"], np.r_[z0["Q4"], z0["N4"][1:]]
        self.lipL = Lip(T["L"])
        self.lipLo = Lip(T["L_out"])
        self.lipQ4 = Lip(np.vstack([arr("Q4", T), arr("N4", T)[1:]]))      # with the short west side (fk_sajt_07, _08)
        self.sQ1 = self.L["Q1"].s0[-1]
        self.sA = self.sQ1 + self.L["A"].s0[-1]
        self.sS2 = self.L["S2"].s0[-1]
        self.sB = self.sS2 + self.L["B"].s0[-1]
        self.sQ4 = self.lipQ4.s0[-1] - self.L["N4"].s0[-1]
        self.hS = float(self.L["S1"].p[-1, 2])                    # height of the spine at its end
        self.vol = dict(M["volcano"], r0=M["volcano"]["r0_built" if LEVEL else "r0"])
        self.ridge = Lip(M["ridge"])
        self._polys()
        self._decks()

    # ---- transitions of the bowl ------------------------------------------------------------------------
    def past(self, P, key, end):
        """Metres past the end (-1) or the start (0) of a pipe, measured in plan along the pipe. The profile changes over this
        coordinate: the nearest position on the lip jumps where the lip bends towards the bowl and made a step of 6 cm."""
        p = self.L[key].p[:, :2]
        n = min(3, len(p) - 1)
        a, b = (p[-1 - n], p[-1]) if end else (p[0], p[n])
        return (np.asarray(P, float)[:, :2] - (b if end else a)) @ ((b - a) / np.linalg.norm(b - a))

    def west(self, P):
        d, s, H, _ = self.lipW.near(P)
        q = quarter(d, H)
        w = W_ROLL["A"][1]
        k = np.clip((self.past(P, "Q1", -1) + 0.2) / 1.6, 0, 1) * np.clip((0.3 - self.past(P, "Q2", 0)) / 1.3, 0, 1)
        k = k * k * (3 - 2 * k)
        return q * (1 - k) + rolled(d, H, w, NOSE["A"]) * k

    def east(self, P):
        d, s, H, _ = self.lipE.near(P)
        q = quarter(d, H)
        # the radius of the spine goes on to the end of its pipe: 300 points of the mural matched between seven frames
        # lie on this surface within 11 cm at the bend (a blend that starts 1.6 m earlier is 30 cm too high there)
        k = np.clip((self.past(P, "S2", -1) + 0.4) / 1.7, 0, 1) * np.clip((1.0 - self.past(P, "Q3", 0)) / 2.2, 0, 1)
        k = k * k * (3 - 2 * k)
        return q * (1 - k) + rolled(d, H, W_ROLL["B"][1], NOSE["B"]) * k

    def hump(self, P):
        """The mound at the end of the spine: across it the radius of the spine goes on, along it a soft back falls to
        the round slab joint 3.35 m from the tip. Measured in the aerial point cloud (0.66 m high 1 m from the tip, 0.46 at
        1.6, 0.20 at 2.3, 0.03 at 3.2) and in v1_092, v1_114, v2_060. No edge and no flat top."""
        P = np.asarray(P, float)
        u = np.maximum(np.abs(P[:, 0] - self.tip[0]) - 0.05, 0)
        v = np.maximum(P[:, 1] - self.tip[1], 0)
        h = np.where(v < 0.66, 0.57 * v * v, (v - 0.33) / 1.33)
        z = quarter(np.hypot(u, h), self.hS)
        cap = 0.72 - 0.03 * v
        k = 0.02 + 0.20 * np.clip(v / 0.5, 0, 1)
        m = np.clip(0.5 + 0.5 * (cap - z) / k, 0, 1)
        return cap + (z - cap) * m - k * m * (1 - m)

    def hump_outline(self):
        w = width(self.hS)
        a = np.linspace(0, np.pi, 49)
        x, y = self.tip
        q = np.column_stack([x + (w + 0.05) * np.cos(a), y + 0.33 + 1.33 * w * np.sin(a)])
        return Polygon(np.vstack([[x + w + 0.05, y], q, [x - w - 0.05, y]]))

    def volcano(self, P):
        d = np.linalg.norm(P - np.array(self.vol["c"]), axis=1) - self.vol["r0"]
        return quarter(np.maximum(d, 0), self.vol["h"], R_VOLCANO)

    def ridge_z(self, P):
        d, s, H, _ = self.ridge.near(P)
        w = M["ridge_w"]
        return np.where(d < w, H * np.cos(np.pi * np.clip(d / w, 0, 1) / 2) ** 2, 0.0)

    def l_hip(self):
        """Corner of the L pipe at its west end with the directions away from its two arms: the two faces meet in one sharp edge
        that runs from the corner of the pipe down to the floor (y1_120, v1_104, v1_184)."""
        p = self.lipL.xy
        u = np.diff(p, axis=0) / self.lipL.L[:, None]
        i = 1 + int(np.argmax([(p[k, 1] < p[0, 1] - 0.3) * (u[k - 1, 1] * -1) * u[k, 0] for k in range(1, len(u))]))
        return p[i], u[i - 1], -u[i]

    def l_way(self, P):
        d, s, H, _ = self.lipL.near(P)
        c, a, b = self.l_hip()
        q = np.asarray(P, float)[:, :2] - c
        x, y = q @ a, q @ b
        return np.where((x > 0) & (y > 0), np.maximum(x, y), d), H

    def lwall(self, P):
        return quarter(*self.l_way(P))

    def z_bowl(self, P):
        P = np.asarray(P, float)
        z = np.maximum(self.west(P), self.east(P))
        z = smax(smax(z, self.ridge_z(P), 0.05), self.volcano(P), VOLCANO_K if LEVEL else 1e-6)
        z = np.maximum(z, self.z_toe_bank(P))
        z = np.maximum(z, self.lwall(P))
        return tilt(P, np.where(z < 0.004, 0.0, z))

    def z_bowl_s(self, P):
        """South part: no L wall (its end is a vertical face on the line of the drop)."""
        P = np.asarray(P, float)
        z = np.maximum(np.maximum(self.west(P), self.east(P)), 0)
        z = smax(smax(z, self.ridge_z(P), 0.05), self.volcano(P), VOLCANO_K if LEVEL else 1e-6)
        return tilt(P, np.where(z < 0.004, 0.0, z))

    def z_hump(self, P):
        P = np.asarray(P, float)
        z = self.hump(P)
        return tilt(P, np.where(z < 0.004, 0.0, z))

    def plan0(self, P):
        """Place on the measured surface (radius R0) with the same way down from the lip: the paint and the stains were sampled there."""
        P = np.asarray(P, float)[:, :2]
        best, out = np.full(len(P), 1e9), P.copy()
        for lip, h0, r, roll in ((self.lipW, self.hW, R, (self.sQ1, self.sA, W_ROLL["A"])), (self.lipE, self.hE, R, (self.sS2, self.sB, W_ROLL["B"])),
                                 (self.lipL, self.hL, R, None), (self.lipQ4, self.hQ4, R_STREET, None)):
            d, s, H, _ = lip.near(P)
            H0 = np.interp(s, lip.s0, h0)
            w1, w0 = width(H, r), width(H0, R0)
            a1, a0 = np.arccos(np.clip(1 - H / r, -1, 1)), np.arccos(np.clip(1 - H0 / R0, -1, 1))
            down = r * (a1 - np.arcsin(np.clip((w1 - np.minimum(d, w1)) / r, 0, 1)))       # way along the arc
            if lip is self.lipE:                                                            # the piece of the King reaches the pipe (hd_188, v1_102, v1_064)
                k = np.interp(s - self.sB, [-0.05, 1.25, 4.45, 6.65], [0, 1, 1, 0])
                down = down + 0.28 * k * np.clip(1 - down / (r * a1), 0, 1)
            e = w0 - R0 * np.sin(np.clip(a0 - down / R0, 0, None)) - np.minimum(d, w1)
            if roll:                                                                        # A: along the slope; B: the traced crest lies elsewhere, place for place
                k = np.clip((np.minimum(s - roll[0], roll[1] - s)) / 1.2, 0, 1)
                e = e * (1 - k) + np.minimum(d, roll[2][1]) * (roll[2][0] / roll[2][1] - 1) * 0.5 * k * (lip is self.lipW)
            e = e * np.clip(1 - (d - w1) / 1.0, 0, 1)                                       # fades out on the floor
            q = np.array([lip_foot(lip, p) for p in P]) if len(P) else P
            m = (d < best) & (d > 1e-6)
            out[m] = (P + (P - q) / np.maximum(d, 1e-6)[:, None] * e[:, None])[m]
            best = np.minimum(best, d)
        c, r0, h = np.array(self.vol["c"]), self.vol["r0"], self.vol["h"]
        q = np.linalg.norm(P - c, axis=1)
        d, w1, w0 = q - r0, float(width(h, R_VOLCANO)), float(width(h, 2.75))
        m = (d > 1e-6) & (d < w1 + 1) & (d < best)
        x = np.minimum(d, w1) * (w0 / w1 - 1) * 0.4 * np.clip(1 - (d - w1) / 1.0, 0, 1)
        out[m] = (P + (P - c) / np.maximum(q, 1e-6)[:, None] * x[:, None])[m]
        return out

    # ---- the raised north-east plaza ----------------------------------------------------------------------
    def plaza(self, Y):
        y0 = np.array([11.0, 14.6, 16.0, 18.0, 21.0, 24.0, 27.0, 29.0, 40.0])
        zz = np.array([0.45, 0.46, 0.48, 0.50, 0.54, 0.59, 0.63, 0.65, 0.65])
        return np.interp(Y, y0, zz)

    @staticmethod
    def ramp(Y):
        """South ramp of the plaza, 0..1: a radius at the foot, then a straight slope up to a sharp break (fk_sajt_18, 20, 23)."""
        y1, y0 = M["ramp_v"]
        k = RAMP_K                                       # part of the radius in the length of the ramp
        t = np.clip((Y - y0) / (y1 - y0), 0, 1)
        g = 1 / (1 - k / 2)
        return np.where(t < k, g * t * t / (2 * k), 1 - g * (1 - t))

    def z_toe_bank(self, P):
        """West edge of the plaza: a slope 2.5 m wide between M3 and the L radius."""
        xt = self.plaza_x0
        z = self.plaza(P[:, 1]) * np.clip((P[:, 0] - xt) / 2.45, 0, 1)
        return np.where(P[:, 1] > self.lipL.xy[0, 1] - 0.3, z, 0.0)

    def z_ne(self, P, toe=False):
        P = np.asarray(P, float)
        X, Y = P[:, 0], P[:, 1]
        base = self.plaza(Y) * np.clip((X - self.plaza_x0) / 2.45, 0, 1)
        base = base * self.ramp(Y)
        # corner bank C1 under the round fence: a short steep radius up to a level strip wide enough to stand on, sloped ends
        d = self.c1_way(P)
        base = base + quarter(d, np.maximum(M["C1"]["z"] - base, 1e-3), M["C1"]["r"])
        # back slope of the L wall, falls to the plaza; its south end is a hip
        dl, s, H, _ = self.lipLo.near(P)
        ys = self.L_hip_y
        dy = np.clip(ys - Y, 0, None)
        dx = np.where(Y < ys, np.clip(X - self.lipLo.xy[self.ix["L_out"][-4], 0], 0, None), dl)
        z = np.where(Y < ys, self.lipLo.p[self.ix["L_out"][9], 2] - np.maximum(dy / 2.3, 0) * 1.03 - dx / 0.95 * 1.05, H - dl / 0.95 * 1.05)
        if toe:
            return z - base                         # zero line = foot of the back slope
        base = np.maximum(base, z)
        out = tilt(P, base)
        # west end of the L wall: the back slope turns into the bowl side without a step
        p0, p1 = self.lipLo.xy[0], arr("plaza_toe_W")[-1, :2]
        e = shapely.distance(shapely.points(P), LineString([p0, p1]))
        w = np.clip(1 - e / 0.8, 0, 1)
        # fades with the angle towards the outer edge of the wall top, where the slope starts at full height
        w = w * np.where(X > p0[0], np.clip(1 - (X - p0[0]) / np.maximum(Y - p0[1], 1e-3), 0, 1), 1.0)
        k = w > 0
        if k.any():
            out[k] += (self.z_bowl(P[k]) - out[k]) * (w[k] ** 2 * (3 - 2 * w[k]))
        return out

    def z_skirt(self, P):
        """Outer slope of the plaza down to the path."""
        P = np.asarray(P, float)
        a, _, _, _ = self.skt.near(P)
        b, _, _, _ = self.skb.near(P)
        # height of the upper edge = the plaza (with its corner bank) at the nearest point of that edge
        ln = LineString(self.skt.xy)
        w = np.clip(b / np.maximum(a + b, 1e-6), 0, 1)
        t = ln.project(shapely.points(P[:, :2]))
        Ht = np.zeros(len(P))
        for k in (-1, -0.5, 0, 0.5, 1):                     # further down the corners of the upper edge are rounded off, no crease runs down the slope
            q = shapely.get_coordinates(ln.interpolate(np.clip(t + k * 0.9 * (1 - w), 0, ln.length)))
            Ht += self.z_ne(q + (np.array([44.0, 24.0]) - q) * 1e-4) / 5
        return Ht * w + tilt(P, np.zeros(len(P))) * (1 - w)                    # flush with the pavers at the foot (fk_sajt_23)

    def c1_way(self, P):
        """Way from the level strip of C1 down its bank. The strip lies between the rim (0.6 m inside the fence, y1_120) and the outer
        edge; past its ends the bank is longer (v1_086, v1_100: the ends slope down over about 2 m)."""
        P = np.asarray(P, float)[:, :2]
        out = np.full(len(P), 50.0)
        m = np.hypot(*(P - [45.0, 31.8]).T) < 9
        if not m.any():
            return out
        q = shapely.get_coordinates(shapely.get_point(shapely.shortest_line(self.P_c1, shapely.points(P[m])), 0))
        v = P[m] - q
        d = np.hypot(*v.T)
        for e, u in self.c1_ends:
            t = v @ u
            k = (t > 1e-6) & (np.hypot(*(q - e).T) < 1.0)
            d[k] = np.sqrt(np.maximum(d[k] ** 2 - t[k] ** 2, 0) + (t[k] / M["C1"]["hip"]) ** 2)
        out[m] = d
        return out

    def z_gap_k(self, P):
        P = np.asarray(P, float)
        g = arr("gap")
        t = np.clip((g[0, 1] - P[:, 1]) / (g[0, 1] - g[2, 1]), 0, 1)
        z0 = self.z_ne(np.column_stack([P[:, 0], np.full(len(P), g[0, 1])]))
        return z0 + (g[2, 2] - z0) * t

    def z_gap_l(self, P):
        """Landing: an almost level floor sunk below the plaza; it runs out into the ramp about 1.2 m behind the kicker."""
        P = np.asarray(P, float)
        g = arr("gap_land")
        t = np.clip((P[:, 1] - g[2, 1]) / (g[0, 1] - g[2, 1]), 0, 1)
        a, b = g[2, 2] * (1 - t) + g[0, 2] * t, self.z_ne(P)
        h = np.clip(0.5 + 0.5 * (b - a) / 0.05, 0, 1)
        return b * (1 - h) + a * h - 0.05 * h * (1 - h)

    # ---- street side ----------------------------------------------------------------------------------------
    def q4_end(self):
        """Corner of the street pipe at its west end: the direction beyond the end and the direction down the radius."""
        p = self.lipQ4.xy
        i = int(np.argmin(p[:12, 0]))                          # the corner is the westernmost point of the pipe
        u = (p[i + 1] - p[i]) / np.linalg.norm(p[i + 1] - p[i])
        return p[i], -u, np.array([u[1], -u[0]])

    @staticmethod
    def end_face(x, H):
        """The end itself: a narrow steep radius (foot joint and hip line read off hd_150t, its edge on the photographed wall)."""
        e = 0.97 * np.clip(1 - np.asarray(x, float) / Q4_END, 0, 1)
        return H * (1 - np.sqrt(1 - e * e)) / (1 - np.sqrt(1 - 0.97 ** 2))

    def z_street(self, P):
        P = np.asarray(P, float)
        z = self.z_street_(P)
        c, a, b = self.q4_end()
        q = P[:, :2] - c
        x, y = q @ a, q @ b
        H = self.lipQ4.p[1, 2]
        e = np.minimum(self.end_face(x, H), quarter(np.maximum(y, 0), H, R_STREET))
        return np.where(x > 0, np.where((y > -1.6) & (e > 0.004), e, 0.0), z)

    def z_street_(self, P):
        d, s, H, _ = self.lipQ4.near(P)
        q = quarter(d, H, R_STREET)
        b = bank(d, H, 1.50, 2.0)
        k = np.clip((s - (self.sQ4 - 0.6)) / 2.2, 0, 1)
        k = k * k * (3 - 2 * k)
        z = q * (1 - k) + b * k
        return np.where(z < 0.004, 0.0, z)

    def z_plbank(self, P):
        """Banks of the planter on three sides; the south side is a vertical face."""
        P = np.asarray(P, float)
        top = LineString(np.vstack([self.pl_top[:, :2], self.pl_top[:1, :2]]))
        toe = LineString(np.vstack([self.pl_toe[4], self.pl_toe[5], self.pl_toe[0], self.pl_toe[1],
                                    self.pl_toe[2], self.pl_toe[3]]))
        pt = shapely.points(P)
        a, b2 = shapely.distance(pt, top), shapely.distance(pt, toe)
        return 0.52 * b2 / np.maximum(a + b2, 1e-6)

    # ---- polygons ---------------------------------------------------------------------------------------------
    def _polys(self):
        T = M["top"]
        c = {k: arr(k, T)[:, :2] for k in T if k != "ix"}
        self.tip = (c["S1"][-1] + c["S2"][0]) / 2
        self.L_s_y = c["L"][-1, 1]
        self.L_hip_y = self.lipLo.xy[self.ix["L_out"][9], 1]
        ia = self.ix["A"][5]
        self.n4_y = c["N4"][-1, 1]
        self.plaza_x0 = arr("plaza_toe_W")[:, 0].mean()
        f1 = self.f1[:, :2]
        q3e = arr("Q3_end")[:, :2]
        y_path = arr("deckD")[0, 1]                 # north edge of the concrete at the path
        # west deck with the funbox tongue, the spine and the Q3 deck
        dw = arr("D_wall")[:, :2]
        yb = M["D_bank_v"]
        self.P_deckW = Polygon(np.vstack([
            [f1[0]], [dw[0]], [[dw[1, 0], yb[1]]], [[c["A"][ia, 0], yb[1]]], c["A"][ia + 1:], c["Q2"][1:], c["S1"][1:],
            c["S2"], c["B"][1:], c["Q3"][1:], q3e[1:], f1[::-1][1:-1], ])).buffer(0)
        self.P_deckD = Polygon(np.vstack([[dw[0]], c["Q1"], c["A"][1:ia + 1], [[c["A"][ia, 0], yb[1]]],
                                          [[dw[1, 0], yb[1]]]])).buffer(0)
        self.P_Ldeck = Polygon(np.vstack([c["L"], c["L_out"][::-1]])).buffer(0)
        # QA23: round the corner C1 both edges of the slope are smooth curves, not the polygon of the measured points (y1_120, v1_086)
        skt, skb = rounded(arr("skirt_top"), 2, 13, drop=(3,)), rounded(arr("skirt_toe"), 3, 12)
        # west of the measured edge the slope runs out behind M3 together with the west bank of the plaza
        top = np.vstack([[self.plaza_x0, skt[0, 1], 0.0], skt])
        self.skt, self.skb = Lip(top), Lip(skb)
        self.P_skirt = Polygon(np.vstack([skb[:, :2], top[::-1, :2]])).buffer(0)
        g, f3 = M["C1"], chaikin3(np.array(M["C1_fence"], float)[:, :2])
        u0, u1 = [(a - b) / np.linalg.norm(a - b) for a, b in ((f3[0], f3[1]), (f3[-1], f3[-2]))]
        f3 = np.vstack([f3[0] + u0 * g["over"], f3, f3[-1] + u1 * g["over"]])
        nr = np.gradient(f3, axis=0)
        nr = np.column_stack([nr[:, 1], -nr[:, 0]]) / np.linalg.norm(nr, axis=1)[:, None]        # towards the plaza
        self.c1_rim = f3 + nr * g["deck"]
        ln = LineString(skt[:, :2])
        t0, t1 = [ln.project(Point(f3[i])) for i in (0, -1)]
        edge = np.array([ln.interpolate(t).coords[0] for t in np.unique(np.r_[t0, [t for t in map(ln.project, shapely.points(skt[:, :2])) if t0 < t < t1], t1])])
        self.P_c1 = Polygon(np.vstack([self.c1_rim, edge[::-1]])).buffer(0)
        self.c1_ends = [(f3[0], u0), (f3[-1], u1)]
        x0 = self.plaza_x0
        ytop = skb[1, 1]
        yr1 = M["ramp_v"][1]
        ys = self.L_s_y
        yw = arr("plaza_toe_W")[1, 1]
        # plaza: right of the toe line; its south-west border is the outer edge of the L deck
        lo = c["L_out"]
        ne = np.vstack([[[x0, ytop]], skb[1:, :2], [[skb[-1, 0], min(yr1, ys)]], [[lo[-1, 0], min(yr1, ys)]],
                        lo[::-1], [[x0, yw]]])
        self.P_ne = Polygon(ne).buffer(0)
        toe = arr("skirt_toe")[:4, :2]                  # nothing of the plaza north of the foot of its slope
        self.P_ne = self.P_ne.difference(Polygon(np.vstack([toe + [0, -0.002], [[toe[-1, 0], 40.0], [toe[0, 0], 40.0]]]))).buffer(0)
        g, gl = arr("gap")[:, :2], arr("gap_land")[:, :2]
        self.P_gk, self.P_gl = Polygon(g), Polygon(gl)
        # street side
        q4, n4 = c["Q4"], c["N4"]
        f2 = arr("F2")[:, :2]
        i0 = 0
        i_f = int(np.argmin(np.linalg.norm(f1 - q4[0], axis=1)))
        q4s = Point(q4[0])
        fl = LineString(f1)
        t = fl.project(q4s)
        on = np.array(fl.interpolate(t).coords[0])
        rest = np.array([p for p in f1 if fl.project(Point(p)) > t + 1e-6])
        self.P_shelf = Polygon(np.vstack([[on], q4[1:], n4[1:], [f2[1]], rest[::-1]])).buffer(0)
        # the outside of the lower shelf is a steep bank, about 0.57 m wide at the foot (fk_02, fk_03, fk_sajt_09 and _10)
        toe2 = arr("F2_toe")[:, :2]
        self.P_f2bank = Polygon(np.vstack([[f2[0]], toe2, [[toe2[-1, 0], f2[1, 1]]], [f2[1]]])).buffer(0)
        p0 = arr("P0_street")[:, :2]
        self.P_street = Polygon(np.vstack([[f1[0]], [f1[1]], f1[2:], [f2[0]], [f2[1]], p0[::-1][0:], ])).buffer(0)
        q = arr("court")[:, :2]
        a = (q[1] - q[2]) / np.linalg.norm(q[1] - q[2]) * COURT_TO_WALL      # later frames: the paint runs up to the wall
        self.P_court = Polygon([q[0], q[1], q[2] - a, q[3] - a])
        self.pl_top, self.pl_toe = arr("planter_top"), arr("planter_toe")[:, :2]
        ys_ = self.pl_top[3:5, 1].mean()
        self.pl_top[3:5, 1] = ys_
        self.pl_toe[3:5, 1] = ys_
        self.P_pl_toe = Polygon(self.pl_toe).buffer(0)
        self.P_pl_top = Polygon(self.pl_top[:, :2]).buffer(0)
        self.P_pit = Polygon(chaikin(arr("pit"), 2)).buffer(0.03).buffer(0)      # rounded outline (v2_207)
        # bowl floor: everything between the decks, the path and the plaza
        xe = skb[-1, 0]
        ye = q3e[-1, 1]
        # QA27: the side of Q1 goes on in the plane of the deck wall and reaches the path line further on. Before, a strip of the bowl
        # 0.5 x 0.045 m stood in front of the wall and broke the picture on it
        q0, w0 = c["Q1"][0], dw[0]
        k = (q0[1] - w0[1]) / (q0[0] - w0[0])
        hull = Polygon([tuple(q0), (q0[0] + (y_path - q0[1]) / k, y_path), (x0, y_path), (x0, ytop), (xe, ytop), (xe, ye), (f1[2, 0], ye),
                        (f1[2, 0], y_path - 10)]).buffer(0)
        used = unary_union([self.P_deckW, self.P_deckD, self.P_Ldeck, self.P_ne, self.P_street, self.P_shelf, self.P_f2bank])
        # south of the plaza the floor ends at the path (fk_01, v1_050)
        hull = hull.difference(shapely.box(EAST_EDGE, -200, 200, 11.12))
        b = hull.difference(used.buffer(1e-6))
        if isinstance(b, MultiPolygon):
            b = max(b.geoms, key=lambda q: q.area)
        # pieces of the bowl with a vertical face between them
        far = 200.0
        self.P_hump = b.intersection(self.hump_outline()).buffer(0)
        x_e = q3e[1, 0]
        self.P_bowlE = b.intersection(shapely.box(x_e, -far, far, 8.0)).buffer(0)
        self.P_bowlS = b.intersection(shapely.box(-far, -far, far, self.L_s_y)).difference(self.P_bowlE).buffer(0)
        self.P_bowl = b.difference(unary_union([self.P_hump, self.P_bowlE, self.P_bowlS])).buffer(0)
        self.P_streetS = self.P_street.intersection(shapely.box(38.0, -far, far, self.n4_y)).buffer(0)

    # ---- decks ---------------------------------------------------------------------------------------------------
    def _decks(self):
        """The upper deck as plane facets between the lips, the parapet and the cross lines at the ends of the ramps."""
        P = self.P_deckW.simplify(0)
        T = M["top"]
        q3, q2 = LineString(self.L["Q3"].xy), LineString(self.L["Q2"].xy)
        e, w, b = M["lips"]["E"]["zp"], M["lips"]["W"]["zp"], M["roll_B"]
        f = np.array(M["F1"], float)
        far = [f[np.argmin(np.hypot(*(f[:, :2] - p).T)), :2] for p in ((17.75, 8.40), (18.85, 7.30), (21.55, 4.62), (22.80, 3.38), (33.30, .379), (36.60, .388), (41.05, .432), (42.45, .45))]
        self.creases = [LineString([q3.interpolate(q3.project(Point(a[:2]))).coords[0], c]) for a, c in zip(e[:8], far)]
        bp = self.L["B"].p                                      # the lines of the deck meet the funbox where its rounded slope has ended
        ends = [bp[np.flatnonzero(bp[:, 2] < b[0][2] + 1e-4)[-1], :2], bp[np.flatnonzero(bp[:, 2] > b[1][2] - 1e-4)[0], :2]]
        self.creases += [LineString([q2.interpolate(q2.project(Point(a[:2]))).coords[0], tuple(c)]) for a, c in zip((w[2], w[1]), ends)]
        ring = np.array(P.exterior.coords)[:-1]
        pts = [tuple(p) for p in ring]
        ix = {(round(x, 4), round(y, 4)): i for i, (x, y) in enumerate(pts)}
        seg = [(i, (i + 1) % len(pts)) for i in range(len(pts))]
        for c in self.creases:
            k = []
            for p in (c.coords[0], c.coords[-1]):
                d = np.hypot(*(ring - p).T)
                i = int(np.argmin(d))
                assert d[i] < 0.01, (p, d[i])
                k.append(i)
            seg.append(tuple(k))
        out = tr.triangulate({"vertices": np.array(pts), "segments": np.array(seg)}, "p")
        V = out["vertices"]
        z = np.full(len(V), float(M["deck_z"]))
        lf = Lip(f)
        q3e = Lip(arr("Q3_end"))
        for lip in (self.lipW, self.lipE, lf, q3e):
            d, _, H, _ = lip.near(V)
            z = np.where(d < 0.004, H, z)
        t = out["triangles"]
        self._facets = V, z, t, shapely.STRtree(shapely.polygons(V[t]))

    def z_deckW(self, P):
        P = np.atleast_2d(np.asarray(P, float))[:, :2]
        V, z, t, tree = self._facets
        i = tree.query_nearest(shapely.points(P), all_matches=False)[1]
        a, b, c = V[t[i, 0]], V[t[i, 1]], V[t[i, 2]]
        d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
        u = ((P[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (P[:, 1] - a[:, 1])) / d
        v = ((b[:, 0] - a[:, 0]) * (P[:, 1] - a[:, 1]) - (P[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])) / d
        out = z[t[i, 0]] * (1 - u - v) + z[t[i, 1]] * u + z[t[i, 2]] * v
        out = np.clip(out, z[t[i]].min(1), z[t[i]].max(1))
        for lip in (self.lipW, self.lipE):                       # the strip behind a pipe lies level with it (the pipe stands 9 mm over it)
            d, _, H, _ = lip.near(P)
            k = np.clip((d - 0.1) / 0.42, 0, 1)
            out = H + (out - H) * k * k * (3 - 2 * k)
        return out

    def z_deckD(self, P):
        P = np.asarray(P, float)
        # the bank D is a radius: along the boards of the seat it starts at their end and is steepest at the top (v2_045, v1_118);
        # towards the pipe it takes on the softer curve of the roll-in A
        y0, y1 = M["D_bank_v"]
        a = self.L["A"].p[: self.ix["A"][6] + 1]

        def bank_d(P):
            t = np.clip((y0 - P[:, 1]) / (y0 - y1), 0, 1)
            za = np.interp(-P[:, 1], -a[:, 1], a[:, 2])
            k = np.clip((P[:, 0] - 1.3) / 6.5, 0, 1)
            k = k * k * (3 - 2 * k)
            z = (1.28 + (M["deck_z"] - 1.28) * t * t) * (1 - k) + za * k
            d, s, H, _ = self.lipW.near(P)
            k = np.clip(d / 0.35, 0, 1)
            return H * (1 - k) + z * k, t
        # and it meets the upper deck without a step
        x = np.linspace(0.0, np.interp(-y1, -a[:, 1], a[:, 0]), 80)
        E = np.column_stack([x, np.full(80, y1)])
        z, t = bank_d(P)
        return z + np.interp(P[:, 0], x, self.z_deckW(E) - bank_d(E)[0]) * t * t

    def z_Ldeck(self, P):
        P = np.asarray(P, float)
        a, _, Ha, _ = self.lipL.near(P)
        b, _, Hb, _ = self.lipLo.near(P)
        return np.where(a + b < 1e-6, Ha, (Ha * b + Hb * a) / np.maximum(a + b, 1e-9))

    def z_shelf(self, P):
        d, s, H, _ = self.lipQ4.near(np.asarray(P, float))
        return H

    def z_f2bank(self, P):
        P = np.asarray(P, float)
        f2, toe = arr("F2"), arr("F2_toe")
        h, y1 = f2[1, 2], f2[1, 1]
        top = np.where(P[:, 0] >= self.lipQ4.xy[-1, 0], h, self.z_street(np.column_stack([P[:, 0], np.full(len(P), y1 + 1e-4)])))
        e = h * (toe[0, 0] - P[:, 0]) / (toe[0, 0] - f2[0, 0])
        so = h * (P[:, 1] - toe[1, 1]) / (y1 - toe[1, 1])
        return np.clip(np.minimum(top, np.minimum(e, so)), 0, h)

    def f2_crease(self):
        """Where the bank N4 runs into the slope at the south end of the shelf."""
        f2, toe = arr("F2"), arr("F2_toe")
        h, y1, y0 = f2[1, 2], f2[1, 1], toe[1, 1]
        x = np.arange(43.3, float(self.lipQ4.xy[-1, 0]) + 0.01, 0.12)
        t = self.z_street(np.column_stack([x, np.full(len(x), y1 + 1e-4)]))
        k = t > 0.03
        P = np.column_stack([x, y0 + (y1 - y0) * np.minimum(t, h) / h])[k]
        return LineString(np.vstack([P, [f2[1, :2] - [0, 1e-3]]]))

    # ---- all regions in the order of priority ---------------------------------------------------------------------
    def regions(self):
        flat0 = lambda P: np.zeros(len(P))
        street = self.P_street
        return [
            ("gapK", self.P_gk, self.z_gap_k, "concrete"),
            ("gapL", self.P_gl, self.z_gap_l, "concrete"),
            ("skirt", self.P_skirt, self.z_skirt, "concrete"),
            ("Ldeck", self.P_Ldeck, self.z_Ldeck, "concrete"),
            ("deckD", self.P_deckD, self.z_deckD, "concrete"),
            ("deckW", self.P_deckW, self.z_deckW, "concrete"),
            ("ne", self.P_ne, self.z_ne, "concrete"),
            ("f2bank", self.P_f2bank, self.z_f2bank, "concrete"),
            ("shelf", self.P_shelf, self.z_shelf, "concrete"),
            ("hump", self.P_hump, self.z_hump, "concrete"),
            ("bowlE", self.P_bowlE, lambda P: tilt(np.asarray(P, float), np.zeros(len(P))), "concrete"),
            ("bowlS", self.P_bowlS, self.z_bowl_s, "concrete"),
            ("bowl", self.P_bowl, self.z_bowl, "concrete"),
            ("pit", self.P_pit, lambda P: np.full(len(P), 0.18), "soil"),
            ("pltop", self.P_pl_top, lambda P: np.full(len(P), 0.52), "concrete"),
            ("plbank", self.P_pl_toe, self.z_plbank, "concrete"),
            ("court", self.P_court, flat0, "court"),
            ("streetS", self.P_streetS, flat0, "concrete"),
            ("street", street, self.z_street, "concrete"),
        ]


# ---- mesh ------------------------------------------------------------------------------------------------------------
def _ring(n, r, c):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)])


def _resample(L, step):
    n = max(2, int(np.ceil(L.length / step)) + 1)
    return np.array([L.interpolate(t).coords[0] for t in np.linspace(0, L.length, n)])


# the paths go on into the wood: the branch to the north-east from the fork and the bend of the north path are measured on fk_sajt_10
# (about 0.5 m); beyond the photographs only the direction is known
PATHS_ON = [([(4.80, 51.0), (5.1, 55.5), (6.3, 60.0), (9.5, 66.0), (15.0, 74.0), (22.0, 88.0)], 1.84), ([(-34.2, 47.6), (-45.0, 56.5), (-60.0, 66.0), (-84.0, 74.0)], 2.9),
            ([(-44.6, 20.2), (-53.0, 10.6), (-66.0, -2.0), (-90.0, -14.0)], 2.1),
            ([(-26.0, 40.8), (-23.3, 42.9), (-18.8, 46.2), (-13.3, 50.1), (-6.0, 54.0), (0.8, 57.5), (5.7, 59.0)], 2.1)]


ALLEY_BENCHES = 1.0 + 5.4 * np.arange(-6, 8)          # along the street


def ground_polys(m):
    """Paths (pavers; main: without the places of the benches) and the lawn around the concrete."""
    pp = [rounded(M["paths"][0], 3, 10)[:, :2]] + [np.array(p)[:, :2] for p in M["paths"][1:7]]         # the last two are asphalt and gravel, see build()
    big = pp[0]                                     # its inner side only has to reach under the concrete
    big[(big[:, 0] > 47.7) & (big[:, 0] < 48.0) & (big[:, 1] < 3), 0] = 47.2
    paths = unary_union([Polygon(p).buffer(0) for p in pp] + [LineString(a).buffer(w / 2, cap_style="flat") for a, w in PATHS_ON])
    main = unary_union([Polygon(p).buffer(0) for p in pp[:2]] + [LineString(a).buffer(w / 2, cap_style="flat") for a, w in PATHS_ON])
    lawn = shapely.box(-110, -110, 190, 175)
    if not SURROUND:                                # QA26: only the path round the park (wish of the owner of 28.12.2026) and the places of its benches
        way = Polygon(rounded(border26.ring(M["paths"][0]), 3, 10)[:, :2]).buffer(0)
        seats = [Polygon(np.array(p)[:, :2]).buffer(0) for p in M["paths"][2:7]]
        paths, main, lawn = unary_union([way] + seats), way, border26.lawn()
    # every turquoise bench of the alley has its own light paving (v1_086, v1_100)
    walks = unary_union([street_band(73.2, 75.6), street_band(90.5, 93.0)] + [street_band(75.55, 76.80, s - 2.15, s + 1.25) for s in ALLEY_BENCHES])
    return paths, main, lawn, walks, street_band(95.6, 118.2)


# the street runs past the park to the north-east; s along it, d from the origin F1 (ground plans of fk_sajt_06, 07, 08 and 09)
STREET_E, STREET_N = np.array([0.4772, -0.8788]), np.array([0.8788, 0.4772])


def street_xy(s, d):
    return np.multiply.outer(np.asarray(s, float), STREET_E) + np.multiply.outer(np.asarray(d, float), STREET_N)


def street_band(d0, d1, s0=-130.0, s1=130.0):
    return Polygon([street_xy(s0, d0), street_xy(s1, d0), street_xy(s1, d1), street_xy(s0, d1)])


def chaikin3(p, step=0.3):
    """A smooth open curve through the points p, in even steps."""
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = np.linspace(0, s[-1], int(np.ceil(s[-1] / step)) + 1)
    return CubicSpline(s, p)(t)


def rounded(p, i0, i1, drop=(), step=0.15):
    """The points i0..i1 of an open line joined by one smooth curve that leaves the straight parts before and after it without a corner."""
    p = np.asarray(p, float)
    q = np.delete(p, list(drop), axis=0)[:, :2]
    j = i1 - sum(d < i1 for d in drop)
    c = q[i0:j + 1]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
    t0, t1 = [(b - a) / np.linalg.norm(b - a) for a, b in ((q[i0 - 1], q[i0]), (q[j], q[j + 1]))]
    t = np.linspace(0, s[-1], int(np.ceil(s[-1] / step)) + 1)
    xy = CubicSpline(s, c, bc_type=((1, t0), (1, t1)))(t)
    return np.vstack([p[:i0], np.column_stack([xy, np.interp(t, s, np.delete(p, list(drop), axis=0)[i0:j + 1, 2])]), p[i1 + 1:]])


def chaikin(p, n):
    """Closed polygon with its corners cut n times."""
    p = np.asarray(p, float)[:, :2]
    for _ in range(n):
        q = np.roll(p, -1, axis=0)
        p = np.stack([0.75 * p + 0.25 * q, 0.25 * p + 0.75 * q], 1).reshape(-1, 2)
    return p


def path_z(P):
    """Paths: follow the fall of the bowl on its open east side only. West of the court everything is level (up to QA20 the lawn and the
    path rose 13 cm above the concrete there, because the fall was carried on to the west)."""
    P = np.asarray(P, float)
    return np.where(P[:, 0] < 20, 0.0, tilt(P, np.zeros(len(P))))


def lawn_z(P):
    """Lawn: level with the concrete and the paths (wish of the owner of 27.12.2026, before it lay 1.5 cm lower); further out it falls 0.4 m towards the street (fk_sajt_18 and 20)."""
    P = np.asarray(P, float)
    t = np.clip((P[:, :2] @ STREET_N - 63) / 12, 0, 1)
    k = np.clip((75 - P[:, 0]) / 15, 0, 1)
    return path_z(P) * k - 0.4 * t * t * (3 - 2 * t)


def _pieces(ab, regs, tol=0.004, k=24):
    """Into how many equal parts every straight line of the plan is cut, so that the edge of a radius stays within tol of its curve
    (up to QA22 the edges of the radii were cut every 35 cm and showed corners)."""
    t = np.linspace(0, 1, k + 1)
    P = ab[:, None, 0] + (ab[:, None, 1] - ab[:, None, 0]) * t[None, :, None]
    L = np.linalg.norm(ab[:, 1] - ab[:, 0], axis=1)
    out = np.maximum(np.ceil(L / 0.35), 1).astype(int)
    mid = shapely.points(P[:, k // 2])
    for q, fn in regs:
        ok = np.nonzero((shapely.distance(mid, q) < 1.5e-3) & (L > 0.05))[0]
        if not len(ok):
            continue
        z = fn(P[ok].reshape(-1, 2)).reshape(len(ok), k + 1)
        for i, zz in zip(ok, z):
            for n in (1, 2, 3, 4, 6, 8, 12, 24):
                if n >= out[i] and (L[i] / n < 0.06 or np.abs(np.interp(t, t[::k // n], zz[::k // n]) - zz).max() < tol):
                    out[i] = n
                    break
    return out


def build(m=None, verbose=True):
    m = m or Model()
    regs = m.regions()
    paths, main, lawn, walks, road = ground_polys(m)
    flat = lambda P: np.zeros(len(P))
    vis = paths.difference(unary_union([r[1] for r in regs]))
    inner = vis.intersection(main).buffer(-CURB, join_style="mitre")      # the places of the benches are laid with the light stones of the border (v1_114, v2_060, v2_129)
    regs += [("pathb", vis.difference(inner), path_z, "path_border"),
             ("path", paths, path_z, "path"),
             *([("asph", unary_union([Polygon(p).buffer(0) for p in M["asphalt"]]), lawn_z, "road"),
                ("alley", street_band(73.42, 75.38), lawn_z, "path"),            # grey between two light borders (v1_086, v1_100)
                ("walk", walks, lawn_z, "path_border"),
                ("road", road, lambda P: lawn_z(P) - 0.12, "road")] if SURROUND else []),
             ("lawn", lawn, lawn_z, "grass")]
    used = None
    polys = []
    for name, pg, fn, mat in regs:
        q = pg if used is None else pg.difference(used)
        q = q.buffer(0)
        used = pg if used is None else used.union(pg)
        polys.append((name, q, fn, mat))
    # hard lines inside the regions
    T = M["top"]
    yr0, yr1 = M["ramp_v"]
    x0 = m.plaza_x0
    lout = m.lipLo.xy
    inner = {
        "ne": [LineString([(x0 + 2.45, 60), (x0 + 2.45, 20)]), LineString([(30, yr0), (60, yr0)]),
               *[LineString([(30, yr1 + (yr0 - yr1) * RAMP_K * t), (60, yr1 + (yr0 - yr1) * RAMP_K * t)]) for t in (0, 0.3, 0.6, 1)],
               m.P_c1.boundary, LineString(m.skt.xy), LineString([lout[0], lout[0] + [0, 0.98]]),
               LineString(lout[:m.ix["L_out"][9] + 1])],
        "bowl": [LineString([(x0, 60), (x0, 20)]), LineString([m.l_hip()[0], m.l_hip()[0] + sum(m.l_hip()[1:]) * (width(m.hL[0]) + 0.05)])],
        "plbank": [LineString([m.pl_toe[0], m.pl_top[0, :2]]), LineString([m.pl_toe[1], m.pl_top[1, :2]]),
                   LineString([m.pl_toe[2], m.pl_top[2, :2]]), LineString([m.pl_toe[5], m.pl_top[5, :2]])],
        "f2bank": [LineString([M["F2"][1][:2], M["F2_toe"][1][:2]]), m.f2_crease()],
        "deckW": m.creases,
        "deckD": [LineString([(0, M["D_bank_v"][0]), (12, M["D_bank_v"][0])])],
    }
    # the slope of the lawn to the street follows its curve; with the large triangles of a flat lawn it lay up to 15 cm off (QA28)
    inner["lawn"] = [LineString([street_xy(-130, d), street_xy(130, d)]) for d in (61, 63, 65, 67, 69, 71, 73, 75, 77)]
    # where a pipe turns outwards the radius goes round its corner as a smooth cone: rays from the corner keep it from breaking into flats
    for lip, reg, rad in ((m.lipE, "bowl", R), (m.lipE, "bowlS", R), (m.lipQ4, "street", R_STREET)):
        u = np.diff(lip.xy, axis=0) / lip.L[:, None]
        for i in range(1, len(u)):
            tu = np.degrees(np.arctan2(u[i - 1, 0] * u[i, 1] - u[i - 1, 1] * u[i, 0], u[i - 1] @ u[i]))
            if 20 < abs(tu) < 60:
                sg = -np.sign(tu)                                                      # the outer side of the corner
                a0 = np.arctan2(sg * u[i - 1, 0], -sg * u[i - 1, 1])
                k = int(np.ceil(abs(tu) / 12))
                for a in a0 + np.radians(tu) * np.arange(0, k + 1) / k:
                    c = lip.p[i]
                    inner.setdefault(reg, []).append(LineString([c[:2], c[:2] + np.array([np.cos(a), np.sin(a)]) * (float(width(c[2], rad)) + 0.05)]))
    # the sharp edge of the west end of the street radius, from the corner of the pipe to the corner of the two feet
    c, a, b = m.q4_end()
    H = m.lipQ4.p[1, 2]
    x = np.r_[np.linspace(0, Q4_END, 60)]
    y = width(H, R_STREET) - np.sqrt(np.maximum(R_STREET ** 2 - (R_STREET - m.end_face(x, H)) ** 2, 0))
    k = [int(np.argmin(np.abs(y - v))) for v in np.linspace(0, width(H, R_STREET), 9)]
    q4_hip = c + x[k][:, None] * a + y[k][:, None] * b
    inner.setdefault("street", []).append(LineString(q4_hip))
    # the foot of the back slope of the L wall as an exact mesh line
    gx, gy = np.arange(29.4, 43.0, 0.05), np.arange(11.0, 31.0, 0.05)
    f = m.z_ne(np.array(np.meshgrid(gx, gy)).reshape(2, -1).T, toe=True).reshape(len(gy), len(gx))
    for l in contourpy.contour_generator(gx, gy, f).lines(0.0):
        if len(l) > 8:
            inner["ne"].append(LineString(l).simplify(0.012))
    lines = []
    for name, q, fn, mat in polys:
        lines.append(q.boundary)
        for l in inner.get(name, []):
            c = l.intersection(q.buffer(-1e-4))
            if not c.is_empty:
                lines.append(c)
    net = shapely.set_precision(unary_union(lines), 1e-4)
    net = unary_union(net)
    # resample the long lines
    segs, pts, idx = [], [], {}

    def vid(p):
        k = (round(p[0] * 2e3), round(p[1] * 2e3))
        if k not in idx:
            idx[k] = len(pts)
            pts.append((float(p[0]), float(p[1])))
        return idx[k]

    core = unary_union([q for n, q, _, _ in polys if n not in ("lawn", "path", "pathb", "walk", "alley", "road", "asph")])
    corebuf = core.buffer(0.3)
    parts = [np.array(g.coords) for g in (net.geoms if hasattr(net, "geoms") else [net]) if g.length >= 1e-3]
    nodes = np.unique(np.vstack(parts), axis=0)
    tree = shapely.STRtree(shapely.points(nodes))

    def through(c):
        """Split a line at every vertex that lies on it, so that two copies of one edge become the same edge."""
        out = [c[0]]
        for a, b in zip(c[:-1], c[1:]):
            L = np.linalg.norm(b - a)
            q = nodes[tree.query(LineString([a, b]), predicate="dwithin", distance=1e-3)]
            t = (q - a) @ (b - a) / L ** 2
            k = (t * L > 2e-3) & ((1 - t) * L > 2e-3)
            out += list(q[k][np.argsort(t[k])]) + [b]
        return np.array(out)

    pieces = [(a, b) for c in map(through, parts) for a, b in zip(c[:-1], c[1:])]
    fine = _pieces(np.array(pieces), [(q, fn) for n, q, fn, _ in polys if n not in ("lawn", "path", "pathb", "walk", "alley", "road", "asph")])
    for (a, b), n1 in zip(pieces, fine):
        L = np.linalg.norm(b - a)
        near = corebuf.contains(Point((a + b) / 2))
        n = max(1, int(np.ceil(L / (0.35 if near else 4.0))), n1)
        if abs(a[1] - m.L_s_y) + abs(b[1] - m.L_s_y) < 2e-3 and L > 0.2:             # the border of two regions crosses the radii here
            n = int(np.ceil(L / 0.1))
        ii = [vid(a + (b - a) * t) for t in np.linspace(0, 1, n + 1)]
        segs += [(p, q) for p, q in zip(ii[:-1], ii[1:]) if p != q]
    segs = np.unique(np.sort(np.array(segs), axis=1), axis=0)
    # rows of points along the lips
    extra = []
    byname = {n: q for n, q, _, _ in polys}

    def rows(lip, region, wfun, n=13, step=0.28, r=R, crest=None):
        ln = LineString(lip.xy)
        S = np.arange(0, ln.length + step / 2, step)
        base = np.array([ln.interpolate(s).coords[0] for s in S])
        tan = np.array([np.subtract(ln.interpolate(min(s + 0.05, ln.length)).coords[0],
                                    ln.interpolate(max(s - 0.05, 0)).coords[0]) for s in S])
        tan /= np.maximum(np.linalg.norm(tan, axis=1), 1e-9)[:, None]
        nr = np.column_stack([-tan[:, 1], tan[:, 0]])
        _, _, H, _ = lip.near(base + 1e-6)
        w = wfun(H, S)
        arc = rows_at(H, r, n)
        plain = np.abs(w - width(H, r) - 0.05) < 1e-6             # circular transition: rows at equal steps of the angle
        area_ = unary_union([byname[r_] for r_ in ((region, "bowlS") if region == "bowl" else (region,))])
        prep = shapely.prepared.prep(area_.buffer(-0.07))
        for sg in (1, -1):
            for k in range(1, n + 1):
                c = crest(H, S) if crest else 0.0                         # the crest of a roll-in gets three rows of its own
                wf = np.where(plain, arc[k - 1], np.where(k <= 3, c * k / 3, c + (w - c) * (k - 3) / (n - 3)) if crest else w * k / n)
                P = base + sg * nr * wf[:, None]
                d = lip.near(P)[0]
                ok = np.abs(d - wf) < 0.03
                for p in P[ok]:
                    if prep.contains(Point(p)):
                        extra.append(p)
    qw = lambda H, S: width(H) + 0.05
    rows(m.lipW, "bowl", lambda H, S: np.where((S > m.sQ1) & (S < m.sA), W_ROLL["A"][1] + 0.05, qw(H, S)), 15, crest=lambda H, S: nose(H, W_ROLL["A"][1], NOSE["A"]))
    rows(m.lipE, "bowl", lambda H, S: np.where((S > m.sS2) & (S < m.sB), W_ROLL["B"][1] + 0.05, qw(H, S)), 15, crest=lambda H, S: nose(H, W_ROLL["B"][1], NOSE["B"]))
    rows(m.lipL, "bowl", qw)
    c, a, b = m.l_hip()                                                            # the same rows round the sharp corner of L
    for w in rows_at(m.lipL.p[1, 2], R, 13):
        for t in np.arange(0, w - 0.1, 0.27):
            extra += [c + a * w + b * t, c + b * w + a * t]
    k0 = len(extra)
    rows(m.lipQ4, "street", lambda H, S: np.where(S > m.sQ4, 2.2, width(H, R_STREET) + 0.05), n=11, r=R_STREET)
    c, a, b = m.q4_end()
    extra[k0:] = [p for p in extra[k0:] if (np.asarray(p) - c) @ a < -0.02]
    c, a, b = m.q4_end()
    for x in Q4_END * np.array([0.1, 0.2, 0.31, 0.44, 0.6, 0.78, 1.0]):              # rows on the steep west end of the street radius
        yy = float(width(m.lipQ4.p[1, 2], R_STREET) - np.sqrt(R_STREET ** 2 - (R_STREET - m.end_face(x, m.lipQ4.p[1, 2])) ** 2))
        extra += [c + a * x + b * y for y in np.arange(-0.7, yy, 0.2) if byname["street"].contains(Point(c + a * x + b * y))]
    vc = np.array(m.vol["c"])
    for r in np.concatenate([[0.3], m.vol["r0"] + width(m.vol["h"], R_VOLCANO) + 0.05 - (width(m.vol["h"], R_VOLCANO) + 0.05) * np.linspace(1, 0, 12)]):
        extra += list(_ring(max(8, int(2 * np.pi * r / 0.27)), r, vc))
    hx, hy = m.tip
    for w in np.linspace(0.23, width(m.hS) - 0.05, 11):                          # rings of the mound at the end of the spine
        a = np.linspace(0, np.pi, max(7, int(np.pi * w * 1.2 / 0.24)))
        extra += list(np.column_stack([hx + w * np.cos(a), hy + 0.12 + 0.21 * np.sin(a) + 1.33 * w * np.sin(a)]))
    extra += [np.array([hx + x, hy + y]) for y in (0.16, 0.32, 0.5) for x in np.arange(-0.6, 0.61, 0.2)]
    rl = LineString(m.ridge.xy)
    for off in np.linspace(-2.4, 2.4, 11):
        c = shapely.offset_curve(rl, off) if abs(off) > 1e-6 else rl
        extra += list(_resample(c, 0.3))
    extra = [p for p in extra if np.isfinite(p).all()]

    def grid(region, step, shrink=0.12):
        q = byname[region].buffer(-shrink)
        if q.is_empty:
            return
        x0_, y0_, x1, y1 = q.bounds
        X, Y = np.meshgrid(np.arange(x0_, x1, step), np.arange(y0_, y1, step))
        X = X + (np.arange(len(X)) % 2)[:, None] * step / 2
        P = np.column_stack([X.ravel(), Y.ravel()])
        P = P[shapely.contains_xy(q, P[:, 0], P[:, 1])]
        extra.extend(P)
    for w in np.linspace(0, 1, 9)[1:]:                                             # rows round the corner bank C1
        w = float(width(M["C1"]["z"] - 0.65, M["C1"]["r"])) * w
        extra += [q for q in _resample(m.P_c1.buffer(w).exterior, 0.25) if byname["ne"].contains(Point(q))]
    grid("ne", 0.45)
    grid("skirt", 0.4, 0.1)
    for lip in (m.lipW, m.lipE):                                                   # a row on the deck behind the pipes where they climb
        for off in (0.11, 0.25, 0.40):
            for g in (lambda q: getattr(q, "geoms", [q]))(LineString(lip.xy).buffer(off).exterior.intersection(byname["deckW"].buffer(-0.1))):
                q = _resample(g, 0.16) if g.length > 0.25 else np.zeros((0, 2))
                if len(q):
                    h = lip.near(q)[2]
                    extra += [p for p, z in zip(q, h) if min(abs(z - v) for v in (1.5, M["deck_z"], 2.17, 1.47)) > 0.002]
    grid("deckW", 0.55, 0.15)
    grid("deckD", 0.6)
    grid("Ldeck", 0.3, 0.1)
    grid("shelf", 0.6, 0.15)
    E = np.array(extra)
    # thin out points that fall closer than 0.13 m to each other or to a line
    from scipy.spatial import cKDTree
    base = np.array(pts)
    far = shapely.distance(shapely.points(E), net) > 0.07
    E = E[far]
    keep = np.ones(len(E), bool)
    t = cKDTree(E)
    for i, nb in enumerate(t.query_ball_point(E, 0.11)):
        if keep[i]:
            for j in nb:
                if j > i:
                    keep[j] = False
    E = E[keep]
    # coarse grid on the flat areas
    ex2 = len(extra)
    extra2 = []
    tt = cKDTree(np.vstack([base, E]))
    X, Y = np.meshgrid(np.arange(-20, 52, 0.9), np.arange(-26, 38, 0.9))
    P = np.column_stack([(X + (np.arange(len(X)) % 2)[:, None] * 0.45).ravel(), Y.ravel()])
    P = P[shapely.contains_xy(core.buffer(-0.3), P[:, 0], P[:, 1])]
    P = P[tt.query(P)[0] > 0.5]
    V = np.vstack([base, E, P])
    sl = np.linalg.norm(V[segs[:, 0]] - V[segs[:, 1]], axis=1)
    if verbose:
        print("terrain16: input", len(V), "points,", len(segs), "segments, shortest", round(float(sl.min()), 4), "m,",
              int((sl < 0.03).sum()), "below 3 cm")
    # no quality refinement: the points are already spaced, and refinement does not end on very sharp corners
    out = tr.triangulate({"vertices": V, "segments": segs}, "pQ")
    xy, tris = out["vertices"], out["triangles"]
    c = xy[tris].mean(axis=1)
    lab = np.full(len(tris), -1)
    for k, (name, q, fn, mat) in enumerate(polys):
        inn = shapely.contains_xy(q, c[:, 0], c[:, 1])
        lab[(lab < 0) & inn] = k
    tris, lab = tris[lab >= 0], lab[lab >= 0]
    # ccw
    a = xy[tris]
    area = (a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 2, 0] - a[:, 0, 0]) * (a[:, 1, 1] - a[:, 0, 1])
    tris[area < 0] = tris[area < 0][:, ::-1]
    ok = np.abs(area) > 1e-7
    tris, lab = tris[ok], lab[ok]
    # height of every (vertex, region) pair
    key = np.unique(np.column_stack([tris.ravel(), np.repeat(lab, 3)]), axis=0)
    z = np.zeros(len(key))
    for k in range(len(polys)):
        s = key[:, 1] == k
        if np.any(s):
            z[s] = polys[k][2](xy[key[s, 0]])
    look = {(int(v), int(r)): i for i, (v, r) in enumerate(key)}
    # weld regions that meet at (almost) one height
    byv = {}
    for i, (v, r) in enumerate(key):
        byv.setdefault(int(v), []).append(i)
    node = np.arange(len(key))
    for v, ii in byv.items():
        ii = sorted(ii, key=lambda i: z[i])
        kinds = {polys[key[i, 1]][0][:4] for i in ii}
        tol = 0.06 if kinds == {"deck", "bowl"} else 0.03         # a deck and a transition always meet without a step
        grp = [ii[0]]
        for i in ii[1:]:
            if z[i] - z[grp[-1]] < tol:
                grp.append(i)
            else:
                z[grp] = z[grp].mean() if z[grp].max() > 0.05 else z[grp].max()
                node[grp] = grp[0]
                grp = [i]
        z[grp] = z[grp].mean() if z[grp].max() > 0.05 else z[grp].max()
        node[grp] = grp[0]
    F = np.array([[node[look[(int(v), int(r))]] for v in t_] for t_, r in zip(tris, lab)])
    XYZ = np.column_stack([xy[key[:, 0]], z])
    # vertical walls
    edge = {}
    for t_, (tri_, r) in enumerate(zip(tris, lab)):
        for i in range(3):
            u, w = int(tri_[i]), int(tri_[(i + 1) % 3])
            edge.setdefault((min(u, w), max(u, w)), []).append((u, w, int(r)))
    walls, wl, wr = [], [], []
    for e, L in edge.items():
        if len(L) != 2 or L[0][2] == L[1][2]:
            continue
        A, B = L
        ia = node[look[(A[0], A[2])]], node[look[(A[1], A[2])]]
        ib = node[look[(A[0], B[2])]], node[look[(A[1], B[2])]]
        if ia == ib:
            continue
        hi_a = z[ia[0]] + z[ia[1]] > z[ib[0]] + z[ib[1]]
        # triangle A lies left of u->w; the wall faces the lower side
        q = [ia[0], ia[1], ib[1], ib[0]]
        if hi_a:
            q = [ib[0], ib[1], ia[1], ia[0]]
            q = [ia[1], ia[0], ib[0], ib[1]]
        else:
            q = [ib[0], ib[1], ia[1], ia[0]]
        q = [v for i, v in enumerate(q) if v != q[i - 1]]
        for k in range(1, len(q) - 1):
            walls.append((q[0], q[k], q[k + 1]))
            wl.append(A[2] if hi_a else B[2])
            wr.append(B[2] if hi_a else A[2])
    names = [p[0] for p in polys]
    mats = np.array([p[3] for p in polys], dtype=object)
    nf = len(F)
    F = np.vstack([F, np.array(walls, int).reshape(-1, 3)])
    label = np.array([names[i] for i in lab] + [names[i] for i in wl], dtype=object)
    low = np.array([""] * nf + [names[i] for i in wr], dtype=object)
    material = np.concatenate([mats[lab], np.array(["wall"] * len(walls), dtype=object)])
    iswall = np.arange(len(F)) >= nf
    if verbose:
        print("terrain16:", len(F), "triangles,", len(walls), "in walls,", len(np.unique(F)), "vertices")
    return {"xyz": XYZ, "tris": F, "label": label, "low": low, "material": material, "is_wall": iswall,
            "model": m, "polys": {n: q for n, q, _, _ in polys}, "fn": {n: f for n, _, f, _ in polys}}


class Ground:
    """Height of the finished surface at any point (used to stand the objects on)."""

    def __init__(self, res):
        self.res = res
        self.big = {n: q.buffer(1e-4) for n, q in res["polys"].items()}
        for q in self.big.values():
            shapely.prepare(q)

    def z(self, P, prefer=None):
        P = np.atleast_2d(np.asarray(P, float))
        out = np.full(len(P), np.nan)
        names = ([prefer] if prefer else []) + [n for n in self.res["polys"] if n != prefer]
        for n in names:
            m = np.isnan(out) & shapely.contains_xy(self.big[n], P[:, 0], P[:, 1])
            if np.any(m):
                out[m] = self.res["fn"][n](P[m])
        return out
