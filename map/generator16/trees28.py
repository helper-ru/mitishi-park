"""QA28: shapes of the trees round the park, built on the parts of trees23.py.

Read off the summer frames (1VCyJHkQ9tw, ONcUGPjjmNE, Ee6qNLV7to0, oqmtNkTQvYE) and the bare trees of fk_sajt_17, 18, 20, 26: limes 14-17 m high whose
trunk forks into several rising boughs, each with a billow of leaves of its own and sky between them; birches with a bright, thin trunk,
boughs that rise and curtains of twigs that hang from their ends; spruces with a ragged outline. Up to QA27 every crown was one egg.

light=True: the same tree with half of the triangles, for places the player never gets near."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "generator"))
import trees23 as t23  # noqa: E402
from foliage23 import UV  # noqa: E402
from trees23 import BASE, Tree, limb, stem, unit  # noqa: E402

UPRIGHT, HANG = {"birch": [2, 3], "willow": [0]}, {"birch": [0, 1], "willow": [1]}


def leaf_card(C, rng, foot, d, face, s, kind, pick, ctr, lobe, wide=1.0, both=False):
    """One picture of a branch: foot at foot, grows along d, looks along face. The normals follow the billow and the crown."""
    d = unit(d)
    n = unit(face - (face @ d) * d)
    r = unit(np.cross(n, d))
    u0, v0, u1, v1 = UV[kind][pick]
    if rng.random() < .5:
        u0, u1 = u1, u0
    w = s * wide / 2
    P = [foot - r * w, foot + r * w, foot + r * w + d * s, foot - r * w + d * s]
    N = [unit(.85 * unit(q - lobe) + .60 * unit((q - ctr) * [1, 1, .7]) + np.array([0, 0, .60])) for q in P]
    uv = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
    if np.cross(P[1] - P[0], P[3] - P[0]) @ (N[0] + N[1] + N[2] + N[3]) < 0:
        P, uv, N = P[::-1], uv[::-1], N[::-1]
    C.quad(P, uv, 1)
    C.N += N
    if both:                                                      # seen against the sky from the far side too: a second card, lit the same way
        o = unit(np.cross(P[1] - P[0], P[3] - P[0])) * .004
        C.quad([q - o for q in P[::-1]], uv[::-1], 1)
        C.N += N[::-1]


def billow(C, rng, c, r, n, kind, pics, ctr, s=1.5, flat=.78):
    """Cloud of n branches round c. They lie on it like shingles, the upper side out: from behind a picture shows its dark side, so only the far
    side of the crown is seen dark, between the leaves of the near one."""
    away = unit((c - ctr) * [1, 1, .6] + np.array([0, 0, 1e-3]))
    for k in range(n):
        z = 1 - 1.80 * (k + .5) / n
        a = k * 2.39996 + rng.uniform(-.4, .4)
        h = math.sqrt(max(0, 1 - z * z))
        o = np.array([h * math.cos(a), h * math.sin(a), z])
        o = unit(o + .45 * away + rng.normal(0, .22, 3))
        q = c + o * r * np.array([1, 1, flat]) * (rng.uniform(.55, 1.05) if k % 4 else rng.uniform(1.0, 1.38))
        side = unit(np.cross(o, [0, 0, 1.0]) + 1e-6)
        rise = unit(np.cross(side, o))                             # up along the surface of the cloud
        if rise[2] < 0:
            rise = -rise
        if z > .72:                                               # on top they point out to all sides
            rise = unit(np.array([math.cos(a * 1.7), math.sin(a * 1.7), .3]))
        t = rng.uniform(-1.0, 1.0)
        d = unit(rise * math.cos(t) + side * math.sin(t) + o * rng.uniform(.10, .85)) * (1 if z > -.45 or rng.random() < .4 else -1)
        l = s * rng.uniform(.84, 1.16)
        leaf_card(C, rng, q - d * l * .48, d, o + rng.normal(0, .20, 3), l, kind, pics[int(rng.integers(len(pics)))], ctr, c, both=k % 4 == 0)


def lime(seed, light=False):
    """14 m. Clean trunk, a dozen rising boughs, one billow of leaves for each, the top a little off the axis."""
    rng = np.random.default_rng(seed)
    H, T, C = BASE["L"], Tree(), Tree()
    at, rad = stem(T, rng, H, .82, .20, .075, 7 if light else 9)
    ctr = np.array([0, 0, .56 * H])
    pics = [k0 := seed % 4, k0, (k0 + 1) % 4]
    m = int(rng.integers(12, 15))
    L = [(at(.80 * H) + np.array([rng.normal(0, .35), rng.normal(0, .35), .055 * H]), 1.55, .62)]
    for k in range(m):
        f = (k + rng.uniform(.2, .8)) / m                         # from the lowest to the highest bough
        a = k * 2.39996 + rng.normal(0, .35)
        out = 2.05 * math.sin(math.pi * (.30 + .52 * f)) ** .9 * rng.uniform(.62, 1.12)
        z = H * (.31 + .53 * f) + rng.normal(0, .30)
        L.append((np.array([out * math.cos(a), out * math.sin(a), z]) + at(z) * [1, 1, 0], rng.uniform(1.05, 1.60) * (1.06 - .20 * f), max(.14, .19 + .46 * f)))
    for c, r, z0 in L:
        foot = at(z0 * H)
        limb(C, rng, foot, c, max(.03, rad(z0 * H) * .42), -.05, 4, 2 if light else 3)
        if not light:
            for _ in range(3):
                e = c + unit(rng.normal(0, 1, 3) + np.array([0, 0, .5])) * r * .8
                limb(C, rng, foot + (c - foot) * rng.uniform(.6, .9), e, .022, 0, 3, 2)
        billow(C, rng, c, r, int((12 if light else 31) * (r / 1.35) ** 2), "lime", pics, ctr, 1.95 if light else 1.5)
    for k in range(8 if light else 22):                           # thin twigs inside the crown close the holes between the billows
        z = H * rng.uniform(.34, .80)
        a = k * 2.4
        o = np.array([math.cos(a), math.sin(a), .15])
        leaf_card(C, rng, at(z) + o * rng.uniform(.3, .9) - np.array([0, 0, .8]), np.array([rng.normal(0, .5), rng.normal(0, .5), 1.]), o, 1.7, "lime", pics[0], ctr, at(z) - np.array([0, 0, 1.]))
    return T, C


def birch(seed, light=False):
    """14 m, slender. The boughs rise and bend over, from their ends hang curtains of thin twigs."""
    rng = np.random.default_rng(seed)
    H, T, C = BASE["B"], Tree(), Tree()
    at, rad = stem(T, rng, H, .96, .135, .06, 7 if light else 8)
    ctr = np.array([0, 0, .60 * H])
    m = 21 if light else 24
    for k in range(m):
        f = (k + rng.uniform(.1, .9)) / m
        z0 = H * (.27 + .66 * f)
        a = k * 2.39996 + rng.normal(0, .3)
        o = np.array([math.cos(a), math.sin(a), 0])
        reach = (.55 + 1.75 * math.sin(math.pi * min(1, .20 + .80 * f)) ** .8) * rng.uniform(.70, 1.15)
        top = at(z0) + o * reach + np.array([0, 0, reach * rng.uniform(.55, 1.0) + .25])
        limb(C, rng, at(z0), top, max(.016, rad(z0) * .40), -.12, 4 if not light else 3, 3 if not light else 2)
        side = np.array([-o[1], o[0], 0])
        lobe = at(min(z0, .9 * H)) + np.array([0, 0, -.6])
        for j in range(4 if light else 6):                        # curtains along the outer half of the bough
            u = (.25, .50, .74, .93)[j] if light else (.25, .45, .62, .76, .88, .97)[j]
            p = at(z0) + (top - at(z0)) * u + side * float(np.clip(rng.normal(0, .20), -.32, .32)) + np.array([0, 0, .14])
            l = (1.75 if light else 1.45) * rng.uniform(.80, 1.18) * (1.0 if f < .85 else .75)
            d = np.array([0, 0, -1.]) + o * rng.uniform(.02, .30) + rng.normal(0, .09, 3)
            w = o + side * rng.uniform(-.9, .9)
            leaf_card(C, rng, p, d, w, l, "birch", HANG["birch"][int(rng.integers(2))], ctr, lobe, .92, True)
        for j in range(2 if light else 3):                        # leafy upper side of the bough
            p = at(z0) + (top - at(z0)) * (.35 + .28 * j)
            d = o * rng.uniform(.0, .5) + np.array([0, 0, .8]) + rng.normal(0, .35, 3)
            leaf_card(C, rng, p - unit(d) * .5, d, o + rng.normal(0, .35, 3) + np.array([0, 0, .3]), rng.uniform(1.15, 1.5) * (1.15 if light else 1), "birch", UPRIGHT["birch"][int(rng.integers(2))], ctr, lobe)
    t = at(.93 * H)
    for k in range(4):
        a = k * 1.571 + .4
        leaf_card(C, rng, t - np.array([0, 0, .5]), np.array([math.cos(a) * .25, math.sin(a) * .25, 1.]), np.array([-math.sin(a), math.cos(a), .2]), 1.25, "birch", UPRIGHT["birch"][k % 2], ctr, t - np.array([0, 0, 2.]))
    return T, C


def spruce(seed, light=False):
    """8 m, branches down to the ground, of uneven length and with gaps; each a picture folded along its middle that sinks and lifts at the end."""
    rng = np.random.default_rng(seed)
    H, T, C = BASE["S"], Tree(), Tree()
    z = np.linspace(-.2, .985 * H, 7)
    T.tube(np.column_stack([z * 0, z * 0, z]), .14 * (1 - .93 * np.clip(z / H, 0, 1)) + .008, 5 if light else 7)
    u0, v0, u1, v1 = UV["spruce"][0]
    vm, up = (v0 + v1) / 2, np.array([0, 0, 1.0])
    zz, o = .20, 0.
    side_of = rng.uniform(0, 6.28)
    while zz < .955 * H:
        f = zz / H
        L = 2.30 * (1 - f) ** .90 * (1 - .20 * math.exp(-zz / .45)) + .20
        nb = (9 if L > 1.3 else 7 if L > .7 else 5) if light else (12 if L > 1.4 else 10 if L > .9 else 8 if L > .5 else 6)
        o += 2.4
        for k in range(nb):
            a = o + 2 * math.pi * k / nb + rng.normal(0, .20)
            r, side = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0])
            l = L * rng.uniform(.62, 1.20) * (1 + .10 * math.cos(a - side_of))
            sink = rng.uniform(.16, .50) - .55 * f
            p0 = np.array([0, 0, zz + rng.uniform(-.13, .13)])
            p1 = p0 + r * l * .56 - up * l * .56 * sink
            p2 = p1 + r * l * .44 - up * l * .44 * (sink - .34)
            w, lay = l * (.42 if light else .33) + .05, rng.uniform(.50, 1.0)
            tilt = rng.normal(0, .22)
            for sg in (-1, 1):
                e = (side * sg * math.cos(lay) - up * math.sin(lay) + up * sg * tilt * .4) * w
                rows = [(p0, p0 + e * .8, 0), (p2, p2 + e * .9, 1)] if light else [(p0, p0 + e * .8, 0), (p1, p1 + e, .56), (p2, p2 + e * .75, 1)]
                for (m0, e0, s0), (m1, e1, s1) in zip(rows, rows[1:]):
                    P = [m0, m1, e1, e0]
                    vv = v0 if sg > 0 else v1
                    q = [(u0 + (u1 - u0) * s0, vm), (u0 + (u1 - u0) * s1, vm), (u0 + (u1 - u0) * s1, vv), (u0 + (u1 - u0) * s0, vv)]
                    N = [unit(r * (.60 + .5 * t_) + up * .85 + side * sg * h) for t_, h in ((s0, 0), (s1, 0), (s1, .45), (s0, .45))]
                    if np.cross(P[1] - P[0], P[3] - P[0]) @ up < 0:
                        P, q, N = P[::-1], q[::-1], N[::-1]
                    C.quad(P, q, 1)
                    C.N += N
            if light and k % 2:
                continue
            for t_ in (.58 + rng.uniform(-.1, .1),):                  # twigs that hang from the branch, seen from outside: the soft outline of a spruce
                m0 = p0 + (p1 - p0) * t_ / .56 if t_ < .56 else p1 + (p2 - p1) * (t_ - .56) / .44
                h, hw = .20 + .16 * l, (.20 + .16 * l) * (1.5 if light else 1)
                e = side * hw + r * rng.normal(0, .25) * hw
                dn = -up * h + r * rng.uniform(.02, .16)
                s0, vv = rng.uniform(.04, .30), v0 if rng.random() < .5 else v1
                C.card([m0 - e + up * .03, m0 + e + up * .03, m0 + e * .9 + dn, m0 - e * .9 + dn], ((s0 * u1, vm), ((s0 + .5) * u1, vm), ((s0 + .5) * u1, vv), (s0 * u1, vv)), 1, unit(r + up * .55))
        if L > .55:                                               # hanging twigs near the trunk close the tree
            for k in range(4 if light else 6):
                a = o + (1.571 if light else 1.047) * k + rng.normal(0, .2)
                r, side = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0])
                m, h = np.array([0, 0, zz + .10]) + r * L * rng.uniform(.28, .50), .50 + .10 * L
                w = side * (.34 + .18 * L) + r * rng.normal(0, .15)
                C.card([m - w, m + w, m + w - up * h - r * .06, m - w - up * h - r * .06],
                       ((.02, v0 + .06), (.40, v0 + .06), (.40, vm), (.02, vm)) if k % 2 else ((.40, vm), (.02, vm), (.02, v1 - .06), (.40, v1 - .06)), 1, unit(r + up * .45))
        zz += max(.16, .29 * (1 - .50 * f)) * (1.35 if light else 1) * rng.uniform(.85, 1.15)
    for a in (0., 1.05, 2.1):                                     # leader
        r = np.array([math.cos(a), math.sin(a), 0]) * .15
        b, t = np.array([0, 0, .90 * H]), np.array([0, 0, 1.02 * H])
        n = unit(np.array([r[1], -r[0], 0]) * 3 + up * .6)
        C.card([b - r, b + r, t + r * .2, t - r * .2], ((.60 * u1, v0 + .06), (.60 * u1, v1 - .06), (u1, v1 - .06), (u1, v0 + .06)), 1, n)
    return T, C


def willow(seed):
    """W: seven to nine stems that lean apart from one stool; the ends bend over and hang (v1_058, v1_228, oqmtNkTQvYE)."""
    rng = np.random.default_rng(seed)
    H, T, C = BASE["W"], Tree(), Tree()
    ctr, m = np.array([0, 0, .60 * H]), 8
    for k in range(m):
        a = 2 * math.pi * k / m + rng.normal(0, .2)
        r = np.array([math.cos(a), math.sin(a), 0])
        lean, h = rng.uniform(.10, .25), H * rng.uniform(.78, .95)
        z = np.linspace(0, 1, 9)
        P = np.array([r * (.14 + .06 * rng.random()) + r * lean * h * (q ** 1.25) + np.array([0, 0, -.12 + h * q]) for q in z]) + np.cumsum(rng.normal(0, .035, (9, 3)) * [1, 1, 0], axis=0)
        T.tube(P, np.linspace(rng.uniform(.055, .10), .014, 9), 7)
        at = lambda t: np.array([np.interp(t, z, P[:, i]) for i in range(3)])
        for j in range(17):
            t = .26 + .74 * ((j + rng.random()) / 17) ** .85
            p = at(t)
            side = unit(rng.normal(0, 1, 3) * [1, 1, .25] + r * .45)
            q = p + side * rng.uniform(.25, 1.35) * (1.2 - .5 * t)
            if j % 3 == 0 or np.linalg.norm(q - p) > .75:
                limb(C, rng, p, q, .016, 0, 3, 2)
            o = unit((q - ctr) * [1, 1, .6])
            lobe = p - np.array([0, 0, .6])
            if rng.random() < .55:
                d = np.array([0, 0, .9]) + o * .5 + rng.normal(0, .35, 3)
                leaf_card(C, rng, q - unit(d) * .55, d, o + rng.normal(0, .4, 3), rng.uniform(1.2, 1.6), "willow", 0, ctr, lobe)
            else:
                d = np.array([0, 0, -1.]) + o * .35 + rng.normal(0, .12, 3)
                leaf_card(C, rng, q + np.array([0, 0, .4]), d, o + rng.normal(0, .5, 3), rng.uniform(1.2, 1.7), "willow", 1, ctr, lobe)
            e = o + rng.normal(0, .5, 3)
            d = o * .6 + np.array([0, 0, .5]) + rng.normal(0, .3, 3)
            leaf_card(C, rng, q - unit(d) * .5, d, e, rng.uniform(1.1, 1.5), "willow", 0, ctr, lobe)
    for q in t23.egg(rng, 110, .36 * H, .98 * H, 2.5, .50, .60, .35):          # the stems lean apart; one crown over them, no notch in the middle
        o = unit((q - ctr) * [1, 1, .8] + rng.normal(0, .2, 3))
        d = o * .5 + np.array([0, 0, .6]) + rng.normal(0, .4, 3)
        leaf_card(C, rng, q - unit(d) * .6, d, o + rng.normal(0, .3, 3), rng.uniform(1.2, 1.6), "willow", 0, ctr, q * [.3, .3, 1] - [0, 0, .8], both=True)
    return T, C


_parts = t23.parts


def ball(k):
    """O: the round willow of ya_pano_02. The shell of trees23 let the sky through its hollow middle: a second, smaller shell and leaves at the foot."""
    T, C = _parts("O", k)
    rng = np.random.default_rng(2899)
    H = BASE["O"]
    ctr = np.array([0, 0, .42 * H])
    for q in t23.egg(rng, 150, .05 * H, .84 * H, 2.7, .40, .70, .35):
        o = unit((q - ctr) * [1, 1, .9] + rng.normal(0, .15, 3))
        d = o * .5 + np.array([0, 0, .7]) + rng.normal(0, .35, 3)
        leaf_card(C, rng, q - unit(d) * .6, d, o + rng.normal(0, .3, 3), rng.uniform(1.4, 1.8), "willow", 0, ctr, ctr, both=True)
    return T, C


def parts(sp, k):
    if sp in "Lt":
        return lime(2810 + 13 * k, sp == "t")
    if sp in "Bb":
        return birch(2850 + 13 * k, sp == "b")
    if sp in "SF":
        return spruce(2870 + k, sp == "F")
    return willow(2890 + 5 * k) if sp == "W" else ball(k) if sp == "O" else _parts(sp, k)


# lower case: light trees for the lawn behind the invisible wall
BASE.update({"t": BASE["L"], "b": BASE["B"], "F": BASE["S"]})
t23.VARIANTS.update({"L": 4, "B": 3, "S": 3, "F": 3, "t": 3, "b": 3})
t23.MATS.update({"t": t23.MATS["L"], "b": t23.MATS["B"]})
t23.parts = parts
t23.CELLS = [(0, "L", 0), (1, "L", 1), (2, "L", 3), (3, "B", 0), (4, "B", 1), (5, "S", 0), (6, "P", 0), (7, "U", 0)]
t23.SPAN.update({"L": 17.2, "B": 15.4, "S": 9.6, "P": 11.6})
t23.ATLAS = "qa28_forest.png"

if __name__ == "__main__":
    import cv2
    if "--edge" not in sys.argv:
        t23.render_atlas()
    t23.treeline(cv2.imread(str(HERE.parent / "textures" / t23.ATLAS), cv2.IMREAD_UNCHANGED), "qa29_treeline.png", 1024, 128)      # behind the last trees
