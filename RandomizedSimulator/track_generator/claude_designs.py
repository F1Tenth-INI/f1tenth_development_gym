"""Hand-designed base maps ("claude" source): track ideas that the random generators rarely produce. Each design is
drawn as a black/white image into track_generator/drawn/claude/<name>.png (+ .yaml with the scale), exactly like a map drawn in
Paint, and imported by build_base like any drawn map.

    python -m RandomizedSimulator.track_generator.claude_designs

Most designs are an outline polygon whose boundary is the centerline (``ring_road``): slots cut into the outline
become two lanes with a wall between them, lobes become sequences of S-bends, and so on.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.interpolate import splev, splprep
from shapely.affinity import rotate, scale, translate
from shapely.geometry import LinearRing, Point, Polygon, box
from shapely.ops import unary_union

OUT = Path(__file__).resolve().parent / "drawn" / "claude"
RES = 0.05


def rounded(poly, r):
    """Round convex and concave corners of an outline with radius r."""
    return poly.buffer(-r, join_style=1).buffer(2 * r, join_style=1).buffer(-r, join_style=1)


def ring_road(outline, w, r=0.6):
    """Road of width w whose centerline is the (rounded) boundary of ``outline``."""
    P = rounded(outline, r)
    if P.geom_type != "Polygon":
        P = max(P.geoms, key=lambda g: g.area)
    return LinearRing(P.exterior.coords).buffer(w / 2, join_style=1)


def spline_road(pts, w, n=3000):
    pts = np.asarray(pts, float)
    tck, _ = splprep([np.r_[pts[:, 0], pts[0, 0]], np.r_[pts[:, 1], pts[0, 1]]], s=0, per=True)
    C = np.column_stack(splev(np.linspace(0, 1, n, endpoint=False), tck))
    return LinearRing(C).buffer(w / 2, join_style=1)


def circle(x, y, r):
    return Point(x, y).buffer(r, resolution=64)


# ---------------------------------------------------------------- designs
def paperclip():
    """Wide oval with a deep slot from below: a long two-lane hairpin dive into the infield and back."""
    out = box(-15, -7, 15, 7).difference(box(-1.6, -7.5, 1.6, 4))
    return ring_road(out, 1.6, 1.2)


def cog():
    """Circle with eight square teeth: a rhythm of short straights and 90-degree corners, in and out."""
    base = circle(0, 0, 9)
    teeth = [rotate(box(8.0, -1.6, 11.5, 1.6), a, origin=(0, 0)) for a in range(0, 360, 45)]
    return ring_road(unary_union([base] + teeth), 1.3, 0.5)


def cloverleaf():
    """Four overlapping lobes: long left arcs joined by tight right-hand kinks."""
    lobes = [circle(6 * math.cos(a), 6 * math.sin(a), 5.2) for a in np.arange(4) * math.pi / 2]
    return ring_road(unary_union(lobes + [circle(0, 0, 4)]), 1.8, 0.8)


def lollipop():
    """A long two-lane stem up to a round head: straight, big loop, straight back, hairpin at the foot."""
    return ring_road(unary_union([circle(0, 13, 7), box(-1.7, -9, 1.7, 8)]), 1.4, 0.7)


def hourglass():
    """Two round halves joined by a narrow waist with both lanes squeezed side by side."""
    return ring_road(unary_union([circle(-11, 0, 8), circle(11, 0, 8), box(-11, -1.9, 11, 1.9)]), 1.5, 0.8)


def trident():
    """Three fingers: three two-lane dead-end dives with hairpins, like a hand."""
    parts = [box(-11, -6, 11, 1)] + [box(x - 1.6, 0, x + 1.6, 10) for x in (-7.5, 0, 7.5)]
    return ring_road(unary_union(parts), 1.4, 0.6)


def comb():
    """Boustrophedon: slots alternately from the top and the bottom, a serpentine of five switchbacks."""
    out = box(-16, -6, 16, 6)
    for k, x in enumerate(np.linspace(-11, 11, 5)):
        out = out.difference(box(x - 1.5, -7 if k % 2 else -2.5, x + 1.5, 2.5 if k % 2 else 7))
    return ring_road(out, 1.3, 0.4)


def star():
    """Five-pointed star: five hairpins on the points, five fast inward kinks between them."""
    pts = [((13 if k % 2 == 0 else 6) * math.cos(math.pi / 2 + k * math.pi / 5),
            (13 if k % 2 == 0 else 6) * math.sin(math.pi / 2 + k * math.pi / 5)) for k in range(10)]
    return ring_road(Polygon(pts), 1.5, 1.0)


def heart():
    """Heart outline: a tight inward V at the top, a sharp point at the bottom, two big lobes."""
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    x = 16 * np.sin(t) ** 3
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    return ring_road(Polygon(np.column_stack((x, y)) * 0.9), 1.7, 0.9)


def omega():
    """Omega shape: a big round body, a narrow gap at the bottom, feet turning outwards."""
    body = circle(0, 2, 10).difference(box(-2, -9, 2, -3)).difference(circle(0, -2.5, 2.2))
    feet = box(-9, -9.5, -2, -6.5).union(box(2, -9.5, 9, -6.5))
    return ring_road(unary_union([body, feet]), 1.5, 0.6)


def monaco():
    """City street circuit: narrow (1.1 m), many short straights and right angles, one long 'tunnel' straight."""
    pts = [(0, 0), (26, 0), (26, 3), (22, 3), (22, 6), (27, 6), (27, 12), (19, 12), (19, 9), (15, 9), (15, 13),
           (9, 13), (9, 10), (5, 10), (5, 7), (2, 7), (2, 4), (0, 4)]
    return ring_road(Polygon(pts), 1.1, 0.3)


def tightening():
    """Kidney with a decreasing-radius corner that closes into a hairpin, then a long back straight."""
    pts = [(0, 0), (12, -1), (20, 2), (24, 8), (22, 13), (17, 14.5), (14, 12), (15, 9), (12, 6), (6, 7), (1, 6)]
    return spline_road(pts, 1.8)


def karting():
    """Compact kart track in 14 x 12 m: constant direction changes, nothing straight for long."""
    pts = [(0, 0), (6, -1), (10, 1), (11, 4), (8, 5), (6, 3.5), (4, 5), (6, 8), (10, 8), (12, 10), (9, 12),
           (3, 11.5), (0, 9), (2, 6.5), (-1, 4)]
    return spline_road(np.array(pts) * 1.0, 1.4)


def drift_arena():
    """Fast loop with an open hall (16 x 9 m) on one side; three pillars stand in the hall."""
    road = ring_road(box(-20, -8, 20, 8), 2.0, 3.0)
    hall = box(4, 3.5, 20, 12.5)
    pillars = [circle(8, 8, 0.5), circle(12.5, 9.5, 0.6), circle(16.5, 7.5, 0.5)]
    return unary_union([road, hall]).difference(unary_union(pillars))


def pit_split():
    """Oval where the main straight splits into two lanes around a long island (pit-lane-like), then merges."""
    road = ring_road(box(-22, -8, 22, 8), 1.8, 4.0)
    wide = box(-12, -10.5, 12, -5.5)
    island = box(-9, -8.35, 9, -7.65)
    return unary_union([road, wide]).difference(island)


def slalom():
    """Long rectangle loop whose back straight has wall bumps alternately left and right (built-in chicanes)."""
    road = ring_road(box(-24, -7, 24, 7), 2.4, 2.5)
    bumps = [circle(x, 7 + (1.2 if k % 2 else -1.2), 1.0) for k, x in enumerate(np.linspace(-15, 15, 7))]
    return road.difference(unary_union(bumps))


def hallway():
    """Building hallway loop (40 x 18 m): columns along the north corridor, door niches along the south one."""
    road = ring_road(box(-20, -9, 20, 9), 2.2, 0.2)
    niches = [box(x - 0.6, -11.6, x + 0.6, -10.0) for x in np.linspace(-14, 14, 6)]
    cols = [box(x - 0.2, 9.4, x + 0.2, 9.8) for x in np.linspace(-15, 15, 8)]
    return unary_union([road] + niches).difference(unary_union(cols))


DESIGNS = [paperclip, cog, cloverleaf, lollipop, hourglass, trident, comb, star, heart, omega, monaco, tightening,
           karting, drift_arena, pit_split, slalom, hallway]


def render(geom, path, margin=2.0):
    minx, miny, maxx, maxy = geom.bounds
    w = int(math.ceil((maxx - minx + 2 * margin) / RES))
    h = int(math.ceil((maxy - miny + 2 * margin) / RES))
    img = np.zeros((h, w), np.uint8)
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)

    def px(coords):
        c = np.asarray(coords)
        return np.round(np.column_stack(((c[:, 0] - minx + margin) / RES, (maxy + margin - c[:, 1]) / RES)) * 8) \
            .astype(np.int32).reshape(-1, 1, 2)

    for p in polys:
        cv2.fillPoly(img, [px(p.exterior.coords)], 255, shift=3)
        for hole in p.interiors:
            cv2.fillPoly(img, [px(hole.coords)], 0, shift=3)
    cv2.imwrite(str(path), img)
    with open(path.with_suffix(".yaml"), "w") as f:
        yaml.safe_dump({"meters_per_pixel": RES}, f)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# Claude's designs", "", "Drawn by `tracks/claude_designs.py` (black = wall, white = floor, 0.05 m/px).", ""]
    for d in DESIGNS:
        g = d()
        render(g, OUT / f"{d.__name__}.png")
        lines.append(f"- **{d.__name__}**: {' '.join(d.__doc__.split())}")
        print(d.__name__, g.geom_type, f"area {g.area:.0f} m2")
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
