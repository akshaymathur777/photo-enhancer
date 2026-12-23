"""Render Reliclear marketplace logos (teal field + cream aperture + copper spark)."""
from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent

TEAL = (15, 110, 99, 255)  # #0F6E63
CREAM = (243, 239, 232, 255)  # #F3EFE8
COPPER = (154, 52, 18, 255)  # #9A3412


def _star(cx: float, cy: float, r_out: float, r_in: float) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(8):
        a = math.radians(i * 45 - 90)
        r = r_out if i % 2 == 0 else r_in
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def draw_icon(size: int) -> Image.Image:
    """Full-bleed teal squircle with cream iris aperture; render 4x then downscale."""
    s = size * 4
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    radius = int(s * 0.22)
    d.rounded_rectangle([0, 0, s - 1, s - 1], radius=radius, fill=TEAL)

    cx = cy = s / 2.0
    # Outer lens ring
    r_ring = s * 0.32
    ring_w = max(3, int(s * 0.042))
    d.ellipse(
        [cx - r_ring, cy - r_ring, cx + r_ring, cy + r_ring],
        outline=CREAM,
        width=ring_w,
    )

    # Classic 6-blade iris: each blade is a thick cream wedge from ring inward,
    # with tips forming a hexagonal opening around the spark.
    blades = 6
    r_outer = s * 0.295
    r_open = s * 0.095  # hexagonal opening radius
    for i in range(blades):
        # Blade spans nearly a full sector, overlapping neighbors slightly
        a_start = math.radians(i * (360 / blades) - 90)
        a_end = math.radians((i + 1.05) * (360 / blades) - 90)
        # Tip angles: offset so blades form hexagon
        tip_a = math.radians(i * (360 / blades) + (360 / blades) * 0.55 - 90)
        tip_b = math.radians((i + 1) * (360 / blades) + (360 / blades) * 0.15 - 90)

        pts: list[tuple[float, float]] = []
        steps = 24
        for t in range(steps + 1):
            a = a_start + (a_end - a_start) * (t / steps)
            pts.append((cx + r_outer * math.cos(a), cy + r_outer * math.sin(a)))
        # Inner hex edge for this blade (two points)
        pts.append((cx + r_open * math.cos(tip_b), cy + r_open * math.sin(tip_b)))
        pts.append((cx + r_open * math.cos(tip_a), cy + r_open * math.sin(tip_a)))
        d.polygon(pts, fill=CREAM)

    # Ensure clean hexagonal / round opening punched in teal
    r_hole = s * 0.088
    d.ellipse(
        [cx - r_hole, cy - r_hole, cx + r_hole, cy + r_hole],
        fill=TEAL,
    )

    # Copper clarity spark — slightly larger for 48–64px readability
    spark = _star(cx, cy, s * 0.078, s * 0.020)
    d.polygon(spark, fill=COPPER)

    return img.resize((size, size), Image.Resampling.LANCZOS)


def main() -> None:
    for size in (48, 64, 128, 256, 512, 1024):
        icon = draw_icon(size)
        if size in (48, 64, 128):
            path = OUT / f"reliclear-logo-{size}-preview.png"
        else:
            path = OUT / f"reliclear-logo-{size}.png"
        icon.save(path, "PNG", optimize=True)
        print(f"wrote {path.name} {icon.size} {path.stat().st_size}")

    preferred = draw_icon(256)
    preferred.save(OUT / "reliclear-logo-256.png", "PNG", optimize=True)
    preferred.save(OUT / "reliclear-logo-256.webp", "WEBP", quality=92)
    print("done")


if __name__ == "__main__":
    main()
