"""Draw FigLift's app icon (an original design) with Pillow.

A rounded blue square with white plot axes, a rising row of data dots and an arrow lifting the
data up and out of the plot. Writes ``figlift_1024.png``, ``figlift_256.png`` and a multi-size
``figlift.ico`` into ``src/figlift/gui/resources``.

    python tools/make_icon.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "src" / "figlift" / "gui" / "resources"
SS = 4  # supersampling factor for smooth edges


def _gradient(size: int, top: tuple[int, int, int], bottom: tuple[int, int, int]) -> Image.Image:
    img = Image.new("RGB", (size, size))
    px = img.load()
    for y in range(size):
        t = y / (size - 1)
        c = tuple(round(a + (b - a) * t) for a, b in zip(top, bottom))
        for x in range(size):
            px[x, y] = c
    return img


def draw(size: int = 1024) -> Image.Image:
    S = size * SS
    u = S / 1024  # design units: a 1024 grid

    # background: rounded square with a vertical blue gradient
    bg = _gradient(S // 8, (32, 112, 196), (14, 64, 128)).resize((S, S), Image.BICUBIC)
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([40 * u, 40 * u, 984 * u, 984 * u], radius=210 * u, fill=255)
    icon = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    icon.paste(bg, (0, 0), mask)
    d = ImageDraw.Draw(icon)

    white = (255, 255, 255, 255)
    # axes (an "L") with a few ticks
    w = 44 * u
    x0, y0 = 220 * u, 800 * u  # origin
    d.rounded_rectangle([x0 - w / 2, 230 * u, x0 + w / 2, y0 + w / 2], radius=w / 2, fill=white)
    d.rounded_rectangle([x0 - w / 2, y0 - w / 2, 820 * u, y0 + w / 2], radius=w / 2, fill=white)
    for k in range(1, 4):
        tx = x0 + k * 140 * u
        d.rounded_rectangle([tx - 10 * u, y0 + 10 * u, tx + 10 * u, y0 + 62 * u], radius=10 * u, fill=white)
        ty = y0 - k * 140 * u
        d.rounded_rectangle([x0 - 62 * u, ty - 10 * u, x0 - 10 * u, ty + 10 * u], radius=10 * u, fill=white)

    # rising scatter dots (warm orange, like digitized points)
    orange = (255, 167, 38, 255)
    dots = [(330, 690), (420, 640), (500, 560), (590, 520)]
    r = 46 * u
    for cx, cy in dots:
        d.ellipse([cx * u - r, cy * u - r, cx * u + r, cy * u + r], fill=orange)

    # the "lift": a bold arrow from the data up and out to the top right
    ax0, ay0 = 600 * u, 470 * u
    ax1, ay1 = 790 * u, 280 * u
    d.line([(ax0, ay0), (ax1 - 40 * u, ay1 + 40 * u)], fill=white, width=round(58 * u))
    head = [(ax1 + 40 * u, ay1 - 40 * u), (ax1 - 150 * u, ay1 - 20 * u), (ax1 + 20 * u, ay1 + 150 * u)]
    d.polygon(head, fill=white)

    return icon.resize((size, size), Image.LANCZOS)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    big = draw(1024)
    big.save(OUT / "figlift_1024.png")
    big.resize((256, 256), Image.LANCZOS).save(OUT / "figlift_256.png")
    big.save(OUT / "figlift.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print(f"Icons written to {OUT}")


if __name__ == "__main__":
    main()
