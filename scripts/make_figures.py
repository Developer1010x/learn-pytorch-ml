"""Draw the SVG figures of the chapters.

uv run python scripts/make_figures.py            write the figures
uv run python scripts/make_figures.py --check    report figures that are out of date
"""

import math
import re
import sys
from pathlib import Path

CHAPTERS = Path(__file__).resolve().parents[1] / "chapters"

INK, GREY, LIGHT = "#1f2937", "#6b7280", "#e5e7eb"
BLUE, ORANGE, PALE_BLUE, PALE_ORANGE = "#1d4ed8", "#c2410c", "#dbeafe", "#ffedd5"


def svg(width: int, height: int, title: str, *parts: str) -> str:
    body = "\n".join(parts)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" font-family="Helvetica, Arial, sans-serif" '
        f'role="img" aria-label="{title}">\n<title>{title}</title>\n'
        f'<rect width="{width}" height="{height}" fill="white"/>\n{body}\n</svg>\n'
    )


def text(x, y, content, size=15, color=INK, anchor="middle", bold=False) -> str:
    weight = ' font-weight="bold"' if bold else ""
    return (
        f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{color}" '
        f'text-anchor="{anchor}"{weight}>{content}</text>'
    )


def box(x, y, w, h, fill="white", stroke=INK, width=1.0) -> str:
    return (
        f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{width:g}"/>'
    )


def line(x1, y1, x2, y2, color=GREY, width=1.5, arrow=False) -> str:
    drawn = (
        f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{color}" '
        f'stroke-width="{width:g}"/>'
    )
    if arrow:
        # The head is a triangle: its tip is the end of the line.
        length = math.hypot(x2 - x1, y2 - y1)
        dx, dy = 10 * (x2 - x1) / length, 10 * (y2 - y1) / length
        corners = [
            (x2, y2),
            (x2 - dx - dy / 2, y2 - dy + dx / 2),
            (x2 - dx + dy / 2, y2 - dy - dx / 2),
        ]
        points = " ".join(f"{x:.1f},{y:.1f}" for x, y in corners)
        drawn += f'<polygon points="{points}" fill="{color}"/>'
    return drawn


def polyline(points, color, width=2.5) -> str:
    joined = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polyline points="{joined}" fill="none" stroke="{color}" stroke-width="{width:g}"/>'


def dot(x, y, color, r=5) -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}"/>'


def grid(x, y, rows, cell=40, fill=lambda r, c: "white") -> str:
    parts = []
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            parts.append(box(x + c * cell, y + r * cell, cell, cell, fill(r, c)))
            parts.append(text(x + (c + 0.5) * cell, y + (r + 0.5) * cell + 5, value))
    return "\n".join(parts)


def strides() -> str:
    def shade(value):
        return PALE_BLUE if value < 3 else PALE_ORANGE

    b = [[0, 3], [1, 4], [2, 5]]
    return svg(
        640,
        300,
        "One line of memory seen as two different tables",
        text(320, 26, "memory: one line of 6 numbers", bold=True),
        grid(200, 40, [list(range(6))], fill=lambda r, c: shade(c)),
        text(150, 126, "a: shape (2, 3), stride (3, 1)", bold=True),
        grid(90, 140, [[0, 1, 2], [3, 4, 5]], fill=lambda r, c: shade(3 * r + c)),
        text(150, 246, "one row down: 3 steps in memory", 13, GREY),
        text(150, 264, "one column right: 1 step", 13, GREY),
        text(480, 126, "b = a.T: shape (3, 2), stride (1, 3)", bold=True),
        grid(440, 140, b, fill=lambda r, c: shade(b[r][c])),
        text(480, 282, "one row down: 1 step, one column right: 3 steps", 13, GREY),
    )


def broadcast() -> str:
    def stretched(rows, along):
        return lambda r, c: PALE_ORANGE if (r if along == "rows" else c) == 0 else LIGHT

    parts = []
    for top, title, small, along, note in [
        (0, "shape (2, 3) + shape (3)", [[1, 0, 5], [1, 0, 5]], "rows", "the row is repeated"),
        (170, "shape (2, 3) + shape (2, 1)", [[10] * 3, [0] * 3], "cols", "the column is repeated"),
    ]:
        marks = [[80, 60, 70], [90, 50, 40]]
        total = [
            [a + b for a, b in zip(m, s, strict=True)] for m, s in zip(marks, small, strict=True)
        ]
        parts += [
            text(30, top + 28, title, anchor="start", bold=True),
            grid(30, top + 42, marks, 44, lambda r, c: PALE_BLUE),
            text(186, top + 92, "+", 22),
            grid(210, top + 42, small, 44, stretched(small, along)),
            text(276, top + 152, note, 13, GREY),
            text(366, top + 92, "=", 22),
            grid(390, top + 42, total, 44),
        ]
    return svg(550, 335, "A row is repeated down the table and a column across it", *parts)


def graph() -> str:
    def node(x, y, label, value, fill):
        return "\n".join(
            [
                box(x, y, 100, 50, fill),
                text(x + 50, y + 21, label),
                text(x + 50, y + 40, value, 13, GREY),
            ]
        )

    return svg(
        720,
        290,
        "The graph for loss = (w * x + b - t) squared, with the backward slopes",
        text(20, 26, "forward: compute values, left to right", 14, BLUE, "start", True),
        text(20, 276, "backward: slope of the loss, right to left", 14, ORANGE, "start", True),
        node(20, 50, "w", "2", PALE_BLUE),
        node(20, 180, "b", "1", PALE_BLUE),
        node(190, 50, "w * x", "2 * 3 = 6", "white"),
        node(330, 115, "+ b", "6 + 1 = 7", "white"),
        node(470, 115, "- t", "7 - 5 = 2", "white"),
        node(610, 115, "square", "loss = 4", PALE_ORANGE),
        line(120, 75, 188, 75, arrow=True),
        line(290, 85, 330, 122, arrow=True),
        line(120, 205, 328, 150, arrow=True),
        line(430, 140, 468, 140, arrow=True),
        line(570, 140, 608, 140, arrow=True),
        text(154, 65, "12", 15, ORANGE, bold=True),
        text(322, 92, "4", 15, ORANGE, bold=True),
        text(224, 200, "4", 15, ORANGE, bold=True),
        text(449, 128, "4", 15, ORANGE, bold=True),
        text(589, 128, "4", 15, ORANGE, bold=True),
    )


def descent() -> str:
    """Real gradient descent on loss = w², drawn to scale."""

    def place(w):
        return 320 + w * 130, 270 - w * w * 52

    curve = [place(-2.1 + 0.05 * i) for i in range(85)]
    steps = [-2.0]
    for _ in range(6):
        steps.append(steps[-1] - 0.2 * 2 * steps[-1])
    points = [place(w) for w in steps]
    return svg(
        640,
        330,
        "Steps moving down a curve towards the lowest point",
        line(40, 290, 600, 290, INK),
        line(40, 290, 40, 30, INK),
        text(320, 316, "value of the parameter w"),
        text(50, 28, "loss", anchor="start"),
        polyline(curve, BLUE),
        *[line(*a, *b, ORANGE, 2) for a, b in zip(points, points[1:], strict=False)],
        *[dot(x, y, ORANGE, 6) for x, y in points],
        text(80, 48, "start", 14, ORANGE, "start"),
        text(320, 250, "lowest loss", 14, INK),
        text(320, 60, "far away: steep slope, long steps", 14, GREY),
        text(320, 80, "near the bottom: short steps", 14, GREY),
    )


def curve() -> str:
    """The numbers come from the table that chapter 6 printed."""
    page = (CHAPTERS / "06_overfitting" / "README.md").read_text(encoding="utf-8")
    table = page.split("degree  training error  validation error\n")[1].split("```")[0]
    rows = [[float(v) for v in row.split()] for row in re.findall(r"[^\n]+", table)]
    rows = [row for row in rows if row[0] <= 11]  # degree 14 is far above the picture

    def place(degree, error):
        return 80 + degree * 40, 280 - error * 330

    train = [place(d, t) for d, t, _ in rows]
    val = [place(d, v) for d, _, v in rows]
    ticks = []
    for error in (0, 0.2, 0.4, 0.6):
        y = place(0, error)[1]
        ticks += [line(80, y, 520, y, LIGHT, 1), text(70, y + 5, f"{error:g}", 13, GREY, "end")]
    for degree, _, _ in rows:
        ticks.append(text(place(degree, 0)[0], 300, f"{degree:g}", 13, GREY))
    return svg(
        680,
        335,
        "Training error keeps falling while validation error falls and then rises",
        *ticks,
        line(80, 280, 520, 280, INK),
        polyline(train, BLUE),
        polyline(val, ORANGE),
        *[dot(x, y, BLUE) for x, y in train],
        *[dot(x, y, ORANGE) for x, y in val],
        text(530, val[-1][1] + 5, "validation error", 14, ORANGE, "start", True),
        text(530, train[-1][1] + 5, "training error", 14, BLUE, "start", True),
        text(300, 325, "degree of the polynomial (how flexible the model is)", 14),
        text(80, 30, "mean squared error", 14, anchor="start"),
    )


def conv() -> str:
    image = [[0, 0, 1, 1, 1]] * 5
    return svg(
        720,
        290,
        "A 3 by 3 kernel moves over a 5 by 5 image and gives a 3 by 3 output",
        text(120, 28, "image, 5 x 5", bold=True),
        grid(20, 45, image, 40, lambda r, c: PALE_ORANGE if r < 3 and c < 3 else "white"),
        box(20, 45, 120, 120, "none", ORANGE, 4),
        text(355, 28, "kernel, 3 x 3", bold=True),
        text(258, 150, "x", 22),
        grid(295, 85, [[-1, 0, 1]] * 3, 40, lambda r, c: PALE_BLUE),
        text(450, 150, "= 3", 20, ORANGE, bold=True),
        line(480, 143, 528, 120, arrow=True),
        text(600, 28, "output, 3 x 3", bold=True),
        grid(540, 85, [[3, 3, 0]] * 3, 40, lambda r, c: PALE_ORANGE if r == c == 0 else "white"),
        text(360, 275, "multiply the 9 pairs, add them, then move the window one step", 14, GREY),
    )


def attention() -> str:
    """Three keys with scores 2, 0 and -1. The weights are their softmax."""
    scores = [2.0, 0.0, -1.0]
    total = sum(math.exp(s) for s in scores)
    weights = [math.exp(s) / total for s in scores]
    parts = [
        box(20, 120, 110, 50, PALE_ORANGE),
        text(75, 142, "query"),
        text(75, 160, "what I look for", 12, GREY),
        text(285, 28, "1. compare", bold=True),
        text(415, 28, "2. softmax", bold=True),
        text(555, 28, "3. weighted mean", bold=True),
        box(640, 120, 90, 50, PALE_ORANGE),
        text(685, 150, "output"),
    ]
    for i, (score, weight) in enumerate(zip(scores, weights, strict=True)):
        y = 50 + i * 75
        parts += [
            line(130, 145, 188, y + 25, arrow=True),
            box(190, y, 70, 50, PALE_BLUE),
            text(225, y + 30, f"key {i + 1}"),
            text(300, y + 30, f"score {score:g}", 14),
            line(335, y + 25, 368, y + 25, arrow=True),
            box(372, y + 13, 90, 24, LIGHT, LIGHT),
            box(372, y + 13, 90 * weight, 24, ORANGE, ORANGE),
            text(417, y + 52, f"{weight:.2f}", 13),
            text(484, y + 30, "x", 16),
            box(505, y, 80, 50, PALE_BLUE),
            text(545, y + 30, f"value {i + 1}"),
            line(585, y + 25, 638, 145, arrow=True),
        ]
    title = "The query is compared with each key, softmax gives weights, and the values are mixed"
    return svg(750, 285, title, *parts)


FIGURES = {
    "01_tensors/strides.svg": strides,
    "02_broadcasting/broadcast.svg": broadcast,
    "03_autograd/graph.svg": graph,
    "04_gradient_descent/descent.svg": descent,
    "06_overfitting/curve.svg": curve,
    "10_cnn/conv.svg": conv,
    "12_attention/attention.svg": attention,
}


def main() -> int:
    outdated = 0
    for name, draw in FIGURES.items():
        path = CHAPTERS / name
        if "--check" not in sys.argv:
            path.write_text(draw(), encoding="utf-8")
        elif not path.exists() or path.read_text(encoding="utf-8") != draw():
            outdated = 1
            print(f"{name} is out of date")
    print("Figures are out of date." if outdated else f"{len(FIGURES)} figures are up to date.")
    return outdated


if __name__ == "__main__":
    sys.exit(main())
