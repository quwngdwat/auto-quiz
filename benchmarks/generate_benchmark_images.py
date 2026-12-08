"""Draw the five flowchart benchmark images with Pillow. Question and options come from the dataset JSON,
so the picture shows what a real quiz screen shows: the diagram, the question and the choices.

    python -m benchmarks.generate_benchmark_images
"""

import json
import textwrap
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "datasets" / "flowchart_benchmark.json"
IMAGES = ROOT / "images"
W, H = 1000, 800
TEXT_X = 640  # question and choices live right of the diagram

Point = tuple[int, int]
LIGHT = {"bg": (255, 255, 255), "fg": (20, 20, 20), "fill": (235, 243, 255), "muted": (90, 90, 90)}
DARK = {"bg": (24, 26, 30), "fg": (232, 232, 232), "fill": (40, 52, 72), "muted": (160, 160, 160)}


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    # Prefer Pillow's bundled FreeType font (>=10.1) so Windows and Linux render identical glyphs.
    try:
        return ImageFont.load_default(size)
    except TypeError:
        try:
            return ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            return ImageFont.load_default()


@dataclass(frozen=True)
class Node:
    cx: int
    cy: int
    w: int
    h: int

    @property
    def top(self) -> Point:
        return self.cx, self.cy - self.h // 2

    @property
    def bottom(self) -> Point:
        return self.cx, self.cy + self.h // 2

    @property
    def left(self) -> Point:
        return self.cx - self.w // 2, self.cy

    @property
    def right(self) -> Point:
        return self.cx + self.w // 2, self.cy


class Chart:
    def __init__(self, theme: dict[str, tuple[int, int, int]]):
        self.theme = theme
        self.img = Image.new("RGB", (W, H), theme["bg"])
        self.d = ImageDraw.Draw(self.img)
        self.font = load_font(20)
        self.small = load_font(17)

    def _label(self, n: Node, text: str) -> None:
        self.d.multiline_text((n.cx, n.cy), text, font=self.font, fill=self.theme["fg"], anchor="mm", align="center")

    def _shape(self, n: Node, text: str, kind: str) -> Node:
        x0, y0, x1, y1 = n.cx - n.w // 2, n.cy - n.h // 2, n.cx + n.w // 2, n.cy + n.h // 2
        fill, line = self.theme["fill"], self.theme["fg"]
        if kind == "term":
            self.d.rounded_rectangle((x0, y0, x1, y1), radius=n.h // 2, fill=fill, outline=line, width=2)
        elif kind == "dec":
            self.d.polygon([(n.cx, y0), (x1, n.cy), (n.cx, y1), (x0, n.cy)], fill=fill, outline=line, width=2)
        elif kind == "io":
            self.d.polygon([(x0 + 18, y0), (x1, y0), (x1 - 18, y1), (x0, y1)], fill=fill, outline=line, width=2)
        else:
            self.d.rectangle((x0, y0, x1, y1), fill=fill, outline=line, width=2)
        self._label(n, text)
        return n

    def term(self, cx: int, cy: int, text: str) -> Node:
        return self._shape(Node(cx, cy, 150, 44), text, "term")

    def proc(self, cx: int, cy: int, text: str, w: int = 230, h: int = 46) -> Node:
        return self._shape(Node(cx, cy, w, h), text, "proc")

    def io(self, cx: int, cy: int, text: str) -> Node:
        return self._shape(Node(cx, cy, 230, 46), text, "io")

    def dec(self, cx: int, cy: int, text: str, w: int = 240, h: int = 84) -> Node:
        return self._shape(Node(cx, cy, w, h), text, "dec")

    def edge(self, points: list[Point], label: str = "", at: Point | None = None, arrow: bool = True) -> None:
        fg = self.theme["fg"]
        self.d.line(points, fill=fg, width=2, joint="curve")
        if arrow:
            (x0, y0), (x1, y1) = points[-2], points[-1]
            dx, dy = (x1 > x0) - (x1 < x0), (y1 > y0) - (y1 < y0)  # edges are axis-aligned
            px, py = -dy, dx
            self.d.polygon([(x1, y1), (x1 - 11 * dx + 6 * px, y1 - 11 * dy + 6 * py), (x1 - 11 * dx - 6 * px, y1 - 11 * dy - 6 * py)], fill=fg)
        if label:
            x, y = at or (points[1][0] + 8, points[1][1] - 24)
            self.d.text((x, y), label, font=self.small, fill=self.theme["muted"])

    def question(self, text: str, options: dict[str, str]) -> None:
        y = 70
        self.d.text((TEXT_X, 30), "Question", font=self.small, fill=self.theme["muted"])
        for line in textwrap.wrap(text, 24):
            self.d.text((TEXT_X, y), line, font=self.font, fill=self.theme["fg"])
            y += 30
        y += 20
        for letter, option in options.items():
            self.d.text((TEXT_X, y), f"{letter}. {option}", font=self.font, fill=self.theme["fg"])
            y += 40


X = 300  # main column of every diagram


def _down(c: Chart, a: Node, b: Node, label: str = "") -> None:
    c.edge([a.bottom, b.top], label, at=(a.bottom[0] + 8, a.bottom[1] + 2))


def fc_001(c: Chart) -> None:
    start, init = c.term(X, 50, "Start"), c.proc(X, 130, "sum = 0 ; i = 1")
    test, add, inc = c.dec(X, 235, "i <= 5 ?"), c.proc(X, 345, "sum = sum + i"), c.proc(X, 415, "i = i + 1")
    out, end = c.io(X, 520, "Print sum"), c.term(X, 600, "End")
    _down(c, start, init)
    _down(c, init, test)
    _down(c, test, add, "Yes")
    _down(c, add, inc)
    c.edge([inc.left, (70, 415), (70, 235), test.left])
    c.edge([test.right, (540, 235), (540, 520), out.right], "No", (550, 205))
    _down(c, out, end)


def fc_002(c: Chart) -> None:
    start, read = c.term(X, 50, "Start"), c.io(X, 125, "Input n = 12")
    even = c.dec(X, 230, "n mod 2 = 0 ?")
    half, triple = c.proc(130, 345, "r = n / 2", 170), c.proc(470, 345, "r = 3n + 1", 170)
    big = c.dec(X, 480, "r > 5 ?")
    yes, no = c.io(130, 590, "Print BIG"), c.io(470, 590, "Print SMALL")
    end = c.term(X, 690, "End")
    _down(c, start, read)
    _down(c, read, even)
    c.edge([even.left, (130, 230), half.top], "Yes", (140, 200))
    c.edge([even.right, (470, 230), triple.top], "No", (430, 200))
    c.edge([half.bottom, (130, 415), (X, 415), big.top])
    c.edge([triple.bottom, (470, 415), (X, 415)], arrow=False)
    c.edge([big.left, (130, 480), yes.top], "Yes", (140, 450))
    c.edge([big.right, (470, 480), no.top], "No", (430, 450))
    c.edge([yes.bottom, (130, 690), end.left])
    c.edge([no.bottom, (470, 690), end.right])


def fc_003(c: Chart) -> None:
    start, init = c.term(X, 50, "Start"), c.proc(X, 130, "a = 48 ; b = 18")
    test = c.dec(X, 240, "b != 0 ?")
    t, m, a = c.proc(X, 360, "t = b"), c.proc(X, 430, "b = a mod b"), c.proc(X, 500, "a = t")
    out, end = c.io(X, 610, "Print a"), c.term(X, 690, "End")
    _down(c, start, init)
    _down(c, init, test)
    _down(c, test, t, "Yes")
    _down(c, t, m)
    _down(c, m, a)
    c.edge([a.left, (70, 500), (70, 240), test.left])
    c.edge([test.right, (540, 240), (540, 610), out.right], "No", (550, 210))
    _down(c, out, end)


def fc_004(c: Chart) -> None:
    start, init = c.term(X, 50, "Start"), c.proc(X, 135, "arr = [3, 8, 2, 9, 4]\ncount = 0 ; i = 0", h=66)
    loop, even = c.dec(X, 255, "i < 5 ?"), c.dec(X, 385, "arr[i] mod 2 = 0 ?", 270)
    add, inc = c.proc(X, 500, "count = count + 1"), c.proc(X, 585, "i = i + 1")
    out, end = c.io(X, 685, "Print count"), c.term(X, 760, "End")
    _down(c, start, init)
    _down(c, init, loop)
    _down(c, loop, even, "Yes")
    _down(c, even, add, "Yes")
    _down(c, add, inc)
    c.edge([even.right, (510, 385), (510, 585), inc.right], "No", (440, 355))
    c.edge([inc.left, (70, 585), (70, 255), loop.left])
    c.edge([loop.right, (570, 255), (570, 685), out.right], "No", (580, 225))
    _down(c, out, end)


def fc_005(c: Chart) -> None:
    start, init = c.term(X, 45, "Start"), c.proc(X, 115, "count = 0 ; i = 1")
    outer, setj = c.dec(X, 215, "i <= 3 ?"), c.proc(X, 315, "j = 1")
    inner, add = c.dec(X, 410, "j <= i ?"), c.proc(X, 515, "count = count + 1")
    incj, inci = c.proc(X, 580, "j = j + 1"), c.proc(X, 650, "i = i + 1")
    out, end = c.io(X, 712, "Print count"), c.term(X, 770, "End")
    _down(c, start, init)
    _down(c, init, outer)
    _down(c, outer, setj, "Yes")
    _down(c, setj, inner)
    _down(c, inner, add, "Yes")
    _down(c, add, incj)
    c.edge([incj.left, (100, 580), (100, 410), inner.left])
    c.edge([inner.right, (500, 410), (500, 650), inci.right], "No", (440, 380))
    c.edge([inci.left, (40, 650), (40, 215), outer.left])
    c.edge([outer.right, (580, 215), (580, 712), out.right], "No", (585, 185))
    _down(c, out, end)


CHARTS = {"fc_001": fc_001, "fc_002": fc_002, "fc_003": fc_003, "fc_004": fc_004, "fc_005": fc_005}
DARK_CHARTS = {"fc_005"}  # one dark theme keeps the dark-mode path covered


def load_dataset(path: Path = DATASET) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def render(item: dict) -> Image.Image:
    chart = Chart(DARK if item["id"] in DARK_CHARTS else LIGHT)
    CHARTS[item["id"]](chart)
    chart.question(item["question_text"], item["options"])
    return chart.img


def generate_all(images_dir: Path = IMAGES, dataset: Path = DATASET) -> list[Path]:
    images_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for item in load_dataset(dataset):
        path = images_dir / Path(item["image_ref"]).name
        render(item).save(path, format="PNG")
        paths.append(path)
    return paths


def ensure_images(images_dir: Path = IMAGES, dataset: Path = DATASET) -> list[Path]:
    """Generate only what is missing; returns every image path."""
    expected = [images_dir / Path(item["image_ref"]).name for item in load_dataset(dataset)]
    return expected if all(p.exists() for p in expected) else generate_all(images_dir, dataset)


if __name__ == "__main__":
    for written in generate_all():
        print("wrote", written.relative_to(ROOT.parent))
