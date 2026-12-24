"""Reads book spines from shelf photos with a vision model alone (no detector, no segmenter).

Dense shelves defeat box detectors: they merge neighbours or halve spines. The model gets the text at full resolution:

1. rows     every shelf board is marked on a small copy of the photo
2. pieces   each row is cut from the full-resolution photo into overlapping pieces the model can take in one go
3. list     the model lists every spine in a piece with its box; hidden letters are written as "…"
4. merge    pieces overlap; a spine seen twice is matched by position and text
5. close-up every spine is cut out, turned upright (both ways) and read again, large: author, title, small print, numbers
"""
import concurrent.futures as cf
import difflib, logging, time

from PIL import Image, ImageDraw, ImageOps

import config, llm
from fragments import HID, fold

try:                                    # iPhone photos may arrive as HEIC
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass
Image.MAX_IMAGE_PIXELS = 120_000_000
log = logging.getLogger("bookhawk.reader")
OVERLAP = 0.35


def load(path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


# ------------------------------------------------------------------------------------------------ rows and pieces
ROWS = ('This photo shows books on shelves. Detect each horizontal row of books (one box per shelf row, covering all '
        'books standing or lying in that row, include rows cut off at the image edge). '
        'Output only JSON: [{"bbox_2d": [x1, y1, x2, y2], "label": "row"}], coordinates relative 0-1000.')


def _box(b, w: float, h: float) -> list[float] | None:
    try:
        x1, y1, x2, y2 = [min(1000.0, max(0.0, float(v))) for v in b]
    except (TypeError, ValueError):
        return None
    return [x1 * w / 1000, y1 * h / 1000, x2 * w / 1000, y2 * h / 1000] if x2 > x1 and y2 > y1 else None


def rows_of(im: Image.Image) -> list[list[float]]:
    W, H = im.size
    out = [b for r in llm.ask_json(ROWS, [im], 1500, kind=list) or [] if isinstance(r, dict) and (b := _box(r.get("bbox_2d"), W, H))]
    out = [b for b in out if b[2] - b[0] >= 0.12 * W and b[3] - b[1] >= 0.03 * H]       # single books are no rows
    return sorted(out, key=lambda b: b[1]) or [[0, 0, W, H]]


def pieces(im: Image.Image, row: list[float]) -> list[dict]:
    """Overlapping parts of one row at full resolution: {"img", "x0", "y0", "scale", "first", "last"}."""
    W, H = im.size
    x1, y1, x2, y2 = row
    px, py = 0.01 * W, 0.03 * (y2 - y1)
    x1, x2, y1, y2 = max(0, x1 - px), min(W, x2 + px), max(0, y1 - py), min(H, y2 + py)
    region = im.crop((int(x1), int(y1), int(x2), int(y2)))
    s = min(1.0, 1600 / region.height)                         # very tall rows (close-ups) are scaled down a little
    if s < 1:
        region = region.resize((int(region.width * s), int(region.height * s)), Image.LANCZOS)
    w, h = region.size
    cw = int(min(w, config.MAX_IMAGE_MP * 1e6 / h))
    step, out, x = max(1, int(cw * (1 - OVERLAP))), [], 0
    while True:
        last = x + cw >= w
        out.append({"img": region.crop((x, 0, min(x + cw, w), h)), "x0": x1 + x / s, "y0": y1, "scale": s, "first": x == 0, "last": last})
        if last:
            return out
        x += step


LIST = ('This is a piece of a photo of a bookshelf. List every book whose spine or cover is visible, in order from '
        'left to right (top to bottom for stacked books), also books that are partly hidden or cut off. For each give:\n'
        '- "author" and "title" exactly as printed (keep the language; "" if none is printed or readable; do not use '
        'publisher names, series logos or catalogue numbers as author or title). Write … for letters that are hidden or cut off, '
        'e.g. "…ODOR …TANE"\n'
        '- "bbox_2d": the spine\'s box in this image [x1, y1, x2, y2], relative 0-1000\n'
        'Never guess or complete text from memory.\n'
        'Output only JSON: [{"author": "...", "title": "...", "bbox_2d": [x1, y1, x2, y2]}]')


def read_piece(c: dict) -> list[dict]:
    w, h = c["img"].size
    out = []
    for b in llm.ask_json(LIST, [c["img"]], 3500, kind=list) or []:
        px = _box(b.get("bbox_2d"), w, h) if isinstance(b, dict) else None
        if not px:
            continue
        # a spine at the edge of a piece is cut there; the neighbouring piece shows it whole (not at the end of the row)
        edge = (px[0] < 0.015 * w and not c["first"]) or (px[2] > 0.985 * w and not c["last"])
        clean = lambda k: " ".join(str(b.get(k) or "").replace("...", HID).split())
        out.append({"author": clean("author"), "title": clean("title"), "edge": edge,
                    "box": [c["x0"] + px[0] / c["scale"], c["y0"] + px[1] / c["scale"], c["x0"] + px[2] / c["scale"], c["y0"] + px[3] / c["scale"]]})
    return out


# ------------------------------------------------------------------------------------------------ merge
def _text(b) -> str:
    return "".join(c for c in fold(f"{b['author']} {b['title']}") if c.isalnum())


def _alike(a, b) -> float:
    ta, tb = _text(a), _text(b)
    if not ta or not tb:
        return 0.5                                             # nothing readable: the position decides
    if min(len(ta), len(tb)) >= 5 and (ta in tb or tb in ta):
        return 1.0
    return difflib.SequenceMatcher(None, ta, tb, autojunk=False).ratio()


def _iou(a, b, i: int) -> tuple[float, float]:
    """Overlap along x (i=0) or y (i=1): share of the narrower and of the union."""
    o = max(0.0, min(a[i + 2], b[i + 2]) - max(a[i], b[i]))
    wa, wb = a[i + 2] - a[i], b[i + 2] - b[i]
    return o / max(1.0, min(wa, wb)), o / max(1.0, wa + wb - o)


def merge(found: list[dict]) -> list[dict]:
    """Spines of one row from overlapping pieces -> one entry per spine (two copies side by side stay two)."""
    kept: list[dict] = []
    for b in sorted(found, key=lambda b: b["edge"]):           # whole ones first
        fits = []
        for k in kept:
            if b["piece"] in k["pieces"]:
                continue                                       # one piece lists a book once
            (xn, xu), (yn, _) = _iou(k["box"], b["box"], 0), _iou(k["box"], b["box"], 1)
            same = _alike(k, b)
            if yn > 0.4 and ((same >= 0.6 and xn > 0.4) or (xu > 0.6 and same >= 0.35) or (b["edge"] and xn > 0.6)):
                fits.append((same, xu, len(fits), k))
        if not fits:
            kept.append({**b, "pieces": {b["piece"]}})
            continue
        dup = max(fits, key=lambda f: f[:3])[3]                # leaning neighbours by one author: the most similar one
        dup["pieces"].add(b["piece"])
        if b["edge"] and dup["edge"]:                          # a long book lying across the border of two pieces: join the halves
            p, q = dup["box"], b["box"]
            dup["box"] = [min(p[0], q[0]), min(p[1], q[1]), max(p[2], q[2]), max(p[3], q[3])]
            if len(_text(b)) > len(_text(dup)):
                dup.update(author=b["author"], title=b["title"])
        elif len(_text(b).replace(HID, "")) > len(_text(dup)) and not b["edge"]:
            dup.update(author=b["author"], title=b["title"])
    return sorted(kept, key=lambda k: k["box"][0])


# ------------------------------------------------------------------------------------------------ close-up
CLOSEUP = '''The two images show the SAME book spine from a bookshelf photo, turned both ways; read the one that is upright. Neighbouring books may be partly visible above or below: ignore them, read only the spine in the middle.
Transcribe exactly what is printed:
- "author": author name(s)
- "title": the title
- "extra": other text: subtitle, series, volume, publisher name or logo
- "numbers": every number printed on the spine, e.g. "12345" or "ISBN 0 306 40615 2"
Where letters are hidden or cut off (photo edge, shelf board, another object) write … in their place, e.g. "…ODOR …TANE" or "BUDDENBR…". Never complete or guess missing letters. Use "" for anything that is not printed.
- "cut": true if part of the author or title is missing
- "kind": "book", or "other" for a game, box, folder or anything that is not a book
Output only JSON: {"author": "", "title": "", "extra": "", "numbers": "", "cut": false, "kind": "book"}'''


def upright(im: Image.Image, box, mx: float = 0.18, my: float = 0.04, long: int = 2300) -> list[Image.Image]:
    """The spine cut out and laid flat, both ways round: small print becomes readable."""
    W, H = im.size
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    vertical = h >= w * 0.9
    px, py = (max(10, w * mx), h * my) if vertical else (w * my, max(10, h * mx))
    c = im.crop((int(max(0, x1 - px)), int(max(0, y1 - py)), int(min(W, x2 + px)), int(min(H, y2 + py))))
    s = min(3.0, long / max(c.size))
    c = c.resize((max(1, int(c.width * s)), max(1, int(c.height * s))), Image.LANCZOS)
    return [c.rotate(90, expand=True), c.rotate(-90, expand=True)] if vertical else [c]


def closeup(im: Image.Image, box) -> dict | None:
    d = llm.ask_json(CLOSEUP, upright(im, box), 300)
    if not d:
        return None
    out = {k: " ".join(str(d.get(k) or "").replace("...", HID).split())[:300] for k in ("author", "title", "extra", "numbers")}
    return {**out, "cut": bool(d.get("cut")), "kind": "other" if d.get("kind") == "other" else "book"}


def agree(first: dict, close: dict | None) -> bool:
    """False if the close-up read a neighbour instead (slanted spines): then only the first reading counts."""
    a = "".join(c for c in fold(f"{first['author']} {first['title']}") if c.isalnum())
    b = "".join(c for c in fold(" ".join((close or {}).get(k, "") for k in ("author", "title", "extra", "numbers"))) if c.isalnum())
    if len(a) < 5 or len(b) < 5:
        return True
    m = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return sum(x.size for x in m.get_matching_blocks() if x.size >= 3) / min(len(a), len(b)) >= 0.4


# ------------------------------------------------------------------------------------------------ whole photo
def read_photo(im: Image.Image, say=log.info) -> list[dict]:
    """-> [{"row", "pos", "box", "author", "title", "close"}] in reading order, boxes in photo pixels."""
    t0 = time.time()
    rows = rows_of(im)
    with cf.ThreadPoolExecutor(config.MODEL_PARALLEL) as ex:
        jobs = [(ri, pi, c) for ri, r in enumerate(rows) for pi, c in enumerate(pieces(im, r))]
        lists = list(ex.map(lambda j: read_piece(j[2]), jobs))
        spines = []
        for ri in range(len(rows)):
            found = [{**b, "piece": pi} for (r, pi, _), bs in zip(jobs, lists) if r == ri for b in bs]
            for pos, b in enumerate(merge(found)):
                spines.append({"row": ri, "pos": pos, "box": [round(v, 1) for v in b["box"]], "author": b["author"], "title": b["title"]})
        t1 = time.time()
        for s, c in zip(spines, ex.map(lambda s: _closeup(im, s["box"]), spines)):
            s["close"], s["agree"] = c, agree(s, c)
    spines = [s for s in spines if s["author"] or s["title"] or (s["close"] and (s["close"]["author"] or s["close"]["title"] or s["close"]["numbers"]))]
    say(f"{len(spines)} spines in {len(rows)} rows: shelf {t1 - t0:.0f} s, close-ups {time.time() - t1:.0f} s")
    return spines


def _closeup(im, box):
    try:
        return closeup(im, box)
    except llm.ModelDown:
        raise
    except Exception as e:  # noqa: BLE001 - one odd crop must not lose the photo
        log.warning("close-up failed: %s", e)
        return None


def crop(im: Image.Image, box, wide: bool = False, mark: bool = False, side: int = 1280) -> Image.Image:
    """One spine for people: wide keeps the neighbours, mark draws a red frame around it."""
    W, H = im.size
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if h >= w:
        px, py = w * (1.6 if wide else 0.25) + (0.01 * W if wide else 0), h * 0.06
    else:
        px, py = w * 0.06, h * (1.6 if wide else 0.25) + (0.01 * H if wide else 0)
    a, b = max(0, x1 - px), max(0, y1 - py)
    c = im.crop((int(a), int(b), int(min(W, x2 + px)), int(min(H, y2 + py))))
    if mark:
        lw = max(3, int(max(c.size) / 150))
        ImageDraw.Draw(c).rectangle([x1 - a - lw, y1 - b - lw, x2 - a + lw, y2 - b + lw], outline=(255, 40, 40), width=lw)
    c.thumbnail((side, side), Image.LANCZOS)
    return c
