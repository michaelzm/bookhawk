"""Draws a bookshelf photo with public domain classics, to try BookHawk without a camera: python tools/demo_shelf.py shelf.jpg

The second board hides parts of some spines, as real shelves do."""
import random, sys

from PIL import Image, ImageDraw, ImageFilter, ImageFont

BOOKS = [
    [("HERMAN MELVILLE", "Moby-Dick", ""), ("SHERIDAN LE FANU", "Carmilla", ""), ("Walter Scott", "IVANHOE", ""), ("H. G. WELLS", "The Time Machine", ""), ("LEO TOLSTOY", "WAR AND PEACE", ""),
     ("Franz Kafka", "Die Verwandlung", "RECLAM"), ("THEODOR FONTANE", "Effi Briest", "dtv"), ("THOMAS MANN", "Buddenbrooks", "FISCHER"), ("George Eliot", "MIDDLEMARCH", ""),
     ("OSCAR WILDE", "The Picture of Dorian Gray", ""), ("R. L. STEVENSON", "TREASURE ISLAND", ""), ("Hermann Hesse", "Siddhartha", "SUHRKAMP"), ("HENRY DAVID THOREAU", "Walden", "")],
    [("JOSEPH CONRAD", "Heart of Darkness", ""), ("Émile Zola", "GERMINAL", ""), ("FJODOR DOSTOJEWSKI", "Schuld und Sühne", ""), ("Lewis Carroll", "ALICE IN WONDERLAND", ""),
     ("GUSTAVE FLAUBERT", "Madame Bovary", ""), ("Theodor Storm", "DER SCHIMMELREITER", ""), ("JACK LONDON", "The Call of the Wild", ""), ("MIGUEL DE CERVANTES", "Don Quijote", ""),
     ("Emily Brontë", "WUTHERING HEIGHTS", ""), ("ALEXANDRE DUMAS", "The Three Musketeers", ""), ("Gottfried Keller", "KLEIDER MACHEN LEUTE", "RECLAM"), ("VICTOR HUGO", "Les Misérables", "")],
]
COLORS = [("#7b1e1e", "#f3e2b3"), ("#16324f", "#ffffff"), ("#e9dcc0", "#3a2a1a"), ("#1f4d36", "#f0e6c8"), ("#0f0f12", "#e0b04a"), ("#c9622b", "#ffffff"), ("#5a3d6e", "#f6eefb"), ("#f4c430", "#1a1a1a"),
          ("#d9d9d6", "#7b1e1e"), ("#2f5d73", "#f7f3e8"), ("#8c6d46", "#fff7e4")]
FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"]


def font(path: str, size: int):
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default(size)


def spine(author: str, title: str, extra: str, h: int, rnd: random.Random) -> Image.Image:
    """Lying down, text from left to right; turned upright later."""
    w = rnd.randint(150, 215)
    bg, fg = rnd.choice(COLORS)
    im = Image.new("RGB", (h, w), bg)
    d, path = ImageDraw.Draw(im), rnd.choice(FONTS)
    size = 84
    while (d.textlength(title, font(path, size)) + d.textlength(author, font(path, int(size * 0.62))) > h - (330 if extra else 220)) or size > w * 0.52:
        size -= 2
    x = 50
    for text, s in ((author, int(size * 0.62)), (title, size)):
        f = font(path, s)
        d.text((x, w / 2), text, fg, f, anchor="lm")
        x += int(d.textlength(text, f)) + 60
    if extra:
        d.text((h - 24, w / 2), extra, fg, font(FONTS[1], 26), anchor="rm")
    for y in (6, w - 8):
        d.line((0, y, h, y), "#00000040", 2)
    return im.rotate(-90 if rnd.random() < 0.5 else 90, expand=True)


def shelf(seed: int = 7) -> Image.Image:
    rnd = random.Random(seed)
    im = Image.new("RGB", (2700, 3000), "#6b4a2c")
    d = ImageDraw.Draw(im)
    for r, books in enumerate(BOOKS):
        top, floor = 70 + r * 1470, 1400 + r * 1470
        d.rectangle((60, top, 2640, floor), "#2a1c10")
        x = 80
        for a, t, e in books:
            s = spine(a, t, e, rnd.randint(1030, 1260), rnd)
            im.paste(s, (x, floor - s.height))
            x += s.width + rnd.randint(2, 9)
        if r == 1:                                             # a plant in front of the second board hides letters
            d.ellipse((300, floor - 420, 620, floor + 40), "#2f6b34")
            d.ellipse((1500, floor - 330, 1760, floor + 40), "#2f6b34")
    return im.rotate(0.6, Image.BICUBIC, fillcolor="#6b4a2c").filter(ImageFilter.GaussianBlur(0.6))


if __name__ == "__main__":
    shelf().save(sys.argv[1] if len(sys.argv) > 1 else "shelf.jpg", quality=90)
