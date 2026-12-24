"""Compare what is visible on a book spine with a catalogue record, letter by letter.

Shelf boards, neighbouring books and the photo edge hide parts of the text. The reader writes "…" where letters are
hidden ("…ODOR …TANE", "BUDDENBR…"), and this module answers one question: could these visible letters be this book?
Nothing is guessed here; a hidden part matches anything, a visible letter has to be right.
"""
import difflib, re, unicodedata
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

HID = "…"
_MAP = str.maketrans({"ß": "ss", "ø": "o", "æ": "ae", "œ": "oe", "ł": "l", "đ": "d", "ı": "i", "’": "'", "`": "'", "´": "'"})
LIGHT = set("der die das den dem des ein eine einer eines einem und oder von vom zu zum zur mit im in am an auf aus "
            "the a an of and or to in on at for with from by le la les l de du des et un une el los las y il lo".split())


ROMAN = {"ii": "2", "iii": "3", "iv": "4", "vi": "6", "vii": "7", "viii": "8", "ix": "9"}          # not i, v, x: they are also initials


def fold(s: str) -> str:
    """Lower case without accents: 'Émile Zöllner' -> 'emile zollner'."""
    s = unicodedata.normalize("NFKD", (s or "").casefold().translate(_MAP))
    return "".join(c for c in s if not unicodedata.combining(c)).replace("...", HID)      # NFKD writes "…" as three dots


@dataclass(frozen=True)
class Tok:
    text: str
    left: bool = False                   # letters are hidden before / after the token
    right: bool = False

    @property
    def weight(self) -> float:
        n = len(self.text)
        if self.text.isdigit():
            return 2.0
        if self.text in LIGHT and not (self.left or self.right):
            return 0.6
        if self.left or self.right:
            return max(float(n), 3.0)    # "N…" is one letter, but the word has to start with it
        return float(n) if n > 1 else 0.3


def tokens(s: str) -> list[Tok]:
    return list(_tokens(s or ""))


@lru_cache(20_000)
def _tokens(s: str) -> tuple[Tok, ...]:
    s = fold(s)
    out = []
    for m in re.finditer(r"[^\W_]+(?:'[^\W_]+)*", s):
        a, b = m.start(), m.end()
        w = m.group(0).replace("'", "")
        out.append(Tok(ROMAN.get(w, w), a > 0 and s[a - 1] == HID, b < len(s) and s[b] == HID))
    return tuple(out)


@lru_cache(200_000)
def _ratio(a: str, b: str) -> float:
    """Similarity of two words; 0 if it cannot reach 0.75 anyway (most pairs, and difflib is slow)."""
    if 2 * min(len(a), len(b)) < 0.75 * (len(a) + len(b)) or 2 * sum((Counter(a) & Counter(b)).values()) < 0.75 * (len(a) + len(b)):
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


@lru_cache(400_000)
def tok_match(v: Tok, f: str, loose: bool = False, fuzzy: bool = True) -> float:
    """How well a visible token fits a full word: 1 = every visible letter fits, less for a misread letter."""
    t = v.text
    if t == f:
        return 1.0
    if t.isdigit() or f.isdigit():
        return 0.0
    n = len(t)
    if v.left and v.right:
        return 1.0 if n >= 3 and t in f else 0.0
    if v.left:
        if f.endswith(t):
            return 1.0
        return 0.7 if fuzzy and n >= 4 and len(f) >= n and _ratio(t, f[-n:]) >= 0.75 else 0.0
    if v.right:
        if f.startswith(t):
            return 1.0
        return 0.7 if fuzzy and n >= 4 and len(f) >= n and _ratio(t, f[:n]) >= 0.75 else 0.0
    if n >= 4 and len(f) >= 4:
        r = _ratio(t, f)
        if r >= 0.8:
            return r
    if loose and n >= 4 and (f.startswith(t) or f.endswith(t)):
        return 0.9                       # cut off without the reader noticing
    return 0.0


def _best(v: Tok, full: list[str], loose: bool, fuzzy: bool = True) -> float:
    return max((tok_match(v, f, loose, fuzzy) for f in full), default=0.0)


def _joined(vs: list[Tok]) -> list[tuple[int, int, Tok]]:
    """Neighbouring tokens glued together: 'WINTER STURM' is 'Wintersturm'."""
    return [(i, i + 1, Tok(a.text + b.text, a.left, b.right)) for i, (a, b) in enumerate(zip(vs, vs[1:]))
            if not a.right and not b.left]


def explained(vs: list[Tok], full: list[str], loose: bool = False) -> float:
    """Share of the visible letters that the full text explains (0-1)."""
    if not vs:
        return 0.0
    got = [_best(v, full, loose) for v in vs]
    for i, j, t in _joined(vs):
        s = _best(t, full, loose)
        if s > max(got[i], got[j]) or (s >= 0.8 and min(got[i], got[j]) < s):
            got[i], got[j] = max(got[i], s), max(got[j], s)
    glued = [a + b for a, b in zip(full, full[1:])]            # printed as one word, catalogued as two
    for i, v in enumerate(vs):
        if got[i] < 0.8 and len(v.text) >= 6:
            got[i] = max(got[i], _best(v, glued, loose, fuzzy=False))
    w = [v.weight for v in vs]
    return sum(a * b for a, b in zip(got, w)) / sum(w)


def covered(full: list[str], vs: list[Tok], loose: bool = False) -> float:
    """Share of the full title that is visible (a partly hidden word counts as seen)."""
    if not full:
        return 0.0
    vv = vs + [t for _, _, t in _joined(vs)]
    # a single letter ("N…") covers a long word only in part
    got = [max((tok_match(v, f, loose) * (min(1.0, (len(v.text) + 1) / 4) if v.left or v.right else 1.0) for v in vv), default=0.0) for f in full]
    for i in range(len(full) - 1):
        s = max((tok_match(v, full[i] + full[i + 1], loose, False) for v in vs if len(v.text) >= 6), default=0.0)
        if s >= 0.8:
            got[i], got[i + 1] = max(got[i], s), max(got[i + 1], s)
    w = [Tok(f).weight for f in full]
    return sum(a * b for a, b in zip(got, w)) / sum(w)


@dataclass
class Reading:
    """One reading of one spine."""
    author: str = ""
    title: str = ""
    extra: str = ""                      # subtitle, series, publisher ...
    numbers: str = ""
    cut: bool = False
    source: str = ""

    def text(self) -> str:
        return " – ".join(x for x in (self.author, self.title) if x)

    @property
    def open(self) -> bool:
        return self.cut or HID in self.author + self.title or "..." in self.author + self.title


@dataclass
class Fit:
    score: float = 0.0                   # overall 0-1
    seen: float = 0.0                    # visible letters explained by the record
    title: float = 0.0                   # share of the record's title that is visible
    author: float | None = None          # how well the visible author fits; None = no author visible
    why: str = ""


def _digits(s: str) -> set[str]:
    return {str(int(x)) for x in re.findall(r"\d+", s or "")} | {ROMAN[x.lower()] for x in re.findall(r"\b[IVX]{2,4}\b", s or "") if x.lower() in ROMAN}


def main_title(t: str) -> str:
    t = re.sub(r"^\s*\[[^\]]*\]\s*;\s*", "", t or "")        # DNB: "[Original title] ; German title / ..."
    return re.split(r"\s[:/=;]\s|\s/\s|:\s", t)[0].strip()


JUNK = re.compile(r"\b(summary|analysis|review|study guide|workbook|notebook|sparknotes|cliffsnotes|companion|zusammenfassung|lekturehilfe|lektureschlussel|interpretation\w*|erlauterung\w*|unterrichts\w*)\b")


def _names(rec: dict) -> list[str]:
    return [t.text for t in tokens(" ".join((rec.get("authors") or []) + [rec.get("resp") or ""]))]


def fit(r: Reading, rec: dict) -> Fit:
    """Does this catalogue record explain the spine? Author and title fields may be mixed up in the reading."""
    title, sub = rec.get("title") or "", rec.get("subtitle") or ""
    if not title:
        return Fit(why="no title")
    dr, dt = _digits(r.title), _digits(f"{title} {sub} {rec.get('series') or ''}")
    if dr and dt and not dr & dt:
        return Fit(why="number")                              # "Magazin 26" is not "Magazin 34"
    names = _names(rec)
    va = tokens(r.author)
    loose = r.open or (len(va) >= 2 and bool(names) and explained(va, names) >= 0.95)       # the author fits exactly: "BRIEST" may be "Effi Briest"
    t_main = [t.text for t in tokens(main_title(title))]
    t_all = [t.text for t in tokens(f"{title} {sub}")]
    vt, vx = tokens(r.title), tokens(r.extra)
    both = [v for v in va + vt if v.text not in ("roman", "thriller", "krimi", "novel")]
    if not both:
        return Fit(why="nothing visible")
    pool = t_all + names + [t.text for t in tokens(rec.get("series") or "")] + \
        [t.text for t in tokens(rec.get("publisher") or "")]
    seen = explained(both, pool, loose)
    cov = max(covered(t_main, va + vt + vx, loose), covered(t_all, va + vt + vx, loose) if sub else 0.0)
    if rec.get("part_of") and dr:                             # "Nordlicht-Magazin Band 12": the series is the title on the spine
        cov = max(cov, covered([t.text for t in tokens(rec["part_of"])], va + vt + vx, loose))
    if loose and cov < 0.99 and cov >= 0.3:
        cov = min(1.0, cov + 0.25)                            # part of the title is hidden: less has to be visible
    sig = [v for v in va if len(v.text) >= 2 and v.text not in LIGHT]
    author, about = None, False
    if sig:
        author = explained(sig, names, True) if names else 0.0
        if len(sig) == 2 and sig[0].text == sig[1].text and names.count(sig[0].text) < 2 and author:
            author = 0.5                                      # "Peter T. Peter" is not "Hans W. Peter"
        if any(len(n) >= 2 and covered(n, sig, loose) >= 0.95 for a in rec.get("authors") or [] if (n := [t.text for t in tokens(a)])):
            author = max(author, 0.85)                        # one of several authors is there in full
        if author < 0.5 and explained(sig, t_all, True) >= 0.85:
            # a book ABOUT that author or a study guide ("... by Theodor Fontane"); without other names it is part of the title
            named = re.search(rf"\b(by|von|nach|zu) ([^\W\d_]+\.? )?{re.escape(sig[-1].text)}\b", fold(title))
            about = bool(names) and (bool(named) or len(sig) >= 2 and (bool(vt) or cov < 0.95))
            author = None
    if author is None:                                        # an author name inside the title field?
        rest = [v for v in vt if len(v.text) >= 3 and v.text not in LIGHT and _best(v, t_all, loose) < 0.8]
        if rest and names:
            a = explained(rest, names, True)
            author = a if a >= 0.6 else None
    score = 0.5 * seen + 0.5 * cov
    if author is not None:
        score = 0.35 * seen + 0.35 * cov + 0.3 * author
        if author < 0.45:
            score = min(score, 0.45)                          # another author: at most a hint
    if about or (JUNK.search(fold(title)) and not JUNK.search(fold(f"{r.title} {r.extra}"))) or (not vt and not names and len(sig) >= 2):
        score = min(score, 0.65)                              # a book about the book, or only a person's name
    return Fit(round(score, 3), round(seen, 3), round(cov, 3), None if author is None else round(author, 3), "about" if about else "")
