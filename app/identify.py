"""Which book is this spine? Catalogues and web search propose, the visible letters decide.

The model never completes a name from memory: on hidden letters it invents plausible authors. Instead the visible
fragments, the small number on the spine (part of the ISBN) and, last, a web search bring up candidates, and
fragments.fit() checks every one of them against the letters that can really be seen."""
import difflib, logging, re
from dataclasses import dataclass, field, replace

import catalog, llm
from fragments import HID, LIGHT, Reading, _digits, explained, fit, fold, main_title, tokens
from spine_numbers import isbn_candidates, publisher_of

log = logging.getLogger("bookhawk.identify")
SURE = 0.80                              # letters explained well enough
MARGIN = 0.08                            # and clearly better than any other book


@dataclass
class Match:
    status: str = "unsure"               # confirmed | corrected | unsure | dropped
    record: dict | None = None
    score: float = 0.0
    how: str = ""                        # isbn | title | fragments | web | model
    options: list[dict] = field(default_factory=list)       # best guesses for the question
    note: str = ""


def book_key(title: str, authors) -> str:
    """Same book, any edition: main title | surname of the first author."""
    a = authors[0] if isinstance(authors, list) and authors else authors if isinstance(authors, str) else ""
    names = [t.text for t in tokens(re.sub(r"\([^)]*\)|,.*", "", a or ""))]
    return "".join(t.text for t in tokens(main_title(title))) + "|" + (names[-1] if names else "")


VOLUME = re.compile(r"\b(?:band|bd|teil|folge|buch|book|vol|volume|part|nr|no) (\d{1,3})\b")


def raw_key(author: str, title: str) -> str:
    """The key of a spine that is no known book yet: its visible letters."""
    return "raw:" + "".join(t.text for t in tokens(title)) + "|" + "".join(t.text for t in tokens(author))


def _rank(readings: list[Reading], records: list[dict], how: str, known: dict | None = None) -> list[tuple[float, dict]]:
    """Best score per book over all readings, best first. `known` keeps scores between the steps of one search."""
    known = {} if known is None else known
    best: dict[str, tuple[float, dict]] = {}
    for r in records:
        if (s := known.get((id(r), how == "isbn"))) is None:
            s = known[id(r), how == "isbn"] = max((_score(x, r, how) for x in readings), default=0.0)
        k = book_key(r["title"], r["authors"])
        if s > 0 and (k not in best or _order(s, r, readings) > _order(*best[k], readings)):
            best[k] = (s, r)
    return sorted(best.values(), key=lambda x: _order(*x, readings), reverse=True)


def _almost(readings: list[Reading], r: dict) -> bool:
    """Only the end of the title's last word is hidden: 'WUTHERING HEIGHT…'. ('Die Spur…' may go on with more words.)"""
    full = _glued(main_title(r["title"]))
    def same(x: Reading) -> bool:
        seen, last = _glued(x.title), (tokens(x.title) or [None])[-1]
        return bool(last and last.right) and HID not in x.title.rstrip(HID + " .") and full.startswith(seen) and 0.85 * len(full) <= len(seen) < len(full)
    return any(same(x) for x in readings)


def _plain(readings: list[Reading], r: dict) -> bool:
    """The title is on the spine word for word."""
    return any(_glued(main_title(r["title"])) == _glued(x.title) for x in readings) or _almost(readings, r)


def _order(s: float, r: dict, readings: list[Reading]) -> tuple:
    """Best fit first; at equal fit the record with the plain title, named authors, an ISBN and few helpers (adaptations have more)."""
    plain = _plain(readings, r)
    return round(s, 2), plain, round(_like(readings, r), 1), bool(r["authors"]), bool(r.get("isbn")), r["source"] == "DNB", -len(r["authors"])


def _volume(x: Reading) -> set[str]:
    """The volume printed beside the title: "Band 2" -> {"2"}"""
    return {str(int(n)) for n in VOLUME.findall(" ".join(t.text for t in tokens(x.extra)))}


def _numbers(r: dict) -> set[str]:
    return _digits(" ".join(str(r.get(k) or "") for k in ("title", "subtitle", "part_no", "series")))


def _score(x: Reading, r: dict, how: str) -> float:
    volume = _volume(x)
    has = _numbers(r) if volume else set()
    if volume and has and not volume & has:
        return 0.0                                             # "Band 2" is printed, this is another one
    f = fit(x, r)
    s = f.score - (0.03 if volume - {"1"} and not has else 0)  # it does not say which volume it is: one that does comes first
    if f.author is None and r["authors"] and not r.get("edited"):
        s -= 0.03                                              # nothing says who wrote it: fine only if no other book fits
    if x.extra and r.get("publisher"):
        pub = {t.text for t in tokens(r["publisher"]) if len(t.text) > 3}
        if pub & {t.text for t in tokens(x.extra)}:
            s += 0.04                                          # the publisher's logo is on the spine
    if (n := _digits(x.title)) and not n & _digits(" ".join(str(r.get(k) or "") for k in ("title", "subtitle", "series"))):
        s -= 0.2                                               # "Magazin 26": this record is not number 26
    if how == "isbn":                                          # its number is printed on this spine
        words = explained(tokens(x.title), [t.text for t in tokens(f"{r['title']} {r.get('subtitle') or ''} {r.get('series') or ''}")], x.open) if x.title else 0
        s = max(s + 0.15 if f.seen >= 0.5 else s, 0.9 if words >= 0.9 and f.title >= 0.9 and len(_glued(x.title)) >= 6 else 0)
    return min(s, 1.0)


def _like(rs: list[Reading], r: dict, main: bool = False) -> float:
    """How much the title on the spine looks like this title (fit() only asks whether the letters could belong to it)."""
    names = [_glued(x) for x in (main_title(r["title"]), r["title"], *([] if main else [f"{main_title(r['title'])} {r.get('subtitle') or ''}", r.get("part_of") or "", r.get("subtitle") or "",
                                 f"{r.get('part_of') or ''} {r.get('part_no') or ''}", r.get("series") or ""])) if x]
    best = 0.0
    for x in rs:
        text = x.title or x.author
        whole, pieces = _glued(text), [g for g in map(_glued, text.split(HID)) if g]
        for n in names:
            if whole and n:
                best = max(best, difflib.SequenceMatcher(None, whole, n, autojunk=False).ratio())
                if x.open and len(whole) >= 4:
                    best = max(best, sum(len(g) for g in pieces if g in n) / len(whole), 1.0 if n.startswith(whole) or n.endswith(whole) else 0.0)
    return best


def _leftover(rs: list[Reading], r: dict) -> bool:
    """The spine shows a longer text that this record does not explain, e.g. the title of one volume of a series."""
    pool = [t.text for t in tokens(" ".join(str(v) for v in (r["title"], r.get("subtitle"), r.get("series"), r.get("publisher"), r.get("resp"), r.get("original_title"), *r["authors"]) if v))]
    for x in rs:
        words = [t for t in tokens(x.extra) if len(t.text) > 3 and not t.text.isdigit() and t.text not in LIGHT and not publisher_of(t.text)]
        if len(words) >= 2 and explained(words, pool, True) < 0.5:
            return True
    return False


def other_text(author: str, title: str, closeup: dict | None, r: dict) -> str:
    """Longer text on the spine that this record does not explain, else ''."""
    return (closeup or {}).get("extra") or "" if _leftover(readings_of(author, title, closeup), r) else ""


def _contradicts(rs: list[Reading], r: dict) -> bool:
    """Every reading shows a longer word that this record does not have: another book, even if the author is right."""
    pool = [t.text for t in tokens(" ".join(str(v) for v in (r["title"], r.get("subtitle"), r.get("series"), r.get("part_of"), r.get("publisher"), r.get("original_title"), *r["authors"]) if v))]
    titled = [x for x in rs if x.title]
    def odd(x: Reading) -> bool:
        vs = tokens(x.title)
        return any(len(v.text) >= 4 and v.text not in LIGHT and explained([v], pool, True) < 0.75 for v in vs) and explained(vs, pool, x.open) < 0.95
    return bool(titled) and all(odd(x) for x in titled)


def _thin(rs: list[Reading]) -> bool:
    """Too few letters to tell books apart: 'JOH… MAR…' fits many, and a lone 'LEAK' may be a misread anything."""
    n = lambda x: sum(len(t.text) for t in tokens(f"{x.author} {x.title}") if t.text not in LIGHT)
    return all(n(x) < 12 if x.open else not x.author and n(x) < 6 for x in rs)


def _glued(s: str) -> str:
    """'WINTER STURM' = 'Wintersturm'"""
    return "".join(x.text for x in tokens(s))


def _core(title: str) -> list[str]:
    """The words of a title that tell books apart: no articles, no 'Buch.', '[1/2]', 'Bd. 1'."""
    s = re.sub(r"\[[^\]]*\]|\bBuch( mit \S+)?\.?|\bB(an)?d\.? ?\d+\.?", " ", main_title(title))
    return [x.text for x in tokens(s) if x.text not in LIGHT]


def _surnames(r: dict) -> set[str]:
    return {n[-1].text for a in r["authors"] if (n := tokens(re.sub(r"\([^)]*\)|,.*", "", a)))}


def _names(r: dict) -> set[str]:
    return {t.text for a in r["authors"] for t in tokens(a) if len(t.text) > 2}


def _same_work(a: dict, b: dict, seen_author: bool, both_seen: bool = False) -> bool:
    """Another edition, adaptation or a thinner record of the same book is no rival."""
    if (da := _digits(a["title"])) and (db := _digits(b["title"])) and da != db:
        return False                                           # volumes of one series
    ta, tb = _core(a["title"]), _core(b["title"])
    if both_seen and ta == tb:
        return True                                            # one record names the first author, one the second; both are on the spine
    contains = bool(ta) and (set(ta) <= set(tb) or (len(tb) > 1 and set(tb) <= set(ta)))
    if not b["authors"] or not a["authors"]:
        return contains and seen_author                        # the record just does not name the author
    same_person = _surnames(a) & _names(b) or _surnames(b) & _names(a)          # "Cervantes" = "Cervantes Saavedra"
    return bool(same_person) and (contains or bool(a.get("original_title")) and a.get("original_title") == b.get("original_title"))


def _clear(ranked: list[tuple[float, dict]], rs: list[Reading] = ()) -> bool:
    """One book fits, and no different one fits about as well."""
    if not ranked or ranked[0][0] < SURE:
        return False
    s, r = ranked[0]
    by = lambda rec: max((fit(x, rec).author or 0 for x in rs), default=0)
    plain = lambda rec: _plain(rs, rec)
    like = lambda rec: _like(rs, rec, True)
    seen_author, exact = by(r) >= 0.8, plain(r)                # the author was read and is this record's author; the title is word for word
    whole = {t.text for x in rs for t in tokens(f"{x.author} {x.title} {x.extra}") if not (t.left or t.right)}
    goes_on = bool(rs) and all(HID in x.title for x in rs) and not _almost(rs, r)       # the title is cut off: a short record is no better than a longer one
    volume = {v for x in rs for v in _volume(x)}
    for t, x in ranked[1:]:
        if volume & _numbers(r) and not _numbers(x):
            continue                                           # only this one has the printed volume number
        if goes_on and _core(r["title"]) != _core(x["title"]) and (t > s - MARGIN or (
                t >= SURE and _surnames(r) & _names(x) and _glued(x["title"]).startswith(_glued(main_title(r["title"]))))):
            return False
        both_names = seen_author and by(x) >= 0.8 and bool(_surnames(r) & whole) and bool(_surnames(x) & whole)
        if t <= s - MARGIN or _same_work(r, x, seen_author, both_names):
            continue
        if seen_author and _core(r["title"]) == _core(x["title"]) and _names(r) & whole and x["authors"] and not _names(x) & whole:
            continue                                           # an adaptation: the author on the spine is only mentioned there
        if seen_author and (by(x) < 0.8 or (exact and not plain(x)) or like(r) >= like(x) + (0.1 if like(r) >= 0.8 else 0.25)):
            continue                                           # somebody else's book, or another title of the same author
        return False
    return True


def readings_of(author: str, title: str, closeup: dict | None) -> list[Reading]:
    """The close-up first, the first glance (whole shelf) second."""
    out = []
    if closeup:
        g = lambda k: " ".join(str(closeup.get(k) or "").split())
        x = Reading(g("author"), g("title"), g("extra"), g("numbers"), bool(closeup.get("cut")), "close-up")
        if not x.author and x.title and HID in x.extra:
            out.append(Reading(x.title, x.extra, "", x.numbers, True, "close-up"))     # "HAN…" + "DER BLAUE R…": or that is the title
            x = replace(x, author=x.extra)                     # "…ODOR …TANE": the half hidden author landed here
        if not x.title and x.extra and not x.author:
            x = replace(x, title=x.extra)
        if x.author or x.title:
            out.insert(0, x)
    if out and closeup.get("cut") and len(_glued(f"{author} {title}")) > 1.6 * len(_glued(f"{out[0].author} {out[0].title} {out[0].extra}")):
        author = title = ""                                    # the first glance "knew" more than is visible: completed from memory
    if (author or title) and not any((r.author, r.title) == (author, title) for r in out):
        cut = bool(closeup and closeup.get("cut")) or HID in (author or "") + (title or "")
        out.append(Reading(author or "", title or "", out[0].extra if out else "", "", cut, "shelf"))
    if len(out) == 2 and _digits(out[1].title) and not _digits(out[0].title) and _glued(out[0].title) in _glued(out[1].title):
        out = [replace(out[0], title=out[1].title, author=out[0].author or out[1].author)]       # "Magazin" and "Magazin 27": the number counts
    if len(out) == 2 and out[0].title and out[1].title and out[1].source == "shelf":      # what only one of them saw counts for both
        a, b = out
        out = [replace(a, author=a.author or b.author), replace(b, author=b.author or a.author)]
    return out


def both(author: str, title: str, closeup: dict | None, images: list = (), web: bool = True, agree: bool = True) -> tuple[Match, bool]:
    """-> (match, True if only the close-up was used although it reads something else, maybe the neighbour)."""
    if agree or not closeup:
        return identify(author, title, closeup, images, web), False
    first = identify(author, title, None, images, web)
    if first.record:
        return first, False
    second = identify("", "", closeup, (), False)
    return (second, bool(second.record)) if second.record or second.note == "offline" else (first, False)


def identify(author: str, title: str, closeup: dict | None = None, images: list = (), web: bool = True) -> Match:
    """Which book is it? note="offline": a catalogue did not answer, so the result may only be a lack of rivals."""
    before = catalog.lost()
    m = _identify(author, title, closeup, images, web)
    if catalog.lost() > before and m.how != "isbn" and m.status != "dropped":
        return Match("unsure", score=m.score, options=[m.record] if m.record else m.options, note="offline")
    return m


def _identify(author: str, title: str, closeup: dict | None = None, images: list = (), web: bool = True) -> Match:
    if closeup and closeup.get("kind") == "other":
        return Match("dropped", note="not a book")
    rs = readings_of(author, title, closeup)
    if not rs:
        return Match("unsure")
    everything: list[tuple[float, dict, str]] = []
    raw: list[dict] = []                                       # with every edition
    known: dict = {}
    maybe: list = []
    thin = _thin(rs)

    def judge(records: list[dict], how: str) -> Match | None:
        raw.extend(records)
        ranked = _rank(rs, records, how, known)
        everything.extend((s, r, how) for s, r in ranked)
        pool = _rank(rs, [r for _, r, h in everything if h != "isbn" or how == "isbn"], how, known) if how != "isbn" else ranked
        if not _clear(pool, rs) or (how != "isbn" and (thin or _contradicts(rs, pool[0][1]))):
            return None
        top = pool[0][1]
        like = _like(rs, top)
        author = max((a for x in rs if (a := fit(x, top).author) is not None), default=1.0)
        if how == "isbn" or (like >= 0.85 and author >= 0.7 and not _leftover(rs, top)):
            return _done(rs, pool, how, raw)
        if like >= 0.6:
            maybe.append((pool, how))                          # good, but a later source may know a better one
        return None

    # 1 the number on the spine is part of the ISBN: this very edition
    numbers = " ".join(str((closeup or {}).get(k) or "") for k in ("numbers",))
    extra = " ".join(str((closeup or {}).get(k) or "") for k in ("extra", "title"))
    if (isbns := isbn_candidates(numbers, extra)) and (m := judge(catalog.by_isbns(isbns), "isbn")):
        return m
    # 2 title and author as they are
    for r in rs:
        if HID in r.title or not r.title:
            continue
        names = " ".join(t.text for t in tokens(r.author) if not (t.left or t.right) and len(t.text) > 2)
        if m := judge(catalog.dnb(main_title(r.title), names), "title"):
            return m
        if names and (m := judge(catalog.dnb(main_title(r.title)), "title")):
            return m
    # 3 only the letters that can be seen
    for r in rs:
        for found in catalog.by_fragments(r.title, r.author, publisher_of(r.extra)):
            if m := judge(found, "fragments"):
                return m
    for r in rs:
        if HID not in r.title and r.title:
            names = " ".join(t.text for t in tokens(r.author) if not (t.left or t.right) and len(t.text) > 2)
            if m := judge(catalog.openlibrary(main_title(r.title), names), "title"):
                return m
    if maybe and len(tokens(rs[0].extra)) >= 2 and rs[0].author:
        volume = re.sub(r"(?i)\b(book|vol(ume)?|band|teil|part|nr|no)\.? *([ivx]+|\d+)\b[:.]?", " ", rs[0].extra)
        alt = identify(rs[0].author, " ".join(volume.split()), None, (), False)
        if alt.record and alt.score >= 0.95 and _like([Reading(title=volume)], alt.record) >= 0.85:
            return alt
    ranked = _rank(rs, [r for _, r, _ in everything], "", known)
    if maybe and not thin and _clear(ranked, rs) and _like(rs, ranked[0][1]) >= 0.6 and not _contradicts(rs, ranked[0][1]):
        return _done(rs, ranked, maybe[-1][1], raw)
    # 4 the web knows books the catalogues spell differently
    if web and (m := judge(_from_web(rs[0]), "web")):
        return m
    # 5 several books fit: the model looks at the spine again, now with the candidates to compare
    ranked = _rank(rs, [r for _, r, _ in everything], "", known)
    good = [x for x in ranked if x[0] >= SURE - 0.1][:6]
    if images and len(good) > 1 and not thin:
        pick = _look_again(images, [r for _, r in good])
        if pick is not None and good[pick][0] >= SURE - 0.03 and _like(rs, good[pick][1]) >= 0.55:          # its opinion does not replace letters
            return _done(rs, [good[pick]], "model", raw)
    return Match("unsure", score=ranked[0][0] if ranked else 0.0, options=[r for s, r in ranked if s >= 0.45][:3])


EDITION = ("isbn", "publisher", "year", "pages")


def _done(rs: list[Reading], ranked, how: str, raw: list[dict]) -> Match:
    s, r = ranked[0]
    if how == "isbn" and r["source"] != "DNB":
        r = {**r, **(catalog.ol_edition(r["isbn"]) or {})}
    if how != "isbn":
        k = book_key(r["title"], r["authors"])
        r = _edition(rs, r, [x for x in raw if x is not r and book_key(x["title"], x["authors"]) == k])
    r = _presentable(rs, r, raw)
    asread = any(not x.open and _glued(x.title) in (_glued(r["title"]), _glued(main_title(r["title"]))) for x in rs)
    return Match("confirmed" if asread and s > 0.95 else "corrected", r, round(s, 3), how)


EDITION_NOTE = r"(?i:\b(?:(?:un)?gekürzte|vollständige|abridged|unabridged|schul|text|großdruck|sonder)[\s-]?(?:ausgabe|fassung|edition|ausg\.))"


def _presentable(rs: list[Reading], r: dict, raw: list[dict]) -> dict:
    """Title and authors as people know the book from its spine."""
    r = {**r, "title": re.sub(r"\s*\[\d+/[\d?]+\]|\s+Buch\.$", "", r["title"]).strip()}
    if not any(re.search(EDITION_NOTE, x.title + " " + x.extra) for x in rs):
        r["title"] = re.sub(rf"\s*[:,(\[–-]?\s*{EDITION_NOTE}.*$", "", r["title"]).strip() or r["title"]       # "Ivanhoe: Gekürzte Ausgabe"
    for a in r["authors"][:1]:
        r["title"] = re.sub(rf"(?i)\s+(by|von)\s+{re.escape(a)}$", "", r["title"]) or r["title"]              # Open Library: "Moby Dick by Herman Melville"
    if r.get("part_of") and any(_like([x], {"title": r["part_of"], "authors": []}) > _like([x], {"title": r["title"], "authors": []}) + 0.1 for x in rs if x.title):
        r["title"] = f"{r['part_of']} {r['part_no']}: {main_title(r['title'])}"
    printed = next((x.author for x in rs if x.author and HID not in x.author and len(tokens(x.author)) >= 2 and not x.cut), "")
    seen = [t.text for x in rs for t in tokens(x.author)]
    if not r["authors"]:                                       # this record does not say; another edition may
        core = _core(r["title"])
        r["authors"] = next((x["authors"] for x in raw if x["authors"] and not x.get("edited") and _core(x["title"]) == core and (not seen or explained(tokens(x["authors"][0]), seen, True) >= 0.5)), [])
        if not r["authors"] and (name := printed or next((x.author for x in rs if x.author and not x.open), "")) and _glued(name) not in _glued(r["title"]):
            r["authors"] = [_full_name(name, r)]
    elif printed and explained(tokens(printed), [t.text for t in tokens(" ".join(r["authors"]))]) < 0.5:       # a pen name: show what is printed
        words = r"\W+".join(re.escape(w) for w in re.findall(r"\w+", printed))
        if m := re.search(words, r.get("resp") or "", re.I):
            r["authors"], r["real_name"] = [m.group(0)], ", ".join(r["authors"])
    if printed and len(r["authors"]) == 1 and re.search("[čšžěėʹʺ]|(?i:ij|yj|oj|aj)$", r["authors"][0]) and not _surnames(r) & {t.text for t in tokens(printed)}:
        r["authors"], r["real_name"] = [printed.title() if printed.isupper() else printed], r["authors"][0]       # "Lev Nikolaevič Tolstoj": the spine says Leo Tolstoy
    if len(r["authors"]) > 4:                                  # anthologies: whoever is printed, else the first three
        r["authors"] = [a for a in r["authors"] if explained(tokens(a), seen) >= 0.9][:3] or r["authors"][:3]
    return r


def _full_name(name: str, r: dict) -> str:
    """'FONTANE' -> 'Theodor Fontane', if the catalogue knows a book of that series or title by such a person."""
    name = name.title() if name.isupper() else name
    if len(tokens(name)) == 1:
        for x in catalog.dnb_query(f"per={fold(name)} and tit={max(_core(r.get('part_of') or r['title']) or ['-'], key=len)} and mat=books", 20) + catalog.openlibrary(main_title(r["title"]), name):
            if full := next((a for a in x["authors"] if tokens(a) and tokens(a)[-1].text == fold(name)), None):
                return full
    return name


def _edition(rs: list[Reading], r: dict, same: list[dict]) -> dict:
    """Which edition stands on the shelf? Known only from its number, from the printed publisher, or if there is just one.
    Otherwise publisher, year and ISBN would be somebody else's: they are left out."""
    printed = {publisher_of(x.extra) for x in rs} - {""}
    pub = lambda x: re.sub(r"(dt\.|deutscher) taschenbuch[- ]?verl(ag|\.)?", "dtv", fold(x.get("publisher") or ""))      # as older records spell it
    fits = [x for x in [r, *same] if any(p in pub(x) for p in printed)] if printed else []
    if fits and len({x.get("isbn") for x in fits}) == 1:
        return fits[0]
    if not printed and not same and r["source"] == "DNB":
        return r
    years = [y for x in [r, *same] for y in (x.get("first_year"), x.get("year")) if y]
    return {**{k: v for k, v in r.items() if k not in EDITION}, "first_year": min(years) if years else None, "any_edition": True}


WEB_PROMPT = """Part of the text on a book spine is hidden ("…" = hidden letters):
{spine}

Search results:
{snippets}

Which books in these results could this be? The visible letters must all fit. Use only authors and titles that appear in the search results, never your own knowledge.
Output only a JSON list, best first, at most 4: [{{"author": "...", "title": "..."}}]. [] if none fits."""


def _from_web(r: Reading) -> list[dict]:
    text = lambda s: " ".join(s.replace(HID, " ").split())
    spine = f'author: "{r.author}"  title: "{r.title}"  other text: "{r.extra}"  numbers: "{r.numbers}"'
    qs = [" ".join(x for x in (text(r.author), text(r.title), text(r.numbers) if r.open else "", "Buch" if catalog.config.LANG == "de" else "book") if x)]
    snips = []
    for q in qs:
        snips += catalog.web_snippets(q)
    if not snips:
        return []
    try:
        got = llm.ask_json(WEB_PROMPT.format(spine=spine, snippets="\n".join("- " + s for s in snips)), max_tokens=400, kind=list) or []
    except llm.ModelDown:
        return []
    out = []
    for g in got[:4]:
        a, t = (str(g.get("author") or ""), str(g.get("title") or "")) if isinstance(g, dict) else ("", "")
        if t and fit(r, {"title": t, "authors": [a]}).score >= 0.6:
            out += catalog.dnb(main_title(t), a) + catalog.openlibrary(main_title(t), a)
    return out


LOOK_PROMPT = """The images show the SAME book spine, turned both ways. Which of these books is it?
{options}
0. none of them, or impossible to tell
Compare the visible letters, the publisher and any number. Answer only with JSON: {{"book": 0}}"""


def _look_again(images, records: list[dict]) -> int | None:
    opts = "\n".join(f"{i}. {', '.join(r['authors'][:2])} – {r['title']} ({r.get('publisher') or '?'}, {r.get('year') or r.get('first_year') or '?'})"
                     for i, r in enumerate(records, 1))
    try:
        d = llm.ask_json(LOOK_PROMPT.format(options=opts), list(images), 40) or {}
        n = int(d.get("book") or 0)
    except (llm.ModelDown, TypeError, ValueError):
        return None
    return n - 1 if 1 <= n <= len(records) else None
