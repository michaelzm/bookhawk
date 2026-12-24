"""Fills in what a book is about: description, cover, rating, one category, topics, a short summary, search vectors."""
import io, logging, re, threading, time

from PIL import Image

import catalog, config, db, library, llm
from fragments import main_title
from i18n import CATEGORIES, LANGUAGE

log = logging.getLogger("bookhawk.enrich")
WORK = threading.Event()                 # wakes the worker thread
READY = "status IN ('confirmed','corrected','user')"


def later() -> None:
    WORK.set()


_wait: dict[int, tuple[float, int]] = {}     # book -> (not before, tries): a source did not answer


def _due(bid: int) -> bool:
    return _wait.get(bid, (0, 0))[0] <= time.time()


def pending() -> int:
    return sum(_due(r["id"]) if r["enriched"] is None else True
               for r in db.q(f"SELECT id, enriched FROM books WHERE {READY} AND (enriched IS NULL OR category IS NULL)") if r["enriched"] is None or r["id"] not in _wait)


def run() -> None:
    for r in db.q(f"SELECT id FROM books WHERE {READY} AND enriched IS NULL ORDER BY id"):
        if not _due(r["id"]):
            continue
        try:
            facts(r["id"])
        except Exception as e:  # noqa: BLE001 - one odd book must not stop the others
            log.warning("book %s: %s: %s", r["id"], type(e).__name__, e)
            db.update_book(r["id"], {"enriched": time.time()})
    describe()
    if n := library.update_vectors():
        log.info("%d search vectors updated", n)


# ------------------------------------------------------------------------------------------------ facts from sources
def cover(url: str, bid: int) -> str | None:
    try:
        data = catalog.fetch(url, binary=True, cache=False, timeout=30)
    except OSError as e:                                       # 404: there is none; anything else: ask again later
        catalog._lost(e)
        return None
    try:
        im = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:  # noqa: BLE001 - no cover, no problem
        return None
    if min(im.size) < 60:                                      # placeholder pixels
        return None
    im.thumbnail((500, 750))
    im.save(config.DATA / "covers" / f"{bid}.jpg", "JPEG", quality=85)
    return f"{bid}.jpg"


def facts(bid: int) -> None:
    b = db.one("SELECT * FROM books WHERE id=?", (bid,))
    if not b:
        return
    title, first = b["title"] or "", (b["authors"] or "").split(", ")[0]
    before, later_ = catalog.lost(), 1800
    up: dict = {"enriched": time.time()}
    empty = lambda k: b[k] in (None, "", "[]") and k not in up
    def fill(src: dict, *keys):
        up.update({k: src[k] for k in keys if empty(k) and src.get(k)})
    other = None
    if config.USE_DNB and (b["dnb_id"] or b["isbn"]):
        rec = next(iter(catalog.dnb_query(f"idn={b['dnb_id']}" if b["dnb_id"] else f"num={b['isbn']}", 1)), None)
        if rec:
            fill(rec, "subtitle", "original_title", "language", "series", "dnb_id")
            if b["edition"] != "any":
                fill(rec, "publisher", "pages", "isbn", "year")
            other = rec["isbn"]                                # good enough for a cover
            if empty("genres") and (rec["genres"] or rec["subjects"]):
                up["genres"] = (rec["genres"] + rec["subjects"])[:8]
            if empty("translators") and rec["translators"]:
                up["translators"] = ", ".join(rec["translators"])
            if empty("description") and len(d := catalog.blurb(rec["blurb"] or "")) > 80:
                up.update(description=d[:4000], desc_source="DNB")
    for mod in catalog.PRIVATE:                                # the owner's own add-ons (app/private/*.py)
        try:
            if x := mod.rating(title, first, up.get("isbn") or b["isbn"]):
                up.update({k: x[k] for k in ("rating", "ratings", "rating_source", "rating_url") if x.get(k)})
                fill(x, "genres", "description", "desc_source", "series", "pages", "original_title")
                if not b["cover"] and "cover" not in up and x.get("cover_url") and (c := cover(x["cover_url"], bid)):
                    up["cover"] = c
        except catalog.Blocked:                                # its daily limit, or the site wants a pause
            catalog._lost(catalog.Blocked()); later_ = 6 * 3600
        except Exception as e:  # noqa: BLE001
            log.info("private source: %s: %s", type(e).__name__, e)
    ol = _open_library(b, title, first)
    if ol:
        fill(ol, "ol_key", "first_year", "pages", "subtitle")
        if empty("genres") and ol.get("subjects"):
            up["genres"] = ol["subjects"][:8]
        if not b["rating"] and "rating" not in up and ol.get("rating"):
            up.update(rating=ol["rating"], ratings=ol.get("ratings"), rating_source="Open Library", rating_url=f"https://openlibrary.org{ol['ol_key']}")
        if empty("description") and (d := catalog.ol_description(ol.get("ol_key") or "")):
            up.update(description=d[:4000], desc_source="Open Library")
    if not b["cover"] and "cover" not in up and config.USE_OPENLIBRARY:
        isbn = up.get("isbn") or b["isbn"] or other
        urls = [f"https://covers.openlibrary.org/b/isbn/{isbn}-L.jpg?default=false"] if isbn else []
        urls += [f"https://covers.openlibrary.org/b/id/{ol['cover_i']}-L.jpg"] if ol and ol.get("cover_i") else []
        if c := next((c for u in urls if (c := cover(u, bid))), None):
            up["cover"] = c
    tries = _wait.pop(bid, (0, 0))[1]
    if catalog.lost() > before and tries < 5:                  # save what is there, ask again later
        up["enriched"] = None
        _wait[bid] = (time.time() + later_, tries + 1)
    if tries and "description" in up and not b["summary"]:     # the category was guessed without it: let the model read it
        up["category"] = None
    if db.val("SELECT key FROM books WHERE id=?", (bid,)) == b["key"]:       # else the owner corrected the book in the meantime
        db.update_book(bid, up)


def _open_library(b, title: str, author: str) -> dict | None:
    from fragments import Reading, fit
    if not config.USE_OPENLIBRARY:
        return None
    if b["isbn"] and (hit := catalog.ol_query({"q": f"isbn:{b['isbn']}"}, 1)):
        return hit[0]
    cands = catalog.openlibrary(main_title(title), author)
    if not cands and b["original_title"]:
        cands = catalog.openlibrary(main_title(b["original_title"]), author)
        title = b["original_title"]
    good = [(fit(Reading(author, main_title(title)), c).score, c.get("ratings") or 0, i, c) for i, c in enumerate(cands)]
    good = [g for g in good if g[0] >= 0.85]
    return max(good)[3] if good else None


# ------------------------------------------------------------------------------------------------ the model reads the texts
DESCRIBE = '''For every book below: choose exactly one category, 2-4 short topics and write a summary.
Categories: {cats}
- "category": one of these names, copied exactly. Fiction belongs to its genre; "Novel" only if no other fits.
- "topics": in {lang}, e.g. places, time, theme (not the category, not the author)
- "summary": 1-2 short sentences in {lang} about what the book is about, only from the text given for it, no praise, no spoilers. null if the text does not tell what THIS book is about. Never use your own memory for the summary.
Output only JSON: [{{"id": 1, "category": "...", "topics": ["..."], "summary": "..."}}]

{books}'''


def describe() -> None:
    ids = [r["id"] for r in db.q(f"SELECT id, enriched FROM books WHERE {READY} AND category IS NULL ORDER BY id") if r["enriched"] or r["id"] in _wait]
    for i in range(0, len(ids), 6):                            # read fresh: the owner may correct a book while this runs
        part = db.q(f"SELECT * FROM books WHERE {READY} AND category IS NULL AND id IN ({','.join(map(str, ids[i:i + 6]))})")
        part, blocks, src = [r for r in part if r["enriched"] or r["id"] in _wait], [], {}
        if not part:
            continue
        for r in part:
            text, src[r["id"]] = (r["description"] or "")[:1400], r["desc_source"] or ""
            if len(text) < 60 and not r["summary"]:
                snips = catalog.web_snippets(f"{main_title(r['title'])} {r['authors'] or ''} {'Buch Inhalt' if config.LANG == 'de' else 'book synopsis'}")
                text, src[r["id"]] = "Web search results: " + " | ".join(snips)[:1600] if snips else "", "web search" if snips else ""
            blocks.append(f"id={r['id']}: \"{r['title']}\" {r['subtitle'] or ''} by {r['authors'] or '?'} ({r['publisher'] or '?'}, {r['year'] or '?'})\n"
                          f"subjects: {', '.join(map(str, db.jlist(r['genres']))) or '-'}\ntext: {text or r['summary'] or '-'}")
        try:
            got = llm.ask_json(DESCRIBE.format(cats=", ".join(CATEGORIES), lang=LANGUAGE, books="\n\n".join(blocks)), max_tokens=2200, kind=list) or []
        except llm.ModelDown as e:
            log.warning("descriptions wait for the model: %s", e)
            return
        by_id = {}
        for x in got:
            if isinstance(x, dict) and (m := re.search(r"\d+", str(x.get("id")))):
                by_id[int(m.group())] = x
        for r in part:
            x = by_id.get(r["id"]) or {}
            cat = next((c for c in CATEGORIES if c.lower() == str(x.get("category") or "").strip().lower()), "Other")
            tags = [str(z).strip()[:40] for z in x.get("topics") or [] if str(z).strip()][:4] if isinstance(x.get("topics"), list) else []
            up = {"category": cat, "tags": tags}
            s = " ".join(str(x.get("summary") or "").split())
            if not r["summary"] and len(s) > 20 and s.lower() not in ("null", "none") and src[r["id"]]:
                up.update(summary=s[:600], summary_source=src[r["id"]])
            if db.val("SELECT key FROM books WHERE id=?", (r["id"],)) == r["key"]:
                db.update_book(r["id"], up)
