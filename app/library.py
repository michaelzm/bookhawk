"""The library itself: search (words, typos, meaning), statistics, and every change with a log and undo."""
import array, csv, difflib, io, json, logging, math, re, time
from collections import Counter

import config, db, llm
from fragments import fold

log = logging.getLogger("bookhawk.library")
READ_STATES = ("unread", "reading", "read", "stopped")


# ------------------------------------------------------------------------------------------------ search
def _hay(r) -> str:
    return fold(" ".join(str(r[k] or "") for k in ("title", "subtitle", "authors", "original_title", "series", "genres", "category", "tags",
                                                   "publisher", "read_title", "read_author", "isbn", "place", "translators")))


def _words(r) -> set[str]:
    return set(re.findall(r"\w{3,}", fold(" ".join(str(r[k] or "") for k in ("title", "authors", "series", "original_title")))))


def rows(scope: str = "owned") -> list:
    where = {"owned": db.OWNED, "wish": "IFNULL(wish,0)=1 AND status!='dropped'", "unsure": "status='unsure'", "dropped": "status='dropped'",
             "lent": f"{db.OWNED} AND lent_to IS NOT NULL", "user": "status='user' AND IFNULL(wish,0)=0"}[scope]
    return db.q(f"SELECT * FROM books WHERE {where}")


def find(text: str, scope: str = "owned", pool: list | None = None) -> list:
    """Every word has to occur; if nothing is found, words may be misspelt ('Fontan', 'Tolstoi')."""
    pool = rows(scope) if pool is None else pool
    terms = [t for t in re.findall(r"[^\s,;/]+", fold(text)) if t]
    if not terms:
        return pool
    exact = [r for r in pool if all(t in (h := _hay(r)) for t in terms)]
    if exact or not all(len(t) >= 4 for t in terms):
        return exact
    return [r for r in pool if all(any(difflib.SequenceMatcher(None, t, w).ratio() >= 0.8 for w in _words(r)) for t in terms)]


def _vec(b: bytes) -> array.array:
    a = array.array("f"); a.frombytes(b)
    return a


def _head(r) -> str:
    return ". ".join(x for x in (r["title"], r["subtitle"], r["authors"], r["category"], ", ".join(db.jlist(r["tags"]) or db.jlist(r["genres"])[:5]),
                                 r["summary"] or (r["description"] or "")[:500]) if x)


def passages(text: str, size: int = 500) -> list[str]:
    """A long text in pieces of whole sentences: one vector for all of it would blur everything that happens in the book."""
    out = [""]
    for s in re.split(r"(?<=[.!?…])\s+|\n+", (text or "").strip()):
        if out[-1] and len(out[-1]) + len(s) > size:
            out.append("")
        out[-1] = f"{out[-1]} {s}".strip()[:2 * size]
    if len(out) > 1 and len(out[-1]) < size * 0.3:
        end = out.pop(); out[-1] += " " + end
    return [p for p in out if len(p) > 40]


def update_vectors() -> int:
    """(Re)computes the vectors of books whose texts changed. Part 0 is title, topics and summary, the others what happens in detail."""
    if not config.EMBED_URL:
        return 0
    have: dict[int, list] = {}
    for v in db.q("SELECT book_id, text, vec FROM passages ORDER BY book_id, part"):
        have.setdefault(v["book_id"], []).append((v["text"], v["vec"]))
    done = 0
    for r in db.q("SELECT b.*, d.text AS plot FROM books b LEFT JOIN details d ON d.book_id=b.id AND d.key=b.key WHERE b.status IN ('confirmed','corrected','user')"):
        texts, old = [_head(r)] + passages(r["description"]) + passages(r["plot"]), dict(have.get(r["id"], []))
        if texts == [t for t, _ in have.get(r["id"], [])]:
            continue
        new = [t for t in dict.fromkeys(texts) if t not in old]
        for i in range(0, len(new), 8):
            vs = llm.embed(new[i:i + 8])
            if vs is None:
                return done
            for t, v in zip(new[i:i + 8], vs):
                n = math.sqrt(sum(x * x for x in v)) or 1.0
                old[t] = array.array("f", [x / n for x in v]).tobytes()
        with db.write_lock:
            db.run("DELETE FROM passages WHERE book_id=?", (r["id"],))
            for i, t in enumerate(texts):
                db.run("INSERT INTO passages (book_id, part, text, vec) VALUES (?,?,?,?)", (r["id"], i, t, old[t]))
        done += 1
    return done


def similar(text: str, n: int = 10, scope: str = "owned", leave_out: set[int] = frozenset()) -> list[tuple[float, object]]:
    """Search by meaning: 'something funny about Scotland', 'the one where a whale sinks the ship'. Half of the score is the book as a
    whole, half its best passage: passages alone find details, but lose the mood and the genre."""
    vs = llm.embed([f"Instruct: Given a wish or topic, find books that fit\nQuery: {text}"])
    if not vs:
        return []
    m = math.sqrt(sum(x * x for x in vs[0])) or 1.0
    q, by_id = [x / m for x in vs[0]], {r["id"]: r for r in rows(scope) if r["id"] not in leave_out}
    head, best = {}, {}
    for v in db.q("SELECT book_id, part, vec FROM passages"):
        if (bid := v["book_id"]) in by_id:
            s = math.sumprod(_vec(v["vec"]), q)
            best[bid] = max(best.get(bid, -1.0), s)
            if v["part"] == 0:
                head[bid] = s
    return sorted((((s + best[i]) / 2, by_id[i]) for i, s in head.items()), key=lambda x: -x[0])[:n]


def near(bid: int, n: int = 6) -> list:
    """Books close in meaning to one of the library."""
    v = db.one("SELECT vec FROM passages WHERE book_id=? AND part=0", (bid,))
    if not v:
        return []
    q, by_id = _vec(v["vec"]), {r["id"]: r for r in rows()}
    got = [(sum(a * b for a, b in zip(_vec(x["vec"]), q)), x["book_id"]) for x in db.q("SELECT book_id, vec FROM passages WHERE book_id!=? AND part=0", (bid,)) if x["book_id"] in by_id]
    return [by_id[i] for s, i in sorted(got, reverse=True)[:n] if s > 0.45]


def weighted(r) -> float:
    """Rating for sorting: 4.7 from 3 readers must not beat 4.3 from 300 000 (pulled towards 3.8 by 25 votes)."""
    if r["my_rating"]:
        return 10.0 + r["my_rating"]
    return ((r["rating"] * (r["ratings"] or 0) + 3.8 * 25) / ((r["ratings"] or 0) + 25)) if r["rating"] else 0.0


def last_name(authors) -> str:
    a = (authors or "").split(",")[0].split()
    return a[-1] if a else ""


SORTS = {"title": lambda r: fold(re.sub(r"^(der|die|das|the|a|an|ein|eine)\s+", "", (r["title"] or "").lower())),
         "author": lambda r: (not r["authors"], fold(last_name(r["authors"])), fold(r["authors"] or ""), r["year"] or 0, fold(r["title"] or "")),
         "rating": lambda r: -weighted(r), "year": lambda r: -(r["year"] or r["first_year"] or 0), "new": lambda r: -(r["created"] or 0),
         "place": lambda r: (r["photo_id"] or 1e9, r["row_no"] or 0, r["pos"] or 0)}


def brief(r) -> dict:
    """One book for the assistant: short, only what is known."""
    d = {"id": r["id"], "title": r["title"], "author": r["authors"], "year": r["year"] or r["first_year"], "series": r["series"], "category": r["category"],
         "language": r["language"], "about": r["summary"], "rating": round(r["rating"], 2) if r["rating"] else None, "ratings": r["ratings"],
         "my_rating": r["my_rating"], "read": r["read_state"], "my_note": r["my_note"], "lent_to": r["lent_to"], "lent_on": r["lent_on"], "place": r["place"],
         "copies": r["copies"] if (r["copies"] or 1) > 1 else None, "wishlist": True if r["wish"] else None}
    return {k: v for k, v in d.items() if v not in (None, "", [])}


def stats() -> dict:
    own = rows()
    split = lambda s: [a for a in (s or "").split(", ") if a]
    c = lambda it: Counter(x for x in it if x).most_common()
    best = sorted((r for r in own if r["rating"] and (r["ratings"] or 0) >= 50), key=lambda r: -weighted(r))[:5]
    return {"books": len(own), "unsure": db.val("SELECT COUNT(*) FROM books WHERE status='unsure'"), "wishlist": len(rows("wish")),
            "authors": len({a for r in own for a in split(r["authors"])}), "top_authors": c(a for r in own for a in split(r["authors"]))[:8],
            "categories": c(r["category"] for r in own)[:12], "languages": c(r["language"] for r in own)[:6], "places": c(r["place"] for r in own)[:12],
            "read": c(r["read_state"] or "unknown" for r in own), "lent": [brief(r) for r in own if r["lent_to"]],
            "pages": sum(r["pages"] or 0 for r in own), "best_rated": [brief(r) for r in best], "web": config.UI_URL}


# ------------------------------------------------------------------------------------------------ changes with undo
CLEAR = {k: None for k in ("subtitle", "original_title", "language", "year", "first_year", "publisher", "isbn", "pages", "series", "translators", "dnb_id", "ol_key", "rating",
                           "ratings", "rating_source", "rating_url", "genres", "category", "tags", "description", "desc_source", "summary", "summary_source", "cover")}   # belongs to one title


def _snapshot(bid: int) -> dict | None:
    r = db.one("SELECT * FROM books WHERE id=?", (bid,))
    return dict(r) if r else None


def change(bid: int, fields: dict, action: str, who: str = "chat") -> dict | None:
    """Changes one book and logs before/after, so that undo() can put it back."""
    with db.write_lock:
        before = _snapshot(bid)
        if not before:
            return None
        db.update_book(bid, fields)
        after = _snapshot(bid)
        diff = [k for k in after if before[k] != after[k] and k != "updated"]
        if before["key"] != after["key"]:                      # another book: details that are filled in later have to go on undo, too
            diff = [k for k in after if k in diff or k in CLEAR]
        if diff:
            db.run("INSERT INTO changes (at, who, action, book_id, before, after) VALUES (?,?,?,?,?,?)",
                   (time.time(), who, action, bid, json.dumps({k: before[k] for k in diff}), json.dumps({k: after[k] for k in diff})))
        return after


def add(fields: dict, action: str = "add", who: str = "chat") -> int:
    with db.write_lock:
        bid = db.insert_book(fields)
        db.run("INSERT INTO changes (at, who, action, book_id, before, after) VALUES (?,?,?,?,?,?)",
               (time.time(), who, action, bid, json.dumps({"status": "dropped"}), json.dumps({"status": fields.get("status")})))
        return bid


def undo() -> dict | None:
    """Takes back the latest change made by the owner (not those of the photo reader)."""
    with db.write_lock:
        c = db.one("SELECT * FROM changes WHERE undone IS NULL ORDER BY id DESC LIMIT 1")
        if not c:
            return None
        if _snapshot(c["book_id"]):
            old, f = json.loads(c["before"]), config.DATA / "covers" / f"{c['book_id']}.jpg"
            if "key" in old and f.exists() and f.stat().st_mtime > c["at"]:          # the file already shows the other book
                old.update(cover=None, enriched=None)
            db.update_book(c["book_id"], old)
        db.run("UPDATE changes SET undone=? WHERE id=?", (time.time(), c["id"]))
        r = db.one("SELECT * FROM books WHERE id=?", (c["book_id"],))
        return {"undone": c["action"], "at": time.strftime("%Y-%m-%d %H:%M", time.localtime(c["at"])), "book": brief(r) if r else None}


# ------------------------------------------------------------------------------------------------ CSV
GOODREADS = ["Title", "Author", "Additional Authors", "ISBN13", "My Rating", "Publisher", "Number of Pages", "Year Published",
             "Original Publication Year", "Date Read", "Date Added", "Bookshelves", "Exclusive Shelf", "My Review", "Owned Copies"]


def to_csv() -> str:
    """In the columns of a Goodreads export, which StoryGraph, LibraryThing, Hardcover and Calibre import too."""
    buf = io.StringIO(); w = csv.writer(buf); w.writerow(GOODREADS)
    shelf = {"read": "read", "reading": "currently-reading"}
    for r in sorted(rows() + rows("wish"), key=SORTS["author"]):
        a = [x for x in (r["authors"] or "").split(", ") if x]
        safe = lambda s: ("'" + s) if s and s[0] in "=+-@\t" else s              # no formulas in spreadsheets
        w.writerow([safe(r["title"] or ""), safe(a[0] if a else ""), safe(", ".join(a[1:])), r["isbn"] or "", r["my_rating"] or 0, safe(r["publisher"] or ""),
                    r["pages"] or "", r["year"] or "", r["first_year"] or "", (r["read_on"] or "").replace("-", "/"),
                    time.strftime("%Y/%m/%d", time.localtime(r["created"] or time.time())), safe(", ".join(x for x in (r["category"], r["place"]) if x)),
                    "to-read" if r["wish"] else shelf.get(r["read_state"], "owned"), safe(r["my_note"] or ""), 0 if r["wish"] else r["copies"] or 1])
    return buf.getvalue()
