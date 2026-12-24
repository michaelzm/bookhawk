"""A photo session from first photo to report: read, identify, store, ask, enrich."""
import concurrent.futures as cf
import json, logging, re, shutil, threading, time

import catalog, config, db, details, dialog, enrich, holds, library, llm, reader, signalc
from fragments import HID, fold, tokens
from i18n import CMD, t
from fragments import _digits
from identify import Match, book_key, both, identify, other_text, raw_key

log = logging.getLogger("bookhawk.process")
STATE = {"processing": None, "last_error": None}
_lock = threading.Lock()


# ------------------------------------------------------------------------------------------------ session
def open_session():
    return db.one("SELECT * FROM sessions WHERE status='open' ORDER BY id DESC LIMIT 1")


def _count(sid: int) -> int:
    return db.val("SELECT COUNT(*) FROM photos WHERE session_id=?", (sid,))


def start(place: str = "") -> dict:
    with _lock:
        s, new, now = open_session(), False, time.time()
        if not s:
            sid, new = db.run("INSERT INTO sessions (started, last_photo, status, place) VALUES (?,?,?,?)", (now, now, "open", place[:60] or None)), True
        else:
            sid = s["id"]
            if place:
                db.run("UPDATE sessions SET place=? WHERE id=?", (place[:60], sid))
    holds.hold("photos", config.SESSION_IDLE_MIN * 60 + 300)
    n = _count(sid)
    return {"session": sid, "new": new, "photos": n, "reply": "📚 " + (
        t("Books mode is on. Send me photos of your shelves: straight from the front, well lit, one or two boards per photo read best. Then {done} (or {cancel}).")
        if new or not n else t("Books mode is already on, {n} photo(s) so far. Keep going, then {done}.", n=n))}


def add_photo(data: bytes, ext: str) -> dict:
    with _lock:
        s = open_session()
        if not s:
            return {"error": "no session"}
        n = _count(s["id"]) + 1
        rel = f"s{s['id']}/{n:03d}{ext}"
        f = config.DATA / "photos" / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
        db.run("INSERT INTO photos (session_id, file, received) VALUES (?,?,?)", (s["id"], rel, time.time()))
        db.run("UPDATE sessions SET last_photo=? WHERE id=?", (time.time(), s["id"]))
    holds.hold("photos", config.SESSION_IDLE_MIN * 60 + 300)
    return {"session": s["id"], "photos": n}


def finish() -> dict:
    with _lock:
        s = open_session()
        again = db.val("SELECT COUNT(*) FROM photos WHERE processed IS NULL AND session_id IN (SELECT id FROM sessions WHERE status='failed')")
        db.run("UPDATE sessions SET status='queued' WHERE status='failed'")              # "I will try again after the next /done"
        if not s and not again:
            return {"error": "no session", "reply": t("Books mode is not on. Start it with {start}.")}
        n, sid = _count(s["id"]) if s else 0, s["id"] if s else None
        if s:
            db.run("UPDATE sessions SET status=?, closed=? WHERE id=?", ("queued" if n else "cancelled", time.time(), sid))
        n += again
    holds.release("photos")
    if not n:
        return {"session": sid, "photos": 0, "queued": False, "reply": t("No photos received, books mode ended.")}
    holds.hold("reading photos", 3 * 3600)
    enrich.later()
    return {"session": sid, "photos": n, "queued": True, "reply": "📥 " + t(
        "{n} photo(s) received. I am reading the spines and checking them against library catalogues (about {a}–{b} min).", n=n, a=max(2, 2 * n), b=max(4, 4 * n)) + " " +
        (t("I will write when I am done.") if signalc.on() else t("Ask me for the status then; {more} shows unclear spines."))}


def cancel() -> dict:
    with _lock:
        s = open_session()
        if not s:
            return {"error": "no session", "reply": t("Books mode is not on. Start it with {start}.")}
        db.run("UPDATE sessions SET status='cancelled', closed=? WHERE id=?", (time.time(), s["id"]))
        shutil.rmtree(config.DATA / "photos" / f"s{s['id']}", ignore_errors=True)        # the rows stay: ids must not be used twice
    holds.release("photos")
    return {"session": s["id"], "cancelled": True, "reply": "🗑️ " + t("Books mode ended, photos discarded.")}


def state() -> dict:
    s = open_session()
    return {"open": {"session": s["id"], "photos": _count(s["id"]), "place": s["place"]} if s else None, "processing": STATE["processing"],
            "queued": db.val("SELECT COUNT(*) FROM sessions WHERE status='queued'"), "books": db.val(f"SELECT COUNT(*) FROM books WHERE {db.OWNED}"),
            "unsure": db.val("SELECT COUNT(*) FROM books WHERE status='unsure'"), "to_ask": len(dialog.open_questions()), "to_enrich": enrich.pending(),
            "failed_photos": db.val("SELECT COUNT(*) FROM photos p JOIN sessions s ON s.id=p.session_id WHERE s.status='failed' AND p.processed IS NULL"),
            "last_error": STATE["last_error"], "sends_itself": signalc.on(), "model": config.MODEL_NAME}


# ------------------------------------------------------------------------------------------------ storing
def _crop(im, box, f, **kw) -> bool:
    try:
        reader.crop(im, box, **kw).save(f, "JPEG", quality=85)
        return True
    except Exception as e:  # noqa: BLE001
        log.warning("crop: %s", e)
        return False


def store(photo_id: int, spines: list[dict], im, place: str | None) -> dict:
    """Each spine carries "match" (identify.Match). A book seen again is updated, never doubled."""
    n = {"new": 0, "known": 0, "unsure": 0, "dropped": 0}
    here: dict[str, int] = {}
    for s in spines:
        m = s["match"]
        c = s["close"] or {}
        s["read"] = (c.get("author") or s["author"], c.get("title") or s["title"]) if c.get("title") else (s["author"] or c.get("author", ""), s["title"] or c.get("extra", ""))
        if s["read"][1] and not _digits(s["read"][1]) and (v := re.search(r"(?i)\b(band|bd|teil|folge|buch|book|vol(ume)?|part|nr|no)\b\.? *([ivx]+|\d{1,3})\b", c.get("extra") or "")):
            s["read"] = (s["read"][0], f"{s['read'][1]} {v.group(0)}")               # volumes of one series are different books
        s["key"] = book_key(m.record["title"], m.record["authors"]) if m.record else raw_key(*s["read"])
        if s["key"] == "raw:|":                                # nothing readable: each one is its own question
            s["key"] = f"raw:{photo_id}/{s['row']}/{s['pos']}"
        here[s["key"]] = here.get(s["key"], 0) + 1
    said = {raw_key(r["read_author"] or "", r["read_title"] or ""): r["id"] for r in db.q("SELECT * FROM books WHERE status='user' AND read_title IS NOT NULL")}
    for s in spines:
        m, key = s["match"], s["key"]
        same = said.get(raw_key(*s["read"])) if len(raw_key(*s["read"])) >= 10 else None  # the owner already said what this reading is
        old = db.one("SELECT * FROM books WHERE id=?", (same,)) if same else db.one("SELECT * FROM books WHERE key=? ORDER BY status='dropped', id", (key,))
        seen = {"photo_id": photo_id, "row_no": s["row"], "pos": s["pos"], "place": place} if place else {"photo_id": photo_id, "row_no": s["row"], "pos": s["pos"]}
        if m.status == "dropped":
            n["dropped"] += 1
            continue
        f = {**seen, "key": key, "status": m.status, "read_author": s["read"][0], "read_title": s["read"][1], "read_json": s["close"], "match_score": m.score,
             "how": m.how or None, "copies": here[key], **(dialog.record_fields(m.record) if m.record else
             {"title": s["read"][1], "authors": s["read"][0] or None, "options": [_option(o) for o in m.options] or None})}
        if old and old["status"] == "dropped" and old["note"] and not old["wish"]:        # the owner removed it: it stays out
            n["dropped"] += 1
            continue
        if old:
            bid = old["id"]
            n["known" if old["status"] not in ("unsure", "dropped") else "new" if m.record else "unsure"] += 1
            db.update_book(bid, {**f, "wish": 0, "note": None} if old["status"] in ("unsure", "dropped") and m.record else {**seen, "copies": max(old["copies"] or 1, here[key]), "wish": 0})
        else:
            bid = db.insert_book(f)
            n["unsure" if m.status == "unsure" else "new"] += 1
        db.run("INSERT OR REPLACE INTO sightings (book_id, photo_id, row_no, pos, box, read_title, read_author) VALUES (?,?,?,?,?,?,?)",
               (bid, photo_id, s["row"], s["pos"], json.dumps(s["box"]), s["title"], s["author"]))
        f1 = config.DATA / "crops" / f"{bid}.jpg"
        if not f1.exists() and _crop(im, s["box"], f1, side=700):
            db.update_book(bid, {"crop": f1.name})
        if m.status == "unsure":
            _crop(im, s["box"], config.DATA / "questions" / f"{bid}.jpg", wide=True, mark=True, side=1280)
    return n


def _option(r: dict) -> dict:
    return {k: r.get(k) for k in ("source", "title", "subtitle", "authors", "year", "first_year", "publisher", "isbn", "dnb_id", "ol_key", "language", "genres", "series", "pages") if r.get(k)}


def _seen_twice(spines: list[dict], key) -> list[dict]:
    """Two real copies stand side by side. Two boxes on top of each other with the same result are one book, or the close-up of a
    thin spine showed its neighbour in large letters: then the text that is left over is the title we want."""
    out = list(spines)
    left = lambda s: other_text(s["author"], s["title"], s["close"], s["match"].record)
    for a, b in ((a, b) for i, a in enumerate(spines) for b in spines[i + 1:]):
        if a not in out or b not in out or a["row"] != b["row"] or not key(a["match"]) or key(a["match"]) != key(b["match"]):
            continue
        (ax, _, ax2, _), (bx, _, bx2, _) = a["box"], b["box"]
        if min(ax2, bx2) - max(ax, bx) < 0.4 * min(ax2 - ax, bx2 - bx):
            continue
        keep, lose = sorted((a, b), key=lambda s: (bool(left(s)), bool((s["close"] or {}).get("cut")), -s["match"].score))
        if (text := left(lose)) and not left(keep):
            m = identify("", text)
            lose.update(author="", title="", close={**lose["close"], "author": "", "title": text, "extra": "", "numbers": ""},
                        match=m if key(m) != key(keep["match"]) else Match("unsure"))
        else:
            out = [s for s in out if s is not lose]
    return out


def read_and_identify(im, say=log.info) -> list[dict]:
    spines = reader.read_photo(im, say)
    t0 = time.time()
    def one(s):
        try:
            return both(s["author"], s["title"], s["close"], reader.upright(im, s["box"], long=1500), agree=s["agree"])
        except llm.ModelDown:
            raise
        except Exception as e:  # noqa: BLE001 - one odd spine must not lose the photo
            log.warning("identify %r: %s: %s", s["title"], type(e).__name__, e)
            return Match("unsure"), False
    with cf.ThreadPoolExecutor(6) as ex:                       # mostly waiting for catalogues; the model has its own limit
        found = list(ex.map(one, spines))
    key = lambda m: book_key(m.record["title"], m.record["authors"]) if m.record else None
    sure = {(s["row"], key(m)) for s, (m, alone) in zip(spines, found) if not alone}
    for s, (m, alone) in zip(spines, found):                   # a close-up that read the neighbour must not double it
        s["match"] = Match("unsure") if alone and (s["row"], key(m)) in sure else m
        if not s["agree"] and not alone:
            s["close"] = None
    spines = _seen_twice(spines, key)
    if (off := sum(s["match"].note == "offline" for s in spines)) > max(2, len(spines) // 5):
        raise catalog.Offline(f"a catalogue did not answer for {off} of {len(spines)} spines")
    say(f"identified {sum(s['match'].record is not None for s in spines)} of {len(spines)} in {time.time() - t0:.0f} s")
    return spines


def process(session_id: int) -> None:
    holds.hold("reading photos", 3 * 3600)
    t0, s = time.time(), db.one("SELECT * FROM sessions WHERE id=?", (session_id,))
    STATE["processing"] = session_id
    try:
        db.run("UPDATE sessions SET status='processing' WHERE id=?", (session_id,))
        for p in db.q("SELECT * FROM photos WHERE session_id=? AND processed IS NULL ORDER BY id", (session_id,)):
            say = lambda m: log.info("photo %s: %s", p["id"], m)
            try:
                im = reader.load(config.DATA / "photos" / p["file"])
                spines = read_and_identify(im, say)
            except (llm.ModelDown, catalog.Offline):
                raise
            except Exception:  # noqa: BLE001
                log.exception("photo %s failed", p["id"])
                db.run("UPDATE photos SET processed=?, n_books=-1 WHERE id=?", (time.time(), p["id"]))
                continue
            n = store(p["id"], spines, im, s["place"])
            db.run("UPDATE photos SET processed=?, n_books=?, width=?, height=?, rows_json=? WHERE id=?",
                   (time.time(), len(spines), *im.size, json.dumps(n), p["id"]))
        report = summary(session_id, max(1, round((time.time() - t0) / 60)))
        db.run("UPDATE sessions SET status='done', closed=?, summary=? WHERE id=?", (time.time(), report, session_id))
        signalc.send(report)
        if signalc.on() and dialog.open_questions():           # else they wait until somebody asks for them
            dialog.ask_next()
        enrich.run()
    except Exception as e:  # noqa: BLE001
        log.exception("session %s failed", session_id)
        STATE["last_error"] = f"{time.strftime('%Y-%m-%d %H:%M')} {type(e).__name__}: {e}"[:300]
        db.run("UPDATE sessions SET status='failed' WHERE id=?", (session_id,))
        signalc.send("⚠️ " + t("Something went wrong while reading ({e}). The photos are saved; I will try again after the next {done}.", e=type(e).__name__))
    finally:
        STATE["processing"] = None
        holds.release("reading photos")


def summary(session_id: int, minutes: int) -> str:
    """From the database, so it is right even if the run was interrupted in between."""
    ph = db.q("SELECT id, n_books, rows_json FROM photos WHERE session_id=?", (session_id,))
    tot = {"new": 0, "known": 0, "unsure": 0}
    for p in ph:
        d = json.loads(p["rows_json"] or "{}")
        for k in tot:
            tot[k] += d.get(k, 0) if isinstance(d, dict) else 0
    bad = sum(p["n_books"] == -1 for p in ph)
    out = ["📚 " + t("{p} photo(s) read in {m} min", p=len(ph) - bad, m=minutes),
           "✅ " + t("{n} new books", n=tot["new"]) + (f", {t('{n} already known', n=tot['known'])}" if tot["known"] else "")]
    if tot["unsure"]:
        out.append("❓ " + t("{n} unclear, I am sending you pictures", n=tot["unsure"]))
    if bad:
        out.append("⚠️ " + t("{n} photo(s) could not be read", n=bad))
    out += [t("Library: {n} books. Ratings, topics and summaries follow in a few minutes.", n=db.val(f"SELECT COUNT(*) FROM books WHERE {db.OWNED}")), f"🌐 {config.UI_URL}"]
    return "\n".join(out)


def worker() -> None:
    """One thread for everything slow: photo sessions, forgotten sessions, missing details."""
    try:
        library.update_vectors()                               # after an update of BookHawk: texts it did not search before
    except Exception:  # noqa: BLE001
        log.exception("vectors")
    while True:
        enrich.WORK.wait(60)
        enrich.WORK.clear()
        try:
            s = open_session()
            if s and time.time() - (s["last_photo"] or s["started"]) > config.SESSION_IDLE_MIN * 60 and (r := finish()).get("queued"):
                signalc.send("📚 " + t("No photo for {m} minutes, so I am reading the {n} photo(s) now.", m=config.SESSION_IDLE_MIN, n=r["photos"]))
            for x in db.q("SELECT id FROM sessions WHERE status IN ('queued','processing') ORDER BY id"):
                process(x["id"])
            if enrich.pending():
                holds.hold("book details", 3600)
                try:
                    enrich.run()
                finally:
                    holds.release("book details")
            elif details.todo():
                holds.hold("book details", 1800)
                try:
                    if details.run():
                        library.update_vectors()
                        enrich.later()                         # and the next few
                finally:
                    holds.release("book details")
        except Exception as e:  # noqa: BLE001 - the worker must survive everything
            STATE["last_error"] = f"{time.strftime('%Y-%m-%d %H:%M')} {type(e).__name__}: {e}"[:300]
            log.exception("worker")
            time.sleep(30)
