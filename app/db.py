"""SQLite storage: books, where they were seen, photos, sessions, questions, a change log for undo, HTTP cache."""
import json, re, shutil, sqlite3, threading, time

import config

DB = config.DATA / "books.db"
VERSION = 2
_local = threading.local()
write_lock = threading.RLock()

# status: confirmed (as read) | corrected (repaired from the catalogue) | user (the owner said so) | unsure | dropped (no book / removed)
BOOK_COLS = {
    "key": "TEXT", "status": "TEXT", "title": "TEXT", "subtitle": "TEXT", "authors": "TEXT", "read_title": "TEXT", "read_author": "TEXT",
    "read_json": "TEXT",              # everything the model read on the spine (close-up)
    "original_title": "TEXT", "language": "TEXT", "year": "INTEGER", "first_year": "INTEGER", "publisher": "TEXT", "isbn": "TEXT",
    "pages": "INTEGER", "series": "TEXT", "translators": "TEXT", "dnb_id": "TEXT", "ol_key": "TEXT",
    "rating": "REAL", "ratings": "INTEGER", "rating_source": "TEXT", "rating_url": "TEXT",
    "genres": "TEXT",                 # JSON list, as the source names them
    "category": "TEXT", "tags": "TEXT",       # one category of enrich.CATEGORIES, JSON list of topics
    "description": "TEXT", "desc_source": "TEXT", "summary": "TEXT", "summary_source": "TEXT",
    "cover": "TEXT", "crop": "TEXT", "photo_id": "INTEGER", "row_no": "INTEGER", "pos": "INTEGER", "copies": "INTEGER DEFAULT 1",
    "place": "TEXT",                  # which shelf / room
    "edition": "TEXT",                # "known", or "any": the catalogue entry is the right book, but maybe another edition
    "how": "TEXT",                    # how it was identified: isbn | title | fragments | web | user | import
    "match_source": "TEXT", "match_score": "REAL", "note": "TEXT", "options": "TEXT",       # options: JSON suggestions for the question
    "read_state": "TEXT", "read_on": "TEXT", "my_rating": "INTEGER", "my_note": "TEXT",      # unread | reading | read | stopped
    "lent_to": "TEXT", "lent_on": "TEXT", "wish": "INTEGER DEFAULT 0", "asked": "REAL",
    "created": "REAL", "updated": "REAL", "enriched": "REAL",
}
SCHEMA = f"""
CREATE TABLE IF NOT EXISTS books (id INTEGER PRIMARY KEY, {', '.join(f'{k} {v}' for k, v in BOOK_COLS.items())});
CREATE INDEX IF NOT EXISTS books_key ON books(key);
CREATE INDEX IF NOT EXISTS books_status ON books(status);
CREATE TABLE IF NOT EXISTS sightings (
  book_id INTEGER, photo_id INTEGER, row_no INTEGER, pos INTEGER, box TEXT, read_title TEXT, read_author TEXT,
  PRIMARY KEY (book_id, photo_id, pos));
CREATE TABLE IF NOT EXISTS photos (
  id INTEGER PRIMARY KEY, session_id INTEGER, file TEXT, received REAL, processed REAL, n_books INTEGER,
  width INTEGER, height INTEGER, rows_json TEXT);
CREATE TABLE IF NOT EXISTS sessions (
  id INTEGER PRIMARY KEY, started REAL, last_photo REAL, closed REAL, status TEXT, summary TEXT, place TEXT);
CREATE TABLE IF NOT EXISTS questions (ref TEXT PRIMARY KEY, book_id INTEGER, asked REAL);   -- ref: id of the chat message about a book
CREATE TABLE IF NOT EXISTS changes (
  id INTEGER PRIMARY KEY, at REAL, who TEXT, action TEXT, book_id INTEGER, before TEXT, after TEXT, undone REAL);
CREATE TABLE IF NOT EXISTS passages (book_id INTEGER, part INTEGER, text TEXT, vec BLOB, PRIMARY KEY (book_id, part));   -- search by meaning
CREATE TABLE IF NOT EXISTS details (book_id INTEGER PRIMARY KEY, key TEXT, source TEXT, url TEXT, text TEXT, at REAL);   -- long texts, only for the search
CREATE TABLE IF NOT EXISTS http_cache (url TEXT PRIMARY KEY, body BLOB, fetched REAL);
CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT);
"""
OWNED = "status IN ('confirmed','corrected','user') AND IFNULL(wish,0)=0"        # what counts as "in the library"


def conn() -> sqlite3.Connection:
    c = getattr(_local, "c", None)
    if c is None:
        config.DATA.mkdir(parents=True, exist_ok=True)
        c = sqlite3.connect(DB, timeout=30, isolation_level=None)       # autocommit; explicit BEGIN where needed
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA busy_timeout=30000")
        _local.c = c
    return c


def init() -> None:
    c = conn()
    old = {r["name"] for r in c.execute("PRAGMA table_info(books)")}
    if old and c.execute("PRAGMA user_version").fetchone()[0] < VERSION:
        _migrate_v1(c, old)
    c.executescript(SCHEMA)
    have = {r["name"] for r in c.execute("PRAGMA table_info(books)")}
    for k, v in BOOK_COLS.items():
        if k not in have:
            c.execute(f"ALTER TABLE books ADD COLUMN {k} {v}")
    if c.execute("SELECT 1 FROM sqlite_master WHERE name='vectors'").fetchone():               # until December 2026: one vector per book
        c.execute("INSERT OR IGNORE INTO passages SELECT book_id, 0, text, vec FROM vectors")
        c.execute("DROP TABLE vectors")
    c.execute(f"PRAGMA user_version={VERSION}")
    for d in ("photos", "crops", "covers", "questions"):
        (config.DATA / d).mkdir(exist_ok=True)


def _migrate_v1(c: sqlite3.Connection, old: set[str]) -> None:
    """Version 1 used German status words, Goodreads columns and the question's message id on the book itself."""
    backup = DB.with_suffix(".v1-backup.db")
    if not backup.exists():
        dst = sqlite3.connect(backup); c.backup(dst); dst.close()
    c.execute("BEGIN IMMEDIATE")
    try:
        for t, col in (("books", BOOK_COLS), ("sessions", {"place": "TEXT"})):
            have = {r["name"] for r in c.execute(f"PRAGMA table_info({t})")}
            for k, v in col.items():
                if k not in have:
                    c.execute(f"ALTER TABLE {t} ADD COLUMN {k} {v}")
        for de, en in (("bestaetigt", "confirmed"), ("korrigiert", "corrected"), ("nutzer", "user"), ("unsicher", "unsure"), ("verworfen", "dropped")):
            c.execute("UPDATE books SET status=? WHERE status=?", (en, de))
        if "gr_rating" in old:
            c.execute("UPDATE books SET rating=gr_rating, ratings=gr_ratings, rating_source='Goodreads', "
                      "rating_url='https://www.goodreads.com/book/show/'||gr_id WHERE gr_rating IS NOT NULL")
            c.execute("UPDATE books SET rating=ol_rating, ratings=ol_ratings, rating_source='Open Library' "
                      "WHERE rating IS NULL AND ol_rating IS NOT NULL")
        for word, code in (("Deutsch", "de"), ("Englisch", "en"), ("Französisch", "fr"), ("Spanisch", "es"), ("Spanish; Castilian", "es"), ("Italienisch", "it"),
                           ("Niederländisch", "nl"), ("Schwedisch", "sv")):
            c.execute("UPDATE books SET language=? WHERE language=?", (code, word))
        _new_keys(c)
        c.execute("CREATE TABLE IF NOT EXISTS questions (ref TEXT PRIMARY KEY, book_id INTEGER, asked REAL)")
        if "followup_ts" in old:
            c.execute("INSERT OR IGNORE INTO questions SELECT CAST(followup_ts AS TEXT), id, updated FROM books WHERE followup_ts IS NOT NULL")
            c.execute("UPDATE books SET asked=updated WHERE followup_ts IS NOT NULL")
            c.execute("DROP INDEX IF EXISTS books_followup")
        c.execute("COMMIT")
    except Exception:
        c.execute("ROLLBACK")
        raise
    if (config.DATA / "followups").is_dir() and not (config.DATA / "questions").exists():
        shutil.move(config.DATA / "followups", config.DATA / "questions")


def _new_keys(c: sqlite3.Connection) -> None:
    """Version 1 kept spaces in the keys; without this every known book would be added again with the next photo."""
    from identify import book_key, raw_key
    for r in c.execute("SELECT id, key, title, authors, read_title, read_author FROM books").fetchall():
        key = r["key"] or ""
        if key.startswith("label:"):
            continue
        title = re.sub(r"\s*\([^()]*#\d+\)$", "", r["title"] or "")          # "Title (Series, #1)"
        new = raw_key(r["read_author"] or "", r["read_title"] or "") if key.startswith("raw:") else book_key(title, r["authors"] or "")
        c.execute("UPDATE books SET key=? WHERE id=?", (new, r["id"]))


def q(sql: str, args=()) -> list[sqlite3.Row]:
    return conn().execute(sql, args).fetchall()


def one(sql: str, args=()):
    return conn().execute(sql, args).fetchone()


def val(sql: str, args=()):
    r = conn().execute(sql, args).fetchone()
    return r[0] if r else None


def run(sql: str, args=()) -> int:
    return conn().execute(sql, args).lastrowid


def _ready(d: dict) -> dict:
    return {k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in d.items() if k in BOOK_COLS}


def insert_book(d: dict) -> int:
    now = time.time()
    d = _ready({"created": now, **d, "updated": now})
    return run(f"INSERT INTO books ({','.join(d)}) VALUES ({','.join('?' * len(d))})", list(d.values()))


def update_book(book_id: int, d: dict) -> None:
    d = _ready({**d, "updated": time.time()})
    run(f"UPDATE books SET {','.join(k + '=?' for k in d)} WHERE id=?", [*d.values(), book_id])


def jlist(s) -> list:
    try:
        v = json.loads(s) if s else []
    except (TypeError, ValueError):
        return []
    return v if isinstance(v, list) else []


def kv_get(k: str, default=None):
    r = one("SELECT v FROM kv WHERE k=?", (k,))
    return json.loads(r["v"]) if r else default


def kv_set(k: str, v) -> None:
    run("INSERT OR REPLACE INTO kv (k, v) VALUES (?,?)", (k, json.dumps(v)))


def cache_get(url: str, ttl_days: float):
    r = one("SELECT body, fetched FROM http_cache WHERE url=?", (url,))
    return r["body"] if r and time.time() - r["fetched"] < ttl_days * 86400 else None


def cache_put(url: str, body) -> None:
    run("INSERT OR REPLACE INTO http_cache (url, body, fetched) VALUES (?,?,?)", (url, body, time.time()))
