"""BookHawk: a personal library from photos of bookshelves.

  :8100  web pages, read-only, for the home network
  :8101  API for the assistant (Hermes plugin), keep it on the host: it can change the library
"""
import hmac, json, logging, os, re, sqlite3, sys, threading, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import config, db, dialog, enrich, export, holds, library, process, reader, signalc, ui
from i18n import t

log = logging.getLogger("bookhawk")
MAX_PHOTO = 40 * 1024 * 1024
TEXT = "text/plain; charset=utf-8"


class Base(BaseHTTPRequestHandler):
    server_version, sys_version, protocol_version = "bookhawk", "", "HTTP/1.1"
    timeout = 120

    def log_message(self, fmt, *args):
        pass

    def send(self, code: int, body, ctype="text/html; charset=utf-8", extra=None):
        if isinstance(body, (dict, list)):
            body, ctype = json.dumps(body, ensure_ascii=False), "application/json; charset=utf-8"
        body = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        for k, v in {"Content-Type": ctype, "Content-Length": str(len(body)), "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", **(extra or {})}.items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def file(self, path: Path, ctype="image/jpeg", age: int = 86400):
        if not path.is_file():
            return self.send(404, t("not found"), TEXT)
        self.send(200, path.read_bytes(), ctype, {"Cache-Control": f"max-age={age}"})

    def download(self, fmt: str):
        name, ctype, data, _ = export.make(fmt)
        self.send(200, data, f"{ctype}; charset=utf-8", {"Content-Disposition": f'attachment; filename="{name}"'})

    def image(self, kind: str, n: int):
        if kind == "photo":
            r = db.one("SELECT file FROM photos WHERE id=?", (n,))
            if not r or not re.fullmatch(r"s\d+/\d+\.(jpg|jpeg|png|heic|webp)", r["file"] or ""):
                return self.send(404, t("not found"), TEXT)
            f, small = config.DATA / "photos" / r["file"], config.DATA / "photos" / (r["file"] + ".web.jpg")
            if not small.exists() and f.exists():
                im = reader.load(f); im.thumbnail((1800, 1800))
                tmp = small.with_name(f"{small.name}.{threading.get_ident()}")
                im.save(tmp, "JPEG", quality=82); os.replace(tmp, small)      # never half a picture
            return self.file(small)
        return self.file(config.DATA / {"cover": "covers", "crop": "crops", "question": "questions"}[kind] / f"{n}.jpg", age=600)


class Pages(Base):
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path != "/api/ping":                              # the health check must not keep the machine awake
            holds.hold("web page open", 900)
        q = {k: v[0][:200] for k, v in urllib.parse.parse_qs(u.query).items()}
        p = u.path
        try:
            if p == "/api/ping":                               # lets a "wake the box" page see that we are up
                return self.send(200, {"ok": True}, extra={"Access-Control-Allow-Origin": "*"})
            if m := re.fullmatch(r"/img/(cover|crop|photo)/(\d{1,9})", p):
                return self.image(m[1], int(m[2]))
            if m := re.fullmatch(r"/library\.(html|csv)", p):
                return self.download(m[1])
            simple = {"/": lambda: ui.index(q), "/authors": ui.authors_page, "/shelves": ui.shelves_page}
            h = simple[p]() if p in simple else ui.detail(int(m[1])) if (m := re.fullmatch(r"/b/(\d{1,9})", p)) else \
                ui.photo_page(int(m[1])) if (m := re.fullmatch(r"/photo/(\d{1,9})", p)) else None
            return self.send(200, h) if h else self.send(404, t("not found"), TEXT)
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception:  # noqa: BLE001
            log.exception("page %s", p)
            return self.send(500, "error", TEXT)

    def do_POST(self):
        self.close_connection = True
        self.send(405, "read-only", TEXT)


def _ext(data: bytes) -> str | None:
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[4:8] == b"ftyp" and data[8:12] in (b"heic", b"heix", b"mif1", b"hevc", b"msf1"):
        return ".heic"
    return ".webp" if data[:4] == b"RIFF" and data[8:12] == b"WEBP" else None


class API(Base):
    def allowed(self) -> bool:
        """Browsers always send Origin with a cross-site request: no web page may talk to this API."""
        if self.headers.get("Origin"):
            self.close_connection = True
            self.send(403, {"error": "not for browsers"})
            return False
        if config.API_TOKEN and not hmac.compare_digest((self.headers.get("Authorization") or "").encode(), f"Bearer {config.API_TOKEN}".encode()):
            self.close_connection = True
            self.send(401, {"error": "wrong or missing token"})
            return False
        return True

    def body(self) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_PHOTO:
            self.close_connection = True
            raise ValueError("too large")
        return self.rfile.read(n) if n > 0 else b""

    def do_GET(self):
        if not self.allowed():
            return
        u = urllib.parse.urlparse(self.path)
        q = {k: v[0][:300] for k, v in urllib.parse.parse_qs(u.query).items()}
        p = u.path
        try:
            if p == "/api/state":
                return self.send(200, process.state())
            if p == "/api/search":
                return self.send(200, search(q))
            if p == "/api/stats":
                return self.send(200, library.stats())
            if p == "/api/unsure":
                rows = db.q("SELECT * FROM books WHERE status='unsure' ORDER BY photo_id, row_no, pos")
                return self.send(200, {"count": len(rows), "spines": [{"id": r["id"], "author_read": r["read_author"], "title_read": r["read_title"],
                                       "suggestions": [dialog.name(o) for o in db.jlist(r["options"])], "asked": bool(r["asked"])} for r in rows[:40]]})
            if m := re.fullmatch(r"/api/export\.(html|csv)", p):
                return self.download(m[1])
            if m := re.fullmatch(r"/img/(cover|crop|question)/(\d{1,9})", p):
                return self.image(m[1], int(m[2]))
            if m := re.fullmatch(r"/api/book/(\d{1,9})", p):
                r = db.one("SELECT * FROM books WHERE id=?", (int(m[1]),))
                return self.send(200, details(r)) if r else self.send(404, {"error": "unknown book"})
            if m := re.fullmatch(r"/api/question/([\w.:=+-]{1,80})", p):
                r = db.one("SELECT book_id FROM questions WHERE ref=?", (m[1],))
                return self.send(200, {"book": r["book_id"]}) if r else self.send(404, {"error": "unknown"})
            return self.send(404, {"error": "unknown"})
        except Exception as e:  # noqa: BLE001
            return self.fail(p, e)

    def do_POST(self):
        if not self.allowed():
            return
        p = urllib.parse.urlparse(self.path).path
        try:
            raw = self.body()
            if p == "/api/photo":
                ext = _ext(raw)
                return self.send(200, process.add_photo(raw, ext)) if ext else self.send(400, {"error": "not a photo"})
            d = json.loads(raw or b"{}")
            if not isinstance(d, dict):
                raise ValueError("a JSON object is needed")
            if p == "/api/session/start":
                return self.send(200, process.start(" ".join(str(d.get("place") or "").split())))
            if p == "/api/session/finish":
                return self.send(200, process.finish())
            if p == "/api/session/cancel":
                return self.send(200, process.cancel())
            if p == "/api/questions/next":
                r = dialog.ask_next(min(30, max(0, int(d.get("n") or 0))))
                return self.send(200, {**r, "reply": "" if r["sent"] else "👍 " + t("No open questions about books.")})
            if p == "/api/remember":                           # the assistant sent a question itself: which message was it?
                dialog.remember(str(d["ref"])[:80], int(d["book"]))
                return self.send(200, {"ok": True})
            if m := re.fullmatch(r"/api/question/([\w.:=+-]{1,80})", p):
                r = dialog.reply(m[1], " ".join(str(d.get("text") or "").split())[:500]) if d.get("text") else None
                return self.send(200, r) if r else self.send(404, {"error": "unknown"})
            if p == "/api/books":
                return self.send(200, dialog.add(d))
            if p == "/api/undo":
                return self.send(200, library.undo() or {"error": "nothing to undo"})
            if p == "/api/send":
                return self.send(200, send_file("csv" if d.get("format") == "csv" else "html"))
            if m := re.fullmatch(r"/api/book/(\d{1,9})", p):
                return self.send(200, dialog.remove(int(m[1])) if d.get("remove") else dialog.edit(int(m[1]), d))
            return self.send(404, {"error": "unknown"})
        except Exception as e:  # noqa: BLE001
            return self.fail(p, e)

    def fail(self, p: str, e: Exception):
        if isinstance(e, (BrokenPipeError, ConnectionResetError)):
            raise e
        if isinstance(e, (ValueError, KeyError, TypeError)):
            log.info("api %s: %s", p, e)
            return self.send(400, {"error": f"{type(e).__name__}: {e}"[:200]})
        log.exception("api %s", p)
        return self.send(500, {"error": type(e).__name__})


def details(r) -> dict:
    d = {**library.brief(r), "status": r["status"], "subtitle": r["subtitle"], "original_title": r["original_title"], "publisher": r["publisher"], "isbn": r["isbn"], "pages": r["pages"],
         "topics": db.jlist(r["tags"]), "description": (r["description"] or "")[:1500], "on_the_spine": " – ".join(x for x in (r["read_author"], r["read_title"]) if x),
         "photo": r["photo_id"], "row": (r["row_no"] or 0) + 1 if r["photo_id"] else None, "web": f"{config.UI_URL}/b/{r['id']}",
         "similar": [dialog.name(x) for x in library.near(r["id"], 5)]}
    return {k: v for k, v in d.items() if v not in (None, "", [])}


def search(q: dict) -> dict:
    """By words; with few hits, or for a wish ("something funny"), also by meaning."""
    text, limit = q.get("q", ""), max(1, min(100, int(q.get("limit") or 25)))
    scope = q.get("scope") if q.get("scope") in ("owned", "wish", "lent", "unsure") else "owned"
    def keep(rows):
        for k, col in (("category", "category"), ("language", "language"), ("read", "read_state"), ("place", "place")):
            if q.get(k):
                rows = [r for r in rows if (r[col] or "").lower() == q[k].lower() or (k == "read" and q[k] == "unread" and not r[col])]
        return rows
    if q.get("mode") == "meaning" and text:
        near = keep([r for s, r in library.similar(text, 200, scope) if s > 0.3])[:min(limit, 15)]
        if near:
            return {"query": text, "found_by_meaning": len(near), "books": [library.brief(r) for r in near], "hint": "best match first; these are guesses by meaning"}
    rows = keep(library.find(text, scope))
    rows = sorted(rows, key=library.SORTS.get(q.get("sort", ""), library.SORTS["author"]))
    out = {"query": text, "hits": len(rows), "books": [library.brief(r) for r in rows[:limit]]}
    if q.get("mode") == "meaning":
        out["hint"] = "search by meaning is not available or found nothing, so only the words were searched"
    elif text and len(rows) < 4 and scope == "owned":
        near = keep([r for s, r in library.similar(text, 100, leave_out={r["id"] for r in rows}) if s > 0.3])[:10]
        if near:
            out["related_by_topic"] = [library.brief(r) for r in near]
            out["hint"] = "related_by_topic are guesses by meaning, not hits for the words"
    return out


def send_file(fmt: str) -> dict:
    """The library as a file in the chat."""
    n = len(library.rows())
    if not n:
        return {"error": "empty", "reply": t("The library is empty. Start with {start}.")}
    if not signalc.on():
        return {"sent": False, "books": n, "download": f"/api/export.{fmt}"}
    import time
    name, ctype, data, n = export.make(fmt)
    d = time.strftime("%d.%m.%Y" if config.LANG == "de" else "%d %b %Y")
    ref = signalc.send("📚 " + t("Your library: {n} books, as of {d}", n=n, d=d), file=(name, ctype, data))
    return {"sent": bool(ref), "books": n, "file": name, "kilobytes": len(data) // 1024, **({} if ref else {"download": f"/api/export.{fmt}"})}


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError, TimeoutError)):
            super().handle_error(request, client_address)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        db.init()
    except (OSError, sqlite3.OperationalError) as e:
        sys.exit(f"Cannot write to the data folder {config.DATA} ({e}). It must belong to user {os.getuid()}: sudo chown -R {os.getuid()} ./data")
    db.run("UPDATE sessions SET status='queued' WHERE status='processing'")      # a restart mid-run: photos already read are skipped
    if db.val("SELECT COUNT(*) FROM sessions WHERE status='queued'"):
        holds.hold("reading photos", 3 * 3600)
    for handler, port in ((Pages, 8100), (API, 8101)):
        threading.Thread(target=Server(("0.0.0.0", port), handler).serve_forever, daemon=True).start()
    log.info("BookHawk is up: pages :8100, API :8101, data %s, model %s, chat %s", config.DATA, config.MODEL, "Signal" if signalc.on() else "through the assistant")
    enrich.later()
    process.worker()


if __name__ == "__main__":
    main()
