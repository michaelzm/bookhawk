"""BookHawk for Hermes Agent: the owner's bookshelf in the chat.

  /books start [place]   photo session; photos go straight to BookHawk, the model never sees them
  /books done | cancel   read the photos | throw them away
  /books file | csv      the whole library as one HTML (or CSV) file in the chat
  /books more            next "which book is this?" pictures
  /books [words]         status, or a quick search without the model
  replies                quoting one of BookHawk's messages about a book corrects that book, in plain words
Tool "books": search by words or meaning, details, statistics, add, correct, rate, lend, wishlist, undo, send the file.

BookHawk keeps all state, so restarting Hermes loses nothing. The hook runs before Hermes' own access check, so it only
reacts to direct messages from allowed users.
"""
from __future__ import annotations

import asyncio, json, logging, os, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path

log = logging.getLogger("hermes_plugins.bookhawk")
CFG = {"url": "http://127.0.0.1:8101", "token": "", "lang": "en", "pause": ""}
IMG = (".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif")
GERMAN = {"buchan": "start", "buchaus": "done", "buchabbruch": "cancel", "buchmehr": "more", "buchliste": "file"}
WORDS = {"start": "start", "on": "start", "an": "start", "done": "done", "stop": "done", "finish": "done", "aus": "done", "fertig": "done", "cancel": "cancel",
         "abbruch": "cancel", "more": "more", "mehr": "more", "file": "file", "html": "file", "liste": "file", "send": "file", "csv": "csv", "undo": "undo"}
_state = {"at": 0.0, "open": False}

DE = {
    "down": "⚠️ BookHawk ist gerade nicht erreichbar ({e}).", "photo": "⚠️ Ein Foto konnte ich nicht übernehmen, bitte noch einmal schicken.",
    "status": "📚 {books} Bücher, {unsure} unklar.{open}{failed}\n/buchan Fotos aufnehmen · /buchliste als Datei · /buchmehr offene Fragen",
    "failed": "\n⚠️ {n} Foto(s) konnte ich noch nicht lesen, /buchaus versucht es noch einmal.", "busy": " Ich lese gerade Fotos.",
    "open": " Bücher-Modus läuft, {n} Foto(s) bisher.", "none": "Nichts gefunden zu „{q}“.", "hits": "📚 {n} Treffer zu „{q}“:", "undo": "↩️ Zurückgenommen: {b}", "undo0": "Nichts zum Zurücknehmen.",
    "sent": "", "file": "📚 Deine Bibliothek: {n} Bücher", "empty": "Die Bibliothek ist noch leer.",
}
EN = {
    "down": "⚠️ BookHawk cannot be reached right now ({e}).", "photo": "⚠️ I could not take over one photo, please send it again.",
    "status": "📚 {books} books, {unsure} unclear.{open}{failed}\n/books start take photos · /books file as a file · /books more open questions",
    "failed": "\n⚠️ {n} photo(s) could not be read yet, /books done tries again.", "busy": " I am reading photos right now.",
    "open": " Books mode is on, {n} photo(s) so far.", "none": "Nothing found for “{q}”.", "hits": "📚 {n} hits for “{q}”:", "undo": "↩️ Undone: {b}", "undo0": "Nothing to undo.",
    "sent": "", "file": "📚 Your library: {n} books", "empty": "The library is still empty.",
}


def t(key: str, **kw) -> str:
    return (DE if CFG["lang"] == "de" else EN)[key].format(**kw)


# ------------------------------------------------------------------------------------------------ BookHawk's API
def api(path: str, body=None, timeout: float = 30, raw: bool = False):
    """GET, or POST if there is a body (bytes: a photo, else JSON)."""
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    head = {"Content-Type": "application/octet-stream" if isinstance(body, bytes) else "application/json"}
    if CFG["token"]:
        head["Authorization"] = f"Bearer {CFG['token']}"
    try:
        with urllib.request.urlopen(urllib.request.Request(CFG["url"] + path, data, head), timeout=timeout) as r:
            return (r.read(), r.headers.get_filename()) if raw else json.load(r)
    except urllib.error.HTTPError as e:
        if e.code in (400, 404):
            try:
                return json.load(e)
            except ValueError:
                pass
        raise


async def aapi(*a, **kw):
    return await asyncio.to_thread(api, *a, **kw)


def _file(fmt: str) -> str:
    """BookHawk sends the file itself if it has a chat; otherwise it is saved here and Hermes sends it."""
    r = api("/api/send", {"format": fmt}, timeout=240)
    if r.get("error"):
        return r.get("reply") or t("empty")
    if r.get("sent"):
        return t("sent")
    data, name = api(r["download"], timeout=120, raw=True)
    folder = Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes") / "cache" / "documents"
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / Path(name or f"library.{fmt}").name
    f.write_bytes(data)
    return f"{t('file', n=r['books'])}\nMEDIA:{f}"


# ------------------------------------------------------------------------------------------------ commands
def _action(words: list[str]) -> str | None:
    """The first word is a command only if it stands alone ("/books On Writing" is a search); a place may follow "start"."""
    if not words:
        return "status"
    first = words[0].lower()
    return WORDS.get(first) if len(words) == 1 or first == "start" else None


def command(args: str) -> str:
    """/books ...: answered here, the model is not involved."""
    words = (args or "").split()
    act = _action(words)
    try:
        if act in ("start", "done", "cancel"):
            r = api({"start": "/api/session/start", "done": "/api/session/finish", "cancel": "/api/session/cancel"}[act], {"place": " ".join(words[1:])} if act == "start" else {})
            _state.update(at=time.time(), open=act == "start")
            return r.get("reply") or str(r.get("error"))
        if act == "more":
            r = api("/api/questions/next", {}, timeout=300)
            return r.get("reply") or "\n\n".join(q["text"] for q in r.get("questions") or [])
        if act in ("file", "csv"):
            return _file("csv" if act == "csv" else "html")
        if act == "undo":
            r = api("/api/undo", {})
            return t("undo0") if r.get("error") else t("undo", b=(r.get("book") or {}).get("title") or r["undone"])
        if act == "status":
            s = api("/api/state", timeout=8)
            now = (t("open", n=s["open"]["photos"]) if s.get("open") else "") + (t("busy") if s.get("processing") or s.get("queued") else "")
            return t("status", books=s["books"], unsure=s["unsure"], open=now, failed=t("failed", n=s["failed_photos"]) if s.get("failed_photos") else "")
        q = " ".join(words)
        r = api("/api/search?" + urllib.parse.urlencode({"q": q, "limit": 15}))
        if not r.get("books"):
            return t("none", q=q)
        return "\n".join([t("hits", n=r["hits"], q=q)] + [f"• {b['title']}" + (f" ({b['author']})" if b.get("author") else "") for b in r["books"]])
    except Exception as e:  # noqa: BLE001 - a command must always answer
        log.warning("bookhawk: /books %s: %s: %s", act, type(e).__name__, e)
        return t("down", e=type(e).__name__)


# ------------------------------------------------------------------------------------------------ photos and quoted replies
def _owners() -> set[str]:
    return {x.strip() for k, v in os.environ.items() if k.endswith("_ALLOWED_USERS") for x in v.split(",") if x.strip() and x.strip() != "*"}


def _allowed(gateway, src) -> bool:
    check = getattr(gateway, "_is_user_authorized", None)
    try:
        if check is not None and check(src) is True:
            return True
    except Exception:  # noqa: BLE001 - another Hermes version: the allow list decides
        pass
    return bool({src.user_id, getattr(src, "user_id_alt", None)} & _owners())


async def _say(gateway, ev, text: str) -> None:
    try:
        await gateway.adapters[ev.source.platform].send(ev.source.chat_id, text)
    except Exception as e:  # noqa: BLE001
        log.warning("bookhawk: reply failed: %s", e)


async def _react(gateway, ev, emoji: str) -> None:
    try:
        a = gateway.adapters[ev.source.platform]
        if hasattr(a, "send_reaction") and (target := a._extract_reaction_target(ev)):
            await a.send_reaction(ev.source.chat_id, emoji, *target)
    except Exception:  # noqa: BLE001 - only decoration
        pass


async def _session_open() -> bool:
    if time.time() - _state["at"] > 3:
        try:
            _state["open"] = bool((await aapi("/api/state", timeout=4)).get("open"))
        except Exception:  # noqa: BLE001 - BookHawk is down: behave as if it did not exist
            _state["open"] = False
        _state["at"] = time.time()
    return _state["open"]


def _command_word(text: str) -> tuple[str, str] | None:
    """'/buchan Wohnzimmer' -> ("start", "Wohnzimmer")"""
    w = text.split()
    if not w or not w[0].startswith("/"):
        return None
    first = w[0][1:].lower()
    if CFG["lang"] == "de" and first in GERMAN:
        return GERMAN[first], " ".join(w[1:])
    if first == "books" and (act := _action(w[1:])):
        return act, " ".join(w[2:])
    return None


async def _paused() -> bool:
    """The chat is handed over to somebody else (e.g. a coding agent that is steered over the same chat)."""
    if not CFG["pause"]:
        return False
    def ask():
        with urllib.request.urlopen(CFG["pause"], timeout=2) as r:
            return bool(json.load(r).get("active"))
    try:
        return await asyncio.to_thread(ask)
    except Exception:  # noqa: BLE001
        return False


async def on_message(event=None, gateway=None, **_):
    """Before Hermes looks at a message: shelf photos and answers about books never reach the model."""
    ev = event
    try:
        src = getattr(ev, "source", None)
        if src is None or getattr(src, "chat_type", "dm") != "dm":
            return None
        text = (ev.text or "").strip()
        urls = list(ev.media_urls or [])
        photos = [p for p, m in zip(urls, list(ev.media_types or []) + [""] * len(urls)) if Path(p).suffix.lower() in IMG or str(m).startswith("image/")]

        ref = str(getattr(ev, "reply_to_message_id", "") or "")
        cmd = _command_word(text)
        if not (ref or photos) or (text.startswith("/") and not cmd) or not _allowed(gateway, src) or await _paused():
            return None
        if ref and text and not photos and not text.startswith("/"):
            q = "/api/question/" + urllib.parse.quote(ref, safe="")
            try:
                ours = "book" in await aapi(q, timeout=4)
            except Exception:  # noqa: BLE001
                ours = False
            if not ours:
                return None
            try:
                r = await aapi(q, {"text": text}, timeout=150)
                answer = r.get("reply") or t("down", e=r.get("error"))
            except Exception as e:  # noqa: BLE001
                answer = t("down", e=type(e).__name__)
            await _react(gateway, ev, "✅" if answer[:1] in "✅🗑👌" else "⚠️")
            await _say(gateway, ev, answer)
            return {"action": "skip", "reason": "bookhawk: answer about a book"}

        if not photos:
            return None                                        # commands are registered, the rest is normal chat
        if cmd and cmd[0] == "start":
            await _say(gateway, ev, await asyncio.to_thread(command, f"start {cmd[1]}"))
        elif not await _session_open():
            return None                                        # a photo outside a session is for the assistant
        failed = 0
        for p in photos:
            try:
                r = await aapi("/api/photo", await asyncio.to_thread(Path(p).read_bytes), timeout=120)
                failed += bool(r.get("error"))
            except Exception as e:  # noqa: BLE001
                log.warning("bookhawk: photo: %s: %s", type(e).__name__, e)
                failed += 1
        if failed:
            await _say(gateway, ev, t("photo"))
        else:
            await _react(gateway, ev, "📚")
        if cmd and cmd[0] == "done":
            await _say(gateway, ev, await asyncio.to_thread(command, "done"))
        return {"action": "skip", "reason": "bookhawk: photo"}
    except Exception as e:  # noqa: BLE001 - never break the chat
        log.warning("bookhawk hook: %s: %s", type(e).__name__, e)
        return None


# ------------------------------------------------------------------------------------------------ the tool
SCHEMA = {
    "name": "books",
    "description": (
        "The user's own books (BookHawk): a library read from photos of their shelves and checked against library catalogues. Use it whenever they ask whether they own a "
        "book, what is on their shelves, what to read next, or want to record something about a book (read, rating, note, lent, wishlist, correction). "
        "This is the only current record: call it even if your memory, an earlier chat or an old list or file already seems to hold the answer, those are out of date.\n"
        "Say only what the tool returns; nothing found means not recorded, which is not the same as not owned.\n"
        "Actions: search (query: author, title, series, topic; every word must match, typos are fine; or mode=meaning for wishes like 'something light set in Scotland'), "
        "details (id), stats, unsure (spines nobody could read yet), ask (send the user pictures of unclear spines), "
        "add (title, author; wish=true puts it on the wishlist), update (id plus the fields to change: title/author = correction, looked up in catalogues; read_state, my_rating, my_note, "
        "lent_to, place, copies; an empty string clears a field), remove (id), undo (takes back the last change), "
        "send_file (sends the whole library into the chat as one HTML file for reading without the home network; format=csv for a spreadsheet), "
        "start_photos / finish_photos (photo session for new shelves).\n"
        "Search first to get the id. Change or remove only what the user asked for, one book per call."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["search", "details", "stats", "unsure", "ask", "add", "update", "remove", "undo", "send_file", "start_photos", "finish_photos"]},
            "query": {"type": "string", "description": "for search"},
            "mode": {"type": "string", "enum": ["words", "meaning"], "description": "for search, default words"},
            "scope": {"type": "string", "enum": ["owned", "wish", "lent", "unsure"], "description": "for search, default owned"},
            "sort": {"type": "string", "enum": ["author", "title", "rating", "year", "new"], "description": "for search"},
            "read": {"type": "string", "enum": ["unread", "reading", "read", "stopped"], "description": "for search: only books in this state"},
            "category": {"type": "string", "description": "for search: a category named by stats"},
            "limit": {"type": "integer", "description": "for search, default 25"},
            "id": {"type": "integer", "description": "book id from search"},
            "title": {"type": "string"},
            "author": {"type": "string"},
            "read_state": {"type": "string", "enum": ["unread", "reading", "read", "stopped", ""]},
            "read_on": {"type": "string", "description": "2026-12-24"},
            "my_rating": {"type": "integer", "minimum": 0, "maximum": 5, "description": "the user's stars, 0 clears"},
            "my_note": {"type": "string"},
            "lent_to": {"type": "string", "description": "who has it; empty string = it is back"},
            "place": {"type": "string", "description": "room or shelf"},
            "copies": {"type": "integer"},
            "wish": {"type": "boolean"},
            "format": {"type": "string", "enum": ["html", "csv"], "description": "for send_file"},
        },
        "required": ["action"],
    },
}
FIELDS = ("title", "author", "read_state", "read_on", "my_rating", "my_note", "lent_to", "place", "copies", "wish")


def _run(a: dict) -> dict:
    act = a.get("action") or "search"
    if act == "search":
        q = {k: a[k] for k in ("mode", "scope", "sort", "read", "category") if a.get(k)}
        return api("/api/search?" + urllib.parse.urlencode({"q": a.get("query") or a.get("title") or a.get("author") or "", "limit": a.get("limit") or 25, **q}), timeout=45)
    if act in ("stats", "unsure"):
        return api(f"/api/{act}")
    if act == "undo":
        return api("/api/undo", {})
    if act == "ask":
        return api("/api/questions/next", {}, timeout=300)
    if act == "add":
        return api("/api/books", {k: a[k] for k in FIELDS if a.get(k) not in (None, "")}, timeout=120)
    if act == "start_photos":
        return {"message_for_the_user": command(f"start {a.get('place') or ''}")}
    if act == "finish_photos":
        return {"message_for_the_user": command("done")}
    if act == "send_file":
        out = _file("csv" if a.get("format") == "csv" else "html")
        if "MEDIA:" in out:
            return {"ready": True, "say": "Put this line unchanged into your answer, it attaches the file", "line": out.splitlines()[-1]}
        return {"sent": not out, **({"message": out} if out else {"note": "The file is already in the chat; just say so briefly."})}
    if not a.get("id"):
        return {"error": "id is missing: search first"}
    path = f"/api/book/{int(a['id'])}"
    if act == "details":
        return api(path)
    if act == "remove":
        return api(path, {"remove": True})
    d = {k: a[k] for k in FIELDS if k in a and a[k] is not None}
    if d.get("my_rating") == 0:
        d["my_rating"] = ""
    return api(path, d, timeout=120)


def books(args: dict, **_) -> str:
    try:
        return json.dumps(_run(args or {}), ensure_ascii=False)
    except Exception as e:  # noqa: BLE001
        log.warning("bookhawk tool: %s: %s", type(e).__name__, e)
        return json.dumps({"error": f"BookHawk cannot be reached ({type(e).__name__})"})


def register(ctx):
    get = getattr(ctx, "get_config", lambda k, d=None: d)
    CFG.update(url=str(os.environ.get("BOOKHAWK_API") or get("api_url", CFG["url"]) or CFG["url"]).rstrip("/"), token=str(os.environ.get("BOOKHAWK_API_TOKEN") or get("api_token", "") or ""),
               lang=str(os.environ.get("BOOKHAWK_LANG") or get("language", "en") or "en")[:2], pause=str(get("pause_url", "") or ""))
    ctx.register_hook("pre_gateway_dispatch", on_message)
    ctx.register_tool(name="books", toolset="bookhawk", schema=SCHEMA, handler=books, emoji="📚", description=SCHEMA["description"])
    ctx.register_command("books", command, description="Your bookshelf: start, done, cancel, more, file, csv, undo, or words to search", args_hint="[start|done|file|...]")
    if CFG["lang"] == "de":
        text = {"start": "Bücher-Fotos aufnehmen", "done": "Bücher-Fotos fertig, jetzt lesen", "cancel": "Bücher-Fotos verwerfen", "more": "Nächste unklare Bücher", "file": "Bibliothek als HTML-Datei"}
        for name, act in GERMAN.items():
            # only "start" may run beside a turn: the others would overtake photos that are still on their way
            ctx.register_command(name, lambda args="", act=act: command(f"start {args}" if act == "start" else act), description=text[act], args_hint="[Ort]" if act == "start" else "",
                                 **({"busy_policy": "dispatch"} if act == "start" else {}))
    for md in sorted((Path(__file__).parent / "skills").glob("*/SKILL.md")):
        ctx.register_skill(md.parent.name, md)
