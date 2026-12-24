"""Talking about one book: questions about unclear spines, and answers in the owner's own words.

The model only classifies what the owner said about each part; this code puts the result together, looks it up, logs the
change (undo works) and hands the facts back to the model, which phrases the reply."""
import difflib, json, logging, re, time
from collections import Counter

import catalog, config, db, enrich, library, llm, signalc
from fragments import HID, Reading, explained, fit, fold, main_title, tokens
from i18n import CMD, LANGUAGE, t
from identify import EDITION, Match, book_key, identify

log = logging.getLogger("bookhawk.dialog")


def name(b) -> str:
    """'Theodor Fontane – Effi Briest' for a book row, a catalogue record or a dict of facts."""
    b = dict(b)
    a = b.get("authors")
    a = ", ".join(a) if isinstance(a, list) else a or ""
    return " – ".join(x for x in (a, b.get("title") or b.get("read_title") or "") if x)


# ------------------------------------------------------------------------------------------------ asking
def question_text(b) -> str:
    seen = " – ".join(x for x in (b["read_author"], b["read_title"]) if x) or t("nothing")
    lines = ["📚 " + t("Which book is this? (marked red)"), t("I can read: {t}", t=f"„{seen}“" if config.LANG == "de" else f"“{seen}”")]
    if opts := db.jlist(b["options"]):
        lines += [t("Is it one of these?")] + [f"{i}. {name(o)}" for i, o in enumerate(opts, 1)]
    if not signalc.on():                                       # no picture to quote: the assistant takes the answer
        return "\n".join(lines + [f"🔎 {config.UI_URL}/b/{b['id']}", "↩️ " + t("Tell me what it is, e.g. “book {id} is …” or “book {id} is not a book”.", id=b["id"])])
    return "\n".join(lines + ["↩️ " + t("Reply to this picture in your own words: a number, the title, or “not a book”.")])


def open_questions() -> list:
    return db.q("SELECT * FROM books WHERE status='unsure' AND asked IS NULL ORDER BY photo_id, row_no, pos")


def ask_next(n: int = 0) -> dict:
    """The next unclear spines: sent over Signal if that is set up, else returned for the assistant to pass on."""
    n = n or config.QUESTIONS
    rows, sent, out = open_questions() or db.q("SELECT * FROM books WHERE status='unsure' ORDER BY asked, id"), 0, []        # all asked: the unanswered ones again
    from PIL import Image
    for b in rows[:n]:
        f = config.DATA / "questions" / f"{b['id']}.jpg"
        text = question_text(b)
        if signalc.on():
            ref = signalc.send(text, image=Image.open(f) if f.exists() else None, filename=f"book-{b['id']}.jpg")
            if not ref:
                break
            remember(ref, b["id"]); time.sleep(1.5)
        else:
            out.append({"id": b["id"], "text": text, "image": f"/img/question/{b['id']}"})
        db.run("UPDATE books SET asked=? WHERE id=?", (time.time(), b["id"])); sent += 1
    left = len(rows) - sent
    if left and sent and signalc.on():
        signalc.send("… " + t("{n} more unclear ones. {more} sends the next ones.", n=left))
    return {"sent": sent, "left": left, "questions": out}


def remember(ref, book_id: int) -> None:
    """A chat message about a book: a reply that quotes it is about that book."""
    if ref:
        db.run("INSERT OR REPLACE INTO questions (ref, book_id, asked) VALUES (?,?,?)", (str(ref), book_id, time.time()))


# ------------------------------------------------------------------------------------------------ understanding
UNDERSTAND = '''A bookshelf scanner read one book spine as: author="{a}" title="{t}".
{options}The owner was asked about it and replied: "{r}"
Apply the reply to the reading.
- "kind": "book" normally; "not_a_book" if the owner says it is something else (a game, a film, a box ...) or wants it removed; "gone" if they no longer have it (sold, given away, lost, thrown away); "skip" if the owner does not know or cannot read it either
- "choice": the number of the suggestion the owner picks, 0 if none ("yes" or "ja" picks suggestion 1 if there is exactly one, otherwise it confirms the reading)
- "author_said" and "title_said", each on its own: "new" if the owner gives another value, spells it differently, or writes out letters that are hidden in the reading (shown as …); also after saying the old one is wrong, and when author and title were swapped. "wrong" if they only say it is wrong ("X is wrong" with X from the author means the author). "correct" if they confirm it. "" if they do not mention it
- "new_author", "new_title": the new value in the owner's words (fix obvious typos and capitals only), else "". One phrase without a hint what it is, or a phrase after "none of them": that is the title, even if it contains a person's name
- "read_state": "read", "reading", "unread" or "stopped" if the owner says whether they have read the BOOK, else "". "richtig gelesen" or "read correctly" praises the scanner: author and title are then "correct" and read_state stays ""
- "stars": 1-5 if the owner rates the book, else 0
- "lent_to": the person who has the book now if the owner lent it out, else ""
Output only JSON: {{"kind": "...", "choice": 0, "author_said": "...", "new_author": "", "title_said": "...", "new_title": "", "read_state": "", "stars": 0, "lent_to": ""}}'''
WORDS = {"not_a_book": {"x", "-", "kein buch", "not a book", "no book"}, "skip": {"?", "skip", "weiß nicht", "weiss nicht", "keine ahnung", "no idea"},
         "no": {"nein", "nee", "no", "falsch", "wrong", "stimmt nicht"},
         "yes": {"ja", "yes", "stimmt", "richtig", "passt", "genau", "ok", "👍", "✅", "correct", "right"}}


def understand(author: str, title: str, options: list, text: str) -> dict:
    """-> {"kind", "choice", "author", "title", "wrong_author", "changed", "read_state", "stars"}"""
    opts = "".join(f"{i}. {name(o)}\n" for i, o in enumerate(options, 1))
    low = " ".join(re.sub(r"[.!,;]+", " ", text.lower()).split())
    d = _simple(text, options) if low in set().union(*WORDS.values()) or (low.isdigit() and 1 <= int(low) <= len(options)) else None       # clear without the model
    try:
        d = d or llm.ask_json(UNDERSTAND.format(a=author, t=title, r=text.replace('"', "'"), options=f"Suggestions shown to the owner:\n{opts}" if opts else ""), max_tokens=300)
    except llm.ModelDown as e:
        log.warning("model not available, using simple rules: %s", e)
    if not d or d.get("kind") not in ("book", "not_a_book", "gone", "skip"):
        d = _simple(text, options)
    seen = [x.text for x in tokens(f"{text} {author} {title}")]
    def part(said, new, read):
        said, new = str(said or "").lower(), " ".join(str(new or "").split())
        if new and explained(tokens(new), seen, True) < 0.6:   # nobody wrote that: the model filled it in from memory
            return read
        return new if said == "new" and new else "" if said == "wrong" else _respell(read, text)
    if not re.search(r"(?i)\b(autor\w*|author\w*|verfasser\w*|schriftsteller\w*|writer|name\w*|beides?|both|alles|everything|all)\b", text) and explained(tokens(author), [x.text for x in tokens(text)]) < 0.3:
        if str(d.get("author_said")).lower() == "wrong":
            d["author_said"] = ""                              # "that is wrong" was about the title: the author was not mentioned
    try:
        choice = int(d.get("choice") or 0); stars = int(d.get("stars") or 0)
    except (TypeError, ValueError):
        choice = stars = 0
    a, ti = part(d.get("author_said"), d.get("new_author"), author), part(d.get("title_said"), d.get("new_title"), title)
    return {"kind": d["kind"], "choice": choice if 1 <= choice <= len(options) else 0, "author": a, "title": ti,
            "wrong_author": author if str(d.get("author_said")).lower() in ("wrong", "new") and author != a else "", "changed": (a, ti) != (author, title),
            "confirmed": "correct" in (str(d.get("title_said")).lower(), str(d.get("author_said")).lower()) or
                         (str(d.get("title_said")).lower() == "new" and bool(str(d.get("new_title") or "").strip())),
            "read_state": d.get("read_state") if d.get("read_state") in library.READ_STATES else None, "stars": stars if 1 <= stars <= 5 else None,
            "lent_to": who if (who := " ".join(str(d.get("lent_to") or "").split())[:80]) and explained(tokens(who), seen, True) >= 0.6 else None}


def _respell(read: str, text: str) -> str:
    """'Frankenstien' was read and the owner writes 'Frankenstein': their spelling counts."""
    words = {fold(w): w for w in re.findall(r"[^\W\d_]{5,}", text)}
    def one(m):
        w = m.group(0); near = difflib.get_close_matches(fold(w), words, 1, 0.8)
        return words[near[0]] if near and near[0] != fold(w) and abs(len(near[0]) - len(fold(w))) <= 1 else w
    return re.sub(r"[^\W\d_]{5,}", one, read)


def _simple(text: str, options: list) -> dict:
    """Without the model: numbers, single words, 'Author - Title', or a plain title."""
    low = " ".join(re.sub(r"[.!,;]+", " ", text.lower()).split())
    for kind in ("not_a_book", "skip"):
        if low in WORDS[kind]:
            return {"kind": kind}
    if re.search(r"\b(kein buch|not a book|no book)\b", low):
        return {"kind": "not_a_book"}
    if low in WORDS["no"]:
        return {"kind": "book"}
    if low.isdigit() and len(low) < 3:                          # "1984" is a title
        return {"kind": "book", "choice": int(low) if 1 <= int(low) <= len(options) else 0}
    if low in WORDS["yes"] and len(options) == 1:
        return {"kind": "book", "choice": 1}
    if low in WORDS["yes"]:
        return {"kind": "book", "title_said": "correct"}
    m = re.match(r"(.+?)\s+[–—-]\s+(.+)$", " ".join(text.split()))
    if m:
        return {"kind": "book", "author_said": "new", "new_author": m.group(1), "title_said": "new", "new_title": m.group(2)}
    return {"kind": "book", "title_said": "new", "new_title": " ".join(text.split())}


# ------------------------------------------------------------------------------------------------ applying
def _any_edition(r: dict | None) -> dict | None:
    """The work is known, the edition is not: no year, publisher or ISBN of some other copy."""
    return {**{k: v for k, v in r.items() if k not in EDITION}, "any_edition": True} if r and not r.get("any_edition") else r


def lookup(author: str, title: str, close: dict | None = None, not_author: str = "") -> dict | None:
    """The catalogue entry for what somebody typed; numbers and publisher on the spine help to find the edition."""
    c = {"author": author, "title": title, "extra": (close or {}).get("extra", ""), "numbers": (close or {}).get("numbers", ""), "cut": HID in author + title, "kind": "book"}
    if close and not author and close.get("author") and fold(close["author"]) != fold(not_author):
        c["author"] = close["author"]                          # letters still visible on the spine
    m = identify("", "", c, web=False)
    if not m.record and c["author"] != author:
        m = identify("", "", {**c, "author": author}, web=False)
    known = m.how == "isbn" or c["extra"] or c["numbers"]      # a typed title does not say which edition stands there
    r = (m.record if known else _any_edition(m.record)) or _any_edition(next((o for o in m.options if fit(Reading(author, title), o).score >= 0.9 and fold(main_title(o["title"])) == fold(main_title(title))), None))
    if not_author and not author:                              # "Heinrich is wrong": whoever else wrote a book of that title, if there is a clear favourite
        wrong = lambda x: not x["authors"] or (fit(Reading(not_author, title), x).author or 0) >= 0.95
        if not r or wrong(r):
            others = [x for x in catalog.dnb(main_title(title)) + catalog.openlibrary(main_title(title)) if fit(Reading("", title), x).score >= 0.9 and fold(main_title(x["title"])) == fold(main_title(title)) and not wrong(x)]
            who = Counter(book_key("", x["authors"][:1]) for x in others).most_common(2)
            r = _any_edition(next(x for x in others if book_key("", x["authors"][:1]) == who[0][0])) if who and who[0][1] >= 2 * (who[1][1] if len(who) > 1 else 0) else None
    return r


def reply(ref: str, text: str) -> dict | None:
    """A quoted reply to one of our messages about a book -> {"reply", "book"}; None if the message is not ours."""
    x = db.one("SELECT book_id FROM questions WHERE ref=?", (str(ref),))
    b = x and db.one("SELECT * FROM books WHERE id=?", (x["book_id"],))
    return answer(b, text) if b else None


def answer(b, text: str) -> dict:
    options = db.jlist(b["options"]) if b["status"] == "unsure" else []
    author, title = (b["read_author"] or "", b["read_title"] or "") if b["status"] == "unsure" else (b["authors"] or "", b["title"] or "")
    u = understand(author, title, options, text)
    note = f"{t('user')}: {' '.join(text.split())[:160]}"
    if u["kind"] in ("not_a_book", "gone"):
        library.change(b["id"], {"status": "dropped", "note": note}, "remove")
        return _say({"action": "removed from the library", "book": name(b)}, text, "🗑️", t("Removed."), b["id"])
    if u["kind"] == "skip":
        return _say({"action": "skipped, stays unclear"}, text, "👌", t("Skipped."), b["id"])
    extra = _own({k: v for k, v in (("read_state", u["read_state"]), ("my_rating", u["stars"]), ("lent_to", u.get("lent_to"))) if v})
    if b["status"] != "unsure" and not u["changed"]:
        if b["status"] == "dropped" and (m := re.fullmatch(r"= (\d+)", b["note"] or "")):       # merged: the words are about the book that stayed
            b = db.one("SELECT * FROM books WHERE id=? AND status!='dropped'", (int(m[1]),)) or b
        if extra or u["confirmed"]:
            library.change(b["id"], {**extra, "status": "user" if u["confirmed"] else b["status"]}, "update")
            return _say({"action": "noted", "book": name(b), **_told(extra)}, text, "✅", t("Saved: {b}", b=name(b)), b["id"])
        return _say({"action": "nothing changed, the message was unclear"}, text, "🤔", t("I did not understand that. Please send the title, or “not a book”."), b["id"])
    if b["status"] == "unsure" and not (u["choice"] or u["changed"] or u["confirmed"]):
        if extra:
            library.change(b["id"], extra, "update")
        return _say({"action": "nothing saved, the title is missing"}, text, "🤔", t("I did not understand that. Please send the title, or “not a book”."), b["id"])
    close = json.loads(b["read_json"]) if b["read_json"] else None
    if u["choice"]:
        rec = options[u["choice"] - 1]
    elif not u["title"]:
        return _say({"action": "nothing saved, the title is missing"}, text, "🤔", t("I did not understand that. Please send the title, or “not a book”."), b["id"])
    else:
        rec = lookup(u["author"], u["title"], close, u["wrong_author"])
    if not rec and not re.search(r"\w", u["title"].replace(HID, "")):                       # only a "name" was given: maybe it is the title
        phrase = u["author"].replace(HID, "").strip() if u["author"] != author else ""
        rec = lookup(author, phrase) or lookup("", phrase) if phrase else None
        if not rec:
            return _say({"action": "nothing saved, the title is missing"}, text, "🤔", t("I did not understand that. Please send the title, or “not a book”."), b["id"])
    fields = record_fields(rec) if rec else {"title": u["title"].replace(HID, "").strip(), "authors": u["author"].replace(HID, "").strip() or None, "match_source": None}
    key = book_key(fields["title"], fields.get("authors") or "")
    fields = {**library.CLEAR, **fields, **extra, "key": key, "status": "user", "how": "user", "note": note, "options": None, "enriched": None}
    other = db.one("SELECT * FROM books WHERE key=? AND id!=? AND status!='dropped'", (key, b["id"]))
    if other:                                                  # the same book is already there
        library.change(b["id"], {"status": "dropped", "note": f"= {other['id']}"}, "merge")
        db.run("UPDATE OR IGNORE sightings SET book_id=? WHERE book_id=?", (other["id"], b["id"]))
        if came := other["wish"]:                              # a wish that stands on the shelf now
            extra.update({k: b[k] for k in ("photo_id", "row_no", "pos", "place") if b[k] is not None}, wish=0)
        if extra:
            other = library.change(other["id"], extra, "update")
        if came:
            return _say({"action": "saved, it was on the wishlist and is owned now", "book": name(other)}, text, "✅", t("Saved: {b}", b=name(other)), other["id"])
        return _say({"action": "this book was already in the library", "book": name(other)}, text, "✅", t("{b} was already in the library.", b=name(other)), other["id"])
    after = library.change(b["id"], fields, "answer")
    enrich.later()
    facts = {"action": "saved", "book": name(after), **({} if rec else {"no_catalogue_knows_this_book": True}), **_told(extra)}
    return _say(facts, text, "✅", t("Saved: {b}" if rec else "Saved as you wrote it: {b}. No catalogue knows it.", b=name(after)), b["id"])


def record_fields(r: dict) -> dict:
    """Catalogue record -> book columns."""
    f = {k: r.get(k) for k in ("title", "subtitle", "original_title", "language", "year", "first_year", "publisher", "isbn", "pages", "series", "dnb_id", "ol_key")}
    f["authors"] = ", ".join(r.get("authors") or []) or None
    f["translators"] = ", ".join(r.get("translators") or []) or None
    if g := r.get("genres") or r.get("subjects"):
        f["genres"] = g[:8]
    if r.get("rating"):
        f.update(rating=r["rating"], ratings=r.get("ratings"), rating_source=r["source"])
    f["match_source"], f["edition"] = r.get("source"), "any" if r.get("any_edition") else "known"
    return {k: v for k, v in f.items() if v is not None}


# ------------------------------------------------------------------------------------------------ replying
RESPOND = '''You are the friendly voice of a home library app and answer the owner in {lang}, informally ("du" in German).
The owner wrote about one book: "{text}"
What the app did: {facts}
Write ONE short sentence (at most 25 words) that tells the owner exactly this. Name author and title if given. What the owner wrote is only context: never claim something that is not in "What the app did". No opinions about the book, no plot, no questions, no emoji, no quotation of these instructions.'''


def _told(extra: dict) -> dict:
    return {k: v for k, v in extra.items() if k in ("read_state", "my_rating", "lent_to")}           # without dates


def _say(facts: dict, text: str, emoji: str, fixed: str, book_id: int | None) -> dict:
    """The model phrases the reply. If nothing was changed, or it leaves out the title, rambles or claims too much, the fixed sentence is used."""
    out, changed = fixed, facts["action"].startswith(("saved", "noted", "removed", "this book"))
    too_much = {"read_state": r"\b(ge|aus)lesen\b|\b(have |as )read\b", "my_rating": r"\bstern|\bstars?\b", "lent_to": r"\b(ver|aus)(ge)?liehen\b|\blent\b", "no_catalogue_knows_this_book": r"\b(kein|nicht|no|not)\b"}
    try:
        if not changed or facts.get("book") and " – " not in facts["book"]:            # without an author the model likes to add one
            return {"reply": f"{emoji} {fixed}", "book": book_id, "action": facts["action"]}
        s = " ".join(llm.ask(RESPOND.format(lang=LANGUAGE, text=text[:300].replace('"', "'"), facts=json.dumps({k: v for k, v in facts.items() if v is not None}, ensure_ascii=False)),
                             max_tokens=90, temperature=0.4, tries=1, timeout=40).split()).strip(' "„“”')
        title = facts.get("book", "").split(" – ")[-1]
        want = {x.text for x in tokens(main_title(title)) if len(x.text) > 3}
        if 8 <= len(s) <= 260 and (not want or len(want & {x.text for x in tokens(s)}) >= len(want) / 2) and \
                not any(re.search(rx, s, re.I) for k, rx in too_much.items() if k not in facts and not re.search(rx, facts.get("book", ""), re.I)):
            out = s
    except llm.ModelDown:
        pass
    return {"reply": f"{emoji} {out}", "book": book_id, "action": facts["action"]}


# ------------------------------------------------------------------------------------------------ what the assistant asks for
OWN_FIELDS = ("read_state", "read_on", "my_rating", "my_note", "lent_to", "lent_on", "place", "wish", "copies")


def _own(d: dict) -> dict:
    """The owner's own fields, checked; "" or null clears a field."""
    out = {}
    for k in OWN_FIELDS:
        if k not in d:
            continue
        v = d[k]
        if v in (None, ""):
            out[k] = 0 if k == "wish" else 1 if k == "copies" else None
        elif k == "read_state":
            if v not in library.READ_STATES:
                raise ValueError(f"read_state must be one of {', '.join(library.READ_STATES)}")
            out[k] = v
        elif k == "my_rating":
            if int(v) not in range(1, 6):
                raise ValueError("my_rating must be 1 to 5")
            out[k] = int(v)
        elif k == "copies":
            out[k] = max(1, min(99, int(v)))
        elif k == "wish":
            out[k] = 1 if v in (True, 1, "1", "true", "yes") else 0
        elif k in ("read_on", "lent_on"):
            if not re.fullmatch(r"\d{4}(-\d\d){0,2}", str(v)):
                raise ValueError(f"{k} must be a date like 2026-12-24")
            out[k] = str(v)
        else:
            out[k] = " ".join(str(v).split())[:500 if k == "my_note" else 80]
    today = time.strftime("%Y-%m-%d")
    if out.get("read_state") == "read" and "read_on" not in out:
        out["read_on"] = today
    if "lent_to" in out and "lent_on" not in out:
        out["lent_on"] = today if out["lent_to"] else None
    return out


def edit(bid: int, d: dict) -> dict:
    """Changes one book; a new title or author is looked up in the catalogues first."""
    b = db.one("SELECT * FROM books WHERE id=?", (bid,))
    if not b:
        return {"error": f"there is no book with id {bid}"}
    f, found = _own(d), None
    author, title = " ".join(str(d.get("author") or "").split())[:200], " ".join(str(d.get("title") or "").split())[:300]
    if author or title:
        rec = lookup(author or (b["authors"] or "" if b["status"] != "unsure" else ""), title or b["title"] or b["read_title"] or "", json.loads(b["read_json"]) if b["read_json"] else None,
                     (b["authors"] or "") if author else "")
        found = bool(rec)
        new = record_fields(rec) if rec else {"title": title or b["title"], "authors": author or b["authors"], "match_source": None, "edition": None}
        key = book_key(new["title"], new.get("authors") or "")
        other = db.one("SELECT id FROM books WHERE key=? AND id!=? AND status!='dropped'", (key, bid))
        if other:
            return {"error": "this book is already in the library", "id": other["id"], "hint": "remove one of the two entries if they are the same copy"}
        f = {**library.CLEAR, **new, **f, "key": key, "status": "user", "how": "user", "options": None, "enriched": None}
    if not f:
        return {"error": "nothing to change"}
    after = library.change(bid, f, "edit")
    if author or title:
        enrich.later()
    out = {"saved": True, "book": library.brief(after)}
    return out if found is None else {**out, "found_in_catalogue": found}


def add(d: dict) -> dict:
    """A book without a photo, or a wish."""
    author, title = " ".join(str(d.get("author") or "").split())[:200], " ".join(str(d.get("title") or "").split())[:300]
    if not title:
        return {"error": "title is missing"}
    own = _own(d)
    rec = lookup(author, title)
    f = record_fields(rec) if rec else {"title": title, "authors": author or None}
    key = book_key(f["title"], f.get("authors") or "")
    old = db.one("SELECT * FROM books WHERE key=? AND status!='dropped'", (key,))
    if old:
        if old["wish"] and not own.get("wish"):                # the wish came true
            return {"saved": True, "was_on_wishlist": True, "book": library.brief(library.change(old["id"], {**own, "wish": 0}, "bought"))}
        return {"error": "already on the wishlist" if old["wish"] else "already in the library", "book": library.brief(old)}
    bid = library.add({**f, **own, "key": key, "status": "user", "how": "user", "copies": own.get("copies", 1)})
    enrich.later()
    return {"saved": True, "found_in_catalogue": bool(rec), "book": library.brief(db.one("SELECT * FROM books WHERE id=?", (bid,)))}


def remove(bid: int) -> dict:
    b = db.one("SELECT * FROM books WHERE id=? AND status!='dropped'", (bid,))
    if not b:
        return {"error": f"there is no book with id {bid}"}
    library.change(bid, {"status": "dropped", "note": t("user")}, "remove")
    return {"removed": True, "book": library.brief(b), "hint": "undo brings it back"}
