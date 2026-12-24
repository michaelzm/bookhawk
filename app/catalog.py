"""Library catalogues and web search: German National Library (DNB), Open Library, SearXNG, optional private sources.

Every answer is cached in SQLite. A source that asks us to stop (403, 429, 503, bot check) is left alone for a while."""
import http.client, importlib.util, json, logging, re, threading, time, unicodedata, urllib.error, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import config, db
from fragments import LIGHT, HID, Tok, tokens

log = logging.getLogger("bookhawk.catalog")
GAP = {"openlibrary.org": 0.35 if config.CONTACT else 1.0, "covers.openlibrary.org": 0.35, "services.dnb.de": 0.25}
_last: dict[str, float] = {}
_slots: dict[str, threading.Semaphore] = {}
_guard = threading.Lock()
_blocked: dict[str, float] = {}


class Blocked(OSError):
    """The site wants a pause (rate limit, bot check). It gets one; nothing here works around it."""


class Offline(Exception):
    """Too many catalogue requests got lost: better try the photo again later."""


_mine = threading.local()
_fails: dict[str, int] = {}


def lost() -> int:
    """Requests of this thread that got no answer (network down, timeout, pause): "nothing found" may then be untrue."""
    return getattr(_mine, "lost", 0)


def _lost(e: Exception) -> None:
    if isinstance(e, OSError) and not (isinstance(e, urllib.error.HTTPError) and e.code in (400, 404, 410, 414)):
        _mine.lost = lost() + 1


def pause(host: str, seconds: float, why: str) -> Blocked:
    _blocked[host] = time.time() + seconds
    log.warning("%s: %s - paused for %d min", host, why, seconds // 60)
    return Blocked(f"{host}: {why}")


def fetch(url: str, ttl_days: float = 90, timeout: float = 25, binary: bool = False, cache: bool = True, gap: float | None = None, ok=None,
          opener=None, limit: int | None = None, rest: float = 1800):
    """`ok(bytes)` decides whether an answer may be kept: maintenance pages and empty results must not."""
    if cache and (hit := db.cache_get(url, ttl_days)) is not None:
        return hit if binary else (hit.decode("utf-8", "replace") if isinstance(hit, bytes) else hit)
    host = urllib.parse.urlparse(url).hostname or ""
    if time.time() < _blocked.get(host, 0):
        raise Blocked(host)
    with _guard:                                               # requests START at least `gap` apart, at most 3 are open at a time
        slot = _slots.setdefault(host, threading.Semaphore(3))
        start = max(time.time(), _last.get(host, 0) + (GAP.get(host, 0.2) if gap is None else gap))
        _last[host] = start
    time.sleep(max(0.0, start - time.time()))
    if time.time() < _blocked.get(host, 0):
        raise Blocked(host)
    with slot:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": config.USER_AGENT, "Accept-Language": f"{config.LANG},en;q=0.8"})
            with (opener or urllib.request.urlopen)(req, timeout=timeout) as r:
                body, status = r.read(limit), r.status
            _fails[host] = 0
        except urllib.error.HTTPError as e:
            if e.code in (403, 429, 503):
                raise pause(host, rest, f"HTTP {e.code}") from e
            raise
        except (OSError, http.client.HTTPException) as e:       # no connection, timeout, answer broken off
            _fails[host] = _fails.get(host, 0) + 1
            if _fails[host] >= 3:                              # one wait, not hundreds
                _fails[host] = 0
                raise pause(host, 300, type(e).__name__) from e
            raise OSError(f"{host}: {e!r}") from e
    if status == 202 or not body:
        raise pause(host, 3600, f"HTTP {status} without content")
    if cache and (ok is None or ok(body)):
        db.cache_put(url, body)
    return body if binary else body.decode("utf-8", "replace")


# ------------------------------------------------------------------------------------------------ DNB
M = "{http://www.loc.gov/MARC21/slim}"
LANGS = {"ger": "de", "eng": "en", "fre": "fr", "ita": "it", "spa": "es", "dut": "nl", "swe": "sv", "nor": "no", "dan": "da", "lat": "la",
         "tur": "tr", "pol": "pl", "rus": "ru", "por": "pt"}


def _clean(s: str) -> str:
    return unicodedata.normalize("NFC", " ".join((s or "").replace("\x98", "").replace("\x9c", "").split()))       # DNB sends "u" + dots


def person(s: str) -> str:
    """'Fontane, Theodor' -> 'Theodor Fontane'"""
    s = _clean(s).rstrip(",")
    if s.count(",") == 1:
        last, first = [x.strip() for x in s.split(",")]
        return f"{first} {last}".strip()
    return s


def dnb_query(cql: str, n: int = 10) -> list[dict]:
    if not config.USE_DNB:
        return []
    url = "https://services.dnb.de/sru/dnb?" + urllib.parse.urlencode(
        {"version": "1.1", "operation": "searchRetrieve", "query": cql, "recordSchema": "MARC21-xml", "maximumRecords": n})
    try:
        body = fetch(url, ok=_is_sru)
        if not _is_sru(body.encode()):
            raise OSError("not a search result")               # a maintenance page or an error message
        root = ET.fromstring(body)
    except (ET.ParseError, OSError) as e:
        log.debug("dnb %s: %s", cql, e)
        _lost(e if isinstance(e, OSError) else OSError("no XML"))
        return []
    return [x for r in root.iter(M + "record") if (x := _dnb_record(r))]


def _parts(title: str, parts: bool) -> tuple[str, str | None, str | None, str | None]:
    """'Randwelt 4. Im Paradies / [von A. B. ...]' -> ("Im Paradies", "Randwelt", "4", "A. B."): old records keep all of it in the title."""
    said_by = None
    if " / " in title:
        title, rest = title.split(" / ", 1)
        parts = True
        m = re.search(r"\[?\b(?:von|by) ([^\].;\[]{5,40}?)(?: \.\.\.)?[\].;]", rest + ";")
        if m and not re.search(r"(?i)übers|übertr|hrsg|ausgew|ill\b", rest[:m.start()]):
            said_by = m.group(1).strip()
    title = re.sub(r"^\.\.\. ", "", title)
    if parts and (m := re.match(r"^(.{4,}?),? *(?:(?:Bd|Band|Folge|Teil|Ausg|Nr|Vol)\.? *)?\[?(\d{1,4})\]?\. ([^\W\d].*)$", title)):
        return m.group(3), re.sub(r"[ ,.:]+$", "", m.group(1)), m.group(2), said_by
    return title, None, None, said_by


def _dnb_record(r) -> dict | None:
    fields = [(d.get("tag"), [(s.get("code"), _clean(s.text)) for s in d.findall(M + "subfield") if s.text]) for d in r.findall(M + "datafield")]

    def sf(tag, code):
        return [t for g, subs in fields if g == tag for c, t in subs if c == code and t]

    title = " ".join(sf("245", "a") + sf("245", "n") + sf("245", "p")).strip().rstrip(" /:;")
    if not title:
        return None
    m = re.match(r"^\[([^\]]+)\]\s*;?\s*(.+)$", title)          # "[Original title] ; German title"
    bracket = m.group(1) if m else None
    title = m.group(2) if m else title
    helpers = " ".join(re.findall(r"(?i)(?:übers|übertr|hrsg|ausgew|ill|dt)[^\]/;]*", title.split(" / ", 1)[1] if " / " in title else ""))
    title, part_of, part_no, said_by = _parts(title, bool(sf("245", "n") or sf("245", "p")))
    people = [(dict(subs), {t for c, t in subs if c == "4"}) for g, subs in fields if g in ("100", "700")]
    def by(*roles): return list(dict.fromkeys(person(d.get("a", "")) for d, rs in people if rs & set(roles) and d.get("a")))
    writers, editors = by("aut"), by("edt", "com")
    if not writers:
        writers = [person(x) for x in sf("100", "a")]
    if not writers and not editors:                              # old records name nobody's role
        writers = list(dict.fromkeys(person(d.get("a", "")) for d, rs in people if d.get("a") and not rs & {"trl", "ill", "nrt"} and person(d["a"]).split()[-1] not in helpers))
    if not writers and not editors:                              # only in the running text: "J. R. Doe. [Aus d. Amerikan. ...]"
        first = re.split(r"\s*(?:\[|;|/| Aus d| Übers| Ill)", (sf("245", "c") or [""])[0])[0].strip(" .,")
        said_by = said_by or (first if re.fullmatch(r"(?:[A-ZÀ-Ý][\w'’.-]*\s?){2,5}", first) else None)
        writers = [said_by] if said_by else []
    years = [int(y) for v in sf("264", "c") + sf("260", "c") for y in re.findall(r"(1[89]\d\d|20\d\d)", v)]
    pages = next((int(m.group(1)) for p in sf("300", "a") if (m := re.search(r"(\d{2,4})\s*(?:S|Seiten)", p))), None)
    isbns = [x for x in (re.sub(r"[^0-9X]", "", v.upper()) for v in sf("020", "a") + sf("020", "9")) if len(x) in (10, 13)]
    genres = [t for g, subs in fields if g == "655" for c, t in subs if c == "a"]
    subjects = [t for g, subs in fields if g in ("650", "689", "653") for c, t in subs if c == "a" and not t.startswith("(")]
    blurb = next((dict(subs).get("u") for g, subs in fields if g == "856" and any("nhaltstext" in t for _, t in subs)), None)
    lang = (sf("041", "a") or [None])[0]
    original = sf("240", "a") + [d["t"] for d, _ in people if d.get("t")] + ([bracket] if bracket else [])
    return {"source": "DNB", "dnb_id": next((c.text for c in r.findall(M + "controlfield") if c.get("tag") == "001"), None),
            "title": title, "subtitle": (sf("245", "b") or [""])[0].rstrip(" /:;"), "resp": (sf("245", "c") or [""])[0],
            "part_of": part_of, "part_no": part_no, "authors": writers or editors, "edited": not writers and bool(editors), "translators": by("trl"),
            "original_title": original[0] if original else None, "year": min(years) if years else None,
            "publisher": (sf("264", "b") or sf("260", "b") or [None])[0], "pages": pages,
            "isbn": next((x for x in isbns if len(x) == 13), isbns[0] if isbns else None), "isbns": isbns,
            "language": LANGS.get(lang, lang),
            "series": f"{part_of} {part_no}" if part_of else " ".join((sf("490", "a") or [""])[:1] + (sf("490", "v") or [""])[:1]).strip() or None,
            "genres": list(dict.fromkeys(genres))[:6], "subjects": list(dict.fromkeys(subjects))[:12], "blurb": blurb}


def cql(s: str) -> str:
    return " ".join(re.sub(r"[\"'?*!=<>()\\^%/…]", " ", s or "").split())


def dnb(title: str, author: str = "", n: int = 10) -> list[dict]:
    t, a = cql(title), cql(author)
    if len(t) < 2:
        return []
    return dnb_query(f'tit="{t}"' + (f' and per="{a}"' if a else "") + " and mat=books", n)


def blurb(url: str) -> str:
    """The publisher's text behind a DNB record (switched off by default: private use only)."""
    if not config.USE_DNB_BLURBS or not url or not re.match(r"https?://(services\.dnb\.de|d-nb\.info|deposit\.dnb\.de)/", url):
        return ""
    try:
        t = fetch(url.replace("http://", "https://", 1), ttl_days=365)
    except OSError as e:
        _lost(e)
        return ""
    t = re.sub(r"(?is)<(script|style|head)\b.*?</\1>", " ", t)
    t = _clean(__import__("html").unescape(re.sub(r"<[^>]+>", " ", t)))
    return t if len(t) > 60 else ""


# ------------------------------------------------------------------------------------------------ Open Library
OL_FIELDS = ("key,title,subtitle,author_name,first_publish_year,isbn,subject,language,cover_i,number_of_pages_median,"
             "ratings_average,ratings_count,publisher")


def _ol_people(names: list[str]) -> list[str]:
    """'Lind, Mara; Vogt, Hanna' and 'mara lind and hanna vogt' are two people each."""
    out = []
    for n in names:
        n = n.replace(",", ";") if n.count(",") > 1 and ";" not in n else n
        for x in re.split(r"\s*;\s*|\s+(?:and|und|&)\s+", n):
            x = person(x)
            out += [x.title() if x.islower() else x] if x else []
    return list(dict.fromkeys(out))


def _is_sru(b: bytes) -> bool:
    """A real answer, even if it is "query not understood"; diagnostics 1 and 2 mean that the catalogue itself is in trouble."""
    return b"searchRetrieveResponse" in b and not re.search(rb"srw/diagnostic/1/[12]<", b)


def _is_json(b: bytes) -> bool:
    try:
        return bool(json.loads(b))
    except ValueError:
        return False


def _has_results(b: bytes) -> bool:
    try:
        return bool(json.loads(b).get("results"))
    except (ValueError, AttributeError):
        return False


def ol_query(params: dict, n: int = 8) -> list[dict]:
    if not config.USE_OPENLIBRARY:
        return []
    try:
        d = json.loads(fetch("https://openlibrary.org/search.json?" + urllib.parse.urlencode({**params, "limit": n, "fields": OL_FIELDS}), ok=_is_json))
    except (ValueError, OSError) as e:
        _lost(e if isinstance(e, OSError) else OSError("no JSON"))
        return []
    out = []
    for x in d.get("docs", []):
        isbns = x.get("isbn") or []
        out.append({"source": "Open Library", "ol_key": x.get("key"), "title": x.get("title") or "", "subtitle": x.get("subtitle") or "",
                    "authors": _ol_people(x.get("author_name") or []), "first_year": x.get("first_publish_year"),
                    "isbn": None, "isbns": isbns[:200], "subjects": (x.get("subject") or [])[:12], "cover_i": x.get("cover_i"),
                    "pages": x.get("number_of_pages_median"), "rating": x.get("ratings_average"), "ratings": x.get("ratings_count")})
    return out


def openlibrary(title: str, author: str = "", n: int = 8) -> list[dict]:
    p = {"title": cql(title)}
    if cql(author):
        p["author"] = cql(author)
    return ol_query(p, n) if len(p["title"]) > 1 else []


def ol_edition(isbn: str) -> dict | None:
    """The exact edition behind an ISBN (year, publisher, language of this copy)."""
    if not config.USE_OPENLIBRARY:
        return None
    hits = ol_query({"q": f"isbn:{isbn}"}, 1)
    if not hits:
        return None
    r = {**hits[0], "isbn": isbn}
    try:
        e = json.loads(fetch(f"https://openlibrary.org/isbn/{isbn}.json"))
        y = re.search(r"(1[89]\d\d|20\d\d)", str(e.get("publish_date") or ""))
        lang = (e.get("languages") or [{}])[0].get("key", "").rsplit("/", 1)[-1]
        r.update({k: v for k, v in {"year": int(y.group(1)) if y else None, "publisher": (e.get("publishers") or [None])[0], "pages": e.get("number_of_pages"),
                                    "language": LANGS.get(lang, lang), "title": e.get("title"), "subtitle": e.get("subtitle")}.items() if v})
    except (ValueError, OSError, AttributeError, IndexError):
        pass
    return r


def ol_description(work_key: str) -> str:
    if not re.fullmatch(r"/works/OL\d+W", work_key or ""):
        return ""
    try:
        d = json.loads(fetch(f"https://openlibrary.org{work_key}.json", ok=_is_json)).get("description")
    except (ValueError, OSError) as e:
        _lost(e if isinstance(e, OSError) else OSError("no JSON"))
        return ""
    return _clean((d.get("value") if isinstance(d, dict) else d) or "")


# ------------------------------------------------------------------------------------------------ searches from fragments
def _term(v: Tok) -> str | None:
    """A visible token as a wildcard term: BUDDENBR… -> buddenbr*"""
    t = re.sub(r"\W", "", v.text)
    if len(t) < 3 or t in LIGHT and not (v.left or v.right):
        return None
    return ("*" if v.left else "") + t + ("*" if v.right else "")


def terms(s: str, n: int = 3) -> list[str]:
    ts = [(len(v.text) - (1 if v.left or v.right else 0), i, x) for i, v in enumerate(tokens(s)) if (x := _term(v))]
    return [x for _, i, x in sorted(sorted(ts, reverse=True)[:n], key=lambda t: t[1])]


def by_fragments(title: str, author: str, publisher: str = ""):
    """Batches of records whose title and author contain the visible letters, from narrow to wide."""
    tt, aa = terms(title), terms(author, 2)
    whole = [t.text for t in tokens(title)]
    longest = sorted(tt, key=len)[-1:]
    tries = []
    if tt and aa:
        tries += [(tt, aa), (tt, aa[-1:]), (tt[:1], aa[-1:]), (longest, aa[-1:])]
        tries += [([a + b], aa[-1:]) for a, b in zip(whole, whole[1:]) if min(len(a), len(b)) >= 3 and HID not in title][:3]     # "WINTER STURM" = Wintersturm
    if (number := next((x for x in whole if x.isdigit()), None)) and longest and not longest[0].isdigit():
        tries.insert(0, ([*sorted((x for x in tt if not x.isdigit()), key=len)[-2:], number], []))      # one issue of a series
    if tt and (len(tt) > 1 or len(tt[0]) >= 6):
        tries += [(tt, []), (sorted(tt, key=len)[-2:], [])]
    if aa and not tt:
        tries += [(aa, [])]                                      # author and title may be mixed up
    seen, full = set(), lambda ts: not any(x.startswith("*") for x in ts)
    for t, a in tries:
        if (key := (tuple(t), tuple(a))) not in seen:
            seen.add(key)
            yield dnb_query(" and ".join([f"tit={x}" for x in t] + [f"per={x}" for x in a]) + " and mat=books", 20)
    if publisher and tt:
        yield dnb_query(" and ".join(f"tit={x}" for x in tt) + f" and vlg={publisher}* and mat=books", 20)
    names = [x.text for x in tokens(author) if len(x.text) > 2 and not x.left and not x.right and x.text not in LIGHT]
    if len(names) >= 2:                                          # everything by this author: a misread title still fits best
        yield dnb_query(" and ".join(f"per={x}" for x in (names[0], names[-1])) + " and mat=books", 100)
    wide = [q for q in ((tt, aa), (longest, aa[-1:]), (tt, [])) if q[0] and full(q[0] + q[1])]       # Open Library: only the end of a word may be hidden
    for t, a in list(dict.fromkeys((tuple(t), tuple(a)) for t, a in wide))[:3]:
        yield ol_query({"q": " AND ".join([f"title:{x}" for x in t] + [f"author:{x}" for x in a])}, 10)
    if len(names) >= 2:
        yield ol_query({"author": f"{names[0]} {names[-1]}"}, 60)


def by_isbns(isbns: list[str]) -> list[dict]:
    out = []
    for i in range(0, min(len(isbns), 24), 12):
        part = isbns[i:i + 12]
        for r in dnb_query(" or ".join(f"num={x}" for x in part), 20):
            r["isbn"] = next((x for x in part if x in r["isbns"] or _to10(x) in r["isbns"]), r["isbn"])
            out.append(r)
    return out


def _to10(isbn13: str) -> str:
    from spine_numbers import check10
    return isbn13[3:12] + check10(isbn13[3:12])


def web_results(query: str) -> list[dict]:
    if not config.SEARXNG_URL:
        return []
    try:
        d = json.loads(fetch(f"{config.SEARXNG_URL}/search?" + urllib.parse.urlencode({"q": query, "format": "json"}), ttl_days=30, ok=_has_results))
    except (ValueError, OSError):
        return []
    return [r for r in d.get("results") or [] if isinstance(r, dict)]


def web_snippets(query: str, n: int = 6) -> list[str]:
    out = [" ".join(((r.get("title") or "") + ": " + (r.get("content") or "")).split())[:400] for r in web_results(query)[:n]]
    return [t for t in out if len(t) > 5]


# ------------------------------------------------------------------------------------------------ private sources
def _private() -> list:
    """Python files in app/private/ (never in the repository) may define rating(title, author, isbn) -> dict | None."""
    mods = []
    for f in sorted((Path(__file__).parent / "private").glob("*.py")):
        try:
            spec = importlib.util.spec_from_file_location(f"private_{f.stem}", f)
            mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
            mods.append(mod)
        except Exception as e:  # noqa: BLE001 - a broken add-on must not stop the service
            log.warning("private source %s not loaded: %s", f.name, e)
    return mods


PRIVATE = _private()
