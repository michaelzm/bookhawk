"""What happens in a book, in detail: the plot section of its Wikipedia article, else pages the web search finds.

Only the search by meaning reads these texts ("the one where a whale sinks the ship"). They are never shown or exported: a plot
section gives away the ending, and the texts belong to their authors.
"""
import difflib, html.parser, http.client, ipaddress, json, logging, re, socket, time, unicodedata, urllib.error, urllib.parse, urllib.request, urllib.robotparser

import catalog, config, db, llm
from fragments import main_title

log = logging.getLogger("bookhawk.details")
MAX = 5000                                # characters kept per book
ENOUGH = 700                              # a description this long needs no web pages
AGAIN = 180 * 86400                       # nothing found: look again after half a year
_wait = 0.0                               # a source did not answer: not before


def on() -> bool:
    return bool(config.EMBED_URL) and (config.USE_WIKIPEDIA or bool(config.SEARXNG_URL and config.USE_WEB_PAGES))


def todo() -> list:
    """Books without a text of their own; the key changes when the owner corrects a book."""
    if not on() or time.time() < _wait:
        return []
    return db.q("SELECT b.* FROM books b LEFT JOIN details d ON d.book_id=b.id AND d.key=b.key WHERE b.status IN ('confirmed','corrected','user') "
                "AND b.enriched IS NOT NULL AND (d.book_id IS NULL OR (IFNULL(d.text,'')='' AND d.at<?)) ORDER BY b.id", (time.time() - AGAIN,))


def run(limit: int = 20) -> int:
    """A few books at a time, so that photos and corrections never wait long. How many were looked up."""
    global _wait
    n, books = 0, todo()[:limit]
    known = titles_known(books) if books and config.USE_WIKIPEDIA else {}
    if time.time() < _wait:
        return 0
    for b in books:
        n += 1
        before = catalog.lost()
        try:
            source, url, text = find(b, known)
        except llm.ModelDown as e:
            log.warning("web pages wait for the model: %s", e)
            _wait = time.time() + 1800
            break
        except Exception as e:  # noqa: BLE001 - one odd page must not stop the others
            log.warning("book %s: %s: %s", b["id"], type(e).__name__, e)
            source, url, text = "", "", ""
        if not text and catalog.lost() > before:               # no answer is not "there is none"
            _wait = time.time() + 1800
            break
        db.run("INSERT OR REPLACE INTO details (book_id, key, source, url, text, at) VALUES (?,?,?,?,?,?)", (b["id"], b["key"], source, url, text[:MAX], time.time()))
        log.info("book %s: %s", b["id"], f"{len(text)} characters from {source}" if text else "no detailed text found")
    return n


def find(b, known: dict | None = None) -> tuple[str, str, str]:
    if config.USE_WIKIPEDIA and (hit := wikipedia(b, titles_known([b]) if known is None else known)):
        return hit
    if config.SEARXNG_URL and config.USE_WEB_PAGES and len(b["description"] or "") < ENOUGH and (hit := web(b)):
        return hit
    return "", "", ""


def _plain(s: str) -> str:
    s = unicodedata.normalize("NFKD", (s or "").lower().replace("ß", "ss"))
    return " ".join(re.findall(r"[a-z0-9]+", "".join(c for c in s if not unicodedata.combining(c))))


def _same(a: str, b: str) -> bool:
    a, b = _plain(a).replace(" ", ""), _plain(b).replace(" ", "")
    return bool(a and b) and (a == b or (min(len(a), len(b)) > 7 and difflib.SequenceMatcher(None, a, b).ratio() >= 0.9))


def _surname(b) -> str:
    return (_plain((b["authors"] or "").split(", ")[0]).split() or [""])[-1]


# ------------------------------------------------------------------------------------------------ Wikipedia
PLOT = re.compile(r"handlung|inhalt|plot|synops|summary|zusammenfassung|überblick|overview|content|story|kernaussage|hauptaussage|thes[ei]", re.I)
NOT_PLOT = re.compile(r"verzeichnis|hintergrund|background|adapt|film", re.I)
OTHER_WORK = re.compile(r"\b(film|filme|fernseh\w*|tv|serie|series|miniseries|album|song|lied|oper|opera|musical|hörspiel|spiel|game|band|begriffsklärung|disambiguation)\b", re.I)


_clock = 0.0                              # all Wikipedias share one limit: 10 requests a minute for clients without a contact address


def _wiki(lang: str, **params) -> dict:
    global _clock, _wait
    url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode({"action": "query", "format": "json", "formatversion": 2, **params})
    if db.cache_get(url, 90) is None:
        time.sleep(max(0.0, _clock + config.WIKIPEDIA_GAP - time.time()))
        _clock = time.time()
    try:
        return json.loads(catalog.fetch(url, ok=catalog._is_json, rest=300)).get("query") or {}
    except (ValueError, AttributeError):
        return {}
    except OSError as e:
        catalog._lost(e)
        if isinstance(e, catalog.Blocked):
            _wait = time.time() + 300
        return {}


def _langs(b) -> list[str]:
    return list(dict.fromkeys((config.LANG, "en")))


def _titles(b) -> list[str]:
    return list(dict.fromkeys(re.sub(r"[|#<>\[\]{}]", " ", main_title(x)).strip()[:200] for x in (b["title"], b["original_title"]) if x))


def titles_known(books: list) -> dict:
    """{(language, book id): articles with that title}, 20 titles per request."""
    out: dict = {}
    for lang in dict.fromkeys(x for b in books for x in _langs(b)):
        want: dict[str, list[int]] = {}
        for b in books:
            for x in _titles(b) if _surname(b) else []:
                for name in (x, f"{x} ({'Roman' if lang == 'de' else 'novel'})"):
                    want.setdefault(name, []).append(b["id"])
        names = list(want)
        for i in range(0, len(names), 20):
            q = _wiki(lang, prop="extracts|pageprops", ppprop="disambiguation", exintro=1, explaintext=1, exlimit=20, redirects=1, titles="|".join(names[i:i + 20]))
            to = {x["from"]: x["to"] for k in ("normalized", "redirects") for x in q.get(k) or []}
            pages = {p.get("title"): p for p in q.get("pages") or [] if not p.get("missing")}
            for n in names[i:i + 20]:
                end = n
                for _ in range(3):
                    end = to.get(end, end)
                if end in pages:
                    for bid in want[n]:
                        out.setdefault((lang, bid), []).append(pages[end])
    return out


def sections(text: str) -> tuple[str, str]:
    """(introduction, plot) of an article in plain text."""
    parts = re.split(r"^(=+) *(.+?) *=+ *$", text, flags=re.M)
    plot, inside = [], 0
    for level, head, body in zip(parts[1::3], parts[2::3], parts[3::3]):
        if inside and len(level) <= inside:
            inside = 0
        if not inside and PLOT.search(head) and not NOT_PLOT.search(head):
            inside = len(level)
        if inside:
            plot.append(body.strip())
    return parts[0].strip(), "\n".join(p for p in plot if p)


def _is_it(b, p: dict) -> bool:
    """An article about this book: its title, its author in the introduction, not a film or a list of meanings."""
    bare, _, kind = (p.get("title") or "").partition(" (")
    intro, titles = p.get("extract") or "", _titles(b)
    return (any(_same(bare, x) or _same(bare.split(": ")[0], x) for x in titles) and not OTHER_WORK.search(kind) and not re.fullmatch(r"\d{4}\)", kind)
            and "pageprops" not in p and _surname(b) in _plain(intro[:900]).split()
            and not re.search(r"\b(?:ist|is|war|was)\b[^.]{0,90}\b(?:\w*film|fernseh\w*|television|miniseries)\b", intro[:400], re.I))


def wikipedia(b, known: dict) -> tuple[str, str, str] | None:
    if len(_surname(b)) < 3:                                   # without an author any article of that name would do
        return None
    spare = None
    for lang in _langs(b):
        page = next((p for p in known.get((lang, b["id"]), []) if _is_it(b, p)), None)
        if not page and (lang == config.LANG or b["language"] == lang or b["original_title"]):
            t = _titles(b)[-1 if lang != config.LANG else 0]
            hits = _wiki(lang, generator="search", gsrlimit=5, gsrsearch=f"{t} {b['authors'].split(', ')[0]}", prop="extracts|pageprops", ppprop="disambiguation",
                         exintro=1, explaintext=1, exlimit=5).get("pages") or []
            page = next((p for p in sorted(hits, key=lambda p: p.get("index", 9)) if _is_it(b, p)), None)
        if not page:
            continue
        intro = page["extract"].strip()
        full = next(iter(_wiki(lang, prop="extracts", explaintext=1, titles=page["title"]).get("pages") or []), {})
        plot = sections(full.get("extract") or "")[1]
        url = f"https://{lang}.wikipedia.org/wiki/" + urllib.parse.quote(page["title"].replace(" ", "_"))
        if len(plot) >= 300:
            return f"Wikipedia ({lang})", url, (intro[:600].rsplit(". ", 1)[0] + ".\n" + plot)[:MAX]
        if len(intro) >= 500 and not spare:
            spare = f"Wikipedia ({lang})", url, intro[:MAX]
    return spare


# ------------------------------------------------------------------------------------------------ pages from the web search
# shops, networks and sites whose terms rule out automated reading: not even asked
SKIP = re.compile(r"(^|\.)(goodreads|amazon|ebay|kleinanzeigen|youtube|facebook|instagram|pinterest|tiktok|twitter|x|reddit|linkedin|wikipedia|archive|scribd|google)\.[a-z.]+$")
EXTRACT = '''Below is the text of a web page that was found for the book "{title}" by {author}.
Copy out what it says about what happens in this book or what the book is about: plot, characters, places, themes; for non-fiction what it explains.
- Only about THIS book. Other books, praise, prices, awards and the author's life do not count.
- Copy word for word from the page. Add nothing from your own memory. At most 250 words.
- If the page does not tell what this book is about, or is about another book: "text": "".
Output only JSON: {{"text": "..."}}

PAGE:
{page}'''
_robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}


def _public(url: str) -> bool:
    """Only the open internet: a search hit must not make us ask machines of the home network."""
    u = urllib.parse.urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname or u.port not in (None, 80, 443):
        return False
    try:
        return all(ipaddress.ip_address(a[4][0]).is_global for a in socket.getaddrinfo(u.hostname, None))
    except (OSError, ValueError):
        return False


class _Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _public(newurl):
            raise urllib.error.HTTPError(newurl, 404, "not a public address", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_open = urllib.request.build_opener(_Redirect).open


def _allowed(url: str) -> bool:
    """robots.txt; a site that does not answer is left alone."""
    u = urllib.parse.urlparse(url); site = f"{u.scheme}://{u.netloc}"
    if site not in _robots:
        rp = urllib.robotparser.RobotFileParser()
        try:
            with _open(urllib.request.Request(site + "/robots.txt", headers={"User-Agent": config.USER_AGENT}), timeout=10) as r:
                rp.parse(r.read(300_000).decode("utf-8", "replace").splitlines())
        except urllib.error.HTTPError as e:
            rp = None if e.code in (401, 403, 429) or e.code >= 500 else rp
            if rp:
                rp.parse([])
        except (OSError, http.client.HTTPException, ValueError):
            rp = None
        _robots[site] = rp
    rp = _robots[site]
    return bool(rp) and rp.can_fetch("bookhawk", url)


class _Text(html.parser.HTMLParser):
    """Visible paragraphs of a page, plus the description it gives to search engines."""
    DROP = {"script", "style", "nav", "footer", "form", "noscript", "svg", "button", "select", "template"}
    BLOCK = {"p", "div", "li", "br", "td", "tr", "h1", "h2", "h3", "h4", "section", "article", "blockquote", "dd", "dt", "main", "ul"}

    def __init__(self):
        super().__init__(); self.out, self.meta, self.drop = [""], [], 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "meta" and (a.get("name") or a.get("property") or "").lower() in ("description", "og:description") and a.get("content"):
            self.meta.append(" ".join(a["content"].split()))
        if tag in self.DROP:
            self.drop += 1
        elif tag in self.BLOCK:
            self.out.append("")

    def handle_endtag(self, tag):
        if tag in self.DROP:
            self.drop = max(0, self.drop - 1)
        elif tag in self.BLOCK:
            self.out.append("")

    def handle_data(self, data):
        if not self.drop:
            self.out[-1] += data


def page_text(raw: bytes) -> str:
    m = re.search(rb"charset=[\"']?([\w-]+)", raw[:3000])
    try:
        s = raw.decode("utf-8")
    except UnicodeDecodeError:
        try:
            s = raw.decode(m.group(1).decode() if m and m.group(1).lower() not in (b"utf-8", b"utf8") else "cp1252", "replace")
        except LookupError:
            s = raw.decode("utf-8", "replace")
    p = _Text()
    try:
        p.feed(s)
    except (AssertionError, ValueError):
        pass
    lines = [" ".join(x.split()) for x in p.out]
    return "\n".join(dict.fromkeys(p.meta + [x for x in lines if len(x) >= 60]))


def _mentions(b, text: str) -> bool:
    words = [w for w in _plain(main_title(b["title"])).split() if len(w) > 2] or _plain(b["title"]).split()
    have = set(_plain(text).split())
    return bool(words) and sum(w in have for w in words) >= 0.8 * len(words) and (not _surname(b) or _surname(b) in have)


def web(b, pages: int = 3) -> tuple[str, str, str] | None:
    title = main_title(b["title"])
    got, urls = [], []
    for r in catalog.web_results(f"{title} {b['authors'] or ''} {'Buch Inhalt' if config.LANG == 'de' else 'book synopsis'}")[:8]:
        url = r.get("url") or ""
        host = (urllib.parse.urlparse(url).hostname or "").lower()
        if pages <= 0 or not host or SKIP.search(host) or url.lower().endswith(".pdf") or not _mentions(b, f"{r.get('title')} {r.get('content')} {url}"):
            continue
        if not _public(url) or not _allowed(url):
            continue
        try:
            text = page_text(catalog.fetch(url, binary=True, cache=False, timeout=15, gap=3.0, opener=_open, limit=2_000_000))
        except (OSError, ValueError, http.client.HTTPException) as e:                     # a site that wants no visitors: next one
            log.info("%s: %s", host, e)
            continue
        if not _mentions(b, text):
            continue
        pages -= 1
        at = max(0, text.lower().find(title.lower()) - 800)
        page = text[at:at + 7000]
        x = llm.ask_json(EXTRACT.format(title=b["title"], author=b["authors"] or "?", page=page), max_tokens=700) or {}
        s = " ".join(str(x.get("text") or "").split())
        words = [w for w in _plain(s).split() if len(w) > 3]
        have = set(_plain(page).split())
        if len(s) >= 150 and sum(w in have for w in words) >= 0.92 * len(words):           # copied, not remembered
            got.append(s); urls.append(url)
            if sum(map(len, got)) > 1200:
                break
    return ("web pages", " ".join(urls), "\n".join(got)) if got else None
