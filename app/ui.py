"""The library in the browser: plain server-rendered HTML, read-only (changes go through the chat)."""
import html, json, time, urllib.parse
from collections import Counter

import config, db, library
from i18n import category, how, lang_name, number, t

E = html.escape
CSS = """
:root{color-scheme:light dark;--bg:#f7f4ee;--fg:#1f1b16;--mut:#6f675c;--card:#fff;--line:#e5dfd4;--acc:#9a3412;--on:#fff;--chip:#efe8dc}
@media(prefers-color-scheme:dark){:root{--bg:#161412;--fg:#eee9e1;--mut:#a69e92;--card:#211e1b;--line:#37322c;--acc:#f0a15c;--on:#1d1206;--chip:#2d2925}}
*{box-sizing:border-box}body{margin:0;font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--fg)}
a{color:inherit;text-decoration:none}header{position:sticky;top:0;z-index:2;background:var(--bg);border-bottom:1px solid var(--line);padding:12px 20px}
.top{display:flex;gap:16px;align-items:baseline;flex-wrap:wrap}.logo{font-weight:700;font-size:19px}.top a:not(.logo){color:var(--mut);font-size:14px}.top a:hover{color:var(--acc)}
.stats{color:var(--mut);font-size:13px}form.f{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}
form.f input,form.f select{font:inherit;padding:7px 10px;border:1px solid var(--line);border-radius:9px;background:var(--card);color:var(--fg);max-width:210px}
form.f input[name=q]{flex:1;min-width:220px;max-width:none}.tabs{display:flex;gap:6px;margin-top:10px;flex-wrap:wrap}
.tab{padding:4px 11px;border-radius:99px;background:var(--chip);font-size:13px}.tab.on{background:var(--acc);color:var(--on)}
main{padding:18px 20px 60px}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;overflow:hidden;display:flex;flex-direction:column}.card:hover{border-color:var(--acc)}
.cv{aspect-ratio:2/3;background:var(--chip);display:flex;align-items:center;justify-content:center;overflow:hidden}
.cv img{width:100%;height:100%;object-fit:cover}.cv img.spine{object-fit:contain;padding:6px}
.ph{padding:10px;text-align:center;color:var(--mut);font-size:13px}.meta{padding:9px 11px 11px;display:flex;flex-direction:column;gap:2px}
.t{font-weight:600;line-height:1.25}.a{color:var(--mut);font-size:13px}.r{font-size:13px}.star{color:#d97706}
.st{font-size:11px;padding:1px 8px;border-radius:99px;background:var(--chip);align-self:flex-start;margin-top:3px}.st.unsure{background:#fde68a;color:#78350f}
.st.user{background:#bfdbfe;color:#1e3a8a}.detail{display:grid;grid-template-columns:minmax(200px,300px) 1fr;gap:28px;max-width:1100px}
@media(max-width:720px){.detail{grid-template-columns:1fr}main{padding:14px 12px 50px}.grid{grid-template-columns:repeat(auto-fill,minmax(138px,1fr));gap:11px}}
.detail img{max-width:100%;border-radius:10px;border:1px solid var(--line)}h1{margin:0 0 4px;font-size:26px}h2{font-size:18px;margin:26px 0 10px}
table.kv{border-collapse:collapse;margin:14px 0}table.kv td{padding:4px 14px 4px 0;vertical-align:top}table.kv td:first-child{color:var(--mut);white-space:nowrap}
.chips{display:flex;gap:6px;flex-wrap:wrap}.chip{background:var(--chip);border-radius:99px;padding:2px 10px;font-size:12.5px}
.box{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin:12px 0}.mut{color:var(--mut)}.empty{color:var(--mut);padding:40px 0}
.authors{columns:3 240px}.authors div{break-inside:avoid;padding:2px 0}
.shelf{position:relative;display:inline-block;max-width:100%}.shelf>img{max-width:100%;display:block;border-radius:10px}
.shelf a{position:absolute;border:1.5px solid transparent;border-radius:3px}.shelf a:hover{border-color:#ff3b30;background:#ff3b3022}.shelf a.unsure{border-color:#f5b301}
"""
TABS = (("", "All", "owned"), ("unsure", "Unsure", "unsure"), ("wish", "Wishlist", "wish"), ("lent", "Lent", "lent"), ("user", "Corrected by you", "user"), ("dropped", "Dropped", "dropped"))
SCOPE = {v: s for v, _, s in TABS}


def _qs(q: dict, **kw) -> str:
    return urllib.parse.urlencode({k: v for k, v in {**q, **kw}.items() if v})


def _page(title: str, body: str, q: dict | None = None) -> str:
    q = q or {}
    own = library.rows()
    n_auth = len({a for r in own for a in (r["authors"] or "").split(", ") if a})
    counts = {"": len(own), **{v: len(library.rows(s)) for v, _, s in TABS if v}}
    top = lambda key: Counter(r[key] for r in own if r[key]).most_common()
    def sel(name, first, items):
        return (f'<select name="{name}" onchange="this.form.submit()" aria-label="{E(first or name)}">' + (f'<option value="">{E(first)}</option>' if first else "")
                + "".join(f'<option value="{E(v)}"{" selected" if v == q.get(name, "") else ""}>{E(l)}</option>' for v, l in items) + "</select>")
    tab = q.get("tab", "")
    tabs = "".join(f'<a class="tab{" on" if tab == v else ""}" href="/?{_qs(q, tab=v)}">{t(l)} {counts[v]}</a>' for v, l, _ in TABS if counts[v] or v in ("", tab))
    places = top("place")
    head = (f'<header><div class="top"><a class="logo" href="/">📚 {t("Library")}</a><span class="stats">{len(own)} {t("books")} · {n_auth} {t("authors")}</span>'
            f'<a href="/authors">{t("Authors")}</a><a href="/shelves">{t("Shelves")}</a><a href="/library.html">⤓ {t("as one file")}</a><a href="/library.csv">⤓ CSV</a></div>'
            f'<form class="f" action="/"><input name="q" type="search" value="{E(q.get("q", ""))}" placeholder="{E(t("Title, author, topic, publisher …"))}">'
            + sel("cat", t("All categories"), [(c, f"{category(c)} ({n})") for c, n in top("category")])
            + sel("lang", t("All languages"), [(c, f"{lang_name(c)} ({n})") for c, n in top("language")])
            + (sel("place", t("Place"), [(c, f"{c} ({n})") for c, n in places]) if places else "")
            + sel("sort", "", [(k, t(l)) for k, l in (("title", "title"), ("author", "author"), ("rating", "rating"), ("year", "year"), ("new", "newest"), ("place", "shelf order"))])
            + (f'<input type="hidden" name="tab" value="{E(tab)}">' if tab else "") + f'</form><div class="tabs">{tabs}</div></header>')
    return (f'<!DOCTYPE html><html lang="{config.LANG}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<link rel="icon" href="data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 100 100%22><text y=%22.9em%22 font-size=%2290%22>📚</text></svg>">'
            f'<title>{E(title)}</title><style>{CSS}</style></head><body>{head}<main>{body}</main></body></html>')


def _rating(r) -> str:
    if r["my_rating"]:
        return f'<span class="star">{"★" * r["my_rating"]}</span>'
    if r["rating"]:
        return f'<span class="star">★</span> {r["rating"]:.2f} <span class="mut">({number(r["ratings"])})</span>'
    return ""


def _cover(r) -> str:
    if r["cover"]:
        return f'<img loading="lazy" src="/img/cover/{r["id"]}" alt="">'
    if r["crop"]:
        return f'<img loading="lazy" class="spine" src="/img/crop/{r["id"]}" alt="">'
    return f'<div class="ph">{E(r["title"] or "")}</div>'


def _cards(rows) -> str:
    out = []
    for r in rows:
        st = f'<span class="st {r["status"]}">{t(r["status"])}</span>' if r["status"] in ("unsure", "dropped") else ""
        st += f'<span class="st">{t("Lent to")} {E(r["lent_to"])}</span>' if r["lent_to"] else f'<span class="st">{t(r["read_state"])}</span>' if r["read_state"] else ""
        sub = " · ".join(x for x in (r["authors"] or r["read_author"] or "", str(r["year"] or r["first_year"] or "")) if x)
        out.append(f'<a class="card" href="/b/{r["id"]}"><div class="cv">{_cover(r)}</div><div class="meta"><div class="t">{E(r["title"] or r["read_title"] or "?")}</div>'
                   f'<div class="a">{E(sub)}</div><div class="r">{_rating(r)}</div>{st}</div></a>')
    return f'<div class="grid">{"".join(out)}</div>'


def index(q: dict) -> str:
    rows = library.find(q.get("q", ""), SCOPE.get(q.get("tab", ""), "owned"))
    for k, col in (("cat", "category"), ("lang", "language"), ("place", "place")):
        if q.get(k):
            rows = [r for r in rows if r[col] == q[k]]
    rows = sorted(rows, key=library.SORTS.get(q.get("sort", ""), library.SORTS["title"]))
    body = f'<p class="mut">{t("{n} hits", n=len(rows))}</p>{_cards(rows)}' if rows else f'<p class="empty">{t("No books found.")}</p>'
    if len(rows) < 5 and q.get("q") and not q.get("tab"):       # few hits for the words: also look for the meaning
        more = [r for s, r in library.similar(q["q"], 8, leave_out={r["id"] for r in rows}) if s > 0.3]
        body += f'<h2>{t("Similar books")}</h2>{_cards(more)}' if more else ""
    return _page(t("Library"), body, q)


def detail(bid: int) -> str | None:
    r = db.one("SELECT * FROM books WHERE id=?", (bid,))
    if not r:
        return None
    kv = []
    def row(k, v):
        if v not in (None, "", []):
            kv.append(f"<tr><td>{t(k)}</td><td>{v}</td></tr>")
    link = lambda url, text: f'<a href="{E(url)}" target="_blank" rel="noreferrer">{E(text)} ↗</a>'
    row("Author", ", ".join(f'<a href="/?q={urllib.parse.quote(a)}">{E(a)}</a>' for a in (r["authors"] or "").split(", ") if a))
    for k, c in (("Original title", "original_title"), ("Series", "series"), ("Year", "year"), ("Publisher", "publisher"), ("Pages", "pages")):
        row(k, E(str(r[c] or "")))
    row("Language", E(lang_name(r["language"])))
    row("Translation", E(r["translators"] or ""))
    row("ISBN", E(r["isbn"] or ""))
    if r["rating"]:
        row("Rating", f'<span class="star">★</span> {r["rating"]:.2f} <span class="mut">({number(r["ratings"])})</span> '
            + (link(r["rating_url"], r["rating_source"] or "") if (r["rating_url"] or "").startswith("https://") else E(r["rating_source"] or "")))
    row("My rating", f'<span class="star">{"★" * (r["my_rating"] or 0)}</span>' if r["my_rating"] else "")
    row("Read", (t(r["read_state"]) if r["read_state"] else "") + (f' ({E(r["read_on"])})' if r["read_on"] else ""))
    row("My note", E(r["my_note"] or ""))
    row("Lent to", E(" · ".join(x for x in (r["lent_to"], r["lent_on"]) if x)))
    row("Place", E(r["place"] or ""))
    if r["photo_id"]:
        row("Found on", f'<a href="/photo/{r["photo_id"]}">{t("Photo {n}", n=r["photo_id"])}</a>, {t("row {n}", n=(r["row_no"] or 0) + 1)}'
            + (f' · {t("{n} copies", n=r["copies"])}' if (r["copies"] or 1) > 1 else ""))
    row("Catalogue", " · ".join(x for x in (link(f"https://d-nb.info/{r['dnb_id']}", "DNB") if r["dnb_id"] else "",
                                            link(f"https://openlibrary.org{r['ol_key']}", "Open Library") if r["ol_key"] else "") if x))
    row("On the spine", E(" – ".join(x for x in (r["read_author"], r["read_title"]) if x)))
    row("Status", t(r["status"]) + (f' <span class="mut">· {t("identified by")} {E(how(r["how"]))}</span>' if how(r["how"]) else ""))
    chips = [f'<a class="chip" href="/?cat={urllib.parse.quote(r["category"])}">{E(category(r["category"]))}</a>'] if r["category"] else []
    chips += [f'<a class="chip" href="/?q={urllib.parse.quote(str(g))}">{E(str(g))}</a>' for g in db.jlist(r["tags"])]
    imgs = f'<img src="/img/cover/{r["id"]}" alt="">' if r["cover"] else ""
    imgs += f'<p class="mut">{t("Spine on the shelf:")}</p><img src="/img/crop/{r["id"]}" alt="" style="max-height:420px">' if r["crop"] else ""
    text = ""
    if r["summary"]:
        text += f'<div class="box"><b>{t("What is it about?")}</b><br>{E(r["summary"])}<br><small class="mut">{E(t("summarised from {src}", src=t(r["summary_source"] or "?")))}</small></div>'
    if r["description"]:
        text += f'<div class="box"><b>{t("Description")}</b> <span class="mut">({E(r["desc_source"] or "")})</span><br>{E(r["description"])}</div>'
    near = [x for x in library.near(bid, 6)]
    body = (f'<div class="detail"><div>{imgs}</div><div><h1>{E(r["title"] or r["read_title"] or "?")}</h1><div class="mut">{E(r["subtitle"] or "")}</div>'
            f'<div class="chips" style="margin-top:10px">{"".join(chips)}</div><table class="kv">{"".join(kv)}</table>{text}</div></div>'
            + (f'<h2>{t("Similar books")}</h2>{_cards(near)}' if near else ""))
    return _page(r["title"] or "?", body)


def authors_page() -> str:
    c = Counter(a for r in library.rows() for a in (r["authors"] or "").split(", ") if a)
    items = sorted(c.items(), key=lambda kv: library.fold(library.last_name(kv[0])))
    return _page(t("Authors"), f'<h1>{t("Authors")}</h1><div class="authors">' + "".join(
        f'<div><a href="/?q={urllib.parse.quote(a)}">{E(a)}</a> <span class="mut">{n}</span></div>' for a, n in items) + "</div>")


def _shelf(p) -> str:
    """The photo with every spine as a link."""
    W, H = p["width"] or 0, p["height"] or 0
    links = []
    for r in db.q("SELECT b.id, b.title, b.authors, b.status, s.box FROM sightings s JOIN books b ON b.id=s.book_id WHERE s.photo_id=? AND b.status!='dropped'", (p["id"],)):
        box = db.jlist(r["box"])
        if len(box) != 4 or not W or not H:
            continue
        x1, y1, x2, y2 = box
        links.append(f'<a class="{r["status"]}" href="/b/{r["id"]}" title="{E(" – ".join(x for x in (r["authors"], r["title"]) if x))}" '
                     f'style="left:{100 * x1 / W:.2f}%;top:{100 * y1 / H:.2f}%;width:{100 * (x2 - x1) / W:.2f}%;height:{100 * (y2 - y1) / H:.2f}%"></a>')
    return f'<div class="shelf"><img loading="lazy" src="/img/photo/{p["id"]}" alt="">{"".join(links)}</div>'


def photo_page(pid: int) -> str | None:
    p = db.one("SELECT * FROM photos WHERE id=?", (pid,))
    if not p:
        return None
    books = db.q("SELECT b.id, b.title, b.authors, b.status, s.row_no FROM sightings s JOIN books b ON b.id=s.book_id WHERE s.photo_id=? AND b.status!='dropped' "
                 "ORDER BY s.row_no, s.pos", (pid,))
    lst = "".join(f'<div>{t("row {n}", n=r["row_no"] + 1)}: <a href="/b/{r["id"]}">{E(r["title"] or "?")}</a> <span class="mut">{E(r["authors"] or "")}'
                  f'{" · " + t("unsure") if r["status"] == "unsure" else ""}</span></div>' for r in books)
    when = time.strftime("%d.%m.%Y %H:%M" if config.LANG == "de" else "%Y-%m-%d %H:%M", time.localtime(p["received"] or 0))
    return _page(t("Photo {n}", n=pid), f'<h1>{t("Photo {n}", n=pid)}</h1><p class="mut">{when} · {len(books)} {t("books")}</p>{_shelf(p)}<div class="box">{lst}</div>')


def shelves_page() -> str:
    ps = db.q("SELECT p.*, s.place FROM photos p LEFT JOIN sessions s ON s.id=p.session_id WHERE p.processed IS NOT NULL ORDER BY s.place, p.id")
    return _page(t("Shelves"), f'<h1>{t("Shelves")}</h1>' + ("".join(
        f'<h2><a href="/photo/{p["id"]}">{E(p["place"] or t("Photo {n}", n=p["id"]))}</a></h2>{_shelf(p)}' for p in ps) or f'<p class="empty">{t("No books found.")}</p>'))
