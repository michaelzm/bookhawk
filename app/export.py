"""The whole library as ONE self-contained HTML file: made for reading on a phone, away from home, without internet.

Works without JavaScript (the iPhone preview in chat apps runs none): real text, jump lists, a filter in pure CSS.
Where scripts do run (Mac, Android) a search box appears."""
import base64, html, io, time

from PIL import Image

import config, db, library
from fragments import fold
from i18n import category, lang_name, number, t

E = html.escape
CSS = """
:root{color-scheme:light dark;--bg:#f7f4ee;--fg:#1f1b16;--mut:#6f675c;--card:#fff;--line:#e5dfd4;--acc:#9a3412;--on:#fff;--chip:#efe8dc}
@media(prefers-color-scheme:dark){:root{--bg:#161412;--fg:#eee9e1;--mut:#a69e92;--card:#211e1b;--line:#37322c;--acc:#f0a15c;--on:#1d1206;--chip:#2d2925}}
*{box-sizing:border-box}html{scroll-behavior:smooth;-webkit-text-size-adjust:100%}
body{margin:0;font:16px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--fg)}
a{color:inherit}header{padding:22px 16px 6px}h1{margin:0;font-size:27px}header p{margin:4px 0 0;color:var(--mut);font-size:14px}
nav{position:sticky;top:0;z-index:3;background:var(--bg);border-bottom:1px solid var(--line);padding:8px 12px;display:flex;gap:6px;overflow-x:auto;-webkit-overflow-scrolling:touch}
nav a{flex:none;text-decoration:none;background:var(--chip);border-radius:99px;padding:6px 12px;font-size:14px}
#q{display:none;flex:1;min-width:170px;font:inherit;font-size:16px;padding:5px 12px;border:1px solid var(--line);border-radius:99px;background:var(--card);color:var(--fg)}
main{padding:0 12px 60px;max-width:900px;margin:auto}
details.x{margin:12px 0;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:0 14px}
details.x>summary{padding:12px 0;font-weight:600;cursor:pointer}details.x>div{padding:0 0 14px}
.l a{display:block;padding:7px 0;border-top:1px solid var(--line);text-decoration:none}.l small,.mut{color:var(--mut)}
.az{display:flex;flex-wrap:wrap;gap:6px}.az a{min-width:40px;text-align:center;padding:8px 6px;background:var(--chip);border-radius:9px;text-decoration:none;font-weight:600}
.f{display:flex;flex-wrap:wrap;gap:7px}.f input{position:absolute;opacity:0;pointer-events:none}
.f label{padding:7px 12px;border-radius:99px;background:var(--chip);font-size:14px;cursor:pointer}.f input:checked+label{background:var(--acc);color:var(--on)}
.f input:focus-visible+label{outline:2px solid var(--fg)}
[hidden]{display:none!important}
h2,section,.b,details.x{scroll-margin-top:60px}h2{font-size:30px;margin:26px 4px 0;color:var(--acc)}h3{margin:16px 4px 8px;font-size:16px}
.b{display:grid;grid-template-columns:76px 1fr;gap:13px;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:11px;margin:0 0 9px}
.b img,.nc{width:76px;height:auto;border-radius:6px;display:block}.nc{height:112px;background:var(--chip);display:flex;align-items:center;justify-content:center;font-size:30px}
.b b{font-size:17px;line-height:1.25;display:block}.b p{margin:5px 0 0;font-size:15px}.b .i{color:var(--mut);font-size:14px;margin-top:2px}
.g{display:inline-block;background:var(--chip);border-radius:99px;padding:1px 9px;font-size:12.5px;margin:6px 4px 0 0}.s{color:#d97706}
.up{display:block;text-align:center;padding:16px;color:var(--mut)}
"""
JS = """
(function(){var q=document.getElementById('q'),B=[].slice.call(document.querySelectorAll('.b')),S=[].slice.call(document.querySelectorAll('main section'));
var f=function(s){return s.toLowerCase().normalize('NFD').replace(/[\\u0300-\\u036f]/g,'').replace(/\\u00df/g,'ss')};
var T=B.map(function(b){return f(b.textContent+' '+(b.getAttribute('data-k')||''))});q.style.display='block';
q.addEventListener('input',function(){var w=f(q.value).split(/\\s+/).filter(Boolean);
B.forEach(function(b,i){b.hidden=!w.every(function(x){return T[i].indexOf(x)>=0})});
S.forEach(function(s){s.hidden=!s.querySelector('.b:not([hidden])')});
document.querySelectorAll('h2').forEach(function(h){h.hidden=!!w.length})})})();
"""


def _cover(r) -> str:
    """A small copy inside the file: about 8 KB each."""
    f = config.DATA / "covers" / (r["cover"] or "-")
    try:
        im = Image.open(f).convert("RGB")
        im.thumbnail((168, 260), Image.LANCZOS)
        buf = io.BytesIO(); im.save(buf, "WEBP", quality=62, method=6)
        return f'<img alt="" loading="lazy" width="{im.width // 2}" height="{im.height // 2}" src="data:image/webp;base64,{base64.b64encode(buf.getvalue()).decode()}">'
    except OSError:
        return '<div class="nc" aria-hidden="true">📖</div>'


def stars(n) -> str:
    return "★" * int(n or 0) + "☆" * (5 - int(n or 0))


def _card(r, cats: list[str]) -> str:
    info = " · ".join(x for x in (str(r["year"] or r["first_year"] or ""), r["series"] or "", lang_name(r["language"]) if r["language"] not in (None, "", config.LANG) else "", r["publisher"] or "") if x)
    chips = [category(r["category"])] if r["category"] else []
    chips += [str(x) for x in db.jlist(r["tags"])]
    own = [t(r["read_state"])] if r["read_state"] else []
    own += [f"{t('My rating')}: {stars(r['my_rating'])}"] if r["my_rating"] else []
    own += [f"{t('Lent to')} {r['lent_to']}"] if r["lent_to"] else []
    own += [f"{t('Place')}: {r['place']}"] if r["place"] else []
    own += [t("{n} copies", n=r["copies"])] if (r["copies"] or 1) > 1 else []
    rate = f'<span class="s">★</span> {r["rating"]:.1f} <small class="mut">({number(r["ratings"])})</small>' if r["rating"] else ""
    k = " ".join(str(r[x] or "") for x in ("original_title", "isbn", "subtitle"))
    return (f'<article class="b k{cats.index(r["category"]) if r["category"] in cats else "x"}" id="b{r["id"]}" data-k="{E(k)}">{_cover(r)}<div>'
            f'<b>{E(r["title"] or "?")}</b><div class="i">{E(r["authors"] or t("without author"))}</div><div class="i">{E(info)}</div>'
            + (f'<div class="i">{rate}</div>' if rate else "") + (f'<p>{E(r["summary"])}</p>' if r["summary"] else "")
            + (f'<p>📝 {E(r["my_note"])}</p>' if r["my_note"] else "")
            + "".join(f'<span class="g">{E(c)}</span>' for c in chips + own) + "</div></article>")


def _letter(s: str) -> str:
    c = fold(s or "")[:1].upper()
    return c if c.isalpha() and c.isascii() else "#"


def filename(ext: str = "html") -> str:
    return f"{'Bibliothek' if config.LANG == 'de' else 'Library'}-{time.strftime('%Y-%m-%d')}.{ext}"


def html_file() -> tuple[str, bytes, int]:
    """-> (file name, bytes, number of books)"""
    rows = sorted(library.rows(), key=library.SORTS["author"])
    count: dict[str, int] = {}
    for r in rows:
        if r["category"]:
            count[r["category"]] = count.get(r["category"], 0) + 1
    cats = sorted(count, key=lambda c: -count[c])
    by_letter: dict[str, dict[str, list]] = {}
    for r in rows:
        a = (r["authors"] or "").split(", ")[0]
        by_letter.setdefault(_letter(library.last_name(a)) if a else "–", {}).setdefault(a, []).append(r)
    body, seen = [], []
    for letter in sorted(by_letter, key=lambda x: (x in "#–", x)):
        lid = "l" + {"#": "0", "–": "00"}.get(letter, letter)
        seen.append((letter, lid))
        body.append(f'<h2 id="{lid}">{E(letter)}</h2>')
        for a, bs in by_letter[letter].items():
            body.append(f'<section><h3>{E(a or t("without author"))}{f" <small class=mut>{len(bs)}</small>" if len(bs) > 1 else ""}</h3>'
                        + "".join(_card(r, cats) for r in bs) + "</section>")
    by_title = "".join(f'<a class="k{cats.index(r["category"]) if r["category"] in cats else "x"}" href="#b{r["id"]}">{E(r["title"] or "?")} <small>{E((r["authors"] or "").split(", ")[0])}</small></a>'
                       for r in sorted(rows, key=library.SORTS["title"]))
    radios = f'<input type="radio" name="k" id="kall" checked><label for="kall">{t("All")} {len(rows)}</label>' + "".join(
        f'<input type="radio" name="k" id="k{i}"><label for="k{i}">{E(category(c))} {count[c]}</label>' for i, c in enumerate(cats))
    rules = "".join(f"body:has(#k{i}:checked) .b:not(.k{i}),body:has(#k{i}:checked) section:not(:has(.k{i})),body:has(#k{i}:checked) .l a:not(.k{i}){{display:none}}" for i in range(len(cats)))
    rules += "body:not(:has(#kall:checked)) h2{height:0;margin:0;overflow:hidden}" if cats else ""
    n_auth = len({a for r in rows for a in (r["authors"] or "").split(", ") if a})
    d = time.strftime("%d.%m.%Y" if config.LANG == "de" else "%d %b %Y")
    page = (f'<!DOCTYPE html>\n<html lang="{config.LANG}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{t("Library")} {d}</title><style>{CSS}{rules}</style></head><body><header id="top"><h1>📚 {t("Library")}</h1>'
            f'<p>{t("{n} books by {a} authors, as of {d}", n=len(rows), a=n_auth, d=d)}</p></header>'
            f'<nav><a href="#az">A–Z</a><a href="#titles">{t("Titles")}</a>' + (f'<a href="#filter">{t("Filter")}</a>' if cats else "")
            + f'<input id="q" type="search" placeholder="{E(t("Search title, author, topic …"))}" aria-label="{E(t("Search title, author, topic …"))}"></nav><main>'
            f'<details class="x" id="az" open><summary>{t("By author")}</summary><div class="az">' + "".join(f'<a href="#{i}">{E(x)}</a>' for x, i in seen) + "</div></details>"
            + (f'<details class="x" id="filter" open><summary>{t("By category")}</summary><div class="f">{radios}</div></details>' if cats else "")
            + f'<details class="x" id="titles"><summary>{t("By title")}</summary><div class="l">{by_title}</div></details>'
            + "".join(body) + f'<a class="up" href="#top">↑ {t("To the top")}</a><p class="mut" style="font-size:13px">'
            + t("This file works offline. Search appears when it is opened in a browser that runs scripts (Mac, Android); on an iPhone use the lists, or ask in the chat.")
            + f"</p></main><script>{JS}</script></body></html>")
    return filename(), page.encode(), len(rows)


def make(fmt: str = "html") -> tuple[str, str, bytes, int]:
    if fmt == "csv":
        return filename("csv"), "text/csv", library.to_csv().encode("utf-8-sig"), len(library.rows())
    name, data, n = html_file()
    return name, "text/html", data, n
