"""Texts people see. English is the source; German is complete; another language needs one more dict (or falls back)."""
import config

DE = {
    # page
    "Library": "Bücher", "books": "Bücher", "authors": "Autoren", "unsure": "unsicher", "Authors": "Autoren", "Shelves": "Regale", "Titles": "Titel",
    "All": "Alle", "Unsure": "Unsicher", "Corrected by you": "Von dir korrigiert", "Dropped": "Verworfen", "Wishlist": "Wunschliste", "Lent": "Verliehen",
    "Title, author, topic, publisher …": "Titel, Autor, Thema, Verlag …", "All categories": "Alle Kategorien", "All languages": "Alle Sprachen",
    "title": "Titel", "author": "Autor", "rating": "Bewertung", "year": "Jahr", "newest": "Neu", "shelf order": "Regal", "No books found.": "Keine Bücher gefunden.",
    "{n} hits": "{n} Treffer", "Author": "Autor", "Original title": "Originaltitel", "Series": "Reihe", "Year": "Jahr", "Publisher": "Verlag", "Pages": "Seiten",
    "Language": "Sprache", "Translation": "Übersetzung", "Rating": "Bewertung", "My rating": "Meine Bewertung", "My note": "Meine Notiz", "Read": "Gelesen",
    "Lent to": "Verliehen an", "Status": "Status", "On the spine": "Auf dem Rücken", "Found on": "Fundort", "Photo {n}": "Foto {n}", "row {n}": "Reihe {n}",
    "{n} copies": "{n} Exemplare", "Catalogue": "Katalog", "What is it about?": "Worum geht's?", "summarised from {src}": "zusammengefasst aus: {src}",
    "Description": "Beschreibung", "Spine on the shelf:": "Buchrücken im Regal:", "Place": "Ort", "similar": "ähnlich", "Similar books": "Ähnliche Bücher",
    "as one file": "als eine Datei", "confirmed": "bestätigt", "corrected": "ergänzt", "user": "von dir", "dropped": "verworfen",
    "unread": "ungelesen", "reading": "lese ich", "read": "gelesen", "stopped": "abgebrochen", "identified by": "erkannt über",
    "how:isbn": "Nummer auf dem Rücken", "how:title": "Titel", "how:fragments": "sichtbare Buchstaben", "how:web": "Websuche", "how:model": "Vergleich mit Katalog", "how:user": "dich",
    "how:import": "Import",
    # file for the phone
    "{n} books by {a} authors, as of {d}": "{n} Bücher von {a} Autoren, Stand {d}", "By author": "Nach Autor", "By title": "Nach Titel", "By category": "Nach Kategorie",
    "Filter": "Filter", "without author": "ohne Autor", "To the top": "Nach oben", "Search title, author, topic …": "Titel, Autor, Thema suchen …",
    "This file works offline. Search appears when it is opened in a browser that runs scripts (Mac, Android); on an iPhone use the lists, or ask in the chat.":
        "Diese Datei funktioniert ohne Internet. Ein Suchfeld erscheint, wenn der Browser Skripte ausführt (Mac, Android); auf dem iPhone helfen die Listen, oder du fragst im Chat.",
    # messages
    "not found": "nicht gefunden", "Books mode is on. Send me photos of your shelves: straight from the front, well lit, one or two boards per photo read best. Then {done} (or {cancel}).":
        "Bücher-Modus an. Schick mir Fotos deiner Regale: gerade von vorne, gut beleuchtet, ein oder zwei Bretter pro Foto sind am besten lesbar. Dann {done} (oder {cancel}).",
    "Books mode is already on, {n} photo(s) so far. Keep going, then {done}.": "Bücher-Modus läuft schon, {n} Foto(s) bisher. Weiter fotografieren, dann {done}.",
    "Books mode ended, photos discarded.": "Bücher-Modus beendet, Fotos verworfen.", "No photos received, books mode ended.": "Keine Fotos erhalten, Bücher-Modus beendet.",
    "I will write when I am done.": "Ich melde mich, wenn ich fertig bin.", "Ask me for the status then; {more} shows unclear spines.": "Frag mich dann nach dem Stand; {more} zeigt unklare Buchrücken.",
    "web search": "Websuche", "Tell me what it is, e.g. “book {id} is …” or “book {id} is not a book”.": "Sag mir, was es ist, z. B. „Buch {id} ist …“ oder „Buch {id} ist kein Buch“.", "{n} photo(s) received. I am reading the spines and checking them against library catalogues (about {a}–{b} min).":
        "{n} Foto(s) erhalten. Ich lese jetzt die Buchrücken und gleiche sie mit Bibliothekskatalogen ab (etwa {a}–{b} Min).",
    "No photo for {m} minutes, so I am reading the {n} photo(s) now.": "Seit {m} Minuten kam kein Foto mehr, ich lese jetzt die {n} Foto(s).",
    "Books mode is not on. Start it with {start}.": "Es läuft keine Bücher-Sitzung. Starte mit {start}.",
    "Something went wrong while reading ({e}). The photos are saved; I will try again after the next {done}.":
        "Beim Lesen ist etwas schiefgegangen ({e}). Die Fotos sind gespeichert; nach dem nächsten {done} versuche ich es noch einmal.",
    "{p} photo(s) read in {m} min": "{p} Foto(s) gelesen in {m} Min", "{n} new books": "{n} neue Bücher", "{n} already known": "{n} schon bekannt",
    "{n} unclear, I am sending you pictures": "{n} unklar, dazu schicke ich dir Bilder", "{n} photo(s) could not be read": "{n} Foto(s) konnte ich nicht lesen",
    "Library: {n} books. Ratings, topics and summaries follow in a few minutes.": "Bibliothek: {n} Bücher. Bewertungen, Themen und Inhalt kommen in den nächsten Minuten.",
    "Which book is this? (marked red)": "Welches Buch ist das? (rot markiert)", "I can read: {t}": "Lesbar ist: {t}", "nothing": "nichts",
    "Is it one of these?": "Ist es eins davon?", "Reply to this picture in your own words: a number, the title, or “not a book”.":
        "Antworte auf dieses Bild, wie du magst: Nummer, Titel oder „kein Buch“.",
    "{n} more unclear ones. {more} sends the next ones.": "{n} weitere sind unklar. {more} schickt die nächsten.", "No open questions about books.": "Keine offenen Fragen zu Büchern.",
    "Saved: {b}": "Gespeichert: {b}", "Saved as you wrote it: {b}. No catalogue knows it.": "So übernommen, wie du es schreibst: {b}. In keinem Katalog gefunden.",
    "{b} was already in the library.": "{b} war schon in der Bibliothek.", "Removed.": "Entfernt.", "Skipped.": "Übersprungen.",
    "I did not understand that. Please send the title, or “not a book”.": "Das habe ich nicht verstanden. Schick mir bitte den Titel oder „kein Buch“.",
    "Your library: {n} books, as of {d}": "Deine Bibliothek: {n} Bücher, Stand {d}", "The library is empty. Start with {start}.": "Die Bibliothek ist noch leer. Fang mit {start} an.",
}
LANG_NAMES = {"de": {"de": "Deutsch", "en": "Englisch", "fr": "Französisch", "es": "Spanisch", "it": "Italienisch", "nl": "Niederländisch", "sv": "Schwedisch", "no": "Norwegisch",
                     "da": "Dänisch", "la": "Latein", "tr": "Türkisch", "pl": "Polnisch", "ru": "Russisch", "pt": "Portugiesisch"},
              "en": {"de": "German", "en": "English", "fr": "French", "es": "Spanish", "it": "Italian", "nl": "Dutch", "sv": "Swedish", "no": "Norwegian",
                     "da": "Danish", "la": "Latin", "tr": "Turkish", "pl": "Polish", "ru": "Russian", "pt": "Portuguese"}}
# one category per book: key -> German name
CATEGORIES = {
    "Crime & Thriller": "Krimi & Thriller", "Science Fiction": "Science-Fiction", "Fantasy": "Fantasy", "Horror": "Horror", "Historical Novel": "Historischer Roman",
    "Romance": "Liebesroman", "Novel": "Roman & Erzählung", "Classic": "Klassiker", "Humour": "Humor", "Children & Young Adult": "Kinder & Jugend", "Comic": "Comic",
    "Biography & Memoir": "Biografie & Erinnerung", "History & Politics": "Geschichte & Politik", "Science & Nature": "Wissenschaft & Natur", "Philosophy & Religion": "Philosophie & Religion",
    "Psychology & Self-help": "Psychologie & Ratgeber", "Business & Money": "Wirtschaft & Finanzen", "Health & Food": "Gesundheit & Kochen", "Travel": "Reise", "Art & Music": "Kunst & Musik",
    "Home & Hobby": "Haus & Hobby", "Computers & Technology": "Computer & Technik", "Language & Reference": "Sprache & Nachschlagewerk", "Other": "Sonstiges",
}
COMMANDS = {"en": {"start": "/books start", "done": "/books done", "cancel": "/books cancel", "more": "/books more", "list": "/books file"},
            "de": {"start": "/buchan", "done": "/buchaus", "cancel": "/buchabbruch", "more": "/buchmehr", "list": "/buchliste"}}
CMD = COMMANDS.get(config.LANG, COMMANDS["en"])
LANGUAGE = {"de": "German", "en": "English"}.get(config.LANG, config.LANG)           # for prompts


def t(s: str, **kw) -> str:
    s = DE.get(s, s) if config.LANG == "de" else s
    return s.format(**{**CMD, **kw}) if "{" in s else s


def number(n) -> str:
    return f"{n or 0:,}".replace(",", ".") if config.LANG == "de" else f"{n or 0:,}"


def category(c: str | None) -> str:
    return (CATEGORIES.get(c, c) if config.LANG == "de" else c) or ""


def lang_name(code: str | None) -> str:
    return LANG_NAMES.get(config.LANG, LANG_NAMES["en"]).get(code or "", code or "")


def how(h: str | None) -> str:
    s = t(f"how:{h}")
    return {"isbn": "number on the spine", "title": "title", "fragments": "visible letters", "web": "web search", "model": "comparison with the catalogue",
            "user": "you", "import": "import"}.get(h or "", "") if s.startswith("how:") else s
