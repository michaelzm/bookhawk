"""One test per bug that was found once. Offline, with invented books."""
import io, json, os, sqlite3, subprocess, sys, tempfile, time, unittest, urllib.error
from pathlib import Path
from unittest import mock

APP = Path(__file__).parent.parent / "app"
sys.path.insert(0, str(APP))
import _env  # noqa: E402,F401
from PIL import Image  # noqa: E402

import catalog, config, db, dialog, enrich, export, holds, identify as I, library, llm, main, process, reader  # noqa: E402
from identify import Match, book_key  # noqa: E402
from test_library import Base, Http  # noqa: E402
from test_matching import rec  # noqa: E402

CLOSE = {"author": "", "title": "", "extra": "", "numbers": "", "cut": False, "kind": "book"}


class Which(unittest.TestCase):
    def run_with(self, books, author, title, **close):
        with mock.patch.multiple(catalog, by_isbns=lambda xs: [], dnb=lambda *a, **k: books, dnb_query=lambda *a, **k: books, openlibrary=lambda *a, **k: [], ol_query=lambda *a, **k: []):
            return I.identify(author, title, {**CLOSE, "author": author, "title": title, **close}, web=False)

    def test_volumes_stay_apart(self):
        books = [rec("Mara Lind", f"Sternenreise Bd. {n}") for n in (1, 2, 3)]
        for n in (1, 2, 3):
            m = self.run_with(books, "Mara Lind", "Sternenreise", extra=f"Band {n}")
            self.assertEqual(m.record and m.record["title"], f"Sternenreise Bd. {n}")
        self.assertEqual(self.run_with(books, "Mara Lind", "Sternenreise").status, "unsure")
        m = self.run_with([rec("Mara Lind", "Sternenreise"), rec("Mara Lind", "Sternenreise 2")], "Mara Lind", "STERNENREISE II")
        self.assertEqual(m.record and m.record["title"], "Sternenreise 2")

    def test_a_record_with_the_volume_number_comes_first(self):
        books = [rec("Mara Lind", "Sternenreise"), rec("Mara Lind", "Sternenreise 2")]
        for extra, want in (("Band 2", "Sternenreise 2"), ("Band 1", "Sternenreise"), ("", "Sternenreise")):
            m = self.run_with(books, "Mara Lind", "Sternenreise", extra=extra); self.assertEqual(m.record and m.record["title"], want, extra)

    def test_another_book_of_the_author_is_no_substitute(self):
        m = self.run_with([rec("Hanna Vogt", "Der Tote im Fjord")], "HANNA VOGT", "DER TOTE IM MOOR")
        self.assertEqual((m.status, m.options[0]["title"]), ("unsure", "Der Tote im Fjord"))

    def test_hidden_letters_with_two_candidates(self):
        self.assertEqual(self.run_with([rec("Otto Meier", "Wintersturm"), rec("Anna Becker", "Wintersturm")], "…ER", "WINTERSTURM", cut=True).status, "unsure")
        house = [rec("Hanna Vogt", t) for t in ("Das Haus", "Das Haus der Vögel", "Das Haus am See")]
        self.assertEqual(self.run_with(house, "HANNA VOGT", "DAS HAUS D…", cut=True).status, "unsure")

    def test_old_spelling_of_a_publisher(self):
        books = [rec("Mara Lind", "Wintersturm", isbn=str(i), publisher=p, year=y) for i, (p, y) in enumerate((("Dt. Taschenbuch-Verl.", 1987), ("Dt. Taschenbuch-Verl.", 1994), ("dtv", 2018)))]
        self.assertNotIn("isbn", self.run_with(books, "Mara Lind", "Wintersturm", extra="dtv").record)

    def test_odd_answer_of_the_model(self):
        with mock.patch.object(catalog, "web_snippets", return_value=["x"]), mock.patch.object(llm, "ask_json", return_value=["Mara Lind – Kaltes Grab", None, 3]):
            self.assertEqual(I._from_web(I.Reading("", "KALTES…")), [])


class ModelPick(unittest.TestCase):
    """Several books fit and the model looks again: its opinion alone is not enough."""
    def pick(self, author, title, records, n=0):
        with mock.patch.multiple(catalog, by_isbns=lambda *a: [], dnb=lambda *a, **k: records, by_fragments=lambda *a: [records], openlibrary=lambda *a, **k: records), \
                mock.patch.object(I, "_look_again", return_value=n) as look:
            return I.identify("", "", {"author": author, "title": title, "extra": "", "numbers": "", "cut": True, "kind": "book"}, ["x.jpg"], False), look

    def test_few_letters_stay_a_question(self):
        m, look = self.pick("", "IM WI…", [rec("Mara Lind", "Im Winter"), rec("Ole Brandt", "Im Winter")])
        self.assertEqual(m.status, "unsure"); look.assert_not_called(); self.assertEqual(len(m.options), 2)

    def test_the_title_has_to_fit(self):
        books = [rec("Mara Lindqvist", "Nordlicht by Mara Lindqvist Omnibus"), rec("Mara Lindqvist", "Tauwetter")]
        with mock.patch.object(I, "_rank", side_effect=lambda rs, recs, how, known=None: [(0.96, r) for r in recs]), mock.patch.object(I, "_clear", return_value=False):
            self.assertEqual(self.pick("Mara Lindqvist", "SIR …", books)[0].status, "unsure")

    def test_an_outage_in_the_second_try_is_not_lost(self):
        with mock.patch.object(I, "identify", side_effect=[Match("unsure"), Match("unsure", note="offline")]):
            m, neighbour = I.both("A", "B", {"title": "C"}, agree=False)
        self.assertEqual((m.note, neighbour), ("offline", False))


class SameBook(unittest.TestCase):
    def match(self, author, title, records, cut=True):
        with mock.patch.multiple(catalog, by_isbns=lambda *a: [], dnb=lambda *a, **k: records, by_fragments=lambda *a: [records], openlibrary=lambda *a, **k: records):
            return I.identify("", "", {**CLOSE, "author": author, "title": title, "cut": cut}, (), False)

    def test_only_the_last_letters_are_hidden(self):
        books = [rec("Emilia Brandt", "Sturmland", subtitle="= Wuthering Fields"), rec("Emilia Brandt", "Wuthering Fields"), rec("Emilia Brandt", "Wuthering Fields + CD (NE)")]
        self.assertEqual(self.match("Emilia Brandt", "WUTHERING FIELD…", books).record["title"], "Wuthering Fields")

    def test_a_word_end_does_not_mean_the_title_ends(self):
        books = [rec("Ken Falk", "Die Spur"), rec("Ken Falk", "Die Spur der Wölfe")]
        self.assertEqual(self.match("KEN FALK", "Die Spur…", books).status, "unsure")
        books = [rec("Jo Rowan", "Henry Pott"), rec("Jo Rowan", "Henry Pott und der blaue Stein")]
        self.assertEqual(self.match("JO ROWAN", "HENRY P…", books).status, "unsure")

    def test_second_surname(self):
        self.assertTrue(I._same_work(rec("Miguel de Cervantes Saavedra", "Don Quijote"), rec("Miguel de Cervantes", "Don Quijote"), True))
        self.assertFalse(I._same_work(rec("Otto Meier", "Nordwind"), rec("Eva Roth", "Nordwind"), True))

    def test_edition_notes_are_no_title(self):
        self.assertEqual(self.match("Walter Scott", "IVANHOE", [rec("Walter Scott", "Ivanhoe: Gekürzte Ausgabe")], False).record["title"], "Ivanhoe")

    def test_the_name_as_printed(self):
        m = self.match("LEO TOLSTOY", "WAR AND PEACE", [rec("Lev Nikolaevič Tolstoj", "War and peace", resp="Leo Tolstoy")], False)
        self.assertEqual(m.record["authors"], ["Leo Tolstoy"])


class SeenTwice(unittest.TestCase):
    def spine(self, x1, x2, author="Mara Lind", title="Wintersturm", extra="", record=None, **kw):
        close = {**CLOSE, "author": author, "title": title, "extra": extra, **kw}
        return {"row": 0, "box": [x1, 0, x2, 900], "author": "", "title": "", "close": close, "agree": True, "match": Match("confirmed", record or rec("Mara Lind", "Wintersturm"), 1.0, "title")}

    def run_on(self, *spines, found=None):
        key = lambda m: book_key(m.record["title"], m.record["authors"]) if m.record else None
        with mock.patch.object(process, "identify", return_value=found or Match("unsure")) as look:
            return process._seen_twice(list(spines), key), look

    def test_two_copies_side_by_side_stay_two(self):
        self.assertEqual(len(self.run_on(self.spine(0, 100), self.spine(85, 190))[0]), 2)

    def test_one_book_in_two_boxes_counts_once(self):
        whole = self.spine(0, 120); out, _ = self.run_on(self.spine(30, 70, cut=True), whole)
        self.assertEqual(out, [whole])

    def test_a_thin_spine_next_to_big_letters(self):
        thin = self.spine(0, 60, extra="Kleines Handbuch der Wolkenkunde"); other = rec("Otto Meier", "Kleines Handbuch der Wolkenkunde")
        out, look = self.run_on(thin, self.spine(30, 120), found=Match("confirmed", other, 1.0, "title"))
        self.assertEqual((len(out), out[0]["match"].record, look.call_args.args), (2, other, ("", "Kleines Handbuch der Wolkenkunde")))

    def test_a_lone_short_word_is_a_question(self):
        self.assertTrue(I._thin([I.Reading("", "LEAK")])); self.assertFalse(I._thin([I.Reading("Ole Brandt", "LEAK")])); self.assertFalse(I._thin([I.Reading("", "Wintersturm")]))


class Pieces(unittest.TestCase):
    def test_a_long_book_across_two_pieces(self):
        b = lambda title, x1, x2, piece: {"author": "", "title": title, "edge": True, "piece": piece, "box": [x1, 0, x2, 90]}
        got = reader.merge([b("DER BLAUE", 300, 1027, 0), b("BLAUE REIHER", 667, 1080, 1)])
        self.assertEqual([k["box"] for k in got], [[300, 0, 1080, 90]])

    def test_leaning_books_by_one_author(self):
        b = lambda n, x, piece, edge=False: {"author": "Mara Lind", "title": f"{n}", "edge": edge, "piece": piece, "box": [x, 0, x + 60, 300]}
        names = ["Wintersturm", "Sommerregen", "Herbstlaub", "Nordwind"]
        got = reader.merge([b(names[0], 0, 0), b(names[1], 30, 0), b(names[2], 60, 0)] + [b(names[1], 31, 1), b(names[2], 61, 1), b(names[3], 90, 1)])
        self.assertEqual([k["title"] for k in got], names)


class Outage(Base):
    def test_no_answer_is_not_no_book(self):
        with mock.patch.object(config, "USE_DNB", True), mock.patch.object(catalog, "fetch", side_effect=OSError("down")):
            m = I.identify("Mara Lind", "Wintersturm", None, web=False)
        self.assertEqual((m.status, m.note), ("unsure", "offline"))

    def test_error_pages_are_not_kept(self):
        sru = '<searchRetrieveResponse xmlns="http://www.loc.gov/zing/srw/">%s</searchRetrieveResponse>'
        for word, page, lost, kept in (("maintenance", "<html>maintenance</html>", 1, 0), ("trouble", sru % "<uri>info:srw/diagnostic/1/2</uri>", 1, 0), ("syntax", sru % "<uri>info:srw/diagnostic/1/10</uri>", 0, 1)):
            answer = mock.MagicMock(status=200); answer.__enter__.return_value = answer; answer.read.return_value = page.encode()
            with self.subTest(word), mock.patch.object(config, "USE_DNB", True), mock.patch("urllib.request.urlopen", return_value=answer):
                before = catalog.lost(); self.assertEqual(catalog.dnb_query(f"tit={word}"), [])
                self.assertEqual((catalog.lost() - before, db.val("SELECT COUNT(*) FROM http_cache WHERE url LIKE ?", (f"%{word}%",))), (lost, kept))

    def test_photo_is_read_again_later(self):
        buf = config.DATA / "p.jpg"; Image.new("RGB", (400, 300), "white").save(buf)
        process.start(); process.add_photo(buf.read_bytes(), ".jpg"); process.finish()
        sid = db.val("SELECT id FROM sessions WHERE status='queued'")
        for e in (catalog.Offline("x"), llm.ModelDown("x")):
            with mock.patch.object(process, "read_and_identify", side_effect=e):
                process.process(sid)
            self.assertEqual((db.val("SELECT status FROM sessions"), db.val("SELECT processed FROM photos")), ("failed", None))
            r = process.finish(); self.assertEqual((r["queued"], r["photos"], db.val("SELECT status FROM sessions")), (True, 1, "queued"))

    def test_details_are_asked_for_again(self):
        db.run("UPDATE books SET enriched=1"); db.update_book(self.ids[0], {"enriched": None, "category": None}); enrich._wait.clear()
        def down(*a, **k):
            catalog._lost(OSError()); return []
        with mock.patch.multiple(config, USE_OPENLIBRARY=True), mock.patch.multiple(catalog, ol_query=down, openlibrary=down, PRIVATE=[]):
            enrich.facts(self.ids[0]); self.assertIsNone(db.val("SELECT enriched FROM books WHERE id=?", (self.ids[0],))); self.assertFalse(enrich._due(self.ids[0]))
            self.assertEqual(enrich.pending(), 0)                                # nothing to do right now: the worker must not spin
            for _ in range(5):
                enrich.facts(self.ids[0])
        self.assertIsNotNone(db.val("SELECT enriched FROM books WHERE id=?", (self.ids[0],)))


    def test_refused_cover_and_description_come_later(self):
        good = {"source": "Open Library", "title": "Wintersturm", "authors": ["Mara Lind"], "ol_key": "/works/OL1W", "cover_i": 7, "subjects": []}
        picture = io.BytesIO(); Image.new("RGB", (200, 300), "red").save(picture, "JPEG"); up = [False]
        def fetch(url, binary=False, **kw):
            if not up[0]:
                raise catalog.Blocked("covers")
            return picture.getvalue() if binary else json.dumps({"description": "A storm cuts off a village for a week, and one of the guests is a murderer."})
        b = self.ids[0]; db.run("UPDATE books SET enriched=1, category='Novel'"); db.update_book(b, {"enriched": None, "summary": None}); enrich._wait.clear()
        with mock.patch.object(config, "USE_OPENLIBRARY", True), mock.patch.multiple(catalog, fetch=fetch, ol_query=lambda *a, **k: [good], openlibrary=lambda *a, **k: [good], PRIVATE=[]):
            enrich.facts(b); r = db.one("SELECT * FROM books WHERE id=?", (b,)); self.assertEqual((r["cover"], r["enriched"], r["category"]), (None, None, "Novel"))
            up[0] = True
            enrich.facts(b); r = db.one("SELECT * FROM books WHERE id=?", (b,)); self.assertEqual((r["cover"], r["category"]), (f"{b}.jpg", None)); self.assertIsNotNone(r["enriched"])

    def test_failed_photos_show_in_the_status(self):
        db.run("INSERT INTO sessions (id, status) VALUES (900, 'failed')"); db.run("INSERT INTO photos (session_id, file) VALUES (900, 'x.jpg')")
        self.assertEqual(process.state()["failed_photos"], 1)


class Answers(Base):
    def setUp(self):
        super().setUp()
        self.b = db.insert_book({"title": "WINTERST", "read_title": "WINTERST", "read_author": "", "key": "raw:winterst|", "status": "unsure",
                                 "options": [{"source": "DNB", "title": "Wintersturz", "authors": ["Otto Meier"], "year": 2001, "isbn": "1"}, {"source": "DNB", "title": "Winterstille", "authors": ["Eva Roth"]}]})
        dialog.remember("7", self.b)
        self.row = lambda bid=None: db.one("SELECT * FROM books WHERE id=?", (bid or self.b,))

    def say(self, text):
        with mock.patch.object(llm, "ask_json", side_effect=llm.ModelDown("off")), mock.patch.object(llm, "ask", side_effect=llm.ModelDown("off")):
            return dialog.reply("7", text)

    def test_replies_that_name_no_book_save_nothing(self):
        for text in ("nein", "3", "0"):
            self.say(text); self.assertEqual(self.row()["status"], "unsure", text)
        self.say("Das ist ein Brettspiel, kein Buch"); self.assertEqual(self.row()["status"], "dropped")

    def heard(self, bid, text, **said):
        d = {"kind": "book", "choice": 0, "author_said": "", "new_author": "", "title_said": "", "new_title": "", "read_state": "", "stars": 0, **said}
        with mock.patch.object(llm, "ask_json", return_value=d), mock.patch.object(llm, "ask", return_value="I have saved it, you have read it and gave it five stars."):
            return dialog.answer(db.one("SELECT * FROM books WHERE id=?", (bid,)), text)

    def test_clear_words_do_not_need_the_model(self):
        with mock.patch.object(llm, "ask_json", side_effect=AssertionError("asked")), mock.patch.object(llm, "ask", side_effect=llm.ModelDown("off")):
            dialog.reply("7", "2"); self.assertEqual(self.row()["title"], "Winterstille")
            db.update_book(self.b, {"status": "unsure"}); dialog.reply("7", "x"); self.assertEqual(self.row()["status"], "dropped")

    def test_nothing_is_saved_without_a_title(self):
        db.update_book(self.b, {"read_title": "…", "read_author": "…NTANE", "options": None}); self.heard(self.b, "Jenny", author_said="new", new_author="Jenny Treibel")
        self.assertEqual(self.row()["status"], "unsure")
        with mock.patch.object(dialog, "identify", side_effect=lambda a, t, c, **k: Match("confirmed", rec("Theodor Fontane", "Frau Jenny Treibel"), 1.0) if "Jenny" in c["title"] else Match("unsure")):
            self.heard(self.b, "none, it is frau jenny treibel", author_said="new", new_author="Frau Jenny Treibel")
        self.assertEqual((self.row()["authors"], self.row()["title"]), ("Theodor Fontane", "Frau Jenny Treibel"))

    def test_sold_books_leave_the_library(self):
        self.heard(self.ids[0], "sold", kind="gone"); self.assertEqual(self.row(self.ids[0])["status"], "dropped")

    def test_the_answer_claims_nothing_that_did_not_happen(self):
        r = self.heard(self.ids[0], "hm"); self.assertIn("did not understand", r["reply"])
        r = self.heard(self.ids[0], "right", title_said="correct"); self.assertEqual(r["reply"], "✅ Saved: Mara Lind – Wintersturm")

    def test_names_the_model_makes_up_are_ignored(self):
        with mock.patch.object(dialog, "lookup", return_value=None) as look:
            self.heard(self.b, "all wrong, it is Schneeblind", author_said="new", new_author="Alessandro Manzoni", title_said="new", new_title="Schneeblind")
            self.assertEqual(look.call_args.args[:2], ("", "Schneeblind"))
            self.heard(self.ids[0], "no, that is Schneeblind", author_said="wrong", title_said="new", new_title="Schneeblind")
            self.assertEqual(look.call_args.args[:2], ("Mara Lind", "Schneeblind"))

    def test_the_owners_spelling_counts(self):
        self.assertEqual(dialog._respell("Frankenstien", "it's Frankenstein by Mary Shelley"), "Frankenstein")
        self.assertEqual(dialog._respell("Wintersturm", "ja, Winter ist ein Sturm"), "Wintersturm")

    def test_lending_by_reply(self):
        r = self.heard(self.ids[0], "lent it to Tom", lent_to="Tom"); self.assertEqual(self.row(self.ids[0])["lent_to"], "Tom"); self.assertIn("Mara Lind", r["reply"])
        self.heard(self.ids[1], "nice", lent_to="Tom"); self.assertIsNone(self.row(self.ids[1])["lent_to"])

    def test_no_year_of_some_other_edition(self):
        books = [rec("Thomas Mann", "Buddenbrooks", year=2026, isbn="1", publisher="X"), rec("Thomas Mann", "Buddenbrooks", year=1901)]
        with mock.patch.multiple(catalog, dnb=lambda *a, **k: books, openlibrary=lambda *a, **k: [], by_fragments=lambda *a: []):
            r = dialog.lookup("", "Buddenbrooks", None, "Heinrich Mann"); self.assertEqual((r["authors"], r.get("year"), r.get("isbn")), (["Thomas Mann"], None, None))

    def test_half_a_name_is_wrong(self):
        books = [rec("Heinrich Mann", "Buddenbrooks"), rec("Thomas Mann", "Buddenbrooks"), rec("Thomas Mann", "Buddenbrooks"), rec("Eva Roth", "Buddenbrooks")]
        with mock.patch.multiple(catalog, dnb=lambda *a, **k: books, openlibrary=lambda *a, **k: [], by_fragments=lambda *a: []):
            self.assertEqual(dialog.lookup("", "Buddenbrooks", None, "Heinrich Mann")["authors"], ["Thomas Mann"])

    def test_a_number_can_be_a_title(self):
        self.say("1984"); self.assertEqual(self.row()["title"], "1984")

    def test_second_answer_replaces_everything(self):
        self.say("1"); db.update_book(self.b, {"summary": "About Wintersturz.", "category": "Novel", "cover": "x.jpg"})
        self.say("Eva Roth - Schneeblind"); r = self.row()
        self.assertEqual((r["title"], r["year"], r["isbn"], r["summary"], r["category"], r["cover"]), ("Schneeblind", None, None, None, None, None))

    def test_words_about_a_merged_spine_reach_the_real_book(self):
        self.say("Mara Lind - Wintersturm"); self.assertEqual(self.row()["status"], "dropped")
        with mock.patch.object(dialog, "understand", return_value={"kind": "book", "choice": 0, "author": "Mara Lind", "title": "Wintersturm", "wrong_author": "", "changed": False, "confirmed": True, "read_state": "read", "stars": 4}):
            dialog.reply("7", "read it, 4 stars")
        self.assertEqual((self.row(self.ids[0])["my_rating"], self.row()["status"]), (4, "dropped"))

    def test_a_wish_on_the_shelf_is_owned(self):
        w = library.add({"title": "Schnee", "authors": "Eva Roth", "key": book_key("Schnee", "Eva Roth"), "status": "user", "wish": 1})
        db.update_book(self.b, {"photo_id": 5, "row_no": 1, "pos": 2})
        self.say("Eva Roth - Schnee"); self.assertEqual((self.row(w)["wish"], self.row(w)["photo_id"]), (0, 5))

    def test_undo_removes_what_came_in_later(self):
        b = self.ids[1]; db.update_book(b, {"enriched": 1})
        with mock.patch.object(dialog, "lookup", return_value=None):
            dialog.edit(b, {"title": "Mordfall", "author": "Otto Roth"})
        db.update_book(b, {"description": "About Mordfall", "series": "Mord 3", "rating": 1.0}); library.undo(); r = self.row(b)
        self.assertEqual((r["title"], r["description"], r["series"], r["rating"]), ("Der blaue Reiher", None, None, 4.9))


class Shelf(Base):
    def store(self, *spines, photo=1):
        s = [{"row": 0, "pos": i, "box": [10 + 40 * i, 10, 40 + 40 * i, 200], "author": a, "title": t, "close": None, "match": m} for i, (a, t, m) in enumerate(spines)]
        return process.store(photo, s, Image.new("RGB", (400, 300)), None)

    def test_what_the_owner_said_is_remembered(self):
        b = db.insert_book({"title": "Schneeland", "authors": "Otto Roth", "read_title": "SCHNEELAN", "read_author": "O ROTH", "key": book_key("Schneeland", "Otto Roth"), "status": "user"})
        n = self.store(("O ROTH", "SCHNEELAN", Match("unsure"))); self.assertEqual((n["known"], n["unsure"]), (1, 0))
        n = self.store(("O ROTH", "SCHNEELAN", Match("corrected", rec("Eva Roth", "Schnee"), 0.9, "title")), photo=2); self.assertEqual((n["known"], n["new"]), (1, 0))
        self.assertEqual(db.val("SELECT title FROM books WHERE id=?", (b,)), "Schneeland")

    def test_unknown_volumes_are_separate_questions(self):
        sp = [{"row": 0, "pos": i, "box": [0, 0, 20, 90], "author": "MARA LIND", "title": "STERNENREISE", "match": Match("unsure"), "close": {"author": "MARA LIND", "title": "STERNENREISE", "extra": f"Band {n}"}} for i, n in enumerate((1, 2, 3))]
        self.assertEqual(process.store(1, sp, Image.new("RGB", (100, 100)), None)["unsure"], 3)
        self.assertEqual([r["read_title"] for r in db.q("SELECT read_title FROM books WHERE status='unsure' ORDER BY pos")], ["STERNENREISE Band 1", "STERNENREISE Band 2", "STERNENREISE Band 3"])

    def test_questions_without_signal_can_be_answered(self):
        self.store(("", "NORDW", Match("unsure"))); b = db.val("SELECT id FROM books WHERE status='unsure'")
        first, again = dialog.ask_next(), dialog.ask_next()                      # unanswered: it comes again
        self.assertIn(f"book {b} is", first["questions"][0]["text"]); self.assertEqual([q["id"] for q in again["questions"]], [b])

    def test_unreadable_spines_are_separate_questions(self):
        self.assertEqual(self.store(("", "…", Match("unsure")), ("", "", Match("unsure")))["unsure"], 2)

    def test_removed_wish_is_owned_when_it_is_on_the_shelf(self):
        w = library.add({"title": "Schnee", "authors": "Eva Roth", "key": book_key("Schnee", "Eva Roth"), "status": "user", "wish": 1}); dialog.remove(w)
        n = self.store(("Eva Roth", "Schnee", Match("confirmed", rec("Eva Roth", "Schnee"), 1.0, "title"))); r = db.one("SELECT * FROM books WHERE id=?", (w,))
        self.assertEqual((n["new"], r["wish"], r["status"]), (1, 0, "confirmed"))

    def test_cancelled_photos_are_deleted(self):
        buf = config.DATA / "p.jpg"; Image.new("RGB", (40, 30)).save(buf)
        process.start(); s = process.add_photo(buf.read_bytes(), ".jpg")["session"]; process.cancel()
        self.assertFalse((config.DATA / "photos" / f"s{s}").exists())

    def test_one_odd_spine_does_not_lose_the_photo(self):
        sp = [{"row": 0, "pos": i, "box": [0, 0, 20, 90], "author": "", "title": t, "close": None, "agree": True} for i, t in enumerate(("A", "B"))]
        with mock.patch.object(reader, "read_photo", return_value=sp), mock.patch.object(process, "both", side_effect=[KeyError("x"), (Match("unsure"), False)]):
            self.assertEqual(len(process.read_and_identify(Image.new("RGB", (100, 100)))), 2)


class Web(Http):
    test_pages = test_api = test_web_pages_cannot_use_the_api = test_token = None

    def test_health_check_does_not_keep_the_machine_awake(self):
        with mock.patch.object(holds, "hold") as h:
            self.get("/api/ping", api=False); self.assertFalse(h.called)
            self.get("/", api=False); self.assertTrue(h.called)

    def test_search_by_meaning_keeps_the_filters(self):
        db.update_book(self.ids[0], {"read_state": "read"}); rows = library.rows()
        with mock.patch.object(library, "similar", return_value=[(0.9, r) for r in rows]):
            d = json.loads(self.get("/api/search?q=storm&mode=meaning&read=unread")[1]); self.assertEqual({b["id"] for b in d["books"]}, set(self.ids[1:]))
        d = json.loads(self.get("/api/search?q=lind&mode=meaning")[1]); self.assertEqual(d["hits"], 2); self.assertIn("not available", d["hint"])

    def test_filters_in_the_file_leave_jump_marks(self):
        h = export.html_file()[1].decode(); self.assertIn("[hidden]{display:none!important}", h); self.assertNotIn("h2{display:none}", h)


class Migration(unittest.TestCase):
    def test_books_of_version_1_are_recognised(self):
        with tempfile.TemporaryDirectory() as d:
            c = sqlite3.connect(f"{d}/books.db")
            c.executescript("""CREATE TABLE books (id INTEGER PRIMARY KEY, key TEXT, title TEXT, authors TEXT, read_title TEXT, read_author TEXT, status TEXT, language TEXT, updated REAL, created REAL);
                               CREATE TABLE sessions (id INTEGER PRIMARY KEY, started REAL, last_photo REAL, closed REAL, status TEXT, summary TEXT);""")
            c.executemany("INSERT INTO books (id,key,title,authors,read_title,read_author,status,language) VALUES (?,?,?,?,?,?,?,?)", [
                (1, "der blaue reiher|vogt", "Der blaue Reiher", "Hanna Vogt", "BLAUE REIHER", "", "bestaetigt", "Deutsch"),
                (2, "raw:winter sturm|", None, None, "WINTER STURM", "", "unsicher", None), (3, "user:x|", "Nordwind (Nordland, #1)", "Otto Meier", "", "", "nutzer", "Englisch")])
            c.commit(); c.close()
            code = "import db; from identify import book_key, raw_key; db.init(); r = db.q('SELECT key, language, status FROM books ORDER BY id'); " \
                   "assert [x['key'] for x in r] == [book_key('Der blaue Reiher', 'Hanna Vogt'), raw_key('', 'WINTER STURM'), book_key('Nordwind', 'Otto Meier')], [x['key'] for x in r]; " \
                   "assert [(x['language'], x['status']) for x in r] == [('de', 'confirmed'), (None, 'unsure'), ('en', 'user')]"
            p = subprocess.run([sys.executable, "-c", code], cwd=APP, env={**os.environ, "BOOKHAWK_DATA": d}, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr[-600:])


class Plugin(unittest.TestCase):
    def test_manifest_can_be_read(self):
        """Plain text with a colon inside must be quoted, or Hermes cannot load the plugin."""
        for n, line in enumerate((APP.parent / "hermes-plugin" / "plugin.yaml").read_text().splitlines(), 1):
            value = line.split(": ", 1)[1].strip() if ": " in line else ""
            if value and value[0] not in "\"'[{":
                self.assertNotRegex(value, r": |\s#|\{", f"line {n}")

    def load(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("bh_plugin", APP.parent / "hermes-plugin" / "__init__.py"); p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
        return p

    def test_hermes_decides_who_may_send_photos(self):
        p = self.load(); src = mock.Mock(user_id="+100", user_id_alt=None); gw = lambda ok: mock.Mock(_is_user_authorized=lambda s: ok)
        with mock.patch.dict(os.environ, {"SIGNAL_ALLOWED_USERS": "+200"}):
            self.assertEqual([p._allowed(gw(True), src), p._allowed(gw(False), src), p._allowed(object(), src), p._allowed(mock.Mock(), src)], [True, False, False, False])
            src.user_id = "+200"; self.assertTrue(p._allowed(object(), src))

    def test_words_and_commands(self):
        p = self.load()
        act = lambda s: p._action(s.split())
        self.assertEqual([act(s) for s in ("", "start", "start living room", "done", "On Writing", "cancel culture", "aus Liebe", "undo", "file")],
                         ["status", "start", "start", "done", None, None, None, "undo", "file"])


del Http, Base
if __name__ == "__main__":
    unittest.main()
