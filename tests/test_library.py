"""Library, dialogue, API and the file for the phone, offline and without a model."""
import json, sys, threading, unittest, urllib.error, urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent / "app"))
import _env  # noqa: E402,F401
from PIL import Image  # noqa: E402

import catalog, config, db, dialog, export, i18n, library, llm, main, process  # noqa: E402
from identify import Match  # noqa: E402

BOOKS = [("Mara Lind", "Wintersturm", {"category": "Crime & Thriller", "rating": 4.1, "ratings": 900, "language": "de", "summary": "A storm cuts off a village."}),
         ("Hanna Vogt", "Der blaue Reiher", {"category": "Novel", "rating": 4.9, "ratings": 2}), ("Mara Lind", "Winterlicht", {"category": "Crime & Thriller"})]


class Base(unittest.TestCase):
    def setUp(self):
        db.init()
        for t in ("books", "changes", "questions", "sightings", "photos", "sessions", "passages", "details"):
            db.run(f"DELETE FROM {t}")
        self.ids = [db.insert_book({"title": t, "authors": a, "key": dialog.book_key(t, a), "status": "confirmed", **kw}) for a, t, kw in BOOKS]


class Library(Base):
    def test_search_words_and_typos(self):
        self.assertEqual(len(library.find("lind")), 2)
        self.assertEqual([r["title"] for r in library.find("Lind Sturm")], ["Wintersturm"])
        self.assertEqual(len(library.find("Reyher")), 1)
        self.assertEqual(library.find("Tolstoi"), [])

    def test_few_votes_do_not_win(self):
        best = sorted(library.rows(), key=library.SORTS["rating"])[0]
        self.assertEqual(best["title"], "Wintersturm")

    def test_change_and_undo(self):
        dialog.edit(self.ids[0], {"read_state": "read", "my_rating": 5})
        r = db.one("SELECT * FROM books WHERE id=?", (self.ids[0],)); self.assertEqual((r["read_state"], r["my_rating"]), ("read", 5)); self.assertTrue(r["read_on"])
        library.undo()
        r = db.one("SELECT * FROM books WHERE id=?", (self.ids[0],)); self.assertEqual((r["read_state"], r["my_rating"], r["read_on"]), (None, None, None))
        self.assertIsNone(library.undo())

    def test_remove_and_bring_back(self):
        dialog.remove(self.ids[1]); self.assertEqual(len(library.rows()), 2)
        library.undo(); self.assertEqual(len(library.rows()), 3)

    def test_add_undo_removes_it(self):
        self.assertTrue(dialog.add({"title": "Nordwind", "author": "Otto Meier"})["saved"]); self.assertEqual(len(library.rows()), 4)
        library.undo(); self.assertEqual(len(library.rows()), 3)

    def test_wish_then_bought(self):
        dialog.add({"title": "Nordwind", "wish": True}); self.assertEqual((len(library.rows()), len(library.rows("wish"))), (3, 1))
        self.assertTrue(dialog.add({"title": "Nordwind"})["was_on_wishlist"]); self.assertEqual((len(library.rows()), len(library.rows("wish"))), (4, 0))

    def test_no_doubles(self):
        self.assertIn("already", dialog.add({"title": "Wintersturm", "author": "Mara Lind"})["error"])

    def test_bad_values_are_refused(self):
        for bad in ({"my_rating": 9}, {"read_state": "eaten"}, {"lent_on": "yesterday"}):
            with self.assertRaises(ValueError):
                dialog.edit(self.ids[0], bad)

    def test_lending(self):
        dialog.edit(self.ids[0], {"lent_to": "Alex"}); self.assertEqual(len(library.rows("lent")), 1)
        dialog.edit(self.ids[0], {"lent_to": ""}); r = db.one("SELECT * FROM books WHERE id=?", (self.ids[0],)); self.assertEqual((r["lent_to"], r["lent_on"]), (None, None))

    def test_csv_has_no_formulas(self):
        db.insert_book({"title": "=HYPERLINK(1)", "authors": "X", "status": "user", "key": "x"})
        self.assertIn("'=HYPERLINK(1)", library.to_csv())


class PhoneFile(Base):
    def test_is_complete_and_self_contained(self):
        db.update_book(self.ids[0], {"my_note": "<script>alert(1)</script>"})
        name, data, n = export.html_file(); h = data.decode()
        self.assertTrue(name.endswith(".html") and h.startswith("<!DOCTYPE html>")); self.assertEqual(n, 3)
        for _, title, _ in BOOKS:
            self.assertIn(title, h)
        self.assertNotIn("<script>alert", h)
        self.assertNotRegex(h, r'(src|href)="https?://')


class Dialogue(Base):
    def setUp(self):
        super().setUp()
        self.b = db.insert_book({"title": "WINTERST…", "read_title": "WINTERST…", "read_author": "", "key": "raw:x", "status": "unsure",
                                 "options": [{"source": "DNB", "title": "Wintersturz", "authors": ["Otto Meier"], "year": 2001}, {"source": "DNB", "title": "Winterstille", "authors": ["Eva Roth"]}]})
        dialog.remember("1700000000001", self.b)
        self.row = lambda: db.one("SELECT * FROM books WHERE id=?", (self.b,))

    def say(self, text, model=None):
        with mock.patch.object(llm, "ask_json", return_value=model) if model else mock.patch.object(llm, "ask_json", side_effect=llm.ModelDown("off")), \
             mock.patch.object(llm, "ask", side_effect=llm.ModelDown("off")):
            return dialog.reply("1700000000001", text)

    def test_number_picks_a_suggestion(self):
        r = self.say("2"); self.assertTrue(r["reply"].startswith("✅")); self.assertEqual((self.row()["title"], self.row()["status"]), ("Winterstille", "user"))

    def test_author_and_title(self):
        self.say("Eva Roth - Schnee"); self.assertEqual((self.row()["authors"], self.row()["title"]), ("Eva Roth", "Schnee"))

    def test_not_a_book(self):
        self.say("kein Buch"); self.assertEqual(self.row()["status"], "dropped")

    def test_sentence_understood_by_the_model(self):
        self.say("the author is wrong, it is Eva Roth, title Schnee, 5 stars", {"kind": "book", "choice": 0, "author_said": "new", "new_author": "Eva Roth", "title_said": "new", "new_title": "Schnee", "read_state": "", "stars": 5})
        self.assertEqual((self.row()["authors"], self.row()["title"], self.row()["my_rating"]), ("Eva Roth", "Schnee", 5))

    def test_a_book_already_there_is_merged(self):
        self.say("Mara Lind - Wintersturm"); self.assertEqual(self.row()["status"], "dropped"); self.assertEqual(len(library.rows()), 3)

    def test_unknown_message(self):
        self.assertIsNone(dialog.reply("42", "hello"))


class Session(Base):
    def test_from_photo_to_report(self):
        im = Image.new("RGB", (400, 300), "white"); buf = config.DATA / "p.jpg"; im.save(buf)
        self.assertTrue(process.start("Hall")["new"]); self.assertEqual(process.add_photo(buf.read_bytes(), ".jpg")["photos"], 1); self.assertTrue(process.finish()["queued"])
        sp = lambda t, pos, m: {"row": 0, "pos": pos, "box": [10 + 40 * pos, 10, 40 + 40 * pos, 200], "author": "", "title": t, "close": None, "match": m}
        new = Match("confirmed", {"source": "DNB", "title": "Nordwind", "authors": ["Otto Meier"]}, 1.0, "title")
        known = Match("confirmed", {"source": "DNB", "title": "Wintersturm", "authors": ["Mara Lind"]}, 1.0, "title")
        with mock.patch.object(process, "read_and_identify", return_value=[sp("NORDWIND", 0, new), sp("WINTERSTURM", 1, known), sp("X…", 2, Match("unsure"))]), mock.patch.object(process.enrich, "run"):
            process.process(db.val("SELECT id FROM sessions WHERE status='queued'"))
        self.assertEqual(len(library.rows()), 4); self.assertEqual(db.val("SELECT COUNT(*) FROM books WHERE status='unsure'"), 1)
        self.assertEqual(db.val("SELECT place FROM books WHERE title='Nordwind'"), "Hall")
        s = db.one("SELECT * FROM sessions"); self.assertEqual(s["status"], "done"); self.assertIn("1 new books, 1 already known", s["summary"])

    def test_done_without_start(self):
        self.assertIn("error", process.finish())


class Http(Base):
    @classmethod
    def setUpClass(cls):
        cls.srv = [main.Server(("127.0.0.1", 0), h) for h in (main.Pages, main.API)]
        for s in cls.srv:
            threading.Thread(target=s.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        for s in cls.srv:
            s.shutdown(); s.server_close()

    def get(self, path, body=None, api=True, **head):
        req = urllib.request.Request(f"http://127.0.0.1:{self.srv[api].server_port}{path}", None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", **head})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def test_pages(self):
        for p in ("/", "/?q=lind", "/?tab=unsure", "/authors", "/shelves", f"/b/{self.ids[0]}", "/library.html", "/library.csv"):
            self.assertEqual(self.get(p, api=False)[0], 200, p)
        for p in ("/b/99999", "/img/cover/../../books.db", "/nothing"):
            self.assertEqual(self.get(p, api=False)[0], 404, p)
        self.assertEqual(self.get("/", {}, api=False)[0], 405)

    def test_api(self):
        self.assertEqual(json.loads(self.get("/api/search?q=lind")[1])["hits"], 2)
        self.assertEqual(json.loads(self.get(f"/api/book/{self.ids[0]}", {"my_rating": 4})[1])["book"]["my_rating"], 4)
        self.assertEqual(self.get(f"/api/book/{self.ids[0]}", {"my_rating": 40})[0], 400)
        self.assertEqual(self.get("/api/photo", {"no": "photo"})[0], 400)
        self.assertIn("download", json.loads(self.get("/api/send", {})[1]))

    def test_web_pages_cannot_use_the_api(self):
        self.assertEqual(self.get("/api/undo", {}, Origin="http://evil.example")[0], 403)

    def test_token(self):
        with mock.patch.object(config, "API_TOKEN", "secret"):
            self.assertEqual(self.get("/api/state")[0], 401); self.assertEqual(self.get("/api/state", Authorization="Bearer secret")[0], 200)


class Texts(unittest.TestCase):
    def test_german_keeps_the_placeholders(self):
        import re
        for en, de in i18n.DE.items():
            self.assertEqual(set(re.findall(r"{\w+}", en)), set(re.findall(r"{\w+}", de)), en)


if __name__ == "__main__":
    unittest.main()
