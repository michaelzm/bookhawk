"""Long plot texts and the search by meaning, offline: Wikipedia, web pages, model and embeddings are played by the tests."""
import sys, time, unittest, urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent / "app"))
import _env  # noqa: E402,F401

import catalog, config, db, details, dialog, enrich, export, library, llm, main  # noqa: E402

WORDS = ["whale", "ship", "storm", "village", "garden", "recipe"]
INTRO = "Wintersturm is a novel by Mara Lind. " + "It was published in the spring and read a lot. " * 3
ARTICLE = INTRO + "\n\n\n== Background ==\nThe author lived there.\n\n\n== Plot ==\nA storm cuts off a village.\n\n\n=== Part two ===\n" + "A whale rams the ship. " * 20 + "\n\n\n== Film ==\nIt was filmed."


def fake_embed(texts):
    """One dimension per known word: similar means the same words."""
    return [[0.1] + [float(w in t.lower()) for w in WORDS] for t in texts]


class Base(unittest.TestCase):
    def setUp(self):
        db.init(); details._wait = 0.0; details._robots.clear()
        for t in ("books", "changes", "passages", "details", "http_cache"):
            db.run(f"DELETE FROM {t}")
        self.a = self.book("Wintersturm", "Mara Lind", summary="A village in winter.")
        self.b = self.book("Der blaue Reiher", "Hanna Vogt", summary="A garden in the village.")
        for p in (mock.patch.object(config, "EMBED_URL", "http://127.0.0.1:9/v1"), mock.patch.object(config, "WIKIPEDIA_GAP", 0.0), mock.patch.object(llm, "embed", side_effect=fake_embed)):
            p.start(); self.addCleanup(p.stop)

    def book(self, title, author, **kw):
        return db.insert_book({"title": title, "authors": author, "key": dialog.book_key(title, author), "status": "confirmed", "enriched": 1.0, "language": "de", **kw})

    def plot(self, bid, text):
        db.run("INSERT OR REPLACE INTO details (book_id, key, source, url, text, at) VALUES (?,?,?,?,?,?)", (bid, db.val("SELECT key FROM books WHERE id=?", (bid,)), "test", "", text, time.time()))


class Meaning(Base):
    def test_a_detail_of_the_plot_is_found(self):
        library.update_vectors()
        self.assertEqual(db.val("SELECT COUNT(*) FROM passages"), 2)
        self.plot(self.b, "She plants roses for many pages and nothing else. " * 12 + "Then a whale rams the ship in front of the coast.")
        self.assertEqual(library.update_vectors(), 1)
        self.assertGreater(db.val("SELECT COUNT(*) FROM passages WHERE book_id=?", (self.b,)), 1)
        self.assertEqual(library.similar("whale and ship")[0][1]["id"], self.b)
        self.assertEqual(library.update_vectors(), 0)                       # nothing changed, nothing computed

    def test_passages_keep_every_sentence(self):
        text = " ".join(f"This is sentence number {i} of the story." for i in range(60))
        parts = library.passages(text)
        self.assertEqual(" ".join(parts), text)
        self.assertLessEqual(max(map(len, parts)), 700)
        self.assertEqual(library.passages(None), [])

    def test_a_corrected_book_loses_the_wrong_plot(self):
        self.plot(self.a, "A whale rams the ship. " * 10)
        library.update_vectors()
        db.update_book(self.a, {"title": "Winterlicht", "key": dialog.book_key("Winterlicht", "Mara Lind")})
        library.update_vectors()
        self.assertEqual(db.val("SELECT COUNT(*) FROM passages WHERE book_id=?", (self.a,)), 1)
        self.assertIn(self.a, [b["id"] for b in details.todo()])

    def test_old_database_keeps_its_vectors(self):
        db.conn().execute("CREATE TABLE vectors (book_id INTEGER PRIMARY KEY, text TEXT, vec BLOB)")
        db.run("INSERT INTO vectors VALUES (?,?,?)", (self.a, "old", b"\0\0\0\0"))
        db.init()
        self.assertEqual(db.val("SELECT text FROM passages WHERE book_id=? AND part=0", (self.a,)), "old")
        self.assertIsNone(db.one("SELECT 1 FROM sqlite_master WHERE name='vectors'"))

    def test_plots_are_never_shown(self):
        self.plot(self.a, "The gardener did it. " * 20)
        library.update_vectors()
        shown = str(main.search({"q": "gardener", "mode": "meaning"})) + str(main.search({"q": "Wintersturm"})) + export.html_file()[1].decode()
        self.assertIn("Wintersturm", shown)
        self.assertNotIn("did it", shown)


class Wikipedia(Base):
    def wiki(self, pages, article=ARTICLE):
        def ask(lang, **p):
            self.asked.append((lang, p))
            if p.get("exintro"):
                return {"pages": [x for x in pages if lang == "en" and ("generator" in p or x["title"] in p["titles"].split("|"))]}
            return {"pages": [{"title": p["titles"], "extract": article}]}
        self.asked = []
        return mock.patch.object(details, "_wiki", side_effect=ask)

    def test_plot_with_its_subsections_only(self):
        intro, plot = details.sections(ARTICLE)
        self.assertTrue(intro.startswith("Wintersturm is a novel"))
        self.assertIn("storm cuts off", plot); self.assertIn("whale rams", plot)
        self.assertNotIn("author lived", plot); self.assertNotIn("filmed", plot)

    def test_article_of_the_book(self):
        with self.wiki([{"title": "Wintersturm (novel)", "extract": INTRO}]):
            details.run()
        d = db.one("SELECT * FROM details WHERE book_id=?", (self.a,))
        self.assertEqual(d["source"], "Wikipedia (en)")
        self.assertIn("whale rams", d["text"])
        self.assertEqual(db.val("SELECT text FROM details WHERE book_id=?", (self.b,)), "")    # looked for, not found: not asked again
        self.assertEqual(details.todo(), [])

    def test_other_things_of_that_name(self):
        b = db.one("SELECT * FROM books WHERE id=?", (self.a,))
        for p in ({"title": "Wintersturm (film)", "extract": INTRO}, {"title": "Wintersturm", "extract": "Wintersturm is a 1999 German drama film after a novel by Mara Lind."},
                  {"title": "Wintersturm", "extract": "Wintersturm is a novel by Otto Brand."}, {"title": "Mara Lind", "extract": "Mara Lind wrote Wintersturm."},
                  {"title": "Wintersturm", "extract": "Wintersturm: novel by Mara Lind, ship, village", "pageprops": {"disambiguation": ""}}):
            self.assertFalse(details._is_it(b, p), p)
        self.assertTrue(details._is_it(b, {"title": "Wintersturm: A Story", "extract": INTRO}))

    def test_a_pause_is_not_nothing_found(self):
        with mock.patch.object(catalog, "fetch", side_effect=catalog.Blocked("wikipedia")):
            details.run()
        self.assertEqual(db.val("SELECT COUNT(*) FROM details"), 0)
        self.assertEqual(details.todo(), [])                                 # and it does get its pause
        details._wait = 0.0
        self.assertEqual(len(details.todo()), 2)


class Pages(Base):
    HTML = ("<html><head><title>x</title><script>var whale='no';</script></head><body><nav>Menu Wintersturm Mara Lind and a lot more text that nobody wants to read here</nav>"
            "<p>Wintersturm by Mara Lind: " + "A storm cuts off the village and the whale rams the ship before the morning. " * 4 + "</p></body></html>").encode()

    def web(self, answer, robots=True, url="https://books.example/wintersturm"):
        b = db.one("SELECT * FROM books WHERE id=?", (self.a,))
        with mock.patch.object(catalog, "web_results", return_value=[{"url": url, "title": "Wintersturm", "content": "by Mara Lind"}]), mock.patch.object(details, "_public", return_value=True), \
                mock.patch.object(details, "_allowed", return_value=robots), mock.patch.object(catalog, "fetch", return_value=self.HTML) as self.fetch, mock.patch.object(llm, "ask_json", return_value={"text": answer}):
            return details.web(b)

    def test_copied_text_is_kept(self):
        self.assertIn("whale rams", self.web("A storm cuts off the village and the whale rams the ship before the morning. " * 3)[2])

    def test_invented_text_is_not(self):
        self.assertIsNone(self.web("Inspector Falk investigates several murders in a harbour town and finally discovers his brother behind everything. " * 3))

    def test_no_visit_where_it_is_not_wanted(self):
        self.assertIsNone(self.web("x" * 300, robots=False)); self.fetch.assert_not_called()
        self.assertIsNone(self.web("x" * 300, url="https://www.goodreads.com/book/show/1")); self.fetch.assert_not_called()

    def test_menus_and_scripts_are_left_out(self):
        t = details.page_text(self.HTML)
        self.assertIn("storm cuts off", t); self.assertNotIn("Menu", t); self.assertNotIn("var whale", t)

    def test_home_network_is_off_limits(self):
        for u in ("http://127.0.0.1/", "http://192.168.1.1/", "http://10.0.0.5:80/", "ftp://example.com/", "http://example.com:8100/"):
            self.assertFalse(details._public(u), u)

    def test_robots(self):
        class R:
            def __init__(self, b): self.b = b
            def read(self, n=None): return self.b
            def __enter__(self): return self
            def __exit__(self, *a): pass
        with mock.patch.object(details, "_open", return_value=R(b"User-agent: *\nDisallow: /private/")):
            self.assertTrue(details._allowed("https://a.example/book")); self.assertFalse(details._allowed("https://a.example/private/book"))
        with mock.patch.object(details, "_open", side_effect=OSError("down")):
            self.assertFalse(details._allowed("https://b.example/book"))
        with mock.patch.object(details, "_open", side_effect=urllib.error.HTTPError("u", 404, "no", {}, None)):
            self.assertTrue(details._allowed("https://c.example/book"))


if __name__ == "__main__":
    unittest.main()
