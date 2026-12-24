"""Rules that decide which book a spine is. Everything here runs offline."""
import sys, unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent / "app"))
import _env  # noqa: E402,F401
import catalog, identify as I, reader  # noqa: E402
from fragments import Reading, fit, tokens  # noqa: E402
from spine_numbers import isbn_candidates, printed_isbns, publisher_of, to13  # noqa: E402


def rec(author, title, **kw):
    return {"source": "DNB", "title": title, "subtitle": "", "authors": [author] if isinstance(author, str) and author else author or [], "resp": "", "isbn": None, **kw}


class Letters(unittest.TestCase):
    def test_hidden_letters_match_anything_visible_ones_must_fit(self):
        self.assertGreater(fit(Reading("…TER …OLL", "DER BLAUE R…", cut=True), rec("Peter Knoll", "Der blaue Reiher")).score, 0.9)
        self.assertLess(fit(Reading("…TER …OLL", "DER BLAUE R…", cut=True), rec("Hanna Vogt", "Der blaue Salon")).score, 0.5)

    def test_words_printed_apart(self):
        self.assertGreater(fit(Reading("Mara Lind", "WINTER STURM"), rec("Mara Lind", "Wintersturm")).score, 0.95)

    def test_volume_number_must_agree(self):
        self.assertEqual(fit(Reading("", "Weltraum Magazin 26"), rec("", "Weltraum-Magazin Folge 34")).score, 0.0)

    def test_book_about_the_author_is_not_by_the_author(self):
        self.assertLess(fit(Reading("Hanna Vogt", "Sturm"), rec("Otto Meier", "Hanna Vogt - Sturm entschlüsselt")).score, 0.7)
        self.assertLess(fit(Reading("VOGT", "THE LONG ROAD"), rec("Ray Miller", "The Long Road by Hanna Vogt")).score, 0.7)

    def test_accents_and_special_letters(self):
        self.assertEqual([t.text for t in tokens("Åsa Møller-Weiß")], ["asa", "moller", "weiss"])


class Numbers(unittest.TestCase):
    def test_publisher_number_becomes_isbn(self):
        self.assertIn("9783442123452", isbn_candidates("12345", "Goldmann"))

    def test_printed_isbn_with_odd_separators(self):
        self.assertEqual(printed_isbns("ISBN 0 306 / 40615 2"), ["9780306406157"])

    def test_wrong_check_digit_is_refused(self):
        self.assertIsNone(to13("0-306-40615-3"))

    def test_publisher_names(self):
        self.assertEqual(publisher_of("rororo THRILLER"), "rowohlt")
        self.assertEqual(publisher_of("Ein Roman"), "")


class CatalogueTitles(unittest.TestCase):
    def test_old_records_keep_everything_in_the_title(self):
        t = "Abenteuer Fernweg 4. Rast am Pass / [aus d. Engl. übertr. von Otto Meier]"
        self.assertEqual(catalog._parts(t, True), ("Rast am Pass", "Abenteuer Fernweg", "4", None))
        self.assertEqual(catalog._parts("Sammelband 2. Fremde Ufer / [von Mara Lind ...]", True)[3], "Mara Lind")

    def test_a_number_in_a_normal_title_stays(self):
        self.assertEqual(catalog._parts("Das Geheimnis der 5. Tür", False)[0], "Das Geheimnis der 5. Tür")

    def test_people_in_one_string(self):
        self.assertEqual(catalog._ol_people(["Lind, Mara; Vogt, Hanna", "otto meier and mara lind"]), ["Mara Lind", "Hanna Vogt", "Otto Meier"])


class Identify(unittest.TestCase):
    """The catalogues are replaced by a small list."""
    BOOKS = [rec("Mara Lind", "Wintersturm", isbn="9783442123452", publisher="Goldmann", year=2009), rec("Mara Lind", "Winterlicht", isbn="9783442123469", publisher="Goldmann"),
             rec("Otto Meier", "Wintersturm", publisher="BoD"), rec("Hanna Vogt", "Der blaue Reiher", publisher="Heyne", year=1999), rec("Hanna Vogt", "Der blaue Reiher", publisher="Knaur", year=2005),
             rec("Hanna Vogt", "Der blaue Salon", publisher="Heyne")]

    def run_with(self, author, title, close=None):
        with mock.patch.object(catalog, "by_isbns", lambda xs: [b for b in self.BOOKS if b["isbn"] in xs]), mock.patch.object(catalog, "dnb", lambda *a, **k: self.BOOKS), \
             mock.patch.object(catalog, "dnb_query", lambda *a, **k: self.BOOKS), mock.patch.object(catalog, "openlibrary", lambda *a, **k: []), \
             mock.patch.object(catalog, "ol_query", lambda *a, **k: []):
            return I.identify(author, title, close, web=False)

    def test_title_and_author(self):
        m = self.run_with("MARA LIND", "WINTERSTURM")
        self.assertEqual((m.status, m.record["authors"]), ("confirmed", ["Mara Lind"]))

    def test_same_title_by_two_people_is_asked(self):
        m = self.run_with("", "WINTERSTURM")
        self.assertEqual(m.status, "unsure")
        self.assertEqual({o["authors"][0] for o in m.options}, {"Mara Lind", "Otto Meier"})

    def test_number_on_the_spine_decides(self):
        m = self.run_with("", "WINTERSTURM", {"author": "", "title": "WINTERSTURM", "extra": "Goldmann", "numbers": "12345", "cut": False, "kind": "book"})
        self.assertEqual((m.how, m.record["authors"]), ("isbn", ["Mara Lind"]))

    def test_edition_is_only_claimed_when_known(self):
        m = self.run_with("Hanna Vogt", "Der blaue Reiher")
        self.assertNotIn("publisher", m.record); self.assertEqual(m.record["first_year"], 1999)
        m = self.run_with("Hanna Vogt", "Der blaue Reiher", {"author": "Hanna Vogt", "title": "Der blaue Reiher", "extra": "Knaur", "numbers": "", "cut": False, "kind": "book"})
        self.assertEqual((m.record["publisher"], m.record["year"]), ("Knaur", 2005))

    def test_few_letters_are_not_enough(self):
        self.assertEqual(self.run_with("", "", {"author": "", "title": "DER BLA…", "extra": "", "numbers": "", "cut": True, "kind": "book"}).status, "unsure")

    def test_other_things_are_dropped(self):
        self.assertEqual(self.run_with("", "Kartenspiel", {"author": "", "title": "Kartenspiel", "extra": "", "numbers": "", "cut": False, "kind": "other"}).status, "dropped")


class Merge(unittest.TestCase):
    def spine(self, title, x1, x2, piece, edge=False):
        return {"author": "", "title": title, "edge": edge, "piece": piece, "box": [x1, 0, x2, 100]}

    def test_overlapping_pieces(self):
        got = reader.merge([self.spine("Wintersturm", 100, 130, 0), self.spine("Wintersturm", 102, 131, 1), self.spine("Der blaue Reiher", 131, 160, 1), self.spine("Der bl", 131, 145, 0, True)])
        self.assertEqual([b["title"] for b in got], ["Wintersturm", "Der blaue Reiher"])

    def test_two_copies_stay_two(self):
        self.assertEqual(len(reader.merge([self.spine("Wintersturm", 100, 130, 0), self.spine("Wintersturm", 130, 160, 0)])), 2)

    def test_close_up_of_the_neighbour_is_noticed(self):
        self.assertFalse(reader.agree({"author": "Mara Lind", "title": "Wintersturm"}, {"author": "Hanna Vogt", "title": "Der blaue Reiher", "extra": "", "numbers": ""}))


if __name__ == "__main__":
    unittest.main()
