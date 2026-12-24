"""The small number on a paperback spine is usually part of its ISBN - the best clue when the author is hidden.

German paperbacks print the title number of the ISBN next to the publisher's logo: rororo 12345 is 978-3-499-12345-0,
Goldmann 54321 is 978-3-442-54321-2, "für Dummies" 12345-8 is 3-527-12345-8. English paperbacks often print the whole
ISBN. The check digits are computed here; a catalogue then has to know the ISBN and the visible letters have to fit.
"""
import re

# publisher (as printed / logo) -> ISBN prefixes: 3 + publisher code; prefix and title number make 9 digits together
PUBLISHERS = {
    "goldmann": ["3442"], "blanvalet": ["3442"], "btb": ["3442"], "manhattan": ["3442"], "mosaik": ["3442"],
    "rororo": ["3499"], "rowohlt": ["3499", "3498"], "wunderlich": ["38052"], "heyne": ["3453"], "diana": ["3453"],
    "knaur": ["3426"], "knauer": ["3426"], "droemer": ["3426"], "lubbe": ["3404", "3431", "37857"], "bastei": ["3404"], "dtv": ["3423"],
    "ullstein": ["3548", "3550"], "list": ["3548", "3471"], "econ": ["3548", "3430"], "fischer": ["3596", "3100"],
    "piper": ["3492"], "diogenes": ["3257"], "insel": ["3458"], "suhrkamp": ["3518"], "kiwi": ["3462"],
    "kiepenheuer": ["3462"], "carlsen": ["3551"], "arena": ["3401"], "cbj": ["3570"], "cbt": ["3570"],
    "bertelsmann": ["3570"], "beck": ["3406"], "herder": ["3451"], "dummies": ["3527"], "wiley": ["3527"],
    "moewig": ["38118"], "aufbau": ["37466", "3351"], "eichborn": ["38218"], "lyx": ["38025", "37363"],
    "reclam": ["315"], "klett": ["3608"], "cotta": ["3608"], "hobbit": ["3608"], "gu": ["38338", "3774"],
    "luchterhand": ["3630"], "limes": ["38090"], "penguin": ["3328"], "festa": ["38655", "386552"], "loewe": ["37855"],
    "oetinger": ["37891", "38415"], "thiele": ["385179"], "emons": ["389705", "395451", "374080"], "mvg": ["386882"],
}
COMMON = ["3442", "3499", "3453", "3426", "3404", "3423", "3548", "3596", "3492", "3257", "3458", "3518", "3462",
          "3551", "3401", "3570", "3406", "3451", "3527", "38118", "37466", "38025"]


def check13(base12: str) -> str:
    return str((10 - sum(int(d) * (3 if i % 2 else 1) for i, d in enumerate(base12)) % 10) % 10)


def check10(base9: str) -> str:
    n = (11 - sum(int(d) * (10 - i) for i, d in enumerate(base9)) % 11) % 11
    return "X" if n == 10 else str(n)


def to13(isbn: str) -> str | None:
    """Any valid ISBN -> ISBN-13, None if the check digit is wrong."""
    s = re.sub(r"[^0-9Xx]", "", isbn or "").upper()
    if len(s) == 10 and s[:9].isdigit() and check10(s[:9]) == s[9]:
        return "978" + s[:9] + check13("978" + s[:9])
    if len(s) == 13 and s.isdigit() and s.startswith(("978", "979")) and check13(s[:12]) == s[12]:
        return s
    return None


def printed_isbns(text: str) -> list[str]:
    """Complete ISBNs in the text; separators may be anything ("ISBN 0 306 / 40.615 2")."""
    out = []
    t = re.sub(r"[\s.\-–/]+", " ", text or "")
    for m in re.finditer(r"(?<!\d)(?:97[89] ?)?(?:\d ?){9}[\dXx](?!\d)", t):
        x = to13(m.group(0))
        if x and x not in out:
            out.append(x)
    return out


def title_numbers(text: str) -> list[tuple[str, str]]:
    """Candidates for the title number: [(digits, printed check digit or "")]; "16 999" and "16.999" count as 16999."""
    t = re.sub(r"(?i)isbn", " ", text or "")
    out: list[tuple[str, str]] = []
    def add(n, c=""):
        if (n, c) not in out and not (len(n) == 4 and n[:2] in ("19", "20")):       # a year
            out.append((n, c))
    for m in re.finditer(r"(?<![\d])(\d{2,3})[ .\-/](\d{3})(?:[ \-]([\dXx]))?(?![\d])", t):
        add(m.group(1) + m.group(2), (m.group(3) or "").upper())
    for m in re.finditer(r"(?<!\d)(\d{4,6})(?:-([\dXx]))?(?!\d)", t):
        add(m.group(1), (m.group(2) or "").upper())
    return out


CATALOGUED = {"rororo": "rowohlt", "knauer": "knaur", "kiwi": "kiepenheuer", "gu": "grafe", "dummies": "wiley", "lubbe": "lubbe", "bastei": "lubbe"}


def publisher_of(text: str) -> str:
    """The publisher whose name or logo is printed, as a catalogue spells it ("" if none is known)."""
    low = (text or "").casefold().replace("ü", "u")
    hit = next((n for n in PUBLISHERS if n not in ("list", "hobbit") and re.search(rf"(?<!\w){n}(?!\w)", low)), "")
    return CATALOGUED.get(hit, hit)


def isbn_candidates(numbers: str, publisher_text: str = "") -> list[str]:
    """ISBN-13s the printed numbers can stand for; with a readable publisher only that publisher's."""
    out = printed_isbns(f"{numbers} {publisher_text}")
    low = publisher_text.casefold().replace("ü", "u")
    known = [p for name, ps in PUBLISHERS.items() if re.search(rf"(?<!\w){name}(?!\w)", low) for p in ps]
    for n, chk in title_numbers(numbers):
        for prefixes in ([known] if known else []) + [COMMON]:
            hits = []
            for p in prefixes:
                for num in ([n] if len(p) + len(n) == 9 else ["2" + n, "3" + n] if p == "3492" and len(n) == 4 else []):
                    base = p + num
                    if chk and check10(base) != chk and check13("978" + base) != chk:
                        continue                               # the printed check digit rules this publisher out
                    x = "978" + base + check13("978" + base)
                    if x not in out and x not in hits:
                        hits.append(x)
            out += hits
            if hits and known:
                break
    return out
