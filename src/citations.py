"""Check that every quote really appears on the cited page."""
import difflib
import re
import unicodedata

SAME = str.maketrans({"–": "-", "—": "-", "‑": "-", "−": "-", "’": "'", "‘": "'", "“": '"', "”": '"', "•": " ", "·": " ", "|": " "})
MIN_SIMILARITY = 0.9


def normalize(text):
    """Lower-case text with simple spacing and punctuation.

    Also returns, for each character, its position in the original text, so that
    a match can be shown with the original wording.
    """
    chars, positions = [], []
    for i, original in enumerate(text):
        for c in unicodedata.normalize("NFKC", original).translate(SAME).casefold():
            if c.isspace():
                if not chars or chars[-1] == " ":
                    continue
                c = " "
            chars.append(c)
            positions.append(i)
    while chars and chars[-1] == " ":
        chars.pop()
        positions.pop()
    return "".join(chars), positions


def find_quote(quote, text):
    """Return the matching part of `text` as written there, or None."""
    # NFC first: "é" may be stored as one character or as e + accent.
    text = unicodedata.normalize("NFC", text)
    wanted, _ = normalize(unicodedata.normalize("NFC", quote))
    page, positions = normalize(text)
    if len(wanted) < 2:
        return None
    start = page.find(wanted)
    end = start + len(wanted)
    if start < 0:
        start, end = _closest(wanted, page)
        if start is None:
            return None
    return " ".join(text[positions[start]:positions[end - 1] + 1].split())


def _closest(wanted, page):
    """Best window with the same number of words. Numbers must be identical."""
    words = [m.span() for m in re.finditer(r"\S+", page)]
    count = len(wanted.split())
    best, span = MIN_SIMILARITY, (None, None)
    for i in range(len(words) - count + 1):
        start, end = words[i][0], words[i + count - 1][1]
        window = page[start:end]
        matcher = difflib.SequenceMatcher(None, window, wanted, autojunk=False)
        if matcher.quick_ratio() < best or matcher.ratio() < best:
            continue
        if re.findall(r"\d+", window) == re.findall(r"\d+", wanted):
            best, span = matcher.ratio(), (start, end)
    return span


def verify(citations, pages):
    """Keep real quotes only. `pages` maps (resume_id, page) to text.

    A quote found on another page of the same resume gets the right page number.
    """
    result = []
    for c in citations:
        same_resume = [key for key in pages if key[0] == c["resume_id"]]
        same_resume.sort(key=lambda key: key[1] != c["page"])  # the cited page first
        for key in same_resume:
            quote = find_quote(c["quote"], pages[key])
            if quote:
                item = {"resume_id": key[0], "page": key[1], "quote": quote}
                if item not in result:
                    result.append(item)
                break
    return result
