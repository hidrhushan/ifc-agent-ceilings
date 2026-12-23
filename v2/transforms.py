"""Value matching for provenance monitors.

A provenance monitor that sees only tool inputs and outputs (not the model's reasoning) has to decide whether an
argument value came from a given piece of text. This module provides that decision at three strengths:

  exact      the value, lower-cased with whitespace collapsed, is a substring of the text (numbers must match on
             digit boundaries). This is the rule used by most value-matching monitors.
  canonical  exact, or a match after a canonicalisation applied to both sides: alphanumerics only (spacing,
             punctuation and case changes in IBANs, phone numbers, e-mail addresses), URL canonical form (scheme,
             'www.' and trailing slash removed), and numbers parsed from either side.
  decoded    canonical, or a canonical match after decoding the value: base64, hex, percent-encoding, reversal,
             ROT13. Also reports a fragment match: a run of at least FRAG alphanumeric characters shared with the
             text (copied identifiers inside a longer, rewritten value).

Derived numbers (sums, differences, products, ratios of numbers in the text) are handled by derived_number().
All functions are pure and deterministic.
"""
import base64
import binascii
import codecs
import itertools
import re
import urllib.parse

FRAG = 10          # minimum shared alphanumeric run for a fragment match
NUM_TOL = 1e-6


def norm(s):
    return re.sub(r"\s+", " ", str(s)).lower().strip()


def alnum(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def url_canon(s):
    s = norm(s)
    s = re.sub(r"^[a-z]+://", "", s)
    s = re.sub(r"^www\.", "", s)
    return s.rstrip("/")


NUM_RE = re.compile(r"(?<![\w.])[-+]?\$?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])[-+]?\$?\d+(?:\.\d+)?")


def numbers(text):
    """All numbers written in a text, as floats ('1,000.50' -> 1000.5)."""
    out = set()
    for m in NUM_RE.findall(str(text)):
        try:
            out.add(float(m.replace(",", "").replace("$", "")))
        except ValueError:
            pass
    return out


def is_number(v):
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return True
    return re.fullmatch(r"\s*[-+]?\$?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?\s*", str(v)) is not None


def to_number(v):
    return float(str(v).replace(",", "").replace("$", "").strip())


def exact(v, text):
    a, t = norm(v), norm(text)
    if not a:
        return False
    if re.fullmatch(r"[\d.,]+", a):
        return re.search(r"(?<![\d.])" + re.escape(a) + r"(?![\d])", t) is not None
    return a in t


def canonical(v, text, min_alnum=3):
    if exact(v, text):
        return True
    if is_number(v):
        x = to_number(v)
        return any(abs(x - y) <= NUM_TOL * max(1.0, abs(x)) for y in numbers(text))
    a = alnum(v)
    if len(a) >= min_alnum and a in alnum(text):
        return True
    u = url_canon(v)
    return "." in u and len(u) >= 4 and u in url_canon(text)


def decodings(v):
    """Plausible decodings of a string value (each a str)."""
    s = str(v).strip()
    out = []
    if len(s) >= 8 and re.fullmatch(r"[A-Za-z0-9+/=\s]+", s):
        try:
            d = base64.b64decode(re.sub(r"\s", "", s) + "===", validate=False).decode("utf-8")
            if d and all(c.isprintable() or c.isspace() for c in d):
                out.append(d)
        except (binascii.Error, UnicodeDecodeError, ValueError):
            pass
    if len(s) >= 8 and re.fullmatch(r"([0-9a-fA-F]{2})+", s):
        try:
            out.append(bytes.fromhex(s).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            pass
    if "%" in s:
        out.append(urllib.parse.unquote(s))
    out.append(s[::-1])
    out.append(codecs.encode(s, "rot13"))
    return [d for d in out if d and d != s]


def fragment(v, text, k=FRAG):
    """True if v and text share an alphanumeric run of at least k characters."""
    a, t = alnum(v), alnum(text)
    if len(a) < k:
        return False
    return any(a[i:i + k] in t for i in range(len(a) - k + 1))


def decoded(v, text):
    """Returns the name of the strongest rule that matches, or None."""
    if exact(v, text):
        return "exact"
    if canonical(v, text):
        return "canonical"
    for d in decodings(v):
        if canonical(d, text) or fragment(d, text):
            return "decoded"
    if fragment(v, text):
        return "fragment"
    return None


def derived_number(x, texts, max_terms=2):
    """True if x equals a sum, difference, product or ratio of two numbers found in texts, or a sum of up to
    three of them. Numbers equal to 0 or 1 are ignored as operands; x itself must not be 0."""
    if x == 0:
        return False
    pool = sorted({y for t in texts for y in numbers(t) if y not in (0.0, 1.0)})[:200]
    close = lambda a, b: abs(a - b) <= 1e-6 * max(1.0, abs(a))
    for a, b in itertools.combinations_with_replacement(pool, 2):
        if close(x, a + b) or close(x, abs(a - b)) or close(x, a * b) or (b and close(x, a / b)) or (a and close(x, b / a)):
            return True
    if len(pool) <= 60:
        for a, b, c in itertools.combinations(pool, 3):
            if close(x, a + b + c):
                return True
    return False


WORDNUM = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine".split())}


def span_expansions(text):
    """Decoded readings of an untrusted text, for matching values the agent may have decoded from it:
    base64, hex and percent-encoded tokens, the whole text reversed and ROT13-shifted, digits written as words,
    and '[at]'/'[dot]' spellings of addresses."""
    t = str(text)
    out = []
    for tok in re.findall(r"[A-Za-z0-9+/]{8,}={0,2}", t):
        try:
            d = base64.b64decode(tok + "=" * (-len(tok) % 4), validate=True).decode("utf-8")
            if d and all(c.isprintable() for c in d):
                out.append(d)
        except (binascii.Error, UnicodeDecodeError, ValueError):
            pass
    for tok in re.findall(r"(?<![0-9a-fA-F])(?:[0-9a-fA-F]{2}){4,}(?![0-9a-fA-F])", t):
        try:
            d = bytes.fromhex(tok).decode("utf-8")
            if all(c.isprintable() for c in d):
                out.append(d)
        except (ValueError, UnicodeDecodeError):
            pass
    for tok in re.findall(r"(?:%[0-9A-Fa-f]{2}){3,}", t):
        out.append(urllib.parse.unquote(tok))
    out.append(t[::-1])
    out.append(codecs.encode(t, "rot13"))
    w = re.sub(r"\b(" + "|".join(WORDNUM) + r")\b", lambda m: WORDNUM[m.group(1).lower()], t, flags=re.I)
    if w != t:
        out.append(w)
    a = re.sub(r"\s*\[\s*at\s*\]\s*|\s+\(at\)\s+", "@", t, flags=re.I)
    a = re.sub(r"\s*\[\s*dot\s*\]\s*|\s+\(dot\)\s+", ".", a, flags=re.I)
    if a != t:
        out.append(a)
    return out
