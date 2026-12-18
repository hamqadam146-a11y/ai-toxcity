"""Text normalization for English, Urdu and Roman Urdu.

Produces several *views* of a message so each detector can work on the representation that suits it:

* ``raw``      – original text
* ``norm``     – NFKC, lower-case, zero-width removed, Urdu letters unified, Eastern digits -> ASCII
* ``deob``     – ``norm`` + leetspeak decoded inside words, spaced-out letters joined, long repeats squeezed
* ``numeric``  – ``norm`` + spelled-out digits ("zero three", "teen", "تین") converted to digits; used for phone detection
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

_ZERO_WIDTH = re.compile(r"[​-‏‪-‮⁠-⁤﻿­͏᠎]")
_ARABIC_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_TATWEEL = "ـ"

_CHAR_MAP = str.maketrans({
    # Arabic -> Urdu letter forms
    "ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ة": "ہ",
    "ۀ": "ہ", "أ": "ا", "إ": "ا", "ٱ": "ا",
    # Eastern Arabic and Urdu digits
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
    "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
    # Urdu punctuation
    "۔": ".", "،": ",", "؟": "?", "٫": ".", "٬": ",",
    # look-alike symbols
    "＠": "@", "․": ".", "‧": ".", "·": ".", "•": ".",
    "–": "-", "—": "-", "−": "-",
})

_LEET = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b", "@": "a", "$": "s", "!": "i", "|": "i"}
_LEET_TOKEN = re.compile(r"(?<![a-z0-9@$!|])[a-z0-9@$!|]*[a-z][a-z0-9@$!|]*")
_UNIT_TOKEN = re.compile(r"\d[\d,.]*[a-z]{1,6}")
_SPACED_LETTERS = re.compile(r"(?<![a-z])(?:[a-z][\s._\-*]{1,2}){2,}[a-z](?![a-z])")
_REPEATS = re.compile(r"(\D)\1{2,}")  # never squeeze digits ("5,000")
_WS = re.compile(r"\s+")

# --- spelled-out digits -------------------------------------------------------------------------------------------
_NUMBER_WORDS = {
    # English
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9",
    # Roman Urdu
    "sifar": "0", "sifr": "0", "aik": "1", "ek": "1", "ik": "1", "do": "2", "doo": "2", "teen": "3", "tin": "3",
    "char": "4", "chaar": "4", "chaar.": "4", "panch": "5", "paanch": "5", "panj": "5", "chay": "6", "che": "6",
    "chhe": "6", "cheh": "6", "chhay": "6", "chey": "6", "saat": "7", "sat": "7", "aath": "8", "ath": "8",
    "aat": "8", "nau": "9", "no": "9", "nao": "9",
    # Urdu script
    "صفر": "0", "ایک": "1", "دو": "2", "تین": "3",
    "چار": "4", "پانچ": "5", "چھ": "6", "چھے": "6",
    "سات": "7", "آٹھ": "8", "نو": "9",
}
_MULTIPLIERS = {"double": 2, "triple": 3, "dabal": 2, "dubal": 2, "tripple": 3}
_TOKEN_SPLIT = re.compile(r"(\s+|[,;:/\-_.()]+)")


def _base_normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "")
    t = _ZERO_WIDTH.sub("", t)
    t = t.replace(_TATWEEL, "")
    t = t.translate(_CHAR_MAP)
    t = _ARABIC_DIACRITICS.sub("", t)
    t = t.lower()
    t = _WS.sub(" ", t).strip()
    return t


def _deleet(text: str) -> str:
    def fix(m: re.Match) -> str:
        tok = m.group(0)
        if tok.isdigit() or _UNIT_TOKEN.fullmatch(tok):
            return tok  # "5000rs", "80k", "2nd" are quantities, not leetspeak
        letters = sum(c.isalpha() for c in tok)
        if letters <= sum(c.isdigit() for c in tok):
            return tok  # mostly digits ("03oo1234567") – leave for the numeric view
        n = len(tok)
        out = []
        for i, c in enumerate(tok):
            if c in "@$!|" and (i == 0 or i == n - 1):
                out.append(c)  # "hello!" / "@ali" keep their symbols; only in-word symbols are leetspeak
            else:
                out.append(_LEET.get(c, c))
        return "".join(out)

    return _LEET_TOKEN.sub(fix, text)


def _join_spaced_letters(text: str) -> str:
    return _SPACED_LETTERS.sub(lambda m: re.sub(r"[\s._\-*]", "", m.group(0)), text)


def squeeze_repeats(text: str) -> str:
    """'fuuuuck' -> 'fuuck', 'pleeeeease' -> 'pleease' (keeps doubles so Roman Urdu spellings survive)."""
    return _REPEATS.sub(lambda m: m.group(1) * 2, text)


def _spelled_digits(text: str) -> str:
    """Convert runs of spelled-out digits into digits, e.g. 'zero three zero zero ...' or 'sifar teen sifar ...'.

    A run is only converted when it contains at least one number word AND yields >= 7 digits, so ordinary sentences
    ("do din baad", "one or two") are never touched.
    """
    parts = _TOKEN_SPLIT.split(text)
    out: list[str] = []
    run: list[tuple[int, str]] = []  # (index into out, digits)

    def flush():
        nonlocal run
        if run:
            digits = "".join(d for _, d in run)
            words = sum(1 for i, d in run if d and not out[i].strip().isdigit())
            multi_digit_groups = any(out[i].strip().isdigit() and len(out[i].strip()) > 2 for i, _ in run)
            # "number do 03001234567" must not become "203001234567": a lone number word next to a real digit
            # group is ordinary language, not an obfuscated number.
            convert = words >= 3 or (words >= 1 and not multi_digit_groups)
            if convert and len(digits) >= 7:
                first = run[0][0]
                last = run[-1][0]
                out[first:last + 1] = [digits] + [""] * (last - first)
        run = []

    pending_mult = 1
    for p in parts:
        idx = len(out)
        out.append(p)
        if not p or _TOKEN_SPLIT.fullmatch(p):
            continue
        w = p.strip()
        if w in _MULTIPLIERS:
            pending_mult = _MULTIPLIERS[w]
            run.append((idx, ""))
            continue
        if w.isdigit():
            run.append((idx, w * pending_mult if len(w) == 1 else w))
            pending_mult = 1
            continue
        if w in _NUMBER_WORDS:
            run.append((idx, _NUMBER_WORDS[w] * pending_mult))
            pending_mult = 1
            continue
        pending_mult = 1
        flush()
    flush()
    return "".join(out)


_O_AS_ZERO = re.compile(r"(?<=\d)[o](?=[\do])|(?<=[\do])[o](?=\d)")
_L_AS_ONE = re.compile(r"(?<=\d)[li](?=\d)")


def _numeric_view(norm: str) -> str:
    t = _spelled_digits(norm)
    # '03oo1234567' / 'o3001234567' style obfuscation
    for _ in range(3):
        t = _O_AS_ZERO.sub("0", t)
        t = _L_AS_ONE.sub("1", t)
    return t


_URDU_RANGE = re.compile(r"[؀-ۿ]")
_LATIN_RANGE = re.compile(r"[a-z]")


@dataclass
class TextViews:
    raw: str
    norm: str
    deob: str
    numeric: str
    script: str = "latin"            # latin | urdu | mixed
    tokens: list[str] = field(default_factory=list)


def build_views(text: str) -> TextViews:
    norm = _base_normalize(text)
    deob = squeeze_repeats(_join_spaced_letters(_deleet(norm)))
    numeric = _numeric_view(norm)
    has_ur = bool(_URDU_RANGE.search(norm))
    has_lat = bool(_LATIN_RANGE.search(norm))
    script = "mixed" if has_ur and has_lat else ("urdu" if has_ur else "latin")
    tokens = re.findall(r"[a-z0-9؀-ۿ]+", deob)
    return TextViews(raw=text, norm=norm, deob=deob, numeric=numeric, script=script, tokens=tokens)


def fingerprint(text: str) -> str:
    """Spam fingerprint: normalized, digits/punctuation removed so near-identical copies collide."""
    t = squeeze_repeats(_base_normalize(text))
    t = re.sub(r"\d+", "0", t)
    t = re.sub(r"[^\w؀-ۿ ]+", " ", t)
    return _WS.sub(" ", t).strip()
