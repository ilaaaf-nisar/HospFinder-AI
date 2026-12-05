"""Lossless spelling and numeric formatting for English search requests."""

import re
import unicodedata


SPELLINGS = {
    r"pa?ediatrics?": "paediatrics",
    r"orthop(?:ae|e)dics?|orthop(?:ae|e)dic": "orthopaedics",
    r"h(?:ae|e)matology": "haematology",
    r"gyn(?:ae|e)cology": "gynaecology",
    r"an(?:ae|e)sthesiology": "anaesthesiology",
    r"kilomet(?:er|re)s?|kms?": "km",
    r"pre[ -]?authori[sz]ation": "preauthorization",
    r"in[ -]patient(?= coverage\b)": "inpatient",
    r"out[ -]patient(?= coverage\b)": "outpatient",
}
DIGITS = dict(zip("zero one two three four five six seven eight nine".split(), "0123456789"))
DIGITS.update({"o": "0", "oh": "0"})
TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))
TEENS = dict(zip("ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(),
                 range(10, 20)))
NUMBER_WORD = "|".join((*DIGITS, *TENS, *TEENS, "hundred", "point"))
NUMBER = rf"(?:[+-]|(?:minus|negative|plus) )?(?:[0-9]+(?:\.[0-9Oo]+)?|(?:{NUMBER_WORD})(?:[ -](?:{NUMBER_WORD}|[0-9]+))*)"
END_NUMBER = r"(?![\w]|[.,]\s*[0-9Oo](?![\w]))"
LABEL = r"(?:latitude|longitude|lat|lon|lng)"


def coordinate_number(value):
    value = value.casefold()
    sign = ""
    match = re.match(r"(?:([+-])|(minus|negative|plus) )", value)
    if match:
        sign = match[1] or ("+" if match[2] == "plus" else "-")
        value = value[match.end():]
    if re.fullmatch(r"\d+(?:\.[0-9o]+)?", value):
        return sign + value.replace("o", "0")
    whole, point, fraction = value.partition(" point ")
    words = re.split(r"[ -]", whole)
    if len(words) >= 2 and words[1] == "hundred" and words[0] in DIGITS:
        prefix = 100 * int(DIGITS[words[0]])
        words = words[2:]
    else:
        prefix = 0
    if not words:
        integer = str(prefix)
    elif len(words) == 1 and words[0] in (TENS | TEENS):
        integer = str(prefix + (TENS | TEENS)[words[0]])
    elif len(words) == 2 and words[0] in TENS and words[1] in DIGITS:
        integer = str(prefix + TENS[words[0]] + int(DIGITS[words[1]]))
    else:
        integer = "".join(DIGITS.get(word, word) for word in words)
        if not integer.isdecimal() or (prefix and len(integer) != 1):
            return None
        if prefix:
            integer = str(prefix + int(integer))
    decimal = "".join(DIGITS.get(word, word) for word in fraction.split())
    if point and not decimal.isdecimal():
        return None
    return sign + integer + (("." + decimal) if point else "")


def normalize_transcript(value):
    value = unicodedata.normalize("NFKC", value)
    value = value.translate(str.maketrans("−‐‑’", "---'"))
    value = "\n".join(re.sub(r"[^\S\n]+", " ", line).strip() for line in value.splitlines()).strip()
    for pattern, canonical in SPELLINGS.items():
        value = re.sub(rf"\b(?:{pattern})\b", canonical, value, flags=re.I)

    def labelled(match):
        number = coordinate_number(match[2])
        tail = match.string[match.end():]
        if (re.search(r"[A-Za-z]", match[2]) and tail and not re.match(
            r"(?:[,.;?!]|\s+(?:(?:and\s+)?(?:latitude|longitude|lat|lon|lng)|within|near|in|under|for|with)\b)",
            tail, re.I,
        )):
            return match[0]
        return f"{match[1]} {number}" if number is not None else match[0]

    def pair(match):
        lat, lon = coordinate_number(match[2]), coordinate_number(match[3])
        return f"{match[1]} {lat}, {lon}" if lat is not None and lon is not None else match[0]

    separator = r"(?:\s*[:,=]\s*|\s+)"
    suffix = r"(?:,(?=\s+(?:longitude|lat(?:itude)?|within)\b))?"
    value = re.sub(rf"(\b{LABEL}\b){separator}({NUMBER}){END_NUMBER}{suffix}", labelled, value, flags=re.I)
    return re.sub(rf"(\b(?:coordinates|gps)\b){separator}({NUMBER})(?:\s*,\s*|\s+and\s+)({NUMBER}){END_NUMBER}{suffix}",
                  pair, value, flags=re.I)
