"""Machine Readable Zone (MRZ) parsing and validation, per ICAO Doc 9303.

Supported formats:
  - TD3: passports, 2 lines x 44 characters
  - TD1: ID cards, 3 lines x 30 characters

Pure Python, no OCR dependency: takes text (already read by an OCR engine),
finds the MRZ lines, fixes common OCR confusions, parses the fields and
verifies the check digits. The check digits are what make the MRZ useful for
KYC: an edited or misread field almost always fails its check.

Known limitation: TD1 "long" document numbers (more than 9 characters, which
overflow into the optional data field) are not yet handled.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from itertools import combinations
from datetime import date

TD3_LINE_LEN = 44
TD1_LINE_LEN = 30
# OCR often drops characters from long "<<<<" runs, so accept somewhat short lines.
_LINE_SHORT_TOLERANCE = 6
_LINE_LONG_TOLERANCE = 3
# Max characters to insert/delete when repairing a data line of the wrong length.
_MAX_LENGTH_REPAIR = 2
_MRZ_CHARS = re.compile(r"^[A-Z0-9<]+$")
# A lone letter between fillers in a data line is almost always a misread "<".
# (Not X: it is a valid sex code.) Some positions aren't covered by any check
# digit, so this is applied by default rather than left to the checks to decide.
_LONE_FILLER_NOISE = re.compile(r"(?<=<)[KCGE](?=<)")

# OCR commonly confuses these characters. Applied only to positions whose
# expected character class is known (digits vs letters).
_TO_DIGIT = str.maketrans({"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1",
                           "Z": "2", "S": "5", "B": "8", "G": "6"})
_TO_ALPHA = str.maketrans({"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G"})


class MRZParseError(ValueError):
    """The text could not be parsed as an MRZ."""


@dataclass
class MRZData:
    format: str  # "TD3" or "TD1"
    document_type: str
    issuing_country: str
    surname: str
    given_names: str
    document_number: str
    nationality: str
    date_of_birth: date | None
    sex: str  # "M", "F" or "X" (unspecified)
    expiry_date: date | None
    optional_data: str
    checks: dict[str, bool] = field(default_factory=dict)
    raw_lines: list[str] = field(default_factory=list)
    # Number of characters inserted/deleted/replaced to make the check digits
    # pass. Non-zero means the OCR was imperfect: treat with more caution.
    repairs: int = 0
    # Exactly which characters were invented or changed by repair, as
    # (line index, column). ``repairs`` is its size.
    repaired_positions: frozenset[tuple[int, int]] = frozenset()
    # Fields not covered by check digits still have a fixed shape (sex is M/F/<,
    # country codes are letters). Catches shifted lines that pass checks by chance.
    structure_ok: bool = True

    @property
    def valid(self) -> bool:
        """True when every check digit matches, both dates are real dates and
        the unchecked fields have the right shape."""
        return (
            all(self.checks.values())
            and self.date_of_birth is not None
            and self.expiry_date is not None
            and self.structure_ok
        )


# --------------------------------------------------------------------------- #
# Check digits
# --------------------------------------------------------------------------- #

def _char_value(ch: str) -> int:
    if ch.isdigit():
        return int(ch)
    if "A" <= ch <= "Z":
        return ord(ch) - ord("A") + 10
    if ch == "<":
        return 0
    raise MRZParseError(f"Invalid MRZ character: {ch!r}")


def compute_check_digit(data: str) -> int:
    """ICAO 9303 check digit: weights 7, 3, 1 repeating, sum mod 10."""
    weights = (7, 3, 1)
    return sum(_char_value(c) * weights[i % 3] for i, c in enumerate(data)) % 10


def _check(data: str, check_char: str) -> bool:
    # A filler '<' is allowed as the check digit of an empty optional field.
    if check_char == "<":
        return set(data) <= {"<"}
    return check_char.isdigit() and compute_check_digit(data) == int(check_char)


# --------------------------------------------------------------------------- #
# Cleaning and locating MRZ lines in OCR output
# --------------------------------------------------------------------------- #

def clean_line(line: str) -> str:
    """Normalise one line of OCR output into MRZ characters."""
    line = line.upper().replace("«", "<<").replace("‹", "<")
    return re.sub(r"\s+", "", line)


def _fit_length(line: str, length: int) -> str:
    return line[:length] if len(line) >= length else line.ljust(length, "<")


def find_mrz_lines(text: str) -> tuple[str, list[str]] | None:
    """Find the MRZ in a block of OCR text.

    Returns ``(format, lines)`` with the cleaned lines as read (not yet fixed
    to the exact length), or ``None`` if no MRZ-shaped block is present.
    TD3 is preferred over TD1.
    """
    candidates = [clean_line(l) for l in text.splitlines()]
    candidates = [l for l in candidates if l and _MRZ_CHARS.match(l)]

    def near(line: str, length: int) -> bool:
        return length - _LINE_SHORT_TOLERANCE <= len(line) <= length + _LINE_LONG_TOLERANCE

    for i in range(len(candidates) - 1):
        block = candidates[i : i + 2]
        if all(near(l, TD3_LINE_LEN) for l in block):
            return "TD3", block

    for i in range(len(candidates) - 2):
        block = candidates[i : i + 3]
        if all(near(l, TD1_LINE_LEN) for l in block):
            return "TD1", block

    return None


def _line_variants(line: str, length: int, *, denoise: bool = True) -> list[tuple[str, frozenset[int]]]:
    """Possible corrections of a data line, fewest edits first.

    Returns ``(line, edited_positions)``: the positions in the corrected line
    whose character was changed or inserted by the repair (for a deletion, the
    position where the removed character was). Characters that were only
    shifted back into place are not counted: OCR did read them.

    Only used together with check digits, which decide which variant is right.
    """
    base, noise = line, frozenset()
    if denoise:
        base = _LONE_FILLER_NOISE.sub("<", line)
        noise = frozenset(i for i, (a, b) in enumerate(zip(line, base)) if a != b)

    variants: list[tuple[str, frozenset[int]]] = [
        (_fit_length(base, length), frozenset(i for i in noise if i < length))
    ]
    diff = len(base) - length
    if 0 < diff <= _MAX_LENGTH_REPAIR:
        # OCR inserted extra characters: try deleting them.
        for drop in combinations(range(len(base)), diff):
            v = "".join(c for i, c in enumerate(base) if i not in drop)
            shift = lambda i: i - sum(d < i for d in drop)  # noqa: E731
            edited = {shift(i) for i in noise if i not in drop}
            edited |= {shift(d) for d in drop if shift(d) < length}
            variants.append((v, frozenset(edited)))
    elif 0 < -diff <= _MAX_LENGTH_REPAIR:
        # OCR dropped characters: try inserting "<", but only next to an
        # existing "<". Dropped fillers come from long "<<<<" runs; inserting
        # anywhere else (e.g. before a document number, which is never
        # "<"-prefixed) lets check digits pass by coincidence.
        def plausible(pos: int) -> bool:
            return (pos > 0 and base[pos - 1] == "<") or (pos < len(base) and base[pos] == "<")

        positions = [p for p in range(len(base) + 1) if plausible(p)]
        for at in combinations(positions, -diff):
            chars = list(base)
            for offset, pos in enumerate(at):
                chars.insert(pos + offset, "<")
            edited = {pos + offset for offset, pos in enumerate(at)}
            edited |= {i + sum(p <= i for p in at) for i in noise}
            variants.append(("".join(chars), frozenset(edited)))

    seen: set[str] = set()
    unique = []
    for v, edited in sorted(variants, key=lambda x: len(x[1])):
        if v not in seen:
            seen.add(v)
            unique.append((v, edited))
    return unique


def _denoise_modes(line: str) -> tuple[bool, ...]:
    """Try with filler-noise removal first; without it only if it changed anything."""
    return (True, False) if _LONE_FILLER_NOISE.search(line) else (True,)


# --------------------------------------------------------------------------- #
# Field helpers
# --------------------------------------------------------------------------- #

def _digits(s: str) -> str:
    return s.translate(_TO_DIGIT)


def _alpha(s: str) -> str:
    return s.translate(_TO_ALPHA)


def _strip_filler(s: str) -> str:
    return s.replace("<", " ").strip()


def _parse_names(field_: str) -> tuple[str, str]:
    field_ = _alpha(field_)
    surname, _, given = field_.partition("<<")
    # Given names are separated by single "<"; the next "<<" starts the trailing
    # filler. Cutting there drops OCR noise like "KK<6KEKKK" read from fillers.
    given = given.split("<<", 1)[0]
    return _strip_filler(surname), re.sub(r"\s+", " ", _strip_filler(given))


def _parse_date(yymmdd: str, *, is_birth: bool, today: date) -> date | None:
    if not yymmdd.isdigit() or len(yymmdd) != 6:
        return None
    yy, mm, dd = int(yymmdd[:2]), int(yymmdd[2:4]), int(yymmdd[4:])
    if is_birth:
        # A birth date can't be in the future, so a "future" year means 19xx.
        century = 2000 if 2000 + yy <= today.year else 1900
    else:
        century = 2000
    try:
        return date(century + yy, mm, dd)
    except ValueError:
        return None


def _parse_sex(ch: str) -> str:
    return ch if ch in ("M", "F") else "X"


_COUNTRY_CODE = re.compile(r"^[A-Z<]{3}$")


def _sex_ok(ch: str) -> bool:
    return ch in ("M", "F", "<")


def _country_ok(code: str) -> bool:
    return bool(_COUNTRY_CODE.match(_alpha(code)))


def _structure_ok(doc_type: str, issuer: str, nationality: str, sex: str) -> bool:
    return doc_type[0].isalpha() and _country_ok(issuer) and _country_ok(nationality) and _sex_ok(sex)


# --------------------------------------------------------------------------- #
# Format parsers
# --------------------------------------------------------------------------- #

def _parse_td3(lines: list[str], today: date) -> MRZData:
    l1, l2 = lines
    doc_number = l2[0:9]
    doc_check = _digits(l2[9])
    nationality = _alpha(l2[10:13])
    dob = _digits(l2[13:19])
    dob_check = _digits(l2[19])
    sex = l2[20]
    expiry = _digits(l2[21:27])
    expiry_check = _digits(l2[27])
    optional = l2[28:42]
    optional_check = _digits(l2[42]) if l2[42] != "<" else "<"
    composite_check = _digits(l2[43])

    composite_data = doc_number + doc_check + dob + dob_check + expiry + expiry_check + optional + optional_check
    surname, given = _parse_names(l1[5:44])

    return MRZData(
        format="TD3",
        document_type=_strip_filler(l1[0:2]),
        issuing_country=_alpha(l1[2:5]).replace("<", ""),
        surname=surname,
        given_names=given,
        document_number=doc_number.replace("<", ""),
        nationality=nationality.replace("<", ""),
        date_of_birth=_parse_date(dob, is_birth=True, today=today),
        sex=_parse_sex(sex),
        expiry_date=_parse_date(expiry, is_birth=False, today=today),
        optional_data=optional.replace("<", ""),
        checks={
            "document_number": _check(doc_number, doc_check),
            "date_of_birth": _check(dob, dob_check),
            "expiry_date": _check(expiry, expiry_check),
            "optional_data": _check(optional, optional_check),
            "composite": _check(composite_data, composite_check),
        },
        raw_lines=[l1, l2],
        structure_ok=_structure_ok(l1[0:2], l1[2:5], l2[10:13], sex),
    )


def _parse_td1(lines: list[str], today: date) -> MRZData:
    l1, l2, l3 = lines
    doc_number = l1[5:14]
    doc_check = _digits(l1[14])
    optional1 = l1[15:30]
    dob = _digits(l2[0:6])
    dob_check = _digits(l2[6])
    sex = l2[7]
    expiry = _digits(l2[8:14])
    expiry_check = _digits(l2[14])
    nationality = _alpha(l2[15:18])
    optional2 = l2[18:29]
    composite_check = _digits(l2[29])

    composite_data = (doc_number + doc_check + optional1
                      + dob + dob_check + expiry + expiry_check + optional2)
    surname, given = _parse_names(l3)

    return MRZData(
        format="TD1",
        document_type=_strip_filler(l1[0:2]),
        issuing_country=_alpha(l1[2:5]).replace("<", ""),
        surname=surname,
        given_names=given,
        document_number=doc_number.replace("<", ""),
        nationality=nationality.replace("<", ""),
        date_of_birth=_parse_date(dob, is_birth=True, today=today),
        sex=_parse_sex(sex),
        expiry_date=_parse_date(expiry, is_birth=False, today=today),
        optional_data=(optional1 + optional2).replace("<", ""),
        checks={
            "document_number": _check(doc_number, doc_check),
            "date_of_birth": _check(dob, dob_check),
            "expiry_date": _check(expiry, expiry_check),
            "composite": _check(composite_data, composite_check),
        },
        raw_lines=[l1, l2, l3],
        structure_ok=_structure_ok(l1[0:2], l1[2:5], l2[15:18], sex),
    )


def _set_repairs(mrz: MRZData, positions: set[tuple[int, int]]) -> None:
    mrz.repaired_positions = frozenset(positions)
    mrz.repairs = len(positions)


def rank(mrz: MRZData) -> tuple[bool, int, int]:
    """Sort key for competing readings: valid first, then more passing checks,
    then fewer repairs (the smallest correction is the most likely one)."""
    return (mrz.valid, sum(mrz.checks.values()), -mrz.repairs)


def _parse_td3_with_repair(lines: list[str], today: date) -> MRZData:
    names_line = _fit_length(lines[0], TD3_LINE_LEN)  # no check digits to guide repair
    best: MRZData | None = None
    for denoise in _denoise_modes(lines[1]):
        for data_line, edited in _line_variants(lines[1], TD3_LINE_LEN, denoise=denoise):
            mrz = _parse_td3([names_line, data_line], today)
            _set_repairs(mrz, {(1, c) for c in edited})
            if best is None or rank(mrz) > rank(best):
                best = mrz
        if best is not None and best.valid:
            break
    assert best is not None
    return best


def _parse_td1_with_repair(lines: list[str], today: date) -> MRZData:
    l1_fit, l2_fit, l3_fit = (_fit_length(l, TD1_LINE_LEN) for l in lines)

    # Narrow each data line down using its own check digits and structure,
    # then confirm the combination with the composite check.
    def l1_ok(v: str) -> bool:
        return _parse_td1([v, l2_fit, l3_fit], today).checks["document_number"] and _country_ok(v[2:5])

    def l2_ok(v: str) -> bool:
        c = _parse_td1([l1_fit, v, l3_fit], today).checks
        return c["date_of_birth"] and c["expiry_date"] and _sex_ok(v[7]) and _country_ok(v[15:18])

    def options(line: str, ok) -> list[tuple[str, int]]:
        for denoise in _denoise_modes(line):
            found = [(v, e) for v, e in _line_variants(line, TD1_LINE_LEN, denoise=denoise) if ok(v)]
            if found:
                return found[:20]  # already sorted by number of edits
        return [(_fit_length(line, TD1_LINE_LEN), frozenset())]

    best: MRZData | None = None
    for v1, e1 in options(lines[0], l1_ok):
        for v2, e2 in options(lines[1], l2_ok):
            mrz = _parse_td1([v1, v2, l3_fit], today)
            _set_repairs(mrz, {(0, c) for c in e1} | {(1, c) for c in e2})
            if best is None or rank(mrz) > rank(best):
                best = mrz
    assert best is not None
    return best


# Data-line segments: (line index, start, end, check name or None).
# Segments with a check name carry their own check digit (included in the slice).
_SEGMENTS = {
    "TD3": [(1, 0, 10, "document_number"), (1, 10, 13, None), (1, 13, 20, "date_of_birth"),
            (1, 20, 21, None), (1, 21, 28, "expiry_date"), (1, 28, 43, "optional_data"),
            (1, 43, 44, None)],
    "TD1": [(0, 5, 15, "document_number"), (0, 15, 30, None), (1, 0, 7, "date_of_birth"),
            (1, 7, 8, None), (1, 8, 15, "expiry_date"), (1, 15, 18, None), (1, 18, 29, None),
            (1, 29, 30, None)],
}
_VALID_DOC_TYPES = {"TD3": ("P", "V"), "TD1": ("I", "A", "C")}


def doc_type_valid(fmt: str, document_type: str) -> bool:
    return document_type[:1] in _VALID_DOC_TYPES[fmt]


def combine_readings(readings: list[MRZData], *, today: date) -> MRZData:
    """Merge several readings of the same MRZ field by field.

    ``readings`` are in priority order (preferred engine first). One engine may
    read the document number right and another the optional data; whole-line
    ranking would have to pick one and lose the other.

    Safeguards (each learned from a real passport scan):
      - A field with its own check digit is taken from a fully valid reading,
        or from a noisier reading only if another reading independently agrees.
        A check digit alone is a 1-in-10 filter, and noisy readings produce
        many wrong values. In passport MRZs the composite check gives no extra
        protection for the document number: it sits at the start of the
        composite string with the same weights as its own check digit.
      - Fields without their own check digit (nationality, sex, composite digit,
        TD1 optional data) are chosen by majority vote, not by "whatever makes
        the checks pass", which would be the same selection bias.

    Names lines are kept from the best single reading; callers choose names
    separately (see ``with_names_from``).
    """
    if not readings:
        raise ValueError("no readings")
    base = max(readings, key=rank)
    fmt = base.format
    readings = [r for r in readings if r.format == fmt]
    if len(readings) == 1:
        return base

    parse = _parse_td3 if fmt == "TD3" else _parse_td1
    priority = {id(r): i for i, r in enumerate(readings)}
    by_preference = sorted(readings, key=lambda r: (not r.valid, r.repairs, priority[id(r)]))
    lines = [list(l) for l in base.raw_lines]
    source: dict[tuple[int, int, int], MRZData] = {}

    def key(r: MRZData, li: int, a: int, b: int, numeric_tail: int) -> str:
        """Segment text with OCR digit confusions normalised where digits are expected."""
        seg = r.raw_lines[li][a:b]
        return seg[: len(seg) - numeric_tail] + _digits(seg[len(seg) - numeric_tail:])

    for li, a, b, check in _SEGMENTS[fmt]:
        if check:
            # Dates are all digits; other checked fields only end in a digit.
            tail = (b - a) if check in ("date_of_birth", "expiry_date") else 1

            def repaired_here(r: MRZData) -> bool:
                return any(pli == li and a <= col < b for pli, col in r.repaired_positions)

            passing = sorted((r for r in by_preference if r.checks.get(check)), key=repaired_here)
            for cand in passing:
                k = key(cand, li, a, b, tail)
                agreed = any(key(o, li, a, b, tail) == k for o in readings if o is not cand)
                if cand.valid or agreed:
                    source[(li, a, b)] = cand
                    break
        else:
            votes: dict[str, list[MRZData]] = {}
            for r in by_preference:
                votes.setdefault(r.raw_lines[li][a:b], []).append(r)
            source[(li, a, b)] = max(votes.values(), key=len)[0]  # ties: preferred reading

    for (li, a, b), r in source.items():
        lines[li][a:b] = r.raw_lines[li][a:b]

    merged = parse(["".join(l) for l in lines], today)
    # Count only repaired characters that made it into the merged result.
    taken = {seg: source.get(seg, base) for seg in ((li, a, b) for li, a, b, _ in _SEGMENTS[fmt])}
    _set_repairs(merged, {(li, col) for (li, a, b), r in taken.items()
                          for (pli, col) in r.repaired_positions if pli == li and a <= col < b})
    return merged if rank(merged) >= rank(base) else base


def with_names_from(mrz: MRZData, source: MRZData) -> MRZData:
    """Return ``mrz`` with the name fields taken from ``source`` (same format).

    Names have no check digit, so when two OCR models read the same document,
    the checks can pick the data line but not the names. This lets the caller
    take names from the model that reads names best.
    """
    if source.format != mrz.format:
        return mrz
    idx = 0 if mrz.format == "TD3" else 2
    names_line = source.raw_lines[idx]
    surname, given = _parse_names(names_line[5:44] if mrz.format == "TD3" else names_line)
    raw = list(mrz.raw_lines)
    raw[idx] = names_line
    return replace(mrz, surname=surname, given_names=given, raw_lines=raw)


def parse_mrz(text: str, *, today: date | None = None) -> MRZData:
    """Find and parse an MRZ in OCR text. Raises ``MRZParseError`` if none is found.

    If the check digits fail on the text as read, small repairs (removing lone
    filler noise, fixing lines that are 1-2 characters too long/short) are
    tried, and a repair is only used if it makes the check digits pass.
    """
    found = find_mrz_lines(text)
    if found is None:
        raise MRZParseError("No MRZ found in text")
    fmt, lines = found
    today = today or date.today()
    if fmt == "TD3":
        return _parse_td3_with_repair(lines, today)
    return _parse_td1_with_repair(lines, today)
