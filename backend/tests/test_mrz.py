from datetime import date

import pytest

from app.services.ocr.mrz import (
    MRZParseError,
    clean_line,
    compute_check_digit,
    find_mrz_lines,
    parse_mrz,
)

# Specimen MRZs from ICAO Doc 9303 (fictional "Utopia" documents).
TD3 = (
    "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<\n"
    "L898902C36UTO7408122F1204159ZE184226B<<<<<10"
)
TD1 = (
    "I<UTOD231458907<<<<<<<<<<<<<<<\n"
    "7408122F1204159UTO<<<<<<<<<<<6\n"
    "ERIKSSON<<ANNA<MARIA<<<<<<<<<<"
)
TODAY = date(2026, 12, 1)


@pytest.mark.parametrize(
    "data, expected",
    [("L898902C3", 6), ("740812", 2), ("120415", 9), ("ZE184226B<<<<<", 1), ("D23145890", 7)],
)
def test_check_digit(data, expected):
    assert compute_check_digit(data) == expected


def test_parse_td3_passport():
    mrz = parse_mrz(TD3, today=TODAY)
    assert mrz.format == "TD3"
    assert mrz.document_type == "P"
    assert mrz.issuing_country == "UTO"
    assert mrz.surname == "ERIKSSON"
    assert mrz.given_names == "ANNA MARIA"
    assert mrz.document_number == "L898902C3"
    assert mrz.nationality == "UTO"
    assert mrz.date_of_birth == date(1974, 8, 12)
    assert mrz.sex == "F"
    assert mrz.expiry_date == date(2012, 4, 15)
    assert mrz.optional_data == "ZE184226B"
    assert all(mrz.checks.values()), mrz.checks
    assert mrz.valid


def test_parse_td1_id_card():
    mrz = parse_mrz(TD1, today=TODAY)
    assert mrz.format == "TD1"
    assert mrz.document_type == "I"
    assert mrz.document_number == "D23145890"
    assert mrz.surname == "ERIKSSON"
    assert mrz.given_names == "ANNA MARIA"
    assert mrz.date_of_birth == date(1974, 8, 12)
    assert mrz.expiry_date == date(2012, 4, 15)
    assert all(mrz.checks.values()), mrz.checks
    assert mrz.valid


def test_tampered_birth_date_fails_checks():
    tampered = TD3.replace("7408122F", "7508122F")  # 1974 -> 1975, check digit left as is
    mrz = parse_mrz(tampered, today=TODAY)
    assert mrz.checks["date_of_birth"] is False
    assert mrz.checks["composite"] is False
    assert not mrz.valid


def test_tampered_document_number_fails_checks():
    mrz = parse_mrz(TD3.replace("L898902C3", "L898902C4"), today=TODAY)
    assert mrz.checks["document_number"] is False
    assert not mrz.valid


def test_common_ocr_errors_are_corrected():
    # Lowercase, spaces between groups, letter O read instead of zero in dates,
    # and "«" read instead of "<<".
    noisy = (
        "p<utoeriksson«anna<maria<<<<<<<<<<<<<<<<<<<\n"
        "L898902C36 UTO74O8122F12O4159ZE184226B<<<<<1O"
    )
    mrz = parse_mrz(noisy, today=TODAY)
    assert mrz.date_of_birth == date(1974, 8, 12)
    assert mrz.expiry_date == date(2012, 4, 15)
    assert mrz.valid, mrz.checks


def test_mrz_found_among_other_text():
    text = "REPUBLIC OF UTOPIA\nPASSPORT\nSurname: Eriksson\n\n" + TD3 + "\n"
    assert parse_mrz(text, today=TODAY).valid


def test_short_names_line_still_found_and_parsed():
    l1, l2 = TD3.splitlines()
    found = find_mrz_lines(l1[:-4] + "\n" + l2)  # OCR dropped trailing fillers
    assert found is not None and found[0] == "TD3"
    mrz = parse_mrz(l1[:-4] + "\n" + l2, today=TODAY)
    assert mrz.valid and mrz.repairs == 0


# --- Repairs for real Tesseract misreads (seen on generated test images) ---

def test_filler_noise_after_given_names_dropped():
    # Tesseract read the trailing "<<<<" fillers as "KK<6KEKKKK..."
    l2 = TD3.splitlines()[1]
    mrz = parse_mrz("P<UTOERIKSSON<<ANNA<MARIA<<<<KK<6KEKKKKKKKKK\n" + l2, today=TODAY)
    assert mrz.given_names == "ANNA MARIA"


def test_extra_character_in_data_line_repaired():
    # Tesseract inserted an "I": "F1204159" read as "F1I204159".
    l1, l2 = TD3.splitlines()
    noisy = l2.replace("F1204159", "F1I204159")
    mrz = parse_mrz(l1 + "\n" + noisy, today=TODAY)
    assert mrz.valid
    assert mrz.expiry_date == date(2012, 4, 15)
    assert mrz.repairs == 1


def test_dropped_filler_in_data_line_repaired():
    l1, l2 = TD3.splitlines()
    noisy = l2.replace("B<<<<<1", "B<<<<1")  # one filler lost from the optional field
    mrz = parse_mrz(l1 + "\n" + noisy, today=TODAY)
    assert mrz.valid and mrz.repairs == 1


def test_td1_lone_filler_noise_and_insertion_repaired():
    # Both seen on a real Tesseract read of the TD1 specimen.
    l1, l2, l3 = TD1.splitlines()
    noisy = "\n".join([l1[:21] + "K" + l1[22:], l2.replace("F1204159", "F1I204159"), l3])
    mrz = parse_mrz(noisy, today=TODAY)
    assert mrz.valid, mrz.checks
    assert mrz.document_number == "D23145890"
    assert mrz.repairs == 2


def test_tampering_is_not_repaired_away():
    # A changed digit keeps the line length, so no repair can make it pass.
    mrz = parse_mrz(TD3.replace("7408122F", "7508122F"), today=TODAY)
    assert not mrz.valid


def test_no_mrz_raises():
    with pytest.raises(MRZParseError):
        parse_mrz("Just some text\nwith no MRZ in it", today=TODAY)


def test_invalid_date_is_flagged():
    bad = TD3.replace("7408122", "7413322")  # month 13 doesn't exist
    mrz = parse_mrz(bad, today=TODAY)
    assert mrz.date_of_birth is None
    assert not mrz.valid


def test_birth_year_century():
    # Born 2010 (not 1910) because 2010 is not in the future.
    l1, l2 = TD3.splitlines()
    dob = "100101"
    l2 = l2[:13] + dob + str(compute_check_digit(dob)) + l2[20:]
    assert parse_mrz(l1 + "\n" + l2, today=TODAY).date_of_birth == date(2010, 1, 1)


def test_clean_line():
    assert clean_line(" p<uto  eriksson« ") == "P<UTOERIKSSON<<"


# --- Fixes from testing on a real passport scan (made-up data, same patterns) ---

from app.services.ocr.mrz import _line_variants, combine_readings  # noqa: E402
from tests.helpers import make_td3  # noqa: E402

REAL_LIKE = make_td3(surname="SAMPLE", given_names="ANNA MARIA", document_number="X1234567",
                     issuer="IND", nationality="IND", date_of_birth=date(1990, 6, 1),
                     expiry=date(2031, 2, 21), optional="12C3456789012")


def test_filler_only_inserted_next_to_existing_fillers():
    # The real scan's eng reading lost a character at the start of the line,
    # and inserting "<" before the document number made the checks pass by
    # coincidence. A document number never starts with "<".
    line = "1234567<5IND"  # short line, no "<" at the start
    for variant, edits in _line_variants(line, len(line) + 1):
        if edits:
            i = variant.index("<")
            assert i > 0, f"inserted at the start: {variant}"


def test_fields_combined_from_different_engines():
    # As on the real scan: the MRZ model read the number right twice (two image
    # versions) but misread C as 0 in the optional data; eng read the optional
    # data right twice but got the number wrong. Each field is confirmed by two
    # readings, so the merge can trust it.
    l1, l2 = REAL_LIKE.splitlines()
    a1 = parse_mrz(l1 + "\n" + l2.replace("12C3456789012", "1203456789012"), today=TODAY)
    a2 = parse_mrz(l1 + "\n" + l2.replace("12C3456789012", "1203456789012"), today=TODAY)
    b1 = parse_mrz(l1 + "\n" + l2.replace("X1234567", "X1234561"), today=TODAY)
    b2 = parse_mrz(l1 + "\n" + l2.replace("X1234567", "X1234569"), today=TODAY)
    assert not a1.valid and not b1.valid and not b2.valid
    merged = combine_readings([a1, a2, b1, b2], today=TODAY)
    assert merged.valid, merged.checks
    assert merged.document_number == "X1234567"
    assert merged.optional_data == "12C3456789012"


def test_uncorroborated_field_from_noisy_reading_not_used():
    # Real blurred scan: one noisy reading's document number passed its check
    # digit by coincidence (1 in 10) while its other fields failed. With no
    # other reading agreeing, it must not be used: better "retake" than a
    # wrong passport number.
    l1, l2 = REAL_LIKE.splitlines()
    # Digit 2 +1 (weight 3) and digit 3 +7 (weight 1) add 10: same check digit.
    wrong_number = "X2934567"
    assert compute_check_digit(wrong_number + "<") == compute_check_digit("X1234567<")
    noisy = parse_mrz(l1 + "\n" + l2.replace("X1234567", wrong_number)
                      .replace("12C3456789012", "1203456789012").replace("9006016", "9006019"),
                      today=TODAY)
    other = parse_mrz(l1 + "\n" + l2.replace("X1234567", "X1834567"), today=TODAY)
    assert noisy.checks["document_number"] and not noisy.valid
    assert not other.checks["document_number"]
    merged = combine_readings([noisy, other], today=TODAY)
    assert merged.document_number != wrong_number
    assert not merged.valid


def test_combine_prefers_unrepaired_field():
    short_number = make_td3(document_number="X12345", issuer="IND", nationality="IND")  # "X12345<<<"
    l1, l2 = short_number.splitlines()
    clean = parse_mrz(short_number, today=TODAY)
    repaired = parse_mrz(l1 + "\n" + l2.replace("<<<", "<<", 1), today=TODAY)  # dropped filler
    assert repaired.repairs == 1 and repaired.valid
    merged = combine_readings([repaired, clean], today=TODAY)
    assert merged.repairs == 0


def test_combine_single_reading_unchanged():
    m = parse_mrz(REAL_LIKE, today=TODAY)
    assert combine_readings([m], today=TODAY) is m


def test_repairs_count_only_characters_used_in_merged_result():
    # Real scan: eng's line needed a "<" inserted near the document number to
    # realign the rest; its optional data was then read correctly. The merged
    # result took the number from the other engine, so no invented character
    # remained and the passport shouldn't go to review for "repairs".
    doc = make_td3(document_number="X12345", issuer="IND", nationality="IND", optional="12C3456789012")
    l1, l2 = doc.splitlines()
    a = parse_mrz(l1 + "\n" + l2.replace("12C3456789012", "1203456789012"), today=TODAY)
    b = parse_mrz(l1 + "\n" + l2.replace("X12345<<<", "X12345<<", 1), today=TODAY)
    assert a.repairs == 0 and not a.checks["optional_data"]
    assert b.repairs == 1 and b.checks["optional_data"]
    assert all(col < 10 for _, col in b.repaired_positions)  # repair was in the number field
    merged = combine_readings([a, b], today=TODAY)
    assert merged.valid and merged.repairs == 0


def test_repair_inside_used_field_is_still_counted():
    doc = make_td3(document_number="X12345", issuer="IND", nationality="IND")
    l1, l2 = doc.splitlines()
    only = parse_mrz(l1 + "\n" + l2.replace("X12345<<<", "X12345<<", 1), today=TODAY)
    assert combine_readings([only], today=TODAY).repairs == 1
