"""German normalization: a correct transcript scores zero, whichever convention
the reference and the hypothesis are written in (issue #156).

Every equivalence is checked in both directions — digits in the reference and
words in the hypothesis, and the mirror image — because a normalizer that maps
only one side onto the other still charges the model for the convention the
dataset happened to choose.
"""

from __future__ import annotations

import pytest
from raven_eval_core import compute_wer, normalize_strict_de
from raven_eval_core.flozi_wer import corpus_wer_pct, normalize_flozi

# (written form, an equally correct written form of the same speech)
EQUIVALENT = [
    # years: spoken in hundreds, never as "eintausendneunhundert…"
    ("im Jahr 1940", "im Jahr neunzehnhundertvierzig"),
    ("im Jahr 1940", "im Jahr eintausendneunhundertvierzig"),
    ("von 1939 bis 1945", "von neunzehnhundertneununddreißig bis neunzehnhundertfünfundvierzig"),
    ("in den 1940er Jahren", "in den neunzehnhundertvierziger Jahren"),
    ("im Jahr 2024", "im Jahr zweitausendvierundzwanzig"),
    # clitics
    ("geht's", "geht es"),
    ("wie geht’s dir", "wie geht es dir"),
    ("gibt's noch Kaffee", "gibt es noch Kaffee"),
    ("gibts noch Kaffee", "gibt es noch Kaffee"),
    ("wenn's regnet", "wenn es regnet"),
    ("auf's Dach", "aufs Dach"),
    ("in's Kino", "ins Kino"),
    # ordinals
    ("am 3. Mai", "am dritten Mai"),
    ("der 3. Platz", "der dritte Platz"),
    ("zum 2. Mal", "zum zweiten Mal"),
    ("am 1. Mai", "am ersten Mai"),
    ("am 12.03.2024", "am zwölften dritten zweitausendvierundzwanzig"),
    # decimals, percent, thousands
    ("2,5 Prozent", "zwei Komma fünf Prozent"),
    ("2,5 %", "zwei Komma fünf Prozent"),
    ("2,25 Meter", "zwei Komma fünfundzwanzig Meter"),
    ("2,25 Meter", "zwei Komma zwei fünf Meter"),
    ("1.000 Euro", "tausend Euro"),
    ("1.000 Euro", "eintausend Euro"),
    ("5 €", "fünf Euro"),
    ("eine Million Euro", "1 Million Euro"),
    ("eine Million Euro", "1.000.000 Euro"),
    # times and the eszett inside a spelled number
    ("um 10:30 Uhr", "um zehn Uhr dreißig"),
    ("um 10:00 Uhr", "um zehn Uhr"),
    ("30 Tage", "dreißig Tage"),
    ("hundert Leute", "100 Leute"),
]


@pytest.mark.parametrize(("a", "b"), EQUIVALENT)
def test_strict_de_scores_equivalent_forms_as_identical(a: str, b: str) -> None:
    assert normalize_strict_de(a) == normalize_strict_de(b)
    assert compute_wer(a, b).wer_strict == 0.0
    assert compute_wer(b, a).wer_strict == 0.0


def test_strict_de_output_is_fully_lowercase_and_folded() -> None:
    # The number expansion used to run after lower() and after ß→ss, so its own
    # output ("Komma", "dreißig") escaped both.
    out = normalize_strict_de("2,5 Prozent und 30 Tage")
    assert out == out.lower()
    assert "ß" not in out
    assert out == "zwei komma fünf prozent und dreissig tage"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("im Jahr 1940", "im jahr neunzehnhundertvierzig"),
        ("geht's", "geht es"),
        ("am 3. Mai", "am dritte mai"),
        ("2,5 Prozent", "zwei komma fünf prozent"),
    ],
)
def test_strict_de_canonical_forms_of_the_issue_cases(text: str, expected: str) -> None:
    assert normalize_strict_de(text) == expected


# A canonical form must not make real errors vanish.
DIFFERENT = [
    ("im Jahr 1940", "im Jahr 1941"),
    ("am 3. Mai", "am drei Mai"),  # the cardinal is not what was said
    ("am 3. Mai", "am vierten Mai"),
    ("geht es", "geht"),
    ("2,5 Prozent", "25 Prozent"),
    ("um 10:30 Uhr", "um 10:40 Uhr"),
]


@pytest.mark.parametrize(("a", "b"), DIFFERENT)
def test_strict_de_keeps_real_errors(a: str, b: str) -> None:
    assert compute_wer(a, b).wer_strict > 0.0
    assert compute_wer(b, a).wer_strict > 0.0


@pytest.mark.parametrize(
    "text",
    ["nichts", "rechts", "nachts", "ein Haus", "eine Frau", "zuerst", "erstens"],
)
def test_strict_de_leaves_words_that_only_look_like_numbers_or_clitics(text: str) -> None:
    assert normalize_strict_de(text) == text.lower()


# --- flozi-strict, the published lens --------------------------------------

FLOZI_EQUIVALENT = [
    ("im Jahr 1940", "im Jahr neunzehnhundertvierzig"),
    ("im Jahr 1940", "im Jahr eintausendneunhundertvierzig"),
    ("am 3. Mai", "am dritten Mai"),
    ("2,5 Prozent", "zwei Komma fünf Prozent"),
]


@pytest.mark.parametrize(("a", "b"), FLOZI_EQUIVALENT)
def test_flozi_scores_number_conventions_as_identical(a: str, b: str) -> None:
    assert normalize_flozi(a) == normalize_flozi(b)
    assert corpus_wer_pct([a], [b]) == 0.0
    assert corpus_wer_pct([b], [a]) == 0.0


def test_flozi_keeps_its_upstream_clitic_convention() -> None:
    # Deliberate (flozi_wer module docstring, "Known limitation: clitics"): the
    # published lens is flozi's normalization verbatim, and flozi fuses "geht's"
    # into "gehts". Expanding it here would move 182 committed numbers away from
    # the dataset-card anchors they are compared with. The convention-free
    # reading is strict-de above; true multi-form ambiguity is #157's lens.
    assert normalize_flozi("geht's") == "gehts"
    assert corpus_wer_pct(["geht es"], ["geht's"]) > 0.0


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("3 Millionen", "drei Millionen"),
        ("3.000.000", "drei Millionen"),
        ("2,5 Millionen", "zwei Komma fünf Millionen"),
        ("3.500.000", "drei Millionen fünfhunderttausend"),
    ],
)
def test_strict_de_scale_words(a: str, b: str) -> None:
    assert normalize_strict_de(a) == normalize_strict_de(b)


def test_strict_de_keeps_a_bare_scale_word() -> None:
    assert normalize_strict_de("Millionen Menschen") == "millionen menschen"


def test_strict_de_reads_lowercase_model_output_like_cased_text() -> None:
    # Some models return lower-case text without punctuation.
    assert normalize_strict_de("im jahr neunzehnhundertvierzig am dritten mai") == (
        normalize_strict_de("Im Jahr 1940, am 3. Mai.")
    )


def test_strict_de_a_wrong_neighbour_does_not_spill_into_the_ordinal() -> None:
    # "per" vs "am" is one error; the ordinal after it is the same either way.
    r = compute_wer("per 1. Januar eingeführt", "am ersten Januar eingeführt")
    assert r.sub + r.ins + r.delete == 1


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Wir sind drei.", "Wir sind 3."),  # a stop after a number is no ordinal
        ("die ersten Tage", "die erste Tage"),  # ordinals compare by value
    ],
)
def test_strict_de_sentence_stops_and_ordinal_inflection(a: str, b: str) -> None:
    assert normalize_strict_de(a) == normalize_strict_de(b)


def test_strict_de_a_spelled_ordinal_is_not_the_cardinal() -> None:
    assert compute_wer("dritter Platz", "drei Platz").wer_strict > 0.0


def test_strict_de_never_leaves_digits_behind() -> None:
    out = normalize_strict_de("Nummer 1,5 bis 2,0,0,0,0 und 10:30 und 1.000.000")
    assert not any(ch.isdigit() for ch in out), out


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("um 19.00 Uhr", "um neunzehn Uhr"),  # German clock time with a dot
        ("um 20.45", "um zwanzig Uhr fünfundvierzig"),
        ("60 000 Soldaten", "sechzigtausend Soldaten"),  # thousands grouped by a space
        ("100 000 Euro", "100.000 Euro"),
        ("60'000 Soldaten", "sechzigtausend Soldaten"),  # Swiss grouping
        ("75’000 Franken", "75.000 Franken"),
        ("am 26.12.2018.", "am sechsundzwanzigsten zwölften zweitausendachtzehn"),
    ],
)
def test_strict_de_written_conventions_found_in_the_committed_corpora(a: str, b: str) -> None:
    assert normalize_strict_de(a) == normalize_strict_de(b)


def test_strict_de_keeps_a_number_too_long_to_spell_as_one_token() -> None:
    # A model that loops emits digit runs like "13232323…" (VibeVoice-ASR on the
    # 2026-11 campaign). num2words has no words past its largest named power and
    # raises OverflowError; the run must stay one token, not abort the score.
    run = "1" + "32" * 1000
    assert normalize_strict_de(f"es sind {run} leute") == f"es sind {run} leute"
    assert normalize_strict_de(f"am {run}. Mai") == f"am {run} mai"
    w = compute_wer("es sind drei leute", f"es sind {run} leute")
    assert w.wer_strict == pytest.approx(0.25)
