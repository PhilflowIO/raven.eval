"""WER / CER / IER computation with three German normalization variants.

Pure ``(reference, hypothesis) -> number`` scoring — no fixtures, no DB, no
schema coupling. Three normalization lenses:

  - strict-de: German canonical form (below), lowercase, ß→ss, Umlaute kept,
    punctuation stripped, fillers (äh/ähm/mhm) stripped, whitespace collapsed
  - permissive: lowercase, only whitespace + punctuation stripped (no num
    expansion, no filler strip)
  - verbatim: only lowercase + whitespace collapse, punctuation kept

All three are computed per (reference, hypothesis) pair so consumers can pick
their lens without re-running the scorer.

Speaker-label stripping
-----------------------
Transcripts sometimes carry bracketed speaker tags (``[sprecher0]``, ``[S1]``).
These are stripped before scoring. In the original Raven source this regex
carried literal person names (``phil|chris|helena``) — PRIVATE data that must
NOT ship in a public package. That has been generalized: stripping is driven by
(a) generic patterns (``[sprecher…]`` / ``[speaker N]`` / ``[SPEAKER_N]`` /
short bracketed initials) plus (b) a caller-supplied ``speaker_labels`` list
(default empty). No human name is hardcoded — a caller who wants a specific
label scrubbed passes it explicitly. A spoken name (e.g. the word "Helena" in
the audio) is therefore never stripped by default, which is the correct
behavior: it is content, not a diarization tag.

strict-de's canonical form (issue #156)
---------------------------------------
A correct transcript has to score zero whichever writing convention the
reference and the hypothesis use, so strict-de maps every written form of the
same speech onto ONE spelling and applies it to both sides:

  1. Clitics with an apostrophe are expanded: ``geht's`` / ``wenn's`` / ``'s``
     → ``… es``; a preposition clitic becomes its standard fused spelling
     (``auf's`` → ``aufs``, ``in's`` → ``ins``). A closed list of fused verb
     clitics without apostrophe (``gibts``, ``gehts``, ``wars`` …) is expanded
     too; an open ``-ts`` rule would split ``nichts``/``rechts``.
  2. Numbers go through their value: every spelled number becomes digits
     (``alpha2digit(de)``, the same parser the flozi lens uses) and every digit
     string is spelled back in one canonical reading. So
     ``neunzehnhundertvierzig``, ``eintausendneunhundertvierzig`` and ``1940``
     meet, as do ``dritten`` and ``3.``, ``zwei Komma fünf`` and ``2,5``.
     Scale words (``Million``, ``Milliarden`` …) stay words on both sides.
  3. The canonical readings: integers 1100–1999 in hundreds (``1940`` →
     ``neunzehnhundertvierzig``, how years are spoken), every other integer as
     the cardinal; ``N,M`` as ``<N> komma`` + the fraction digit by digit
     (``zwei Komma fünfundzwanzig`` is folded onto ``2,25`` first); ``H:MM``
     and the German ``H.MM`` as ``<H> uhr <MM>``; ``1.000``, ``1 000`` and the Swiss
     ``1'000`` as a grouped integer; ``d.m.yyyy`` as two ordinals and a year; ``1940er`` as
     ``neunzehnhundertvierziger``; ``%`` / ``€`` as ``prozent`` / ``euro``
     (a reference that drops the spoken "Prozent" now shows as an insertion).
  4. Ordinals compare by value, in the uninflected ``-te`` form (``am 3. Mai``
     and ``am dritten Mai`` → ``am dritte mai``). Their ending is not scored:
     deriving it from the preceding word would turn one wrong word into two
     errors. A written ``N.`` is an ordinal when a determiner precedes it
     (``am``, ``zum``, ``der`` …), a month name follows it, or it is part of a
     date; otherwise its dot ends a sentence. Sentence stops are dropped before
     the parser runs, because it writes an ordinal word as ``N.`` too.
  5. Lowercasing and ß→ss run LAST, after the expansion, so the expansion's own
     output (``Komma``, ``dreißig``) is folded like everything else.

What normalization deliberately does not decide, because the written form does
not say which reading was spoken — these need a lens that accepts several
references (the equivalence-list lens, #157), not a single canonical form:

  - ``1 Haus`` vs ``ein Haus`` (article vs numeral), ``2020`` vs ``zwanzig
    zwanzig`` (a year read in two-digit pairs);
  - fractions and colloquial numbers (``zweieinhalb``, ``drei viertel``, ``halb
    elf``, ``zehn nach drei``), ``10:30`` without ``Uhr`` read as ``zehn
    dreißig``; an English decimal point (``2.50``) is read as a clock time;
  - clitics without apostrophe outside the closed list, ``so'n`` (``ein`` or
    ``einen``), elided ``hab'``; and an apostrophe genitive (``Andrea's``) is
    read as a clitic — it scores equal only against the same spelling;
  - ``die 2.`` at the end of a sentence is read as the ordinal ``die zweite``,
    and ``3. Platz`` without a determiner as the cardinal ``drei platz``.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

import jiwer
from num2words import num2words
from text_to_num import alpha2digit

# Generic (non-name) bracketed speaker-tag patterns. NO hardcoded human names —
# see module docstring. ``[a-z]{1,3}`` covers short bracketed initials/aliases
# like ``[s1]`` / ``[ab]``; it is length-bounded so it cannot match a real name.
_GENERIC_LABEL_PATTERNS: tuple[str, ...] = (
    r"sprecher[^\]]*",
    r"speaker[\s_]*\d+",
    r"[a-z]{1,3}",
)

_FILLERS = re.compile(
    r"\b(mhm+|hm+|äh+|ähm+|öh+|ähem|em|ää+|ehm|hmm+)\b",
    re.IGNORECASE,
)
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_WHITESPACE = re.compile(r"\s+")


def _build_speaker_label_re(speaker_labels: Iterable[str] | None) -> re.Pattern[str]:
    """Compile the bracketed speaker-label regex.

    Combines the generic (name-free) patterns with any caller-supplied literal
    labels. Only bracketed occurrences (``[label]``) are matched — a bare word
    in the transcript body is never treated as a speaker tag.
    """
    parts = list(_GENERIC_LABEL_PATTERNS)
    for lab in speaker_labels or ():
        lab = lab.strip()
        if lab:
            parts.append(re.escape(lab))
    return re.compile(r"\[(" + "|".join(parts) + r")\]", re.IGNORECASE)


#: Default label regex (generic patterns only, no caller labels, no names).
_DEFAULT_SPEAKER_LABEL = _build_speaker_label_re(None)


def _strip_speaker_labels(
    text: str, speaker_labels: Iterable[str] | None = None
) -> str:
    label_re = (
        _DEFAULT_SPEAKER_LABEL
        if not speaker_labels
        else _build_speaker_label_re(speaker_labels)
    )
    return label_re.sub(" ", text)


# --- German canonical form (see "strict-de's canonical form" above) ----------

_APOSTROPHES = "'’ʼ`´"
_CLITIC_PREPOSITION = re.compile(
    rf"\b(an|auf|durch|für|hinter|in|über|um|unter|vor)[{_APOSTROPHES}]s\b",
    re.IGNORECASE,
)
_CLITIC_ES = re.compile(rf"(?<=\w)[{_APOSTROPHES}]s\b")
_CLITIC_ES_LEADING = re.compile(rf"(?<!\w)[{_APOSTROPHES}]s\b")
_CLITIC_FUSED = re.compile(
    r"\b(gibt|geht|gab|ging|war|ist|klappt|passt|stimmt|macht|läuft|gefällt)s\b",
    re.IGNORECASE,
)


def _expand_clitics_de(text: str) -> str:
    text = _CLITIC_PREPOSITION.sub(r"\1s", text)
    text = _CLITIC_ES.sub(" es", text)
    text = _CLITIC_ES_LEADING.sub("es", text)
    return _CLITIC_FUSED.sub(r"\1 es", text)


# alpha2digit reads a scale word on its own as a number ("Millionen Menschen"
# -> "1000000 Menschen", "eine Million" -> "eine 1000000"). Scale words stay
# words: the parser only sees the text between them, and a digit before a scale
# word is spelled like any other number ("3 Millionen" -> "drei millionen").
_SCALE_WORD_SPLIT = re.compile(
    r"(\b(?:millionen|million|milliarden|milliarde|billionen|billion)\b)", re.IGNORECASE
)
# "zwei Komma fünfundzwanzig" parses as "2 komma 25"; "zwei Komma zwei fünf"
# as "2,25". Both say 2,25.
_SPOKEN_DECIMAL = re.compile(r"\b(\d+)\s+komma\s+(\d+)\b", re.IGNORECASE)


def _alpha2digit_de(text: str) -> str:
    # text2num raises on some degenerate inputs; the text is then left as is,
    # which is what the flozi lens does with the same parser.
    try:
        return alpha2digit(text, "de")
    except Exception:  # noqa: BLE001 - third-party parser, any failure = no-op
        return text


def _words_to_digits_de(text: str) -> str:
    parts = _SCALE_WORD_SPLIT.split(text)
    # odd indices are the captured scale words
    text = "".join(p if i % 2 else _alpha2digit_de(p) for i, p in enumerate(parts))
    return _SPOKEN_DECIMAL.sub(r"\1,\2", text)


_DATE = re.compile(r"(?<![\w.,])(\d{1,2})\.(\d{1,2})\.(\d{4}(?!\w))?")
_GROUPED_INT = re.compile(r"(?<![\w.,])\d{1,3}(?:[. \u00a0\u202f'’]\d{3})+(?![\w]|[.,]\d)")
_DOT_DECIMAL = re.compile(r"(?<=\d)\.(?=\d)")
# "10:30" and the German "10.30": a dot between hours and two-digit minutes is
# a clock time (a German decimal is written with a comma).
_CLOCK = re.compile(r"(?<![\w:.,])(\d{1,2})[:.]([0-5]\d)(?![\w:]|[.,]\d)(\s+uhr\b)?", re.IGNORECASE)
_SYMBOLS = (("%", " prozent "), ("€", " euro "))
_NUMBER_TOKEN = re.compile(r"(?<!\w)(\d+)(?:,(\d+))?(?:(er)\b|(\.)(?!\d))?(?!\w)")
_ORDINAL_TOKEN = re.compile(r"\d+\.")
_SENTENCE_STOP = re.compile(r"[.!?;]")
_MONTHS = frozenset(
    {
        "januar", "jänner", "februar", "märz", "april", "mai", "juni", "juli",
        "august", "september", "oktober", "november", "dezember",
    }
)
# Words after which a written "N." is an ordinal ("am 3. Mai", "zum 2. Mal").
_DETERMINERS = frozenset(
    {
        "am", "im", "vom", "zum", "zur", "beim", "dem", "den", "des", "der", "die",
        "das", "einem", "einen", "eines", "diese", "dieser", "diesem", "diesen",
        "dieses", "jede", "jeder", "jedem", "jeden", "jedes",
    }
)
_SCALE_WORD = re.compile(r"(?:million|milliard|billion)", re.IGNORECASE)
# Ordinals one and two stay words in alpha2digit (its threshold is 3); every
# inflection of them is folded to the form the other ordinals are spelled in.
_LOW_ORDINAL = re.compile(r"\b(erst|zweit)(?:e|en|er|es|em)\b", re.IGNORECASE)
_CONTEXT_CHARS = 60


def _bare(token: str) -> str:
    return re.sub(r"[^\w]", "", token).lower()


def _cardinal_de(n: int) -> str:
    if 1100 <= n <= 1999:
        return num2words(n, lang="de", to="year")
    return num2words(n, lang="de")


def _ordinal_de(n: int) -> str:
    # The uninflected "-te" form ("dritte"): an ordinal is compared by its
    # value, so its ending never depends on a neighbouring word that may itself
    # be wrong.
    return num2words(n, lang="de", to="ordinal")


def _written_ordinal(n: int, before: list[str], after: list[str]) -> bool:
    """Whether a written ``N.`` is an ordinal rather than a number ending a sentence."""
    # inside a date, only day and month are ordinals; the year after them is not
    return (
        bool(after and _ORDINAL_TOKEN.fullmatch(after[0]))
        or bool(before and _ORDINAL_TOKEN.fullmatch(before[-1]) and n < 100)
        or bool(after and _bare(after[0]) in _MONTHS)
        or bool(before and _bare(before[-1]) in _DETERMINERS)
    )


def _spell_number(match: re.Match[str], *, dot_is_ordinal: bool | None) -> str:
    """Spell one number token. ``dot_is_ordinal`` None: decide from context.

    A number num2words has no words for (the digit run of a model that loops,
    past its largest named power) stays as its digits: one token, scored like
    any other wrong word, instead of aborting the score of the whole pair.
    """
    try:
        return _spell_number_words(match, dot_is_ordinal=dot_is_ordinal)
    except (OverflowError, NotImplementedError):
        return match.group(1)


def _spell_number_words(match: re.Match[str], *, dot_is_ordinal: bool | None) -> str:
    whole, fraction, er_suffix, dot = match.groups()
    n = int(whole)
    if fraction is not None:
        digits = " ".join(num2words(int(d), lang="de") for d in fraction)
        return f"{_cardinal_de(n)} komma {digits}"
    if er_suffix:
        return f"{_cardinal_de(n)}er"
    text = match.string
    before = text[max(0, match.start() - _CONTEXT_CHARS) : match.start()].split()
    after = text[match.end() : match.end() + _CONTEXT_CHARS].split()
    if dot:
        ordinal = (
            _written_ordinal(n, before, after) if dot_is_ordinal is None else dot_is_ordinal
        )
        if ordinal:
            return _ordinal_de(n)
    if n == 1 and after and _SCALE_WORD.match(after[0]):
        return "eine"
    return _cardinal_de(n)


def _split_date(m: re.Match[str]) -> str:
    day, month = int(m.group(1)), int(m.group(2))
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return m.group(0)
    return f"{day}. {month}." + (f" {m.group(3)}" if m.group(3) else "")


def _clock(m: re.Match[str]) -> str:
    hours, minutes = int(m.group(1)), int(m.group(2))
    if hours > 24:
        return m.group(0)
    return f"{hours} uhr" + (f" {minutes}" if minutes else "")


def _written_digits_to_words_de(text: str) -> str:
    """Spell every number written in digits, reading ``N.`` from its context."""
    text = _DATE.sub(_split_date, text)
    text = _CLOCK.sub(_clock, text)
    text = _GROUPED_INT.sub(lambda m: re.sub(r"\D", "", m.group(0)), text)
    text = _DOT_DECIMAL.sub(",", text)
    for symbol, word in _SYMBOLS:
        text = text.replace(symbol, word)
    return _NUMBER_TOKEN.sub(lambda m: _spell_number(m, dot_is_ordinal=None), text)


def canonical_numbers_de(text: str) -> str:
    """Clitics expanded and every number in one spelled reading (not yet lowercased).

    Three passes, because alpha2digit writes an ordinal word as ``N.`` — the
    same shape as a number that ends a sentence ("drei." -> "3."):

      1. numbers written in digits are spelled, a written ``N.`` read as an
         ordinal or a cardinal from its context;
      2. sentence stops are dropped, so the only ``N.`` alpha2digit can now
         produce is an ordinal word, and number words become digits;
      3. those digits are spelled in the same canonical reading as pass 1.
    """
    text = _expand_clitics_de(text)
    text = _written_digits_to_words_de(text)
    text = _SENTENCE_STOP.sub(" ", text)
    text = _words_to_digits_de(text)
    text = _NUMBER_TOKEN.sub(lambda m: _spell_number(m, dot_is_ordinal=True), text)
    return _LOW_ORDINAL.sub(lambda m: m.group(1) + "e", text)


def normalize_strict_de(
    text: str, speaker_labels: Iterable[str] | None = None
) -> str:
    """Industry-standard German normalization for ranking-grade WER.

    Case folding runs after the canonical form, so the expansion's own output
    is folded too (see "strict-de's canonical form" in the module docstring).
    """
    text = _strip_speaker_labels(text, speaker_labels)
    text = unicodedata.normalize("NFC", text)
    text = canonical_numbers_de(text)
    text = text.lower()
    text = text.replace("ß", "ss")
    text = _FILLERS.sub(" ", text)
    text = _PUNCT.sub(" ", text)
    text = _WHITESPACE.sub(" ", text)
    return text.strip()


def normalize_permissive(
    text: str, speaker_labels: Iterable[str] | None = None
) -> str:
    """Light normalization for diagnostic WER (no number/filler munging)."""
    text = _strip_speaker_labels(text, speaker_labels)
    text = text.lower()
    text = _PUNCT.sub(" ", text)
    text = _WHITESPACE.sub(" ", text)
    return text.strip()


def normalize_verbatim(
    text: str, speaker_labels: Iterable[str] | None = None
) -> str:
    """Verbatim WER — keeps punctuation, only lowercases + collapses spaces."""
    text = _strip_speaker_labels(text, speaker_labels)
    text = unicodedata.normalize("NFC", text)
    text = text.lower()
    text = _WHITESPACE.sub(" ", text)
    return text.strip()


@dataclass(frozen=True)
class WerResult:
    wer_strict: float
    wer_permissive: float
    wer_verbatim: float
    cer: float
    sub: int
    ins: int
    delete: int
    ref_word_count: int
    ier: float  # ins / ref_word_count — hallucination proxy on speech audio


def _safe_wer(ref: str, hyp: str) -> float:
    if not ref or not hyp:
        return 1.0 if ref or hyp else 0.0
    return jiwer.wer(ref, hyp)


def _safe_cer(ref: str, hyp: str) -> float:
    if not ref or not hyp:
        return 1.0 if ref or hyp else 0.0
    return jiwer.cer(ref, hyp)


def compute_wer(
    reference: str,
    hypothesis: str,
    speaker_labels: Iterable[str] | None = None,
) -> WerResult:
    """Compute the full WER metric stack for one (ref, hyp) pair.

    ``speaker_labels`` (optional) is a list of literal bracketed speaker tags to
    strip in addition to the generic patterns — e.g. ``["Helena"]`` to scrub
    ``[Helena]`` diarization tags. Empty/None → generic patterns only (no name
    is ever hardcoded; see module docstring).
    """
    ref_strict = normalize_strict_de(reference, speaker_labels)
    hyp_strict = normalize_strict_de(hypothesis, speaker_labels)
    ref_perm = normalize_permissive(reference, speaker_labels)
    hyp_perm = normalize_permissive(hypothesis, speaker_labels)
    ref_verb = normalize_verbatim(reference, speaker_labels)
    hyp_verb = normalize_verbatim(hypothesis, speaker_labels)

    ref_words = ref_strict.split()
    ref_word_count = len(ref_words)

    if ref_strict and hyp_strict:
        details = jiwer.process_words(ref_strict, hyp_strict)
        sub = details.substitutions
        ins = details.insertions
        delete = details.deletions
    else:
        sub = ins = delete = 0

    ier = (ins / ref_word_count) if ref_word_count else 0.0

    return WerResult(
        wer_strict=_safe_wer(ref_strict, hyp_strict),
        wer_permissive=_safe_wer(ref_perm, hyp_perm),
        wer_verbatim=_safe_wer(ref_verb, hyp_verb),
        cer=_safe_cer(ref_strict, hyp_strict),
        sub=sub,
        ins=ins,
        delete=delete,
        ref_word_count=ref_word_count,
        ier=ier,
    )


def utterance_strict_de_units(
    references: Iterable[str], hypotheses: Iterable[str]
) -> list[tuple[float, int]]:
    """Per-utterance ``(wer_strict · ref_words, ref_words)`` — the decomposition of
    :func:`corpus_wer_strict_de_pct`, so ``Σnum/Σden · 100`` is that number exactly.

    An utterance whose strict-normalized reference is empty contributes
    ``(0.0, 0)``: it carries no weight, exactly as the corpus aggregate skips it.
    """
    units: list[tuple[float, int]] = []
    for ref, hyp in zip(references, hypotheses, strict=True):
        r = compute_wer(ref, hyp)
        if r.ref_word_count <= 0:
            units.append((0.0, 0))
        else:
            units.append((r.wer_strict * r.ref_word_count, r.ref_word_count))
    return units


def corpus_wer_strict_de_pct(
    references: Iterable[str], hypotheses: Iterable[str]
) -> float:
    """Corpus WER (%) under the strict-de lens, weighted by reference length.

    ``Σ(wer_strict · ref_word_count) / Σ ref_word_count`` over the pairs whose
    strict-normalized reference has at least one word. This is the rule the Raven
    benchmark page aggregates a dataset by, stated here so the page number is
    computed by this repo rather than only next to it.

    Deliberately NOT ``Σ(sub + del + ins) / Σ ref_word_count``: for an empty
    hypothesis ``compute_wer`` reports ``wer_strict = 1.0`` but zero edit
    counts, so the edit-count form would score a model that returns nothing as
    perfect on that utterance.
    """
    num = 0.0
    den = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        r = compute_wer(ref, hyp)
        if r.ref_word_count <= 0:
            continue
        num += r.wer_strict * r.ref_word_count
        den += r.ref_word_count
    if den == 0:
        raise ValueError("no pair with a non-empty strict-de reference to score")
    return 100.0 * num / den
