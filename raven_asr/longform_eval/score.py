"""Whole-recording WER and where its errors sit relative to the cuts.

The unit is one recording. Its reference (timed segments) and its hypothesis
(the block texts joined in order) are normalized under one lens and aligned as
ONE string pair, as the long-form protocols do (Whisper §3.8, Open ASR
Leaderboard long-form track): an error a cut causes is counted wherever it
lands, including a word duplicated or dropped across the seam.

Locating errors needs a time per reference word only; the hypothesis needs no
timestamps, which keeps every model comparable whatever its server returns:

* a reference word takes its segment's time span, divided evenly over the
  segment's words (caption-level references cannot do better; SWC's word
  alignment gives segments of a few words, so the error stays small);
* a substitution or deletion sits at its reference word;
* an insertion sits midway between the reference words on either side.

A cut point "owns" every reference word within ``±window`` seconds. The seam
rate is the errors in those windows over the reference words in them; the
background rate the same over every other word. ``seam_excess_pp`` is what
the seams add to the recording's WER: (seam errors − background rate × seam
words) / all reference words × 100. A control draws as many pseudo-cuts at
random reference-word times (seeded, away from real cuts): a seam rate no
higher than the pseudo-cut rate is noise, not a seam effect.
"""

from __future__ import annotations

import gzip
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from jiwer import process_words, wer_standardize

from raven_eval_core.flozi_wer import normalize_flozi
from raven_eval_core.glm_wer import load_glm, normalize_glm_de

#: The two lenses every number is reported under: the published one with the
#: corrected German normalizer, and the equivalence lens on top of it.
LENSES: dict[str, Callable[[str], str]] = {
    "flozi-strict": normalize_flozi,
    "glm-de": lambda text: normalize_glm_de(text, load_glm()),
}

#: Seconds either side of a cut whose reference words count as "at the seam".
WINDOWS_S = (1.0, 2.0)

#: Whisper's repetition-loop detector: a block whose text compresses better
#: than this is a loop, not speech (Radford et al. 2022, §4.5).
LOOP_GZIP_RATIO = 2.4
LOOP_MIN_CHARS = 60


@dataclass(frozen=True)
class RefSegment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Cut:
    """A point on the source axis where the audio a model hears was cut.

    ``kind``: ``split`` — two consecutive requests meet with no audio removed
    between them (a cut inside running speech); ``edge`` — a request starts or
    ends at a silence the VAD removed; ``splice`` — inside one request, two
    stretches of speech are joined across removed silence.
    """

    t: float
    kind: str


def lens_words(text: str, lens: str) -> list[str]:
    """``text`` under ``lens``, as the word list jiwer aligns."""
    normalized = LENSES[lens](text)
    out = wer_standardize(normalized)
    return [w for sentence in out for w in sentence]


def timed_reference(
    segments: Sequence[RefSegment], lens: str
) -> tuple[list[str], list[float]]:
    """Reference words under ``lens`` with one time each (see the module docstring)."""
    words: list[str] = []
    times: list[float] = []
    for seg in segments:
        seg_words = lens_words(seg.text, lens)
        n = len(seg_words)
        span = max(seg.end - seg.start, 0.0)
        for i, w in enumerate(seg_words):
            words.append(w)
            times.append(seg.start + (i + 0.5) / n * span)
    return words, times


@dataclass
class Alignment:
    n_ref: int
    sub: int
    dele: int
    ins: int
    #: one (time, kind) per error; kind in {"S", "D", "I"}
    errors: list[tuple[float, str]] = field(default_factory=list)
    #: per reference word: 1 if it is substituted or deleted
    ref_error: list[int] = field(default_factory=list)
    longest_deletion_run: int = 0

    @property
    def edits(self) -> int:
        return self.sub + self.dele + self.ins

    @property
    def wer_pct(self) -> float | None:
        return 100.0 * self.edits / self.n_ref if self.n_ref else None


def align(ref_words: list[str], ref_times: list[float], hyp_words: list[str]) -> Alignment:
    """One minimum-edit alignment of the whole recording, errors placed in time."""
    n = len(ref_words)
    if n == 0:
        return Alignment(0, 0, 0, len(hyp_words))
    if not hyp_words:
        return Alignment(n, 0, n, 0, [(t, "D") for t in ref_times], [1] * n, n)
    out = process_words(" ".join(ref_words), " ".join(hyp_words))
    res = Alignment(n, 0, 0, 0, ref_error=[0] * n)

    def time_between(k: int) -> float:
        if k <= 0:
            return ref_times[0]
        if k >= n:
            return ref_times[-1]
        return 0.5 * (ref_times[k - 1] + ref_times[k])

    run = 0
    for chunk in out.alignments[0]:
        if chunk.type == "equal":
            run = 0
            continue
        if chunk.type == "insert":
            t = time_between(chunk.ref_start_idx)
            for _ in range(chunk.hyp_end_idx - chunk.hyp_start_idx):
                res.errors.append((t, "I"))
                res.ins += 1
            continue
        kind = "S" if chunk.type == "substitute" else "D"
        for k in range(chunk.ref_start_idx, chunk.ref_end_idx):
            res.errors.append((ref_times[k], kind))
            res.ref_error[k] = 1
            if kind == "S":
                res.sub += 1
            else:
                res.dele += 1
        if kind == "D":
            run += chunk.ref_end_idx - chunk.ref_start_idx
            res.longest_deletion_run = max(res.longest_deletion_run, run)
        else:
            run = 0
    return res


def _in_any(t: float, centres: Sequence[float], window: float) -> bool:
    # centres sorted; binary search for the nearest
    lo, hi = 0, len(centres)
    while lo < hi:
        mid = (lo + hi) // 2
        if centres[mid] < t:
            lo = mid + 1
        else:
            hi = mid
    for j in (lo - 1, lo):
        if 0 <= j < len(centres) and abs(centres[j] - t) <= window:
            return True
    return False


def _rate(errors: int, words: int) -> float | None:
    return 100.0 * errors / words if words else None


def window_counts(
    al: Alignment, ref_times: Sequence[float], centres: Sequence[float], window: float
) -> tuple[int, int]:
    """(errors, reference words) within ``±window`` of any of ``centres``."""
    centres = sorted(centres)
    if not centres:
        return 0, 0
    words = sum(1 for t in ref_times if _in_any(t, centres, window))
    errors = sum(1 for t, _ in al.errors if _in_any(t, centres, window))
    return errors, words


def pseudo_cuts(
    ref_times: Sequence[float], real: Sequence[float], count: int, window: float, seed: int
) -> list[float]:
    """``count`` random reference-word times at least ``2·window`` from every real cut."""
    real_sorted = sorted(real)
    pool = [t for t in ref_times if not _in_any(t, real_sorted, 2 * window)]
    if not pool or count <= 0:
        return []
    rng = random.Random(seed)
    return sorted(rng.sample(pool, min(count, len(pool))))


def seam_stats(
    al: Alignment, ref_times: Sequence[float], cuts: Iterable[Cut], *, seed: int = 22131
) -> dict[str, object]:
    """Seam, background and pseudo-cut error rates per window (module docstring)."""
    cuts = list(cuts)
    out: dict[str, object] = {
        "n_cuts": {k: sum(1 for c in cuts if c.kind == k) for k in ("split", "edge", "splice")}
    }
    all_t = sorted(c.t for c in cuts)
    for w in WINDOWS_S:
        key = f"w{w:g}s"
        seam_err, seam_words = window_counts(al, ref_times, all_t, w)
        bg_err = al.edits - seam_err
        bg_words = al.n_ref - seam_words
        bg_rate = bg_err / bg_words if bg_words else 0.0
        per_kind = {}
        for kind in ("split", "edge", "splice"):
            e, n = window_counts(al, ref_times, [c.t for c in cuts if c.kind == kind], w)
            per_kind[kind] = {"errors": e, "ref_words": n, "rate_pct": _rate(e, n)}
        pseudo = pseudo_cuts(ref_times, all_t, max(len(all_t), 50), w, seed)
        pe, pn = window_counts(al, ref_times, pseudo, w)
        out[key] = {
            "seam_errors": seam_err,
            "seam_ref_words": seam_words,
            "seam_rate_pct": _rate(seam_err, seam_words),
            "background_errors": bg_err,
            "background_ref_words": bg_words,
            "background_rate_pct": _rate(bg_err, bg_words),
            "seam_excess_pp": (
                100.0 * (seam_err - bg_rate * seam_words) / al.n_ref if al.n_ref else None
            ),
            "by_kind": per_kind,
            "pseudo_cuts": len(pseudo),
            "pseudo_errors": pe,
            "pseudo_ref_words": pn,
            "pseudo_rate_pct": _rate(pe, pn),
        }
    return out


def outside_sent_audio(
    al: Alignment, ref_times: Sequence[float], sent: Sequence[tuple[float, float]]
) -> dict[str, int]:
    """Reference words the requests never carried (the VAD cut them), and how many were lost."""
    spans = sorted(sent)
    starts = [s for s, _ in spans]

    def covered(t: float) -> bool:
        lo, hi = 0, len(starts)
        while lo < hi:
            mid = (lo + hi) // 2
            if starts[mid] <= t:
                lo = mid + 1
            else:
                hi = mid
        return lo > 0 and spans[lo - 1][0] <= t <= spans[lo - 1][1]

    unsent = [k for k, t in enumerate(ref_times) if not covered(t)]
    return {
        "unsent_ref_words": len(unsent),
        "unsent_ref_words_in_error": sum(al.ref_error[k] for k in unsent) if al.ref_error else 0,
    }


def is_loop(text: str) -> bool:
    """Whisper's gzip-ratio loop test on one request's text."""
    raw = text.encode("utf-8")
    if len(raw) < LOOP_MIN_CHARS:
        return False
    return len(raw) / len(gzip.compress(raw)) > LOOP_GZIP_RATIO
