#!/usr/bin/env python3
"""Tier-1 zero-setup verification: re-score committed model outputs → published numbers.

Scans ``artifacts/**/<run>/<model>/predictions_<subset>.jsonl`` (the exact
per-utterance ``{"reference","prediction","latency_s"}`` lines Raven's eval
runner writes), re-computes the **corpus** WER + CER per subset with our own
scorer, and asserts each matches the expected value committed alongside in
``artifacts/<run>/<model>/expected.json``. Runs with no GPU and no API keys.

BLEU rides the same artifact, not a parallel one. A subset whose expected entry
carries a ``"bleu"`` key is additionally re-scored with
``raven_eval_core.bleu.corpus_bleu_score`` and compared the same way. That key is
optional by design: it is present exactly for the translation-shaped corpora
(Swiss-German dialect spoken, standard German transcribed) whose loaders declare
``bleu+wer``, and absent for plain transcription sets, where a BLEU would be
noise. ``sacrebleu`` is a base dependency precisely so this path stays GPU-free
and network-free like the rest of Tier-1.

The numeric entity hit rate rides it too, and is required like the WER
interval: ``entity_hit_rate_pct`` with its 95 % interval re-derived within the
same ±0.05 pp, and the two counts it rests on (``n_entities``,
``n_utterances_with_entities``) matched exactly. A subset whose references hold
no number commits ``null`` for the rate and must re-score to ``null``.

The runaway count is required the same way: ``n_runaway`` (utterances whose
hypothesis has more than ``wer.runaway.length_ratio`` times the reference's
words) matched exactly, ``runaway_pct`` and ``runaway_edit_share_pct`` (their
share of the corpus word edits) within ±0.05 pp. A loop is counted in the WER
and named beside it.

Coverage is checked before any number: a subset fails if a line records a failed
request (``"prediction": null`` plus ``"error"``), or if the file does not hold
exactly the ``n_samples`` lines its expected.json commits to. A WER computed over
only the clips a model finished is not the published quantity, however well it
re-scores.

Integrity is checked before coverage: the artifacts dir must match its sha256
manifest (``artifacts/SHA256SUMS``, written by ``scripts/manifest.py``) — no file
modified, missing or unlisted — or nothing is re-scored at all. Re-scoring bytes
that are not the sealed ones would answer a question nobody asked.

The format is checked before the numbers: an artifact whose ``summary.json``
declares a ``schema_version`` this code does not know — or a current one without
a well-formed run manifest — fails without being re-scored
(``raven_eval_core.run_manifest``). A summary with no version field is the
legacy format every artifact committed before the field existed is in.

Throughput is not re-scored: it measures one run on one machine, and nothing
committed can re-derive it. A summary row that carries a ``throughput`` block is
held to its own arithmetic instead — totals equal the sum of its passes, ``rtfx``
equals ``total_audio_s / total_wall_s`` within rounding
(``raven_asr.throughput.throughput_problem``). A row without one, as in every
artifact committed before throughput was recorded, is not failed for lacking it.

The ``serving`` block (which recipe, engine, batching, decoding and precision
answered a self-hosted run — ``raven_asr.serving``) is a recording too. It is held to the passes it
summarises: well formed, and equal to the block every recorded pass names. A row
without the key, as in every artifact committed before serving was recorded,
passes.

Exit code is nonzero on any mismatch, on manifest drift, OR on an empty artifacts
dir (so CI can't silently go green on a run that produced nothing).

--------------------------------------------------------------------------------
Why this file re-implements the flozi WER pipeline instead of calling
``raven_eval_core.normalize_strict_de``
--------------------------------------------------------------------------------
The published Raven ASR numbers come from the german-asr runner, whose
``evaluate()`` (flow.raven/evaluation/german-asr/german_asr/wer.py) uses the
*flozi-strict* method. That method is materially DIFFERENT from
``raven_eval_core.normalize_strict_de`` — using the latter would NOT reproduce
the published number. The concrete divergences (each would move WER):

  1. Number handling. flozi runs ``alpha2digit(text,"de")`` — number *words*
     -> *digits* ("drei" -> "3") — and stops there. ``normalize_strict_de``
     goes on to spell every digit string back in one canonical reading
     (``num2words``; years in hundreds, ordinals by value) and expands clitics
     ("geht's" -> "geht es"), which flozi fuses ("gehts").
  2. Fillers. flozi-strict does NOT strip fillers (that is a separate
     ``compute_wer_filler_tolerant_pct`` variant). ``normalize_strict_de``
     strips äh/ähm/… unconditionally, deleting reference words -> different WER.
  3. Transliteration. flozi runs ``unidecode`` (umlauts preserved via an
     escape/restore dance). ``normalize_strict_de`` does not.
  4. Case. flozi keeps case in ``normalize_text`` and defers lowercasing to
     jiwer's ``wer_standardize`` transforms at WER time.
     ``normalize_strict_de`` lowercases inline and calls plain ``jiwer.wer``.

So the flozi normalization (``unidecode``/``alpha2digit``), per-utterance jiwer
alignment, corpus aggregation and raw-text CER is what scores here. Goal, per
the task contract: same ``predictions_*.jsonl`` in -> same published ``wer_pct``
out. (Alignment is the one deliberate divergence from flozi's own code, which
concatenates the subset into one sentence first — see
``raven_eval_core.flozi_wer``.)

Canonical implementation (imported, NOT copied): ``raven_eval_core.flozi_wer``.
Etappe 3 mirrored the flozi pipeline inline here; Etappe 4 collapsed that copy
into the core so the runner (writer) and this re-scorer (checker) share one
implementation and cannot drift. ``normalize_flozi`` / ``corpus_wer_pct`` /
``corpus_cer_pct`` are re-exported below under their historic names so callers
and tests keep working.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

from raven_eval_core.entities import entity_hit_rate

from raven_asr.analysis import entity_interval, wer_interval
from raven_asr.config import RUNAWAY_LENGTH_RATIO
from raven_asr.longform import summary_longform_problem
from raven_asr.serving import serving_problem
from raven_asr.throughput import throughput_problem
from raven_diar.score import DerScore, score_rttm_pairs
from raven_eval_core.bleu import bleu_signature, corpus_bleu_score
from raven_eval_core.flozi_wer import corpus_cer_pct, corpus_wer_pct, runaway_stats
from raven_eval_core.flozi_wer import normalize_flozi as normalize_text
from raven_eval_core.run_manifest import summary_problem
from raven_eval_core.wer import corpus_wer_strict_de_pct

# Abs-diff tolerance on wer_pct / cer_pct. 0.05 pp absorbs float/lib jitter
# (jiwer/text_to_num patch releases) without hiding a real regression: a single
# extra word error on a subset of a few hundred ref words moves WER by >0.1 pp.
TOLERANCE_PCT = 0.05

# DER re-score tolerance (percentage points). pyannote.metrics DER is
# deterministic given the same RTTMs, so 0.05 pp only absorbs float/round jitter.
DER_TOLERANCE_PCT = 0.05

# BLEU re-score tolerance, on sacrebleu's 0-100 scale. sacrebleu is deterministic
# given the same text and the same pinned tokenizer, so this only absorbs float
# jitter across patch releases — not a changed tokenizer, which would move BLEU by
# whole points and MUST fail here.
BLEU_TOLERANCE = 0.05

__all__ = [
    "BLEU_TOLERANCE",
    "DER_TOLERANCE_PCT",
    "TOLERANCE_PCT",
    "bleu_signature",
    "corpus_bleu_score",
    "corpus_cer_pct",
    "corpus_wer_pct",
    "count_lines",
    "find_der_model_dirs",
    "main",
    "normalize_text",
    "read_pairs",
    "score_der_dir",
    "score_jsonl",
    "score_jsonl_bleu",
    "verify",
    "verify_der",
    "verify_entities",
]

# scripts/ is not a package, so the sibling manifest module is loaded by path —
# the same way the tests load this file, which keeps both entry points working.
_MANIFEST_SPEC = importlib.util.spec_from_file_location(
    "raven_eval_manifest", Path(__file__).resolve().parent / "manifest.py"
)
manifest = importlib.util.module_from_spec(_MANIFEST_SPEC)
sys.modules["raven_eval_manifest"] = manifest  # dataclasses resolve it by name
assert _MANIFEST_SPEC.loader is not None
_MANIFEST_SPEC.loader.exec_module(manifest)

# --- artifact scanning + comparison -------------------------------------------

_PRED_RE = re.compile(r"^predictions_(?P<subset>.+)\.jsonl$")


def _read_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
                row["reference"]
                row["prediction"]
            except (json.JSONDecodeError, KeyError) as exc:
                raise ValueError(f"{path}:{lineno}: bad record: {exc}") from exc
            rows.append(row)
    return rows


def _is_failed(row: dict) -> bool:
    return row.get("error") is not None or row["prediction"] is None


def count_lines(path: Path) -> tuple[int, int]:
    """``(lines, failed lines)`` of one predictions_*.jsonl."""
    rows = _read_rows(path)
    return len(rows), sum(1 for r in rows if _is_failed(r))


def read_pairs(path: Path) -> tuple[list[str], list[str]]:
    """Read one predictions_*.jsonl -> (references, predictions), raw text.

    Refuses a file with failed-request lines rather than scoring around them:
    a caller that wants the coverage question answered asks :func:`count_lines`.
    """
    rows = _read_rows(path)
    failed = [i for i, r in enumerate(rows, 1) if _is_failed(r)]
    if failed:
        raise ValueError(
            f"{path}: {len(failed)} line(s) record a failed request "
            f"(first: line {failed[0]}) — there is no transcription to score"
        )
    return [r["reference"] for r in rows], [r["prediction"] for r in rows]


def score_jsonl(path: Path) -> tuple[float, float, int]:
    """Read one predictions_*.jsonl -> (wer_pct, cer_pct, n_samples)."""
    refs, preds = read_pairs(path)
    return corpus_wer_pct(refs, preds), corpus_cer_pct(refs, preds), len(refs)


def score_jsonl_bleu(path: Path) -> float:
    """Corpus BLEU (0-100) for one predictions_*.jsonl, on RAW text.

    Deliberately NOT flozi-normalized: flozi strips punctuation and case and maps
    number words to digits, all of which are part of what a translation-shaped
    reference is asking for. BLEU's tokenizer is the declared normalization here
    (``benchmark.config.yaml`` → ``bleu.variants[published].tokenize``).
    """
    refs, preds = read_pairs(path)
    return corpus_bleu_score(refs, preds)


#: What expected.json must commit for the numeric entity score of a subset.
ENTITY_FIELDS = (
    "entity_hit_rate_pct", "entity_ci_lo", "entity_ci_hi",
    "n_entities", "n_utterances_with_entities",
)


def _within(got: float | None, committed: object) -> bool:
    """Equal within tolerance, where ``None`` (no entity in the subset) only equals ``None``."""
    if got is None or committed is None:
        return got is None and committed is None
    return abs(got - float(committed)) <= TOLERANCE_PCT  # type: ignore[arg-type]


def verify_entities(pred_path: Path, exp: dict) -> tuple[dict, str]:
    """Re-derive one subset's numeric entity score; ``(row fields, problem or "")``."""
    missing = [f for f in ENTITY_FIELDS if f not in exp]
    if missing:
        return {}, f"expected.json does not commit the entity score ({', '.join(missing)})"
    refs, hyps = read_pairs(pred_path)
    result = entity_hit_rate(refs, hyps)
    ci = entity_interval(pred_path)
    fields = {"entity": result.hit_rate_pct, "exp_entity": exp["entity_hit_rate_pct"],
              "n_entities": result.n_entities}
    problems = []
    counts = (result.n_entities, result.n_utterances_with_entities)
    committed = (exp["n_entities"], exp["n_utterances_with_entities"])
    if counts != tuple(int(c) for c in committed):
        problems.append(f"entity counts {counts} vs committed {committed}")
    if not _within(result.hit_rate_pct, exp["entity_hit_rate_pct"]):
        problems.append(
            f"entity hit rate {result.hit_rate_pct} vs committed "
            f"{exp['entity_hit_rate_pct']} (tol {TOLERANCE_PCT})"
        )
    lo, hi = (None, None) if ci is None else (ci.lo, ci.hi)
    if not (_within(lo, exp["entity_ci_lo"]) and _within(hi, exp["entity_ci_hi"])):
        problems.append(
            f"entity interval [{lo}, {hi}] vs committed "
            f"[{exp['entity_ci_lo']}, {exp['entity_ci_hi']}] (tol {TOLERANCE_PCT})"
        )
    return fields, " ".join(problems)


RUNAWAY_FIELDS = ("n_runaway", "runaway_pct", "runaway_edit_share_pct")


def verify_runaway(pred_path: Path, exp: dict) -> tuple[dict, str]:
    """Re-derive one subset's runaway count and edit share; ``(row fields, problem)``.

    Published beside every WER (``benchmark.config.yaml`` → ``wer.runaway``), so
    required like the entity score: the count exactly, the two shares within
    the WER tolerance.
    """
    missing = [f for f in RUNAWAY_FIELDS if f not in exp]
    if missing:
        return {}, f"expected.json does not commit the runaway count ({', '.join(missing)})"
    refs, hyps = read_pairs(pred_path)
    got = runaway_stats(refs, hyps, RUNAWAY_LENGTH_RATIO)
    fields = {"n_runaway": got.n_runaway, "runaway_edit_share": got.edit_share_pct}
    problems = []
    if got.n_runaway != int(exp["n_runaway"]):
        problems.append(f"n_runaway {got.n_runaway} vs committed {exp['n_runaway']}")
    if not _within(got.runaway_pct, exp["runaway_pct"]):
        problems.append(f"runaway_pct {got.runaway_pct} vs committed {exp['runaway_pct']}")
    if not _within(got.edit_share_pct, exp["runaway_edit_share_pct"]):
        problems.append(
            f"runaway_edit_share_pct {got.edit_share_pct} vs committed "
            f"{exp['runaway_edit_share_pct']}"
        )
    return fields, " ".join(problems)


def _coverage_problem(n_lines: int, n_failed: int, exp: dict | None) -> str:
    """Why a subset's predictions cannot stand for the whole subset, or ``""``."""
    if exp is None:
        return "no expected entry for subset"
    if n_failed:
        return (
            f"{n_failed} of {n_lines} line(s) record a failed request — a run "
            "with failures is not publishable"
        )
    if "n_samples" not in exp:
        return "expected.json does not commit n_samples for this subset"
    if n_lines != int(exp["n_samples"]):
        return (
            f"{n_lines} prediction line(s), expected.json commits "
            f"n_samples={exp['n_samples']}"
        )
    return ""


def _summary_format_problem(model_dir: Path) -> str:
    """Why this artifact's ``summary.json`` is in a format we do not read, or ``""``.

    An artifact without a summary is not failed here: the committed fixtures
    carry none, and that every published artifact has one is asserted where the
    published table is (``tests/test_published_table.py``).
    """
    path = model_dir / "summary.json"
    if not path.exists():
        return ""
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return f"malformed summary.json: {exc}"
    return summary_problem(summary)


def _longform_problem(model_dir: Path) -> str:
    """Why this WER artifact's summary does not say how it split long audio, or ``""``.

    Two rows of one model on two setups must be able to say why they differ
    (#158). Like the format check, an artifact without a summary is not failed
    here (the committed fixtures carry none).
    """
    path = model_dir / "summary.json"
    if not path.exists():
        return ""
    return summary_longform_problem(json.loads(path.read_text(encoding="utf-8")))


def _drop_problem(exp: dict) -> str:
    """Why a committed drop count cannot be trusted, or ``""``.

    ``n_dropped`` counts corpus rows the loader never yielded, so it cannot be
    re-derived from the predictions. What can be held is that it agrees with its
    own breakdown. Absent on artifacts promoted before the counters existed —
    those are not failed for lacking it.
    """
    if "n_dropped" not in exp and "dropped_by_reason" not in exp:
        return ""
    n, by_reason = exp.get("n_dropped"), exp.get("dropped_by_reason")
    if (
        not isinstance(n, int) or isinstance(n, bool) or n < 0
        or not isinstance(by_reason, dict)
        or not all(
            isinstance(v, int) and not isinstance(v, bool) and v > 0
            for v in by_reason.values()
        )
    ):
        return (
            f"n_dropped={n!r} / dropped_by_reason={by_reason!r}: expected a "
            "count and a {reason: positive count} breakdown"
        )
    if n != sum(by_reason.values()):
        return (
            f"n_dropped={n} does not equal the sum of dropped_by_reason "
            f"({sum(by_reason.values())})"
        )
    return ""


def _summary_rows(model_dir: Path) -> dict[str, dict]:
    """``{subset: summary row}`` of the artifact's summary, where one exists.

    Read only after :func:`_summary_format_problem` passed, so the file parses.
    """
    path = model_dir / "summary.json"
    if not path.exists():
        return {}
    summary = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(r["subset"]): r
        for r in summary.get("results", [])
        if isinstance(r, dict) and "subset" in r
    }


def find_model_dirs(artifacts_dir: Path) -> list[Path]:
    """Every dir containing at least one predictions_<subset>.jsonl."""
    dirs = {
        p.parent
        for p in artifacts_dir.rglob("predictions_*.jsonl")
        if _PRED_RE.match(p.name)
    }
    return sorted(dirs)


def verify(artifacts_dir: Path) -> tuple[bool, list[dict]]:
    """Re-score every model dir and compare to its expected.json.

    Returns ``(all_ok, rows)``. ``all_ok`` is False if any subset mismatches,
    an expected.json is missing/malformed, or NO model dirs were found at all.
    """
    model_dirs = find_model_dirs(artifacts_dir)
    rows: list[dict] = []
    if not model_dirs:
        return False, rows

    all_ok = True
    for model_dir in model_dirs:
        rel = model_dir.relative_to(artifacts_dir)
        format_problem = _summary_format_problem(model_dir) or _longform_problem(model_dir)
        if format_problem:
            rows.append({"model": str(rel), "subset": "*", "status": "FAIL",
                         "detail": format_problem})
            all_ok = False
            continue
        expected_path = model_dir / "expected.json"
        expected: dict = {}
        summary_rows = _summary_rows(model_dir)
        if not expected_path.exists():
            rows.append(
                {"model": str(rel), "subset": "*", "status": "FAIL",
                 "detail": "missing expected.json"}
            )
            all_ok = False
        else:
            try:
                expected = json.loads(expected_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                rows.append(
                    {"model": str(rel), "subset": "*", "status": "FAIL",
                     "detail": f"malformed expected.json: {exc}"}
                )
                all_ok = False
                continue

        for pred_path in sorted(model_dir.glob("predictions_*.jsonl")):
            m = _PRED_RE.match(pred_path.name)
            assert m  # glob guarantees the pattern
            subset = m.group("subset")
            n_lines, n_failed = count_lines(pred_path)
            exp = expected.get(subset)
            coverage = _coverage_problem(n_lines, n_failed, exp)
            if coverage:
                rows.append(
                    {"model": str(rel), "subset": subset, "n": n_lines,
                     "status": "FAIL", "detail": coverage}
                )
                all_ok = False
                continue
            assert exp is not None  # _coverage_problem reports a missing entry
            wer_pct, cer_pct, n = score_jsonl(pred_path)
            wer_ok = abs(wer_pct - float(exp["wer_pct"])) <= TOLERANCE_PCT
            cer_ok = abs(cer_pct - float(exp["cer_pct"])) <= TOLERANCE_PCT
            ok = wer_ok and cer_ok
            detail = "" if ok else (
                f"Δwer={wer_pct - float(exp['wer_pct']):+.3f} "
                f"Δcer={cer_pct - float(exp['cer_pct']):+.3f} (tol {TOLERANCE_PCT})"
            )
            row = {"model": str(rel), "subset": subset, "n": n,
                   "wer": wer_pct, "cer": cer_pct,
                   "exp_wer": float(exp["wer_pct"]),
                   "exp_cer": float(exp["cer_pct"])}

            # strict-de is opt-in per subset, like BLEU: artifacts promoted before
            # the key existed carry only the flozi-strict number and are not
            # failed for lacking it.
            if "wer_strict_de_pct" in exp:
                refs_sd, hyps_sd = read_pairs(pred_path)
                wer_sd = corpus_wer_strict_de_pct(refs_sd, hyps_sd)
                exp_sd = float(exp["wer_strict_de_pct"])
                row["wer_strict_de"] = wer_sd
                row["exp_wer_strict_de"] = exp_sd
                if abs(wer_sd - exp_sd) > TOLERANCE_PCT:
                    detail = (detail + " " if detail else "") + (
                        f"Δwer_strict_de={wer_sd - exp_sd:+.3f} (tol {TOLERANCE_PCT})"
                    )
                    ok = False

            # BLEU is opt-in per subset: the key is present only where the corpus
            # is translation-shaped. Absent -> not scored, and not failed for it.
            if "bleu" in exp:
                bleu = score_jsonl_bleu(pred_path)
                exp_bleu = float(exp["bleu"])
                bleu_ok = abs(bleu - exp_bleu) <= BLEU_TOLERANCE
                row["bleu"] = bleu
                row["exp_bleu"] = exp_bleu
                if not bleu_ok:
                    detail = (detail + " " if detail else "") + (
                        f"Δbleu={bleu - exp_bleu:+.3f} (tol {BLEU_TOLERANCE})"
                    )
                ok = ok and bleu_ok

                # The signature, not the word "BLEU", is what makes the number
                # comparable: tokenizer, case handling, smoothing and sacrebleu
                # version. Checking only the score would let a tokenizer default
                # shift inside our `>=2.4,<3` range pass unnoticed whenever the
                # shift happens to move the score by less than the tolerance —
                # which is precisely the drift the signature exists to catch.
                exp_sig = exp.get("bleu_signature")
                if exp_sig is not None:
                    sig = bleu_signature()
                    if sig != exp_sig:
                        detail = (detail + " " if detail else "") + (
                            f"bleu_signature drift: committed {exp_sig!r}, "
                            f"this environment {sig!r}"
                        )
                        ok = False

            # The interval is a published quantity like the point: re-derived from
            # the same predictions under the contract's seed and resample count.
            if "wer_ci_lo" not in exp or "wer_ci_hi" not in exp:
                detail = (detail + " " if detail else "") + (
                    "expected.json does not commit the WER interval"
                )
                ok = False
            else:
                ci = wer_interval(pred_path)
                row["wer_ci"] = (ci.lo, ci.hi)
                off = max(abs(ci.lo - float(exp["wer_ci_lo"])),
                          abs(ci.hi - float(exp["wer_ci_hi"])))
                if off > TOLERANCE_PCT:
                    detail = (detail + " " if detail else "") + (
                        f"WER interval [{ci.lo:.3f}, {ci.hi:.3f}] vs committed "
                        f"[{exp['wer_ci_lo']}, {exp['wer_ci_hi']}] (tol {TOLERANCE_PCT})"
                    )
                    ok = False

            # Rows the loader dropped: opt-in like strict-de, held to its own
            # breakdown when committed.
            drop_problem = _drop_problem(exp)
            if drop_problem:
                detail = (detail + " " if detail else "") + drop_problem
                ok = False

            # The numeric entity score is published beside the WER, so it is
            # re-derived like it — point, interval and the counts it rests on.
            entity_row, entity_problem = verify_entities(pred_path, exp)
            row.update(entity_row)
            if entity_problem:
                detail = (detail + " " if detail else "") + entity_problem
                ok = False

            # Loops are counted in the WER and named beside it — re-derived too.
            runaway_row, runaway_problem = verify_runaway(pred_path, exp)
            row.update(runaway_row)
            if runaway_problem:
                detail = (detail + " " if detail else "") + runaway_problem
                ok = False

            # Throughput: a measurement, not reproduced — only held consistent.
            summary_row = summary_rows.get(subset, {})
            tp_problem = throughput_problem(summary_row.get("throughput"))
            if tp_problem:
                detail = (detail + " " if detail else "") + tp_problem
                ok = False

            # Serving: also a recording — held to its own passes, not re-derived.
            sv_problem = serving_problem(summary_row)
            if sv_problem:
                detail = (detail + " " if detail else "") + sv_problem
                ok = False

            all_ok = all_ok and ok
            row["status"] = "PASS" if ok else "FAIL"
            row["detail"] = detail
            rows.append(row)
    return all_ok, rows


# --- Tier-1 DER re-score (recompute DER from committed gold+hyp RTTMs) --------
#
# Layout: artifacts/<run>/<model>/{gold,hyp}/<dataset>/<file>.rttm + expected.json
#   expected.json = {"<dataset>": {der_full, der_classic, miss, fa, conf}}  (percent)
# We re-load gold+hyp and re-score with the SAME module the runner used
# (raven_diar.score → raven_eval_core.der → pyannote.metrics, no torch), then
# assert a match on every published scalar. This is the DER analogue of the WER
# re-score above; it needs no GPU and no gated model.


def find_der_model_dirs(artifacts_dir: Path) -> list[Path]:
    """Every dir that holds a DER artifact (a ``gold/`` subtree + expected.json)."""
    dirs = {
        p.parent
        for p in artifacts_dir.rglob("expected.json")
        if (p.parent / "gold").is_dir() and any((p.parent / "gold").rglob("*.rttm"))
    }
    return sorted(dirs)


def score_der_dir(model_dir: Path) -> dict[str, dict[str, float]]:
    """Recompute per-dataset DER (percent) from the committed gold/hyp RTTMs.

    Returns ``{dataset: {<every published scalar>, n_files}}``. Each dataset
    aggregates every ``gold/<dataset>/<file>.rttm`` against its
    ``hyp/<dataset>/<file>.rttm`` via NIST-correct corpus accumulation, and
    additionally reports the file-mean aggregation of the same files — the other
    convention in the literature, published so a reader never has to guess which
    one a number is under.

    The scoring goes through ``raven_diar.score``, the same module the Tier-2
    runner uses, so this re-score cannot answer a different question than the run
    that produced the artifact.
    """
    gold_root = model_dir / "gold"
    hyp_root = model_dir / "hyp"
    out: dict[str, dict[str, float]] = {}
    for ds_dir in sorted(p for p in gold_root.iterdir() if p.is_dir()):
        dataset = ds_dir.name
        rttm_pairs = []
        for gold_rttm in sorted(ds_dir.glob("*.rttm")):
            hyp_rttm = hyp_root / dataset / gold_rttm.name
            if not hyp_rttm.exists():
                raise FileNotFoundError(
                    f"missing hypothesis RTTM for {dataset}/{gold_rttm.name} "
                    f"(expected {hyp_rttm})"
                )
            rttm_pairs.append((gold_rttm, hyp_rttm))
        score = score_rttm_pairs(dataset, rttm_pairs)
        row = {f: float(getattr(score, f)) for f in DerScore.EXPECTED_FIELDS}
        row["n_files"] = float(score.n_files)
        out[dataset] = row
    return out


_DER_FIELDS = DerScore.EXPECTED_FIELDS


def verify_der(artifacts_dir: Path) -> tuple[bool, list[dict]]:
    """Re-score every committed DER artifact and compare to its expected.json.

    Returns ``(all_ok, rows)``. ``all_ok`` is False on any field mismatch or a
    malformed/absent expected entry. An empty result (no DER artifacts) yields
    ``(True, [])`` — the *combined* emptiness guard lives in :func:`main`, so a
    repo with only WER artifacts is not failed for lacking DER ones.
    """
    model_dirs = find_der_model_dirs(artifacts_dir)
    rows: list[dict] = []
    all_ok = True
    for model_dir in model_dirs:
        rel = model_dir.relative_to(artifacts_dir)
        format_problem = _summary_format_problem(model_dir)
        if format_problem:
            rows.append({"model": str(rel), "dataset": "*", "status": "FAIL",
                         "detail": format_problem})
            all_ok = False
            continue
        try:
            expected = json.loads(
                (model_dir / "expected.json").read_text(encoding="utf-8")
            )
        except json.JSONDecodeError as exc:
            rows.append({"model": str(rel), "dataset": "*", "status": "FAIL",
                         "detail": f"malformed expected.json: {exc}"})
            all_ok = False
            continue
        recomputed = score_der_dir(model_dir)
        for dataset, got in recomputed.items():
            exp = expected.get(dataset)
            if exp is None:
                rows.append({"model": str(rel), "dataset": dataset,
                             "n": int(got["n_files"]), "status": "FAIL",
                             "detail": "no expected entry for dataset"})
                all_ok = False
                continue
            deltas = {
                f: got[f] - float(exp[f]) for f in _DER_FIELDS if f in exp
            }
            missing = [f for f in _DER_FIELDS if f not in exp]
            ok = not missing and all(
                abs(d) <= DER_TOLERANCE_PCT for d in deltas.values()
            )
            all_ok = all_ok and ok
            worst = max(deltas.items(), key=lambda kv: abs(kv[1]), default=("", 0.0))
            detail = ""
            if missing:
                detail = f"missing expected fields: {missing}"
            elif not ok:
                detail = (f"Δ{worst[0]}={worst[1]:+.3f} (tol {DER_TOLERANCE_PCT})")
            row = {
                "model": str(rel), "dataset": dataset, "n": int(got["n_files"]),
                "exp_full": float(exp["der_full"]),
                "status": "PASS" if ok else "FAIL", "detail": detail,
            }
            row.update({f: got[f] for f in _DER_FIELDS})
            rows.append(row)
    return all_ok, rows


def _print_der_table(rows: list[dict]) -> None:
    # Each collar carries its own decomposition: miss+fa+conf sums to the DER in
    # the SAME column group, never across groups. `fmean25` is the file-mean
    # aggregation of the classic collar — the other convention, printed beside
    # the corpus figure so the two are never mistaken for one another.
    hdr = (f"{'model':<28} {'dataset':<14} {'n':>4} {'der0%':>8} {'exp0%':>8} "
           f"{'miss0%':>7} {'fa0%':>6} {'conf0%':>7} "
           f"{'der25%':>8} {'miss25%':>8} {'fa25%':>7} {'conf25%':>8} "
           f"{'fmean25%':>9} {'status':>6}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        nan = float("nan")
        print(
            f"{r.get('model',''):<28} {r.get('dataset',''):<14} "
            f"{r.get('n',''):>4} "
            f"{r.get('der_full', nan):>8.3f} "
            f"{r.get('exp_full', nan):>8.3f} "
            f"{r.get('miss', nan):>7.3f} "
            f"{r.get('fa', nan):>6.3f} "
            f"{r.get('conf', nan):>7.3f} "
            f"{r.get('der_classic', nan):>8.3f} "
            f"{r.get('miss_classic', nan):>8.3f} "
            f"{r.get('fa_classic', nan):>7.3f} "
            f"{r.get('conf_classic', nan):>8.3f} "
            f"{r.get('der_classic_filemean', nan):>9.3f} "
            f"{r['status']:>6}"
            + (f"  {r['detail']}" if r.get("detail") else "")
        )


def _print_table(rows: list[dict]) -> None:
    # The BLEU columns appear only when a subset actually carries one, so a
    # transcription-only artifacts dir prints exactly the table it always did.
    with_bleu = any("bleu" in r for r in rows)
    hdr = (f"{'model':<28} {'subset':<14} {'n':>4} {'wer%':>8} {'exp%':>8} "
           f"{'cer%':>8} {'entity%':>8} {'n_ent':>5}")
    if with_bleu:
        hdr += f" {'bleu':>8} {'expbleu':>8}"
    hdr += f" {'status':>6}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        line = (
            f"{r.get('model',''):<28} {r.get('subset',''):<14} "
            f"{r.get('n',''):>4} "
            f"{r.get('wer',float('nan')):>8.3f} "
            f"{r.get('exp_wer',float('nan')):>8.3f} "
            f"{r.get('cer',float('nan')):>8.3f} "
            # A subset without numbers has no hit rate: blank, not a fake 0.
            + (f"{r['entity']:>8.3f}" if r.get("entity") is not None else f"{'':>8}")
            + f" {r.get('n_entities', ''):>5}"
        )
        if with_bleu:
            # A subset without a declared BLEU prints blank, not a fake 0/nan.
            got = f"{r['bleu']:>8.3f}" if "bleu" in r else f"{'':>8}"
            want = f"{r['exp_bleu']:>8.3f}" if "exp_bleu" in r else f"{'':>8}"
            line += f" {got} {want}"
        line += f" {r['status']:>6}"
        print(line + (f"  {r['detail']}" if r.get("detail") else ""))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifacts-dir", type=Path, default=Path("artifacts"),
        help="root to scan for predictions_*.jsonl (default: artifacts/)",
    )
    args = parser.parse_args(argv)

    if not args.artifacts_dir.exists():
        print(f"FAIL: artifacts dir does not exist: {args.artifacts_dir}",
              file=sys.stderr)
        return 2

    drift = manifest.check_manifest(args.artifacts_dir)
    if not drift.ok:
        print(drift.report(args.artifacts_dir), file=sys.stderr)
        return 1

    wer_ok, wer_rows = verify(args.artifacts_dir)
    der_ok, der_rows = verify_der(args.artifacts_dir)

    if not wer_rows and not der_rows:
        print(
            f"FAIL: no WER (predictions_*.jsonl) or DER (gold/hyp RTTMs) artifacts "
            f"found under {args.artifacts_dir} — nothing to verify (Tier-1 must not "
            "go green on an empty run).",
            file=sys.stderr,
        )
        return 2

    all_ok = True
    total = 0
    n_fail = 0
    if wer_rows:
        # Naming the BLEU signature on the run is the point of sacrebleu: the
        # string, not the word "BLEU", is what makes the number comparable.
        print("== WER ==" + (
            f"  (BLEU where declared: {bleu_signature()})"
            if any("bleu" in r for r in wer_rows) else ""
        ))
        _print_table(wer_rows)
        all_ok = all_ok and wer_ok
        total += len(wer_rows)
        n_fail += sum(1 for r in wer_rows if r["status"] == "FAIL")
        print()
    if der_rows:
        print("== DER ==")
        _print_der_table(der_rows)
        all_ok = all_ok and der_ok
        total += len(der_rows)
        n_fail += sum(1 for r in der_rows if r["status"] == "FAIL")
        print()

    if all_ok:
        # Name the tolerances that were actually applied. WER/BLEU rows and DER
        # rows are checked against separate constants; printing one of them over
        # a mixed count states a tolerance that half the rows were not held to.
        tolerances = []
        if wer_rows:
            tolerances.append(f"WER/CER/entity ±{TOLERANCE_PCT} pp")
            if any("bleu" in r for r in wer_rows):
                tolerances.append(f"BLEU ±{BLEU_TOLERANCE}")
        if der_rows:
            tolerances.append(f"DER ±{DER_TOLERANCE_PCT} pp")
        print(f"OK: {total} row(s) reproduced ({', '.join(tolerances)}); "
              f"artifacts match {manifest.MANIFEST_NAME}.")
        return 0
    print(f"FAIL: {n_fail}/{total} row(s) did not reproduce.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
