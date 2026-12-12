"""Promote a Tier-2 run into a committable Tier-1 artifact (Handoff Etappe-4 task 4).

Takes a runner output dir (``results/.../<label>/`` holding
``predictions_<subset>.jsonl`` + ``summary.json``) and materialises the exact
layout ``scripts/verify.py`` re-scores:

    artifacts/<run-name>/<label>/
        predictions_<subset>.jsonl   (copied verbatim — the per-utterance model output)
        expected.json                ({subset: {wer_pct, cer_pct, n_samples}} from
                                      summary.json, with n_dropped and
                                      dropped_by_reason when the run counted
                                      them, plus wer_strict_de_pct, the
                                      95 % WER interval, the numeric entity hit
                                      rate and the runaway count scored from the
                                      predictions)
        throughput_<subset>.jsonl    (copied verbatim when the run recorded one —
                                      every pass's wall time and audio; summary.json
                                      carries the totals. A measurement of the run,
                                      held consistent by verify, never re-scored;
                                      each pass also names the serving setup)

Once committed, ``make verify`` re-computes the corpus WER/CER from the copied
predictions with the SAME core scorer that produced ``summary.json`` and asserts
they match ``expected.json`` within tolerance — no GPU, no keys. That is the
trust payoff: anyone re-checks the published number in seconds.

``expected.json`` is derived from ``summary.json`` (never hand-typed) so it can
only ever equal what the scorer actually produced.

A run in which any request failed is refused. Its WER covers only the clips the
model finished, and a model that fails on the hardest clips would publish a
*better* number than one that transcribes them badly. The fix is a re-run of the
subset, never a promotion.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import shutil
import sys
from pathlib import Path

from raven_eval_core.run_manifest import summary_problem

from .serving import serving_problem


def _safe_run_name(name: str) -> str:
    """Sanitize a run-name into a single path segment.

    Prevents ``--run-name`` from escaping ``artifacts/`` via ``../`` or an
    absolute path. Mirrors the filename sanitizer in ``raven_asr.runner``.
    """
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "run"
    if safe in {".", ".."}:
        safe = "run"
    return safe


#: A host clause in the operator's hardware label ("1x RTX 3090, driver 615.71.09,
#: host <name>"). The label may name the host for the operator's own runs; a
#: public artifact names hardware, not infrastructure (``raven_asr/throughput.py``),
#: so promote drops the clause and records in ``post_hoc`` that it did.
_HOST_CLAUSE = re.compile(r",\s*host\s+[^,]+")


def _redact_hardware(value: object) -> object:
    """The hardware label without its host clause (str, list of str, or None)."""
    if isinstance(value, str):
        return _HOST_CLAUSE.sub("", value).strip()
    if isinstance(value, list):
        return [_redact_hardware(v) for v in value]
    return value


def _redact_pass_lines(text: str) -> tuple[str, bool]:
    """Pass lines with the host clause dropped; torn lines are kept as they are."""
    out, changed = [], False
    for line in text.splitlines(keepends=True):
        try:
            record = json.loads(line)
        except ValueError:
            out.append(line)
            continue
        if not isinstance(record, dict) or "hardware" not in record:
            out.append(line)
            continue
        redacted = _redact_hardware(record["hardware"])
        if redacted == record["hardware"]:
            out.append(line)
            continue
        record["hardware"] = redacted
        out.append(json.dumps(record, ensure_ascii=False) + "\n")
        changed = True
    return "".join(out), changed


def _redact_summary(summary: dict) -> bool:
    """Drop the host clause from every throughput block; True if one was there."""
    changed = False
    for row in summary.get("results", []):
        block = row.get("throughput") if isinstance(row, dict) else None
        if not isinstance(block, dict):
            continue
        for holder in [block, *(block.get("passes") or [])]:
            if isinstance(holder, dict) and "hardware" in holder:
                redacted = _redact_hardware(holder["hardware"])
                if redacted != holder["hardware"]:
                    holder["hardware"] = redacted
                    changed = True
    return changed


class IncompleteRunError(ValueError):
    """A run with failed requests: its WER does not cover the whole subset."""


def _expected_from_summary(summary: dict) -> dict[str, dict[str, float]]:
    """Build the {subset: {wer_pct, cer_pct, n_samples}} contract from a summary.

    ``n_samples`` binds the committed predictions file to its length, so a line
    lost after promotion fails ``make verify`` instead of quietly shifting the
    number.
    """
    expected: dict[str, dict[str, float]] = {}
    for r in summary.get("results", []):
        subset = r["subset"]
        expected[subset] = {
            "wer_pct": round(float(r["wer_pct"]), 4),
            "cer_pct": round(float(r["cer_pct"]), 4),
            "n_samples": int(r["n_samples"]),
        }
        # Corpus rows the loader could not yield: n_samples does not cover
        # them, so the published artifact has to say how many there were. Not a
        # reason to refuse — a corpus can legitimately hold an empty row. Left
        # out when the run did not count (a summary from before the counters).
        if r.get("n_dropped") is not None:
            expected[subset]["n_dropped"] = int(r["n_dropped"])
            expected[subset]["dropped_by_reason"] = dict(
                r.get("dropped_by_reason") or {}
            )
    return expected


def _failed_lines(path: Path) -> int:
    """Prediction lines that record a failed request rather than a transcription."""
    n = 0
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.strip():
            row = json.loads(raw)
            if row.get("error") is not None or row.get("prediction") is None:
                n += 1
    return n


def _refuse_incomplete(summary: dict, preds: list[Path]) -> None:
    """Raise unless every attempted request of every subset got a transcription.

    Checked on both sides: the summary's counters, and the predictions files
    themselves — the latter is what gets committed, so it is the one that has to
    be clean even for a summary written before the counters existed.
    """
    problems = [
        f"{r['subset']}: {r['n_failed']} of {r.get('n_attempted', '?')} requests failed"
        for r in summary.get("results", [])
        if r.get("n_failed")
    ]
    problems += [
        f"{p.name}: {n} failed line(s)" for p in preds if (n := _failed_lines(p))
    ]
    if problems:
        raise IncompleteRunError(
            "refusing to promote an incomplete run — its WER covers only the "
            "clips that succeeded. Re-run the affected subset(s): "
            + "; ".join(problems)
        )


def _refuse_unsummarized(summary: dict, preds: list[Path], results_dir: Path) -> None:
    """Raise if a predictions file has no row in the summary.

    Its numbers would be committed without an ``expected.json`` entry, which
    ``make verify`` rejects. A directory written one subset per invocation before
    the runner kept every finished subset holds such files; re-summarize it first.
    """
    rows = {re.sub(r"[^A-Za-z0-9._-]+", "_", str(r.get("subset")))
            for r in summary.get("results", []) if isinstance(r, dict)}
    missing = sorted(p.name for p in preds
                     if p.name.removeprefix("predictions_").removesuffix(".jsonl") not in rows)
    if missing:
        raise ValueError(
            f"{results_dir}: no summary row for {', '.join(missing)}. Rebuild the "
            f"summary from the finished subsets first: python -m raven_asr.resummarize "
            f"{results_dir}"
        )


def _read_pairs(path: Path) -> tuple[list[str], list[str]]:
    refs: list[str] = []
    preds: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.strip():
            row = json.loads(raw)
            refs.append(row["reference"])
            preds.append(row["prediction"])
    return refs, preds


def _add_bleu(expected: dict[str, dict], preds: list[Path]) -> None:
    """Attach corpus BLEU + its signature to every translation-shaped subset.

    ``benchmark.config.yaml`` makes BLEU the headline for a ``bleu+wer`` corpus
    (spoken dialect, Standard German reference). The verifier already re-scores
    a committed ``bleu`` key; this is where a real run gets one, from the
    dataset's declared metric rather than from a flag the caller could forget.
    Scored on raw text, exactly as ``scripts/verify.py`` re-scores it.
    """
    from raven_asr.config import WER_DATASETS, resolve_wer_dataset
    from raven_eval_core import bleu_signature, corpus_bleu_score

    for path in preds:
        subset = _subset_for(path, expected)
        if subset is None:
            continue
        try:
            dataset_id, _ = resolve_wer_dataset(subset)
        except KeyError:
            continue
        if WER_DATASETS[dataset_id].metric != "bleu+wer":
            continue
        refs, hyps = _read_pairs(path)
        expected[subset]["bleu"] = round(corpus_bleu_score(refs, hyps), 4)
        expected[subset]["bleu_signature"] = bleu_signature()


def _subset_for(path: Path, expected: dict) -> str | None:
    # Same filename rule as raven_asr.runner._safe (not imported: the runner
    # pulls numpy/tqdm, and promote must stay light).
    for s in expected:
        if path.name == f"predictions_{re.sub(r'[^A-Za-z0-9._-]+', '_', s)}.jsonl":
            return s
    return None


def _add_interval(expected: dict[str, dict], preds: list[Path]) -> None:
    """Attach the 95 % bootstrap interval around every published WER.

    Settings come from the scoring contract (``wer.uncertainty``); the interval
    is around the exact published estimator, so ``make verify`` can re-derive it
    from the same predictions like any other committed number.
    """
    from raven_asr.analysis import wer_interval

    for path in preds:
        subset = _subset_for(path, expected)
        if subset is None:
            continue
        ci = wer_interval(path)
        expected[subset]["wer_ci_lo"] = round(ci.lo, 4)
        expected[subset]["wer_ci_hi"] = round(ci.hi, 4)


def _add_entities(expected: dict[str, dict], preds: list[Path]) -> None:
    """Attach the numeric entity hit rate, its counts and its 95 % interval.

    The counts are part of the published number: a hit rate over 4 entities and
    one over 400 read the same and mean very different things. A subset whose
    references hold no number commits ``null`` for the rate and its interval —
    a 0 % there would claim every number was wrong.
    """
    from raven_eval_core.entities import entity_hit_rate

    from raven_asr.analysis import entity_interval

    for path in preds:
        subset = _subset_for(path, expected)
        if subset is None:
            continue
        refs, hyps = _read_pairs(path)
        result = entity_hit_rate(refs, hyps)
        ci = entity_interval(path)
        expected[subset].update({
            "entity_hit_rate_pct": (
                None if result.hit_rate_pct is None else round(result.hit_rate_pct, 4)
            ),
            "n_entities": result.n_entities,
            "n_utterances_with_entities": result.n_utterances_with_entities,
            "entity_ci_lo": None if ci is None else round(ci.lo, 4),
            "entity_ci_hi": None if ci is None else round(ci.hi, 4),
        })


def _add_runaway(expected: dict[str, dict], preds: list[Path]) -> None:
    """Attach the runaway count and its share of the corpus edits.

    The rule is the contract's (``wer.runaway``): a hypothesis with more than
    ``length_ratio`` times the reference's words ran away from the audio. Published
    beside the WER so a few loops cannot pass for general inaccuracy; the WER
    itself still counts them.
    """
    from raven_eval_core.flozi_wer import runaway_stats

    from raven_asr.config import RUNAWAY_LENGTH_RATIO

    for path in preds:
        subset = _subset_for(path, expected)
        if subset is None:
            continue
        refs, hyps = _read_pairs(path)
        got = runaway_stats(refs, hyps, RUNAWAY_LENGTH_RATIO)
        expected[subset].update({
            "n_runaway": got.n_runaway,
            "runaway_pct": round(got.runaway_pct, 4),
            "runaway_edit_share_pct": (
                None if got.edit_share_pct is None else round(got.edit_share_pct, 4)
            ),
        })


def add_required_fields(expected: dict[str, dict], preds: list[Path]) -> None:
    """Attach every derived field ``make verify`` requires of a WER subset.

    The WER interval and the numeric entity score: both are functions of the
    committed predictions alone. One function for both callers — promotion of a
    new run, and ``raven_asr.rescore`` backfilling an artifact committed before
    a field existed — so the two can never derive a field differently.
    """
    _add_interval(expected, preds)
    _add_entities(expected, preds)
    _add_runaway(expected, preds)


def _add_strict_de(expected: dict[str, dict[str, float]], preds: list[Path]) -> None:
    """Attach the strict-de corpus WER to every subset that has predictions.

    The published ``wer_pct`` is flozi-strict; the Raven benchmark page reads
    strict-de, length-weighted (``raven_eval_core.corpus_wer_strict_de_pct``).
    Committing both lets ``make verify`` defend the page number too, instead of
    the page computing it from these predictions on its own.
    """
    from raven_eval_core import corpus_wer_strict_de_pct

    for path in preds:
        subset = _subset_for(path, expected)
        if subset is None:
            continue
        refs, hyps = _read_pairs(path)
        expected[subset]["wer_strict_de_pct"] = round(
            corpus_wer_strict_de_pct(refs, hyps), 4
        )


def promote(
    results_dir: Path,
    artifacts_dir: Path,
    run_name: str,
) -> Path:
    """Copy predictions + emit expected.json under ``artifacts/<run-name>/<label>/``.

    Returns the destination model dir. Raises on a results dir that has no
    predictions or no summary.json (so we never emit an empty/undefended
    artifact), and on a run with failed requests (:class:`IncompleteRunError`).
    """
    summary_path = results_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"no summary.json in {results_dir} — run the model first "
            f"(python -m raven_asr.reproduce ...)"
        )
    preds = sorted(results_dir.glob("predictions_*.jsonl"))
    if not preds:
        raise FileNotFoundError(
            f"no predictions_*.jsonl in {results_dir} — nothing to promote"
        )

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    # Refused here rather than at the next `make verify`: an artifact in a format
    # the verifier does not read would be committed only to fail there.
    if problem := summary_problem(summary):
        raise ValueError(f"{summary_path}: {problem}")
    _refuse_incomplete(summary, preds)
    _refuse_unsummarized(summary, preds, results_dir)
    # The serving block travels inside summary.json; refuse one that contradicts
    # its own passes rather than publish it for verify to fail.
    for row in summary.get("results", []):
        if isinstance(row, dict) and (problem := serving_problem(row)):
            raise ValueError(f"{summary_path}: {row.get('subset')}: {problem}")
    expected = _expected_from_summary(summary)
    _add_strict_de(expected, preds)
    _add_bleu(expected, preds)
    add_required_fields(expected, preds)
    if not expected:
        raise ValueError(f"summary.json in {results_dir} has no results to promote")

    dest = artifacts_dir / _safe_run_name(run_name) / results_dir.name
    dest.mkdir(parents=True, exist_ok=True)
    for p in preds:
        shutil.copy2(p, dest / p.name)
    # The passes behind each summary row's throughput block, so a reader can
    # see how the totals were assembled (several passes for a resumed subset).
    # A host clause in the hardware label is dropped on the way (_HOST_CLAUSE).
    redacted_files: list[str] = []
    for subset in expected:
        tp = results_dir / f"throughput_{re.sub(r'[^A-Za-z0-9._-]+', '_', subset)}.jsonl"
        if tp.is_file():
            text, changed = _redact_pass_lines(tp.read_text(encoding="utf-8"))
            if changed:
                (dest / tp.name).write_text(text, encoding="utf-8")
                redacted_files.append(tp.name)
            else:
                shutil.copy2(tp, dest / tp.name)
    (dest / "expected.json").write_text(
        json.dumps(expected, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    # Carry the summary alongside for provenance (model and dataset revisions,
    # adapter, limit, coverage counters, run manifest, serving setup).
    if _redact_summary(summary) or redacted_files:
        summary["post_hoc"] = list(summary.get("post_hoc") or []) + [{
            "step": "hardware-label-redact",
            "removed": "the host clause of the hardware label",
            "files": ["summary.json", *sorted(redacted_files)],
            "at": datetime.datetime.now(datetime.timezone.utc)
            .isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "why": "the operator's hardware label named the host; a public artifact "
                   "names hardware, not infrastructure (raven_asr/throughput.py)",
        }]
        (dest / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    else:
        shutil.copy2(summary_path, dest / "summary.json")
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="raven-asr-promote", description=__doc__
    )
    parser.add_argument(
        "--results-dir", type=Path, required=True,
        help="runner output dir (…/<label>/) with predictions + summary.json",
    )
    parser.add_argument(
        "--artifacts-dir", type=Path, default=Path("artifacts"),
        help="destination root (default: artifacts/)",
    )
    parser.add_argument(
        "--run-name", default=None,
        help="run subdir name (default: today's date, YYYY-MM-DD)",
    )
    args = parser.parse_args(argv)

    run_name = args.run_name or datetime.date.today().isoformat()
    dest = promote(args.results_dir, args.artifacts_dir, run_name)
    n_preds = len(list(dest.glob("predictions_*.jsonl")))
    print(f"promoted {n_preds} prediction file(s) -> {dest}")
    print(f"  wrote {dest / 'expected.json'}")
    print("Now: make verify   (re-scores the copied predictions, no GPU)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
