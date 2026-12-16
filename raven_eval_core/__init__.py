"""raven-eval-core — standalone DER + WER + BLEU + numeric-entity scoring.

The secret-free metric core of the raven.eval public benchmark. Everything here
is a pure ``(reference, hypothesis) -> number`` function built on the standard
libs (``pyannote.metrics`` for DER, ``jiwer`` for WER/CER, ``sacrebleu`` for
BLEU).

``SCORED_METRICS`` names the metrics this core implements. It is the
implementation side of the scoring contract: ``benchmark.config.yaml`` declares
exactly these metric blocks, and ``tests/test_metric_contract.py`` fails the
build in both directions if the two ever disagree.

DER is the one metric with a heavy dependency (``pyannote.metrics`` pulls
scikit-learn, which has no musllinux wheel), so it is the ``der`` extra and its
names load on first use: ``import raven_eval_core.wer`` works without it, and
``from raven_eval_core import compute_der`` raises the ImportError that names the
extra to install.
"""

from __future__ import annotations

import importlib
from typing import Any

from .bleu import (
    BLEU_EFFECTIVE_ORDER,
    BLEU_LOWERCASE,
    BLEU_MAX_NGRAM_ORDER,
    BLEU_SMOOTH_METHOD,
    BLEU_TOKENIZE,
    BleuResult,
    bleu_signature,
    corpus_bleu_score,
    evaluate_bleu,
    sentence_bleu_diagnostic,
)
from .entities import (
    ENTITY_MATCHING,
    ENTITY_NORMALIZATION,
    EntityResult,
    entity_hit_rate,
    entity_units,
    extract_numeric_entities,
    utterance_entity_hits,
)
from .flozi_wer import (
    FloziWerResult,
    corpus_cer_pct,
    corpus_wer_filler_tolerant_pct,
    corpus_wer_pct,
    evaluate,
    normalize_flozi,
    normalize_flozi_before_punctuation_strip,
    strip_fillers,
)
from .wer import (
    WerResult,
    compute_wer,
    corpus_wer_strict_de_pct,
    normalize_permissive,
    normalize_strict_de,
    normalize_verbatim,
)

#: Metrics implemented by this core. Mirrored by the top-level metric blocks in
#: benchmark.config.yaml; the pairing is enforced by tests/test_metric_contract.py.
SCORED_METRICS: frozenset[str] = frozenset({"der", "wer", "bleu", "entity"})

__all__ = [
    "SCORED_METRICS",
    # BLEU (translation-shaped corpora, e.g. Swiss-German dialect -> standard German)
    "corpus_bleu_score",
    "evaluate_bleu",
    "sentence_bleu_diagnostic",
    "bleu_signature",
    "BleuResult",
    "BLEU_TOKENIZE",
    "BLEU_LOWERCASE",
    "BLEU_SMOOTH_METHOD",
    "BLEU_EFFECTIVE_ORDER",
    "BLEU_MAX_NGRAM_ORDER",
    # flozi-strict ASR-WER (the published-number SSOT)
    "normalize_flozi",
    "strip_fillers",
    "corpus_wer_pct",
    "corpus_cer_pct",
    "corpus_wer_filler_tolerant_pct",
    # strict-de lens, length-weighted — the Raven benchmark page's dataset rule
    "corpus_wer_strict_de_pct",
    "evaluate",
    "FloziWerResult",
    # numeric-entity hit rate (dates, amounts, counts — what WER hides)
    "extract_numeric_entities",
    "utterance_entity_hits",
    "entity_units",
    "entity_hit_rate",
    "EntityResult",
    "ENTITY_NORMALIZATION",
    "ENTITY_MATCHING",
    "normalize_flozi_before_punctuation_strip",
    # DER
    "compute_der",
    "compute_der_components",
    "compute_der_corpus",
    "compute_der_corpus_detailed",
    "file_mean_der",
    "DerComponents",
    "parse_rttm",
    "load_rttm",
    "to_rttm",
    "assign_word_speakers",
    "DiarSegment",
    "DiarSegmentText",
    "TimedWord",
    # WER
    "compute_wer",
    "normalize_strict_de",
    "normalize_permissive",
    "normalize_verbatim",
    "WerResult",
]

__version__ = "0.1.0"

#: Names re-exported from :mod:`raven_eval_core.der`, imported on first access
#: (PEP 562) so the package imports without the ``der`` extra.
_DER_NAMES: frozenset[str] = frozenset({
    "DerComponents",
    "DiarSegment",
    "DiarSegmentText",
    "TimedWord",
    "assign_word_speakers",
    "compute_der",
    "compute_der_components",
    "compute_der_corpus",
    "compute_der_corpus_detailed",
    "file_mean_der",
    "load_rttm",
    "parse_rttm",
    "to_rttm",
})


def __getattr__(name: str) -> Any:
    if name in _DER_NAMES:
        try:
            der = importlib.import_module(".der", __name__)
        except ImportError as exc:
            raise ImportError(
                f"raven_eval_core.{name} scores DER and needs pyannote.metrics: "
                "install raven-eval-core[der]"
            ) from exc
        return getattr(der, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
