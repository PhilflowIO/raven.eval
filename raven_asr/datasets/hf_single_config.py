"""Shared base for the single-config HF audio corpora (FLEURS / MLS-de / VoxPopuli-de).

``flozi_mixed_evals`` is a one-repo, one-split dataset whose three subsets live in
a ``from`` column, so it can load flat ``data/*.parquet`` files out of a local HF
snapshot. The corpora in this module are shaped differently: one *config* per
language inside a multi-hundred-GB repo, with a conventional
``{train,validation,test}`` split layout. There is no flat parquet directory to
short-circuit to, so each loader names the split's files at a **pinned
revision** (``hf_data_files``) — the harness fetches the corpus itself, it never
assumes it is already on disk.

By default the split is read from a pinned local snapshot of exactly its files
(``hf_data_files``, see :mod:`raven_asr.datasets.hf_snapshot`), fetched once into
the HF cache — ``python -m raven_asr.prefetch`` does that ahead of a run. A full
run streamed from the Hub dies on Hub timeouts; a run off local disk does not.
``streaming=True`` (``--streaming``) streams from the Hub instead, which saves the
download for a quick ``--limit`` smoke run.

Every loader in this module yields the same :class:`~raven_asr.datasets.base.Sample`
contract as ``flozi_mixed_evals`` — one dataset contract in this repo, not two.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from .base import (
    DECODE_ERRORS,
    DROP_EMPTY_REFERENCE,
    DROP_UNDECODABLE,
    RowTally,
    Sample,
)
from .hf_snapshot import ParquetRows, hub_split, local_split, snapshot_paths

TARGET_SAMPLE_RATE = 16000

# Subset selector accepted by every loader in addition to its own id.
ALL_SUBSETS = "All"


class HFSingleConfigLoader:
    """Streams :class:`Sample` records from one config/split of an HF corpus.

    Subclasses set the class attributes below. The ``subset`` attribute is the
    dataset id as it appears in ``benchmark.config.yaml`` — the loader accepts
    exactly that id (or ``"All"``) so a caller's ``--dataset fleurs`` reaches the
    right loader without a second naming scheme.
    """

    # --- subclass contract ---------------------------------------------------
    name: str = ""
    subset: str = ""                # == benchmark.config.yaml datasets.wer[].id
    hf_dataset_id: str = ""
    hf_config: str | None = None
    hf_split: str = "test"
    audio_column: str = "audio"
    text_column: str = "text"
    license: str = "unknown"        # SPDX-ish slug
    source_url: str = ""            # human-readable provenance link
    # Repo-relative files of ``hf_config``/``hf_split`` at the pinned revision —
    # the files ``datasets`` resolves for that split when it streams. Changing
    # the revision pin means re-checking this list.
    hf_data_files: tuple[str, ...] = ()

    def __init__(self, streaming: bool = False, revision: str | None = None) -> None:
        self._streaming = streaming
        # Pin a HF dataset revision for byte-reproducible references. ``None``
        # resolves to ``main`` HEAD at run time — the pins live in
        # ``raven_asr.config.WER_DATASETS`` and the runner threads them here.
        self._revision = revision
        self._cache: ParquetRows | None = None
        self._source: str | None = None  # "local-snapshot" | "hf-streaming"
        self.tally = RowTally()

    # ----- loading -----------------------------------------------------------

    def _load(self) -> ParquetRows:
        if self._cache is not None:
            return self._cache
        # Both read the split a few rows at a time (hf_snapshot.ParquetRows), so
        # a run holds the clips in flight, not the split. Audio stays undecoded
        # until _decode_audio: soundfile, never torchcodec, and the file's TRUE
        # sample rate rather than the one the dataset card declares.
        if self._streaming:
            rows = hub_split(self.hf_dataset_id, self._revision, self.hf_data_files)
            self._source = "hf-streaming"
        else:
            rows = local_split(self.hf_dataset_id, self._revision, self.hf_data_files)
            self._source = "local-snapshot"
        self._cache = rows
        return rows

    def prefetch(self) -> list[Path]:
        """Fetch the pinned split files into the local cache; return their paths."""
        paths = snapshot_paths(
            self.hf_dataset_id, self._revision, self.hf_data_files, download=True
        )
        assert paths is not None
        return paths

    # ----- per-row extraction ------------------------------------------------

    @staticmethod
    def _decode_audio(audio_field: object) -> tuple[np.ndarray, int]:
        """Decode a ``datasets`` Audio() field to (float32 mono, sample_rate)."""
        if not isinstance(audio_field, dict):
            raise TypeError(f"unexpected audio field type: {type(audio_field)}")
        arr_obj = audio_field.get("array")
        if arr_obj is not None:
            arr = np.asarray(arr_obj, dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=1).astype(np.float32)
            sr = int(audio_field.get("sampling_rate", TARGET_SAMPLE_RATE))
            return arr, sr
        # Bytes form — the normal path here, because the parquet reader hands an
        # Audio() column back as its raw struct. soundfile decodes it,
        # which keeps torchcodec (and therefore a system FFmpeg build) out of the
        # WER lane. ``path`` is carried only for provenance, never opened: a
        # streaming row's path points into the remote archive, not at a local file.
        raw = audio_field.get("bytes")
        if raw is None:
            raise ValueError(
                f"audio field has neither 'array' nor 'bytes' "
                f"(keys: {sorted(audio_field)})"
            )
        import soundfile as sf

        data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        return np.asarray(data, dtype=np.float32), int(sr)

    def _reference_from_row(self, row: dict[str, Any]) -> str:
        ref = row.get(self.text_column)
        if ref is None:
            raise KeyError(
                f"{self.name}: text column {self.text_column!r} not in row "
                f"(have {sorted(row.keys())})"
            )
        return str(ref)

    def _sample_id(self, idx: int, row: dict[str, Any]) -> str:
        return f"{self.subset}-{idx}"

    # ----- public contract ---------------------------------------------------

    def iter_samples(self, subset: str, limit: int | None = None) -> Iterator[Sample]:
        if subset not in (self.subset, ALL_SUBSETS):
            raise ValueError(
                f"unknown subset {subset!r} for loader {self.name!r}; "
                f"expected one of {(self.subset, ALL_SUBSETS)}"
            )
        ds: Any = self._load()
        tally = self.tally = RowTally()
        try:
            for idx, row in enumerate(ds):
                tally.rows_read += 1
                try:
                    arr, sr = self._decode_audio(row[self.audio_column])
                except DECODE_ERRORS:
                    tally.drop(DROP_UNDECODABLE)
                    continue
                reference = self._reference_from_row(row)
                if not reference:
                    # An empty reference makes WER undefined (division by zero
                    # on that utterance's word count) — drop it, and count it,
                    # rather than letting it silently deflate the corpus
                    # denominator.
                    tally.drop(DROP_EMPTY_REFERENCE)
                    continue
                tally.yielded += 1
                yield Sample(
                    audio=arr,
                    sample_rate=sr,
                    reference=reference,
                    sample_id=self._sample_id(idx, row),
                    subset=self.subset,
                )
                if limit is not None and tally.yielded >= limit:
                    return
        finally:
            tally.log(self.subset)
