"""A WER run holds the clips in flight, never the split (raven.eval#151).

The HF corpora put a whole split in one parquet row group (avemio: 9,799 clips,
1.3 GB). Read through ``datasets``, that row group was one record batch, so the
client held the split before it sent its first clip: 4.3 GiB on avemio, OOM
under a 7 GiB cap next to a vLLM server. These tests build such a split for
real — one row group of distinct encoded clips — and measure what the reader
keeps alive: Arrow memory (``pyarrow.total_allocated_bytes``) and decoded
waveforms (weak references), at the first sample and across a whole run.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import weakref
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("soundfile")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

from raven_asr import runner
from raven_asr.adapters.base import TranscribeResult
from raven_asr.datasets import hf_snapshot
from raven_asr.datasets.avemio_german_mixed_test import AvemioGermanMixedTestLoader
from raven_asr.datasets.fleurs_de import FleursDeLoader
from raven_asr.datasets.flozi_mixed_evals import DATA_FILES, FloziMixedEvalsLoader
from raven_asr.datasets.mls_german import MlsGermanLoader
from raven_asr.datasets.voxpopuli_de import VoxPopuliDeLoader

N_CLIPS = 1200
#: Every text column any of the loaders reads, so one fixture serves all of them.
TEXT_COLUMNS = (
    "transkription", "raw_transcription", "transcription", "transcript",
    "raw_text", "normalized_text", "text", "references",
)


def _clip(i: int) -> bytes:
    """A second of noise as FLAC: distinct per clip, so parquet cannot
    dictionary-encode the column down to one value. The first sample is the
    clip's index, exact in 16-bit PCM, so a request names the clip it carries."""
    noise = np.random.default_rng(i).uniform(-0.5, 0.5, 16000).astype(np.float32)
    noise[0] = i / 32768
    buf = io.BytesIO()
    sf.write(buf, noise, 16000, format="FLAC")
    return buf.getvalue()


@pytest.fixture(scope="module")
def split(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, int]:
    """One row group of N_CLIPS clips, the way the HF corpora store a split.

    A page — the smallest unit parquet decodes — is kept to a few clips, as in
    the Hub's files (pyarrow would otherwise put up to 1,024 rows in one page).
    """
    clips = [_clip(i) for i in range(N_CLIPS)]
    rows = [
        {"audio": {"bytes": c, "path": f"{i}.flac"}, "from": "Tuda-De",
         **{col: f"satz nummer {i}" for col in TEXT_COLUMNS}}
        for i, c in enumerate(clips)
    ]
    path = tmp_path_factory.mktemp("split") / "test.parquet"
    pq.write_table(
        pa.Table.from_pylist(rows), path, row_group_size=N_CLIPS, write_batch_size=8
    )
    assert pq.ParquetFile(path).metadata.num_row_groups == 1
    return path, sum(len(c) for c in clips)


READ_BOUND = 8 << 20


def _serve(monkeypatch: pytest.MonkeyPatch, files: list[Path]) -> None:
    monkeypatch.setattr(hf_snapshot, "snapshot_paths", lambda *_a, **_kw: files)


def _bound(audio_bytes: int) -> int:
    """What the reader may hold: a batch of rows, a page, the dictionary page the
    writer started the column with, the read buffer — a few MB however large the
    split is. The split here is ~37 MB, so a reader that holds it cannot pass."""
    assert audio_bytes > 4 * READ_BOUND
    return READ_BOUND


@pytest.mark.parametrize(
    "loader_cls",
    [AvemioGermanMixedTestLoader, FleursDeLoader, MlsGermanLoader, VoxPopuliDeLoader],
)
def test_a_one_row_group_split_is_not_read_whole_for_its_first_clip(
    loader_cls: type, split: tuple[Path, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    path, audio_bytes = split
    _serve(monkeypatch, [path])
    loader = loader_cls(revision="pin")
    samples = loader.iter_samples(loader.subset)
    first = next(samples)
    held = pa.total_allocated_bytes()
    samples.close()
    assert first.reference == "satz nummer 0"
    assert held < _bound(audio_bytes), (
        f"{held} bytes of Arrow memory alive at the first clip of a "
        f"{audio_bytes}-byte split: the reader took in the whole row group"
    )


def test_flozi_does_not_read_a_shard_whole_for_its_first_clip(
    split: tuple[Path, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    path, audio_bytes = split
    _serve(monkeypatch, [path] * len(DATA_FILES))
    samples = FloziMixedEvalsLoader(revision="pin").iter_samples("Tuda-De")
    first = next(samples)
    held = pa.total_allocated_bytes()
    samples.close()
    assert first.sample_id == "Tuda-De-0"
    assert held < _bound(audio_bytes)


class _Recorder:
    """An endpoint stand-in that measures what the client holds while it waits.

    Clips are told apart by the index in their first sample. Those in ``fail`` get an error
    back, so a second pass has something to resume.
    """

    provider_id = "recorder"
    model_id = "recorder"

    def __init__(self, fail: set[int] | None = None) -> None:
        self.fail = fail or set()
        self.alive: list[weakref.ref[np.ndarray]] = []
        self.peak_arrays = 0
        self.peak_arrow = 0
        self.sent: list[int] = []
        self.in_flight = 0
        self.peak_in_flight = 0

    async def atranscribe(self, audio: np.ndarray, sample_rate: int) -> TranscribeResult:
        self.alive.append(weakref.ref(audio))
        self.in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        try:
            self.alive = [r for r in self.alive if r() is not None]
            self.peak_arrays = max(self.peak_arrays, len(self.alive))
            self.peak_arrow = max(self.peak_arrow, pa.total_allocated_bytes())
            clip = round(float(audio[0]) * 32768)
            self.sent.append(clip)
            await asyncio.sleep(0.001)
            if clip in self.fail:
                raise ValueError("the endpoint refused this clip")
            return TranscribeResult(text="satz nummer", latency_s=0.001, raw={})
        finally:
            self.in_flight -= 1

    async def aclose(self) -> None:
        pass


def _run(out: Path, monkeypatch: pytest.MonkeyPatch, adapter: _Recorder, *,
         limit: int | None = None, concurrency: int = 4) -> None:
    monkeypatch.setattr(runner, "_make_adapter", lambda _spec: adapter)
    runner.run(
        model_key="openai/whisper-large-v3", subsets=["voxpopuli-de"], limit=limit,
        out_dir=out, concurrency=concurrency,
    )


def _ids(out: Path) -> list[str]:
    text = (out / "predictions_voxpopuli-de.jsonl").read_text(encoding="utf-8")
    return [json.loads(line)["sample_id"] for line in text.splitlines()]


def test_a_run_holds_its_requests_in_flight_not_the_split(
    split: tuple[Path, int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through the real runner and loader: bounded, in split order, resumable."""
    path, audio_bytes = split
    _serve(monkeypatch, [path])
    # pytest's log capture keeps every record, and a failed clip's record carries
    # its traceback, whose frames hold the clip: 900 waveforms kept alive by the
    # test harness, not by the runner. A real run's handlers keep no records.
    monkeypatch.setattr(logging.getLogger("raven_asr.runner"), "propagate", False)
    # Pass 1 gets an error back for every clip from 300 on; pass 2 resumes.
    failing = set(range(300, N_CLIPS))
    one = _Recorder(fail=failing)
    _run(tmp_path, monkeypatch, one)
    assert sorted(one.sent) == list(range(N_CLIPS))
    two = _Recorder()
    _run(tmp_path, monkeypatch, two)
    assert sorted(two.sent) == sorted(failing), "resume re-sends only the failures"

    # Split order, one row per utterance, all scored.
    assert _ids(tmp_path) == [f"voxpopuli-de-{i}" for i in range(N_CLIPS)]
    [row] = json.loads((tmp_path / "summary.json").read_text())["results"]
    assert row["n_samples"] == N_CLIPS

    for rec in (one, two):
        assert rec.peak_in_flight <= 4
        # The requests in flight, plus the clip the loader is decoding next and
        # the one the pool has pulled but not handed to a request yet.
        assert rec.peak_arrays <= 4 + 2, rec.peak_arrays
        assert rec.peak_arrow < _bound(audio_bytes), rec.peak_arrow


def test_a_limited_run_reads_and_sends_only_its_head(
    split: tuple[Path, int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, audio_bytes = split
    _serve(monkeypatch, [path])
    rec = _Recorder()
    _run(tmp_path, monkeypatch, rec, limit=50, concurrency=8)
    assert _ids(tmp_path) == [f"voxpopuli-de-{i}" for i in range(50)]
    assert sorted(rec.sent) == list(range(50))
    assert rec.peak_arrays <= 8 + 2
    assert rec.peak_arrow < _bound(audio_bytes)
