"""Pinned local snapshots of the HF-hosted WER corpora.

Streaming a test split from the Hub for the length of a full run is the
failure mode this module removes: parquet streaming from huggingface.co has
been observed to time out on jobs longer than about five hours, and a corpus of
ten thousand utterances against a slow model is such a job. Instead, the exact
files a split consists of at the pinned revision are fetched once into the HF
Hub cache (``HF_HOME`` / ``HF_HUB_CACHE``, resolved by ``huggingface_hub``) and
then read from local disk.

Each loader names its split's files explicitly (``hf_data_files``): repo-relative
paths at the pinned revision, the same files ``datasets`` resolves for that
config and split when it streams. Naming them is what makes the snapshot
checkable offline — a snapshot is complete when every named file is on disk, not
when a directory of the right name exists — and it keeps a test-split fetch from
pulling a multi-hundred-GB train split along with it.

The files are read a few rows at a time (:class:`ParquetRows`), so a run holds a
handful of encoded clips, not a split, and never converts a split to a second
on-disk copy. That has to be done here rather than through ``datasets``: its
parquet reader hands out one record batch per row group, and the corpora put a
whole split in one row group (avemio: 9,799 clips, 1.3 GB, one row group). A run
over ``datasets`` therefore read the split whole before its first clip was sent:
4.3 GiB of client memory on avemio, 3.8 GiB on voxpopuli-de (raven.eval#151).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import IO, Any, Final

logger = logging.getLogger("raven_asr.datasets")


def snapshot_paths(
    repo_id: str,
    revision: str | None,
    files: Sequence[str],
    *,
    download: bool,
) -> list[Path] | None:
    """Local paths of ``files`` from ``repo_id`` at ``revision``, in the given order.

    With ``download=False`` this never touches the network and returns None
    unless every file is already in the cache. With ``download=True`` the
    missing files are fetched first; an incomplete result then raises.
    """
    if revision is None:
        raise ValueError(
            f"{repo_id}: a local snapshot needs a pinned revision; pass the "
            f"registry pin, or stream with --streaming"
        )
    if not files:
        raise ValueError(f"{repo_id}: the loader names no data files to snapshot")
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    if download:
        logger.info(
            "fetching %d pinned file(s) of %s@%s into the HF cache",
            len(files), repo_id, revision[:12],
        )
    try:
        root = Path(
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                revision=revision,
                allow_patterns=list(files),
                local_files_only=not download,
            )
        )
    except LocalEntryNotFoundError:
        if download:
            raise
        return None
    paths = [root / f for f in files]
    missing = [f for f, p in zip(files, paths, strict=True) if not p.is_file()]
    if not missing:
        return paths
    if not download:
        return None
    raise RuntimeError(
        f"{repo_id}@{revision}: the pinned files {missing} are not in the repo at "
        f"that revision. A --dataset-revision other than the registry pin needs "
        f"its own file list; stream it with --streaming instead."
    )


#: Rows decoded from parquet at a time. Each row carries one encoded clip (tens to
#: hundreds of kB), so this, not the split, bounds what the reader holds.
ROWS_PER_BATCH: Final[int] = 16
#: Read buffer per column stream. With a buffer, pyarrow reads a column chunk
#: page by page; without one (its default) it reads the whole chunk before the
#: first row decodes — and with one row group per file, the chunk is the split.
READ_BUFFER_BYTES: Final[int] = 1 << 20


class ParquetRows:
    """The rows of a split's parquet files as dicts, in file order, a few at a time.

    Iterable more than once; every pass reads the files afresh. A struct column
    comes back as a plain dict, so an HF ``Audio()`` column is its raw
    ``{bytes, path}`` and the loader decodes it with soundfile — ``datasets``
    would decode it through ``torchcodec`` while building the row, which needs a
    system FFmpeg the WER lane deliberately does not depend on.

    ``sources`` are local paths, or (``hub=True``) ``hf://`` paths read through
    :class:`huggingface_hub.HfFileSystem` with range requests: the same bounded
    read for a ``--streaming`` run as for a run off the local snapshot.
    """

    def __init__(self, sources: Sequence[str], *, hub: bool = False) -> None:
        self.sources = list(sources)
        self.hub = hub

    def _open(self, source: str) -> AbstractContextManager[IO[bytes] | str]:
        if not self.hub:
            return nullcontext(source)
        from huggingface_hub import HfFileSystem

        fh: IO[bytes] = HfFileSystem().open(source, "rb", block_size=READ_BUFFER_BYTES)
        return fh

    def __iter__(self) -> Iterator[dict[str, Any]]:
        import pyarrow.parquet as pq

        for source in self.sources:
            with self._open(source) as fh:
                parquet = pq.ParquetFile(
                    fh, buffer_size=READ_BUFFER_BYTES, pre_buffer=False
                )
                try:
                    for batch in parquet.iter_batches(batch_size=ROWS_PER_BATCH):
                        yield from batch.to_pylist()
                finally:
                    parquet.close()


def local_split(
    repo_id: str, revision: str | None, files: Sequence[str]
) -> ParquetRows:
    """The split's rows off the local snapshot, fetching the snapshot if absent."""
    paths = snapshot_paths(repo_id, revision, files, download=False)
    if paths is None:
        paths = snapshot_paths(repo_id, revision, files, download=True)
        assert paths is not None
    return ParquetRows([str(p) for p in paths])


def hub_split(
    repo_id: str, revision: str | None, files: Sequence[str]
) -> ParquetRows:
    """The split's rows streamed from the Hub, without a local copy.

    ``revision=None`` reads ``main`` as it is at run time. A revision whose repo
    does not hold ``files`` fails on the first read with the missing path.
    """
    if not files:
        raise ValueError(f"{repo_id}: the loader names no data files to stream")
    at = f"@{revision}" if revision is not None else ""
    return ParquetRows([f"hf://datasets/{repo_id}{at}/{f}" for f in files], hub=True)


__all__ = [
    "READ_BUFFER_BYTES",
    "ROWS_PER_BATCH",
    "ParquetRows",
    "hub_split",
    "local_split",
    "snapshot_paths",
]
