"""Backfill ``longform`` into committed WER artifacts measured before runs recorded it.

    uv run python -m raven_asr.backfill_longform [--dry-run]

A run writes its long-audio declaration itself (``raven_asr.longform``, #158).
An artifact measured earlier gets one here, and only where the code at the
artifact's commit proves which declaration applied; everything else is
``unknown``. The commit is the run's own (``run_manifest.git.sha``), or, for a
summary that records none, the commit that added the artifact.

* **self-hosted** (``vllm_openai``): every row must name one serving recipe; the
  ``serving/`` tree at the commit must hash that recipe to exactly the sha256 the
  server reported (so the recipe is the one that answered), and its ``chunking``
  must say what today's table says, in words. Then today's table is the block.
* **Modal**: the adapter at the commit must route at the threshold declared today.
* **hosted / streaming**: every version of the adapter up to the commit must be
  the version the declaration describes (the file has not changed since).

Each backfilled summary gets a ``post_hoc`` step (``longform-backfill``) naming
that evidence. No other byte of the summary changes and no score is touched;
``make manifest`` re-seals ``artifacts/`` afterwards. A summary that already
records ``longform`` is never rewritten.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import importlib.util
import json
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from . import longform
from .config import KNOWN_MODELS, ModelSpec

__all__ = ["KNOWN_MODELS", "GitHistory", "backfill", "decide", "main", "unknown_block"]

TOOL = "raven_asr.backfill_longform"
REPO_ROOT = Path(__file__).resolve().parent.parent
_MODAL_ADAPTER = "raven_asr/adapters/modal_app.py"
_FIXTURE_PREFIXES = ("_demo",)


class History(Protocol):
    """What :func:`decide` reads from the repository's past."""

    def recipe_at(self, commit: str, rid: str) -> tuple[str, Any] | None:
        """``(recipe_sha256, chunking)`` of recipe ``rid`` at ``commit``, or None."""

    def file_at(self, commit: str, path: str) -> str | None:
        """A file's text at ``commit``, or None where it did not exist."""

    def blobs_up_to(self, commit: str, path: str) -> list[str]:
        """The blob of ``path`` in every commit up to ``commit`` that touched it."""

    def head_blob(self, path: str) -> str | None:
        """The blob of ``path`` at HEAD."""

    def added_in(self, path: str) -> str | None:
        """The commit that added ``path``."""


def unknown_block(reason: str) -> dict[str, Any]:
    """The block of a run whose long-audio handling the code cannot tell."""
    block = {key: None for key in longform.LONGFORM_KEYS}
    block.update(
        mode="unknown",
        note=f"Not determinable from the code that produced this artifact: {reason}",
        source="raven_asr/backfill_longform.py",
    )
    return block


def _unknown(reason: str) -> tuple[dict[str, Any], str]:
    return unknown_block(reason), reason


def _commit(summary: dict[str, Any], history: History, artifact: str) -> tuple[str | None, str]:
    sha = ((summary.get("run_manifest") or {}).get("git") or {}).get("sha")
    if sha:
        return sha, f"raven.eval {sha[:12]} (the run's own commit)"
    added = history.added_in(f"{artifact}/summary.json")
    if added:
        return added, (f"raven.eval {added[:12]} (the commit that added the artifact; "
                       "the summary records no commit)")
    return None, "no commit (the summary records none and git knows no commit adding it)"


def _rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    results = summary.get("results") or []
    return list(results.values()) if isinstance(results, dict) else list(results)


def _self_hosted(
    summary: dict[str, Any], history: History, commit: str | None, where: str
) -> tuple[dict[str, Any], str]:
    recipes = [((r.get("serving") or {}).get("recipe")) for r in _rows(summary)]
    if not recipes or any(not isinstance(r, dict) for r in recipes):
        return _unknown(
            "the summary records no serving recipe, so the server that answered is "
            f"not identified, and no server code for it is in this repository at {where}"
        )
    identities = {(r.get("id"), r.get("sha256")) for r in recipes}
    if len(identities) != 1 or commit is None:
        return _unknown(f"rows name {len(identities)} serving recipes; checked at {where}")
    ((rid, sha),) = identities
    found = history.recipe_at(commit, str(rid))
    if found is None:
        return _unknown(f"serving/recipes.toml at {where} has no recipe {rid!r}")
    at_hash, chunking = found
    if at_hash != sha:
        return _unknown(
            f"the server reported recipe {rid} sha256 {str(sha)[:12]}, but serving/ at "
            f"{where} hashes it to {at_hash[:12]}: the recipe that answered is not that "
            "commit's"
        )
    table = longform._recipe_module().load_recipes()[rid]["chunking"]
    said = chunking.get("note") if isinstance(chunking, dict) else chunking
    if chunking != table and said != table["note"]:
        return _unknown(
            f"recipe {rid} at {where} reads {said!r}, which today's chunking table "
            f"({table['note']!r}) does not say"
        )
    block = longform.from_table(table, source=f'serving/recipes.toml [recipes."{rid}"].chunking')
    return block, (
        f"the server reported recipe {rid} sha256 {str(sha)[:12]}; serving/ at {where} "
        f"hashes to exactly that, and its chunking reads {said!r}, which "
        "serving/recipes.toml declares as this table"
    )


def _modal_thresholds(source: str) -> dict[str, float] | None:
    for node in ast.walk(ast.parse(source)):
        target = getattr(node, "target", None) or next(iter(getattr(node, "targets", [])), None)
        if isinstance(target, ast.Name) and target.id == "DEFAULT_LONGFORM_THRESHOLD_S":
            with contextlib.suppress(ValueError):
                value = ast.literal_eval(node.value)  # type: ignore[attr-defined]
                if isinstance(value, dict):
                    return value
    return None


def _spec(summary: dict[str, Any]) -> ModelSpec:
    return ModelSpec(
        model_id=str(summary.get("model_id")), adapter=str(summary.get("adapter")),
        label=str(summary.get("label")),
    )


def _modal(
    summary: dict[str, Any], history: History, commit: str | None, where: str
) -> tuple[dict[str, Any], str]:
    label = str(summary.get("label"))
    source = history.file_at(commit, _MODAL_ADAPTER) if commit else None
    thresholds = _modal_thresholds(source) if source else None
    declared = longform.MODAL_LONGFORM_THRESHOLD_S.get(label)
    if thresholds is None or declared is None or thresholds.get(label) != declared:
        return _unknown(
            f"{_MODAL_ADAPTER} at {where} does not route {label} at the "
            f"{declared} s declared today"
        )
    return longform.declared_for(_spec(summary)), (
        f"{_MODAL_ADAPTER} at {where} routes {label} to transcribe_longform above "
        f"{declared:g} s, the threshold declared today"
    )


def _client(
    summary: dict[str, Any], history: History, commit: str | None, where: str
) -> tuple[dict[str, Any], str]:
    path = f"raven_asr/adapters/{summary.get('adapter')}.py"
    blobs = set(history.blobs_up_to(commit, path)) if commit else set()
    head = history.head_blob(path)
    if not blobs or blobs != {head}:
        return _unknown(
            f"{path} up to {where} is not the version today's declaration describes "
            f"({len(blobs)} version(s))"
        )
    return longform.declared_for(_spec(summary)), (
        f"{path} has one version up to {where} (blob {str(head)[:12]}), unchanged since: "
        "the adapter this declaration describes"
    )


def decide(
    summary: dict[str, Any], *, history: History, artifact: str
) -> tuple[dict[str, Any], str]:
    """``(longform block, evidence)`` for one committed WER summary."""
    commit, where = _commit(summary, history, artifact)
    adapter = summary.get("adapter")
    if adapter == "vllm_openai":
        return _self_hosted(summary, history, commit, where)
    if adapter == "modal_app":
        return _modal(summary, history, commit, where)
    if adapter in longform.CLIENT_DECLARATIONS:
        return _client(summary, history, commit, where)
    return _unknown(f"adapter {adapter!r} declares no long-audio handling")


def _wer_artifacts(artifacts_dir: Path) -> Iterator[Path]:
    dirs = {p.parent for p in artifacts_dir.rglob("predictions_*.jsonl")}
    for model_dir in sorted(dirs):
        rel = model_dir.relative_to(artifacts_dir)
        if rel.parts[0].startswith(_FIXTURE_PREFIXES) or (model_dir / "gold").is_dir():
            continue
        if (model_dir / "summary.json").is_file():
            yield model_dir


def backfill(
    artifacts_dir: Path, *, history: History, at: str, dry_run: bool = False
) -> list[Path]:
    """Add ``longform`` to every WER summary under ``artifacts_dir`` without one.

    Returns the artifact dirs it filled (or would fill, ``dry_run``).
    """
    filled: list[Path] = []
    for model_dir in _wer_artifacts(artifacts_dir):
        path = model_dir / "summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        if "longform" in summary:
            continue
        try:
            artifact = str(model_dir.resolve().relative_to(REPO_ROOT))
        except ValueError:
            artifact = str(model_dir)
        block, evidence = decide(summary, history=history, artifact=artifact)
        summary["longform"] = block
        summary["post_hoc"] = [*(summary.get("post_hoc") or []), {
            "step": longform.BACKFILL_STEP, "tool": TOOL, "evidence": evidence, "at": at,
        }]
        if problem := longform.summary_longform_problem(summary):
            raise ValueError(f"{model_dir}: {problem}")
        print(f"{longform.label(block):24} {model_dir.relative_to(artifacts_dir)}: {evidence}")
        if not dry_run:
            path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        filled.append(model_dir)
    return filled


class GitHistory:
    """:class:`History` over this repository's git history."""

    def __init__(self, repo: Path = REPO_ROOT) -> None:
        self._repo = repo
        self._tmp = tempfile.TemporaryDirectory(prefix="backfill-longform-")
        self._recipes: dict[str, Any] = {}

    def close(self) -> None:
        self._tmp.cleanup()

    def _git(self, *args: str) -> str | None:
        done = subprocess.run(
            ["git", "-C", str(self._repo), *args], capture_output=True, text=True, check=False
        )
        return done.stdout.strip() if done.returncode == 0 else None

    def _recipe_module(self, commit: str) -> Any:
        if commit not in self._recipes:
            dest = Path(self._tmp.name) / commit
            dest.mkdir()
            archive = subprocess.run(
                ["git", "-C", str(self._repo), "archive", commit, "serving"],
                capture_output=True, check=True,
            ).stdout
            tar_path = dest / "serving.tar"
            tar_path.write_bytes(archive)
            with tarfile.open(tar_path) as tar:
                tar.extractall(dest, filter="data")
            name = f"_recipe_at_{commit}"
            spec = importlib.util.spec_from_file_location(name, dest / "serving" / "recipe.py")
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            self._recipes[commit] = module
        return self._recipes[commit]

    def recipe_at(self, commit: str, rid: str) -> tuple[str, Any] | None:
        module = self._recipe_module(commit)
        recipes = module.load_recipes()
        if rid not in recipes:
            return None
        return module.recipe_sha256(rid, recipes), recipes[rid]["chunking"]

    def file_at(self, commit: str, path: str) -> str | None:
        return self._git("show", f"{commit}:{path}")

    def blobs_up_to(self, commit: str, path: str) -> list[str]:
        commits = (self._git("log", "--format=%H", commit, "--", path) or "").split()
        blobs = [self._git("rev-parse", f"{c}:{path}") for c in commits]
        return [b for b in blobs if b]

    def head_blob(self, path: str) -> str | None:
        return self._git("rev-parse", f"HEAD:{path}")

    def added_in(self, path: str) -> str | None:
        found = (self._git("log", "--diff-filter=A", "--format=%H", "--", path) or "").split()
        return found[-1] if found else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--artifacts-dir", type=Path, default=REPO_ROOT / "artifacts")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    history = GitHistory()
    try:
        at = datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        filled = backfill(args.artifacts_dir, history=history, at=at, dry_run=args.dry_run)
    finally:
        history.close()
    print(f"{'would fill' if args.dry_run else 'filled'} {len(filled)} artifact(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
