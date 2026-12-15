"""The long-audio backfill of committed artifacts (#158): evidence or ``unknown``.

An artifact measured before runs recorded ``longform`` gets the declaration of
the adapter or recipe that produced it — but only where the code at the
artifact's commit proves which one that was. These tests drive the decision
over a fake history, so they need no git checkout with depth (CI clones one
commit); the committed result is held by ``test_artifact_provenance``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from raven_asr import backfill_longform as bf
from raven_asr import longform

COMMIT = "a" * 40
SHA = "b" * 64


class _History:
    """A git history in memory: what each commit held."""

    def __init__(self, *, recipe=None, files=None, versions=None, head=None, added=None):
        self._recipe = recipe or {}
        self._files = files or {}
        self._versions = versions or {}
        self._head = head or {}
        self._added = added

    def recipe_at(self, commit, rid):
        return self._recipe.get((commit, rid))

    def file_at(self, commit, path):
        return self._files.get((commit, path))

    def blobs_up_to(self, commit, path):
        return self._versions.get((commit, path), [])

    def head_blob(self, path):
        return self._head.get(path)

    def added_in(self, path):
        return self._added


def _wer(adapter: str, *, recipe=None, sha=COMMIT, label="x") -> dict:
    serving = None if recipe is None else {"engine": "vllm 0.33.0", "recipe": recipe,
                                           "batching": None}
    summary = {
        "model_id": "m", "label": label, "adapter": adapter, "model_revision": None,
        "results": [{"subset": "fleurs", "wer_pct": 4.0, "serving": serving}],
    }
    if sha is not None:
        summary["schema_version"] = 2
        summary["run_manifest"] = {"git": {"sha": sha, "dirty": False}}
    return summary


def _current_whisper() -> tuple[str, dict]:
    from raven_asr.config import KNOWN_MODELS

    block = longform.declared_for(KNOWN_MODELS["openai/whisper-large-v3"])
    return "openai-whisper-large-v3", block


def test_a_self_hosted_run_gets_its_recipe_when_the_recorded_hash_is_the_commits() -> None:
    rid, current = _current_whisper()
    history = _History(recipe={(COMMIT, rid): (SHA, current["note"])})
    block, evidence = bf.decide(_wer("vllm_openai", recipe={"id": rid, "sha256": SHA}),
                                history=history, artifact="a/b")
    assert block == current
    assert SHA[:12] in evidence and COMMIT[:12] in evidence


def test_a_recipe_hash_the_commit_does_not_produce_is_unknown() -> None:
    rid, current = _current_whisper()
    history = _History(recipe={(COMMIT, rid): ("c" * 64, current["note"])})
    block, evidence = bf.decide(_wer("vllm_openai", recipe={"id": rid, "sha256": SHA}),
                                history=history, artifact="a/b")
    assert block["mode"] == "unknown"
    assert "hash" in evidence


def test_a_recipe_whose_words_changed_since_is_unknown() -> None:
    """The structured table is today's; it only describes a run whose recipe
    said the same thing in words."""
    rid, _ = _current_whisper()
    history = _History(recipe={(COMMIT, rid): (SHA, "engine: something else")})
    block, evidence = bf.decide(_wer("vllm_openai", recipe={"id": rid, "sha256": SHA}),
                                history=history, artifact="a/b")
    assert block["mode"] == "unknown"
    assert "something else" in evidence


def test_a_server_that_reported_no_recipe_is_unknown() -> None:
    block, evidence = bf.decide(_wer("vllm_openai", recipe=None, sha=None),
                                history=_History(added=COMMIT), artifact="a/b")
    assert block["mode"] == "unknown"
    assert "recipe" in evidence
    assert longform.longform_problem(block) == ""


def test_a_modal_run_gets_the_threshold_its_adapter_routed_on() -> None:
    path = "raven_asr/adapters/modal_app.py"
    src = 'DEFAULT_LONGFORM_THRESHOLD_S: dict[str, float] = {\n    "modal-parakeet": 180.0,\n}\n'
    history = _History(files={(COMMIT, path): src})
    block, evidence = bf.decide(_wer("modal_app", label="modal-parakeet"),
                                history=history, artifact="a/b")
    assert block == longform.declared_for(
        next(s for s in bf.KNOWN_MODELS.values() if s.label == "modal-parakeet"))
    assert "180" in evidence


def test_a_modal_run_on_another_threshold_is_unknown() -> None:
    path = "raven_asr/adapters/modal_app.py"
    src = 'DEFAULT_LONGFORM_THRESHOLD_S = {"modal-parakeet": 60.0}\n'
    history = _History(files={(COMMIT, path): src})
    block, _ = bf.decide(_wer("modal_app", label="modal-parakeet"),
                         history=history, artifact="a/b")
    assert block["mode"] == "unknown"


def test_a_hosted_run_gets_its_adapter_when_the_adapter_never_changed() -> None:
    path = "raven_asr/adapters/xai.py"
    history = _History(versions={(COMMIT, path): ["f" * 40]}, head={path: "f" * 40},
                       added=COMMIT)
    block, evidence = bf.decide(_wer("xai", sha=None), history=history, artifact="a/b")
    assert block["mode"] == "provider"
    assert "one version" in evidence


def test_a_hosted_run_whose_adapter_changed_since_is_unknown() -> None:
    path = "raven_asr/adapters/xai.py"
    history = _History(versions={(COMMIT, path): ["e" * 40, "f" * 40]},
                       head={path: "f" * 40}, added=COMMIT)
    block, _ = bf.decide(_wer("xai", sha=None), history=history, artifact="a/b")
    assert block["mode"] == "unknown"


# ── writing ──────────────────────────────────────────────────────────────────


def _artifact(root: Path, summary: dict) -> Path:
    model = root / "run" / "model"
    model.mkdir(parents=True)
    (model / "predictions_fleurs.jsonl").write_text("{}\n", encoding="utf-8")
    (model / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return model


def test_the_backfill_adds_the_block_and_its_evidence_and_nothing_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    summary = _wer("xai", sha=None)
    model = _artifact(tmp_path, summary)
    unknown = bf.unknown_block("test")
    monkeypatch.setattr(bf, "decide", lambda *_a, **_k: (unknown, "because"))
    assert bf.backfill(tmp_path, history=_History(), at="2026-12-15T00:00:00Z") == [model]
    written = json.loads((model / "summary.json").read_text(encoding="utf-8"))
    assert written.pop("longform") == unknown
    (step,) = written.pop("post_hoc")
    assert step == {"step": longform.BACKFILL_STEP, "tool": "raven_asr.backfill_longform",
                    "evidence": "because", "at": "2026-12-15T00:00:00Z"}
    assert written == summary  # every score as committed


def test_the_backfill_never_rewrites_a_recorded_block(tmp_path: Path) -> None:
    rid, current = _current_whisper()
    _artifact(tmp_path, {**_wer("vllm_openai"), "longform": current})
    assert bf.backfill(tmp_path, history=_History(), at="t") == []


def test_the_backfill_leaves_fixtures_and_der_artifacts_alone(tmp_path: Path) -> None:
    (tmp_path / "_demo" / "m").mkdir(parents=True)
    (tmp_path / "_demo" / "m" / "predictions_x.jsonl").write_text("{}\n")
    (tmp_path / "_demo" / "m" / "summary.json").write_text("{}")
    (tmp_path / "der" / "m" / "gold").mkdir(parents=True)
    (tmp_path / "der" / "m" / "summary.json").write_text("{}")
    assert bf.backfill(tmp_path, history=_History(), at="t") == []
