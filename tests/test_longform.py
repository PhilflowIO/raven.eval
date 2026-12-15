"""How a run splits long audio: declared once per adapter or recipe, recorded per run.

The same model can score differently on two serving setups, and the usual cause
is long-form handling — where audio is cut, how long the pieces are, whether
they overlap, whether a VAD picks the cut, whether a piece sees the text of the
one before. Each adapter and each serving recipe decides this for itself, so it
is declared there, in one vocabulary (``raven_asr.longform``), and the runner
writes the declaration into every summary. These tests hold the declarations to
the code that acts on them and a run without one to a refusal.
"""

from __future__ import annotations

import pytest

from raven_asr import longform
from raven_asr.config import KNOWN_MODELS, ModelSpec


def _block(**overrides: object) -> dict:
    base = {key: None for key in longform.LONGFORM_KEYS}
    base.update(mode="whole_clip", note="the whole clip in one request", source="test")
    base.update(overrides)
    return base


# ── every model that can run says how it splits ─────────────────────────────


@pytest.mark.parametrize("key", sorted(KNOWN_MODELS))
def test_every_known_model_declares_how_long_audio_is_split(key: str) -> None:
    block = longform.declared_for(KNOWN_MODELS[key])
    assert longform.longform_problem(block) == "", (key, block)
    assert block["mode"] != "unknown", "only a backfill may say unknown"
    assert set(block) == set(longform.LONGFORM_KEYS)


def test_a_model_on_an_undeclared_adapter_cannot_run() -> None:
    spec = ModelSpec(model_id="x/y", adapter="some_new_adapter", label="x-y")
    with pytest.raises(longform.UndeclaredLongformError, match="some_new_adapter"):
        longform.declared_for(spec)


def test_a_self_hosted_model_without_a_recipe_cannot_run() -> None:
    """A server the repository has no recipe for has no declared split."""
    spec = ModelSpec(model_id="x/y", adapter="vllm_openai", label="x-y")
    with pytest.raises(longform.UndeclaredLongformError, match="recipe"):
        longform.declared_for(spec)


def test_the_runner_refuses_to_start_without_a_declaration() -> None:
    """The manifest is built before the first request, so no clip is spent."""
    pytest.importorskip("tqdm")
    from raven_asr import runner

    spec = ModelSpec(model_id="x/y", adapter="some_new_adapter", label="x-y")
    with pytest.raises(longform.UndeclaredLongformError):
        runner._run_manifest(spec, None, None)


def test_the_declaration_is_part_of_the_hashed_run_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rows measured under another split are not resumed into this run."""
    pytest.importorskip("tqdm")
    from raven_asr import runner

    spec = KNOWN_MODELS["openai/whisper-large-v3"]
    before = runner._run_manifest(spec, None, None)["config_sha256"]
    other = {**longform.declared_for(spec), "above_s": 20.0}
    monkeypatch.setattr(runner.longform, "declared_for", lambda _spec: other)
    assert runner._run_manifest(spec, None, None)["config_sha256"] != before


# ── the declarations are the numbers the code acts on ───────────────────────


def test_the_modal_adapter_routes_at_the_declared_threshold() -> None:
    from raven_asr.adapters import modal_app

    assert modal_app.DEFAULT_LONGFORM_THRESHOLD_S is longform.MODAL_LONGFORM_THRESHOLD_S
    for label, threshold in longform.MODAL_LONGFORM_THRESHOLD_S.items():
        spec = next(s for s in KNOWN_MODELS.values() if s.label == label)
        block = longform.declared_for(spec)
        assert f"{threshold:g} s" in block["note"], label
        if block["mode"] == "split_above":
            assert block["above_s"] == threshold, label


def test_every_modal_label_has_a_threshold() -> None:
    labels = {s.label for s in KNOWN_MODELS.values() if s.adapter == "modal_app"}
    assert labels == set(longform.MODAL_LONGFORM_THRESHOLD_S)


def test_the_streaming_adapter_feeds_the_declared_chunk() -> None:
    from raven_asr.adapters import assemblyai_realtime

    spec = KNOWN_MODELS["assemblyai/universal-3-6-pro-realtime"]
    block = longform.declared_for(spec)
    assert block["mode"] == "stream"
    assert block["window_s"] == assemblyai_realtime.DEFAULT_CHUNK_S


@pytest.mark.parametrize("key", [
    "openai/whisper-large-v3", "openai/whisper-large-v3-turbo",
    "primeline/whisper-large-v3-german", "primeline/whisper-large-v3-turbo-german",
])
def test_whisper_on_vllm_is_cut_above_its_30_s_window(key: str) -> None:
    """vLLM 0.33.0 splits past max_audio_clip_s (30 for Whisper) at the quietest
    100 ms of the last second; each piece is its own engine request, decoded in
    the same batch, without the text of the piece before."""
    block = longform.declared_for(KNOWN_MODELS[key])
    assert block["mode"] == "split_above"
    assert block["where"] == "engine"
    assert block["above_s"] == 30
    assert block["window_s"] == 30
    assert block["boundary"] == "quiet_point"
    assert block["condition_on_previous_text"] is False
    assert block["pieces"] == "batched"


def test_a_self_hosted_declaration_names_the_recipe_it_comes_from() -> None:
    block = longform.declared_for(KNOWN_MODELS["primeline/parakeet-primeline"])
    assert block["source"] == 'serving/recipes.toml [recipes."primeline-parakeet"].chunking'
    assert block["above_s"] == 900
    assert block["window_s"] == 600
    assert block["overlap_s"] == 3


# ── the vocabulary ───────────────────────────────────────────────────────────


def test_a_well_formed_block_has_no_problem() -> None:
    assert longform.longform_problem(_block()) == ""


@pytest.mark.parametrize(("overrides", "match"), [
    ({"mode": "chunked"}, "mode"),
    ({"note": ""}, "note"),
    ({"source": ""}, "source"),
    ({"above_s": 30.0}, "whole_clip"),
    ({"mode": "split_above", "where": "engine", "boundary": "silence"}, "boundary"),
    ({"mode": "split_above", "where": "engine", "above_s": -1}, "above_s"),
    ({"mode": "split_above", "where": None}, "where"),
    ({"mode": "split_above", "where": "engine", "vad": "silero",
      "boundary": "fixed"}, "vad"),
    ({"mode": "split_above", "where": "engine", "pieces": "parallel"}, "pieces"),
    ({"mode": "split_above", "where": "engine",
      "condition_on_previous_text": "yes"}, "condition_on_previous_text"),
    ({"mode": "stream", "where": "harness"}, "window_s"),
    ({"mode": "provider", "where": "engine"}, "provider"),
    ({"mode": "unknown", "where": "engine"}, "unknown"),
])
def test_a_malformed_block_is_named(overrides: dict, match: str) -> None:
    assert match in longform.longform_problem(_block(**overrides))


def test_a_block_with_an_unknown_key_is_rejected() -> None:
    assert "keys" in longform.longform_problem({**_block(), "chunk_len": 30})
    assert "keys" in longform.longform_problem(
        {k: v for k, v in _block().items() if k != "vad"}
    )


def test_a_recipe_table_is_completed_with_nulls() -> None:
    block = longform.from_table({"mode": "whole_clip", "note": "n"}, source="s")
    assert set(block) == set(longform.LONGFORM_KEYS)
    assert block["above_s"] is None and block["source"] == "s"


def test_a_recipe_table_with_an_unknown_key_is_refused() -> None:
    with pytest.raises(ValueError, match="chunk_len"):
        longform.from_table({"mode": "whole_clip", "note": "n", "chunk_len": 3}, source="s")


@pytest.mark.parametrize(("overrides", "label"), [
    ({}, "whole clip"),
    ({"mode": "split_above", "where": "engine", "above_s": 30.0}, "split > 30 s"),
    ({"mode": "split_above", "where": "engine"}, "split > clip limit"),
    ({"mode": "stream", "where": "harness", "window_s": 0.1}, "streamed in 0.1 s chunks"),
    ({"mode": "provider", "where": "provider"}, "hosted, undisclosed"),
    ({"mode": "unknown"}, "unknown"),
])
def test_the_published_label(overrides: dict, label: str) -> None:
    assert longform.label(_block(**overrides)) == label


# ── a summary carries one ────────────────────────────────────────────────────


def _summary(**fields: object) -> dict:
    return {"model_id": "m", "adapter": "xai", "results": [], **fields}


def test_a_wer_summary_without_a_longform_block_is_a_problem() -> None:
    assert "longform" in longform.summary_longform_problem(_summary())


def test_a_run_may_not_record_unknown() -> None:
    """Unknown is what a backfill says when the code could not tell; a run knows."""
    summary = _summary(longform=_block(mode="unknown"))
    assert "unknown" in longform.summary_longform_problem(summary)


def test_a_backfill_may_record_unknown_and_says_it_was_one() -> None:
    step = {"step": longform.BACKFILL_STEP, "tool": "raven_asr.backfill_longform",
            "evidence": "the server's source is not in this repository", "at": "t"}
    summary = _summary(longform=_block(mode="unknown"), post_hoc=[step])
    assert longform.summary_longform_problem(summary) == ""


def test_a_backfill_step_must_say_why() -> None:
    step = {"step": longform.BACKFILL_STEP, "tool": "raven_asr.backfill_longform", "at": "t"}
    summary = _summary(longform=_block(mode="unknown"), post_hoc=[step])
    assert "evidence" in longform.summary_longform_problem(summary)


def test_a_malformed_block_in_a_summary_is_named() -> None:
    summary = _summary(longform=_block(mode="chunked"))
    assert "mode" in longform.summary_longform_problem(summary)
