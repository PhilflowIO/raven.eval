"""How a run splits long audio — declared once per adapter or recipe, recorded per run.

The same model can score differently on two serving setups, and the usual cause
is long-form handling: where audio is cut, how long the pieces are, whether they
overlap, whether a VAD picks the cut, whether a piece is decoded with the text of
the one before. The harness itself never cuts a clip (one utterance, one
request); whoever answers the request decides. So the decision is declared where
it is made:

* a **self-hosted** model (``vllm_openai``) — in its serving recipe,
  ``serving/recipes.toml`` ``[recipes.<id>].chunking``, beside the engine and the
  flags that implement it. The recipe hash every response reports covers it.
* a **Modal app**, a **hosted API** or the **streaming** adapter — here, in
  :data:`MODAL_LONGFORM_THRESHOLD_S` and :data:`CLIENT_DECLARATIONS`. The two
  numbers the harness itself acts on (the Modal routing threshold and the
  streaming chunk) live here and the adapters read them from here, so the
  declaration cannot drift from the code.

:func:`declared_for` resolves a model's declaration before the first request;
a model without one does not run (:class:`UndeclaredLongformError`). The runner
writes it into ``summary.json`` as ``longform`` and into the hashed run config,
so rows measured under another split are never resumed into a run.

One block, every key always present (``null``: does not apply, or not disclosed):

    mode        whole_clip   every clip reaches the model whole
                split_above  clips longer than ``above_s`` are cut into pieces,
                             shorter ones go whole
                stream       the clip is fed in ``window_s`` chunks at real-time
                             pace and the session decides where turns end
                provider     the clip is uploaded whole to a hosted API, which
                             does not disclose what it does with long audio
                unknown      a backfill could not determine it (never a run)
    where       who cuts: harness | server | engine | provider
    above_s     the length above which a clip is cut (null: the model's own clip
                limit, not stated)
    window_s    the longest piece (stream: the chunk the harness sends)
    overlap_s   audio shared by consecutive pieces (0: none)
    boundary    how a cut is placed: fixed | quiet_point | vad
    vad         the VAD that places cuts, null for none
    condition_on_previous_text
                whether a piece is decoded with the text of the piece before
    pieces      how the pieces are decoded: batched | sequential
    note        the declaration in words, as the recipe or adapter states it
    source      where the declaration lives

Stdlib only: ``scripts/verify.py`` imports this.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

#: Every key of a ``longform`` block, in recorded order.
LONGFORM_KEYS: Final[tuple[str, ...]] = (
    "mode", "where", "above_s", "window_s", "overlap_s", "boundary", "vad",
    "condition_on_previous_text", "pieces", "note", "source",
)
MODES: Final[frozenset[str]] = frozenset(
    {"whole_clip", "split_above", "stream", "provider", "unknown"}
)
WHERE: Final[frozenset[str]] = frozenset({"harness", "server", "engine", "provider"})
BOUNDARIES: Final[frozenset[str]] = frozenset({"fixed", "quiet_point", "vad"})
PIECES: Final[frozenset[str]] = frozenset({"batched", "sequential"})
#: The keys that describe a cut; a mode that does not cut leaves them null.
_CUT_KEYS: Final[tuple[str, ...]] = (
    "above_s", "window_s", "overlap_s", "boundary", "vad",
    "condition_on_previous_text", "pieces",
)

#: The ``post_hoc`` step that records a ``longform`` block added to an artifact
#: measured before runs recorded one (``raven_asr.backfill_longform``).
BACKFILL_STEP: Final[str] = "longform-backfill"

_SERVING_DIR: Final[Path] = Path(__file__).resolve().parent.parent / "serving"


class UndeclaredLongformError(LookupError):
    """A model whose adapter or recipe does not declare how it splits long audio."""


# ── the declarations the harness side owns ───────────────────────────────────

#: Clips longer than this go to the Modal app's ``transcribe_longform`` function
#: instead of ``transcribe`` (``raven_asr.adapters.modal_app`` routes on it).
MODAL_LONGFORM_THRESHOLD_S: Final[dict[str, float]] = {
    "modal-parakeet": 180.0,
    "modal-qwen3-asr": 180.0,
    "modal-voxtral-2507": 180.0,
    "modal-voxtral-2602": 180.0,
}

#: The chunk the streaming adapter feeds at real-time pace
#: (``raven_asr.adapters.assemblyai_realtime``).
STREAM_CHUNK_S: Final[float] = 0.1

_MODAL_SOURCE = "raven_asr/longform.py MODAL_LONGFORM_THRESHOLD_S"
_MODAL_NOT_HERE = (
    "The Modal app's source is not in this repository; what it does is stated by "
    "the adapter (raven_asr/adapters/modal_app.py)."
)


def _modal(label: str) -> dict[str, Any]:
    threshold = MODAL_LONGFORM_THRESHOLD_S[label]
    if label == "modal-parakeet":
        return _complete({
            "mode": "whole_clip",
            "note": (
                f"Clips up to {threshold:g} s go to the Modal app's transcribe, longer "
                "ones to transcribe_longform, which runs Parakeet with local attention "
                f"in one call: no clip is cut. {_MODAL_NOT_HERE}"
            ),
        }, source=_MODAL_SOURCE)
    return _complete({
        "mode": "split_above",
        "where": "server",
        "above_s": threshold,
        "boundary": "vad",
        "vad": "silero",
        "condition_on_previous_text": True,
        "note": (
            f"Clips up to {threshold:g} s go to the Modal app's transcribe whole; "
            "longer ones to transcribe_longform, which cuts at Silero-VAD boundaries "
            "and carries the decoder prefix and language=de from piece to piece. "
            f"Window length and overlap are not stated. {_MODAL_NOT_HERE}"
        ),
    }, source=_MODAL_SOURCE)


def _hosted(vendor: str) -> dict[str, Any]:
    return {
        "mode": "provider",
        "where": "provider",
        "note": (
            f"The harness uploads each clip whole in one request; how {vendor} "
            "handles long audio is not disclosed."
        ),
    }


#: Per adapter, for every adapter whose split is not a serving recipe's.
CLIENT_DECLARATIONS: Final[dict[str, dict[str, Any]]] = {
    "deepgram": _hosted("Deepgram"),
    "openai_whisper": _hosted("OpenAI"),
    "voxtral_mistral": _hosted("Mistral"),
    "xai": _hosted("xAI"),
    "assemblyai_realtime": {
        "mode": "stream",
        "where": "harness",
        "window_s": STREAM_CHUNK_S,
        "note": (
            f"The clip is fed over the vendor's WebSocket in {STREAM_CHUNK_S:g} s "
            "PCM16 chunks at real-time pace; the session's own turn detection "
            "decides where turns end, and the transcript is its final turns."
        ),
    },
}
_CLIENT_SOURCE = "raven_asr/longform.py CLIENT_DECLARATIONS"


def _recipe_module() -> Any:
    """``serving/recipe.py`` of this checkout (stdlib, imported the way
    ``raven_asr.stream`` does)."""
    serving = str(_SERVING_DIR)
    if serving not in sys.path:
        sys.path.insert(0, serving)
    import recipe

    return recipe


def _from_recipe(spec: Any) -> dict[str, Any]:
    recipe = _recipe_module()
    recipes = recipe.load_recipes()
    try:
        rid = recipe.resolve(spec.label, recipes)
    except recipe.RecipeError:
        try:
            rid = recipe.resolve(spec.model_id, recipes)
        except recipe.RecipeError:
            raise UndeclaredLongformError(
                f"{spec.label}: no serving recipe in serving/recipes.toml, so nothing "
                "declares how its server splits long audio; add one (its chunking "
                "table) before measuring the model"
            ) from None
    source = f'serving/recipes.toml [recipes."{rid}"].chunking'
    return from_table(recipes[rid]["chunking"], source=source)


def declared_for(spec: Any) -> dict[str, Any]:
    """The ``longform`` block of a model (a ``raven_asr.config.ModelSpec``).

    Raises :class:`UndeclaredLongformError` when nothing declares it — the
    runner calls this before the first request, so such a model never runs.
    """
    if spec.adapter == "vllm_openai":
        block = _from_recipe(spec)
    elif spec.adapter == "modal_app":
        if spec.label not in MODAL_LONGFORM_THRESHOLD_S:
            raise UndeclaredLongformError(
                f"{spec.label}: no entry in MODAL_LONGFORM_THRESHOLD_S "
                "(raven_asr/longform.py)"
            )
        block = _modal(spec.label)
    elif spec.adapter in CLIENT_DECLARATIONS:
        block = _complete(CLIENT_DECLARATIONS[spec.adapter], source=_CLIENT_SOURCE)
    else:
        raise UndeclaredLongformError(
            f"{spec.label}: adapter {spec.adapter!r} declares no long-audio handling; "
            "add it to CLIENT_DECLARATIONS in raven_asr/longform.py"
        )
    if problem := longform_problem(block):
        raise ValueError(f"{spec.label}: malformed long-audio declaration: {problem}")
    return block


# ── the block ────────────────────────────────────────────────────────────────


def _complete(table: Mapping[str, Any], *, source: str) -> dict[str, Any]:
    block = {key: None for key in LONGFORM_KEYS}
    block.update(table)
    block["source"] = source
    return block


def from_table(table: object, *, source: str) -> dict[str, Any]:
    """A full block from a declaration that leaves out what does not apply.

    TOML has no null, so a recipe's ``chunking`` table names only the keys that
    say something; every other key is null here. An unknown key is refused —
    a misspelt ``overlap`` would otherwise read as "no overlap".
    """
    if not isinstance(table, Mapping):
        raise TypeError(f"expected a table of {list(LONGFORM_KEYS[:-1])}, got {table!r}")
    unknown = sorted(set(table) - set(LONGFORM_KEYS[:-1]))
    if unknown:
        raise ValueError(f"unknown long-audio keys {unknown}")
    block = _complete(table, source=source)
    if problem := longform_problem(block):
        raise ValueError(problem)
    return block


def _positive(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def longform_problem(block: object) -> str:
    """Why ``block`` is not a well-formed ``longform`` block, or ``""``."""
    if not isinstance(block, dict) or set(block) != set(LONGFORM_KEYS):
        return f"longform: expected an object with keys {list(LONGFORM_KEYS)}"
    mode = block["mode"]
    if mode not in MODES:
        return f"longform.mode {mode!r} is not one of {sorted(MODES)}"
    for key in ("note", "source"):
        if not (isinstance(block[key], str) and block[key].strip()):
            return f"longform.{key} must be a non-empty string"
    where = block["where"]
    if where is not None and where not in WHERE:
        return f"longform.where {where!r} is not one of {sorted(WHERE)}"
    if mode in {"whole_clip", "unknown"}:
        set_keys = [k for k in ("where", *_CUT_KEYS) if block[k] is not None]
        if set_keys:
            return f"longform: a {mode} block cuts nothing, but sets {set_keys}"
        return ""
    if mode == "provider":
        if where != "provider":
            return "longform: a provider block is cut, if at all, by the provider"
        set_keys = [k for k in _CUT_KEYS if block[k] is not None]
        return f"longform: a provider block discloses no cut, but sets {set_keys}" if set_keys else ""
    if where is None:
        return f"longform.where: a {mode} block names who cuts"
    if mode == "stream" and not _positive(block["window_s"]):
        return "longform.window_s: a stream block names the chunk it feeds"
    for key in ("above_s", "window_s"):
        if block[key] is not None and not _positive(block[key]):
            return f"longform.{key} must be null or a positive number of seconds"
    overlap = block["overlap_s"]
    if overlap is not None and not (
        isinstance(overlap, (int, float)) and not isinstance(overlap, bool) and overlap >= 0
    ):
        return "longform.overlap_s must be null or a non-negative number of seconds"
    if block["boundary"] is not None and block["boundary"] not in BOUNDARIES:
        return f"longform.boundary {block['boundary']!r} is not one of {sorted(BOUNDARIES)}"
    vad = block["vad"]
    if vad is not None and not (isinstance(vad, str) and vad and block["boundary"] == "vad"):
        return "longform.vad names the VAD that places the cuts (boundary vad), or is null"
    cond = block["condition_on_previous_text"]
    if cond is not None and not isinstance(cond, bool):
        return "longform.condition_on_previous_text must be null, true or false"
    if block["pieces"] is not None and block["pieces"] not in PIECES:
        return f"longform.pieces {block['pieces']!r} is not one of {sorted(PIECES)}"
    return ""


def label(block: dict[str, Any]) -> str:
    """How a block reads in a published table: ``whole clip``, ``split > 30 s``,
    ``split > clip limit``, ``streamed in 0.1 s chunks``, ``hosted, undisclosed``,
    ``unknown``."""
    mode = block["mode"]
    if mode == "whole_clip":
        return "whole clip"
    if mode == "split_above":
        above = block["above_s"]
        return f"split > {above:g} s" if above is not None else "split > clip limit"
    if mode == "stream":
        return f"streamed in {block['window_s']:g} s chunks"
    if mode == "provider":
        return "hosted, undisclosed"
    return "unknown"


def summary_longform_problem(summary: object) -> str:
    """Why a WER ``summary.json`` does not say how its run split long audio, or ``""``.

    A run records the declaration it ran under and never ``unknown``. A
    summary measured before runs recorded one carries a backfilled block and a
    ``post_hoc`` step naming the evidence for it.
    """
    if not isinstance(summary, dict):
        return "summary.json is not an object"
    if "longform" not in summary:
        return "summary.json does not record how the run split long audio (longform)"
    if problem := longform_problem(summary["longform"]):
        return problem
    steps = summary.get("post_hoc") or []
    backfills = [s for s in steps if isinstance(s, dict) and s.get("step") == BACKFILL_STEP]
    for step in backfills:
        if not (isinstance(step.get("evidence"), str) and step["evidence"].strip()):
            return f"post_hoc {BACKFILL_STEP}: a backfill names its evidence"
    if summary["longform"]["mode"] == "unknown" and not backfills:
        return (
            "longform.mode unknown is only a backfill's answer; a run records the "
            "declaration it ran under"
        )
    return ""
