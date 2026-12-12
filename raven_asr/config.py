"""Registry of supported models, adapters, and the flozi-published reference numbers.

The reference numbers below come from `flozi00/asr-german-mixed-evals` datacard
(snapshot 2026-05-18). They serve as sanity-check anchors — a run that drifts
>15% from these on the same model+subset indicates a methodological bug, not a
new finding. See README.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

# Per-subset reference WER (%), from flozi-published table on
# https://huggingface.co/datasets/flozi00/asr-german-mixed-evals
# Subset keys match the `from` column values in the dataset.
FLOZI_REFERENCE_WER: Final[dict[str, dict[str, float]]] = {
    "primeline/whisper-large-v3-turbo-german": {
        "All": 2.62, "Tuda-De": 6.37, "multilingual_librispeech": 2.06, "common_voice_19_0": 3.22,
    },
    "nyrahealth/CrisperWhisper": {
        "All": 2.68, "Tuda-De": 5.17, "multilingual_librispeech": 2.85, "common_voice_19_0": 1.90,
    },
    "primeline/whisper-large-v3-german": {
        "All": 2.76, "Tuda-De": 7.78, "multilingual_librispeech": 2.12, "common_voice_19_0": 3.31,
    },
    "primeline/parakeet-primeline": {
        "All": 2.95, "Tuda-De": 4.11, "multilingual_librispeech": 2.60, "common_voice_19_0": 3.03,
    },
    "openai/whisper-large-v3": {
        "All": 3.28, "Tuda-De": 7.86, "multilingual_librispeech": 2.85, "common_voice_19_0": 3.46,
    },
    "nvidia/parakeet-tdt-0.6b-v3": {
        "All": 3.64, "Tuda-De": 7.05, "multilingual_librispeech": 2.95, "common_voice_19_0": 3.70,
    },
}

# Subset identifiers (match `from` column in flozi00/asr-german-mixed-evals).
# Per-subset licenses (committing the reference transcripts):
#   Tuda-De                  CC-BY-4.0  — ok to commit *with attribution* (see NOTICE)
#   common_voice_19_0        CC0        — ok to commit
#   multilingual_librispeech CC-BY-4.0  — ok to commit *with attribution* (see NOTICE)
FLOZI_SUBSETS: Final[tuple[str, ...]] = (
    "Tuda-De",
    "multilingual_librispeech",
    "common_voice_19_0",
)

# Public repo: only the flozi public subsets. Raven's private meeting corpus is
# Tier-3 (not portable) and lives only in the internal harness.
SUBSETS: Final[tuple[str, ...]] = FLOZI_SUBSETS

# The flozi dataset revision every german-mixed number is scored against. This
# is the `main` HEAD the 2026-07-30 artifacts were measured at: the repo's last
# commit (2026-01-06) predates that run, and the published per-subset counts
# (Tuda-De 414, MLS 3996, CV 5389) equal the row counts of this revision's 25
# data shards exactly (recounted 2026-09-19). Threaded through to the loader and
# recorded per result in summary.json / model-index.yaml.
FLOZI_DATASET_REVISION: Final[str] = "9c34cbcc0e75b841f6abc4d4e452eeb61dcab156"

DRIFT_TOLERANCE_PCT: Final[float] = 15.0

# Bootstrap settings for every published WER interval — mirrored from
# ``benchmark.config.yaml`` → ``wer.uncertainty`` and asserted equal by
# ``tests/test_metric_contract.py``. An interval is a published quantity, so its
# settings are contract, not a CLI default.
BOOTSTRAP_RESAMPLES: Final[int] = 10_000
BOOTSTRAP_SEED: Final[int] = 20260903
BOOTSTRAP_CONFIDENCE: Final[float] = 0.95

# The runaway rule published beside every WER — mirrored from
# ``benchmark.config.yaml`` → ``wer.runaway.length_ratio`` and asserted equal by
# ``tests/test_metric_contract.py``: an utterance whose hypothesis has more than
# this many times the reference's words (flozi-strict) ran away from the audio.
RUNAWAY_LENGTH_RATIO: Final[float] = 3.0

# Fewest utterances a dialect region needs before its WER/BLEU is printed as a
# number — mirrored from ``benchmark.config.yaml`` →
# ``dialect_region_breakdown.min_n`` and asserted equal by
# ``tests/test_metric_contract.py``. Below it the region shows its n and a note.
REGION_MIN_N: Final[int] = 30


@dataclass(frozen=True)
class WerDatasetSpec:
    """A public WER dataset + how its audio and references are obtained.

    Mirrors ``raven_diar.config.DiarDatasetSpec``. ``id`` is the key published in
    ``benchmark.config.yaml`` under ``datasets.wer[].id``; the contract test
    asserts the two lists match in both directions.
    """

    id: str
    loader: str              # loader module under raven_asr.datasets
    license: str
    source: str              # HF slug or upstream URL — the acquisition path
    revision: str | None     # HF revision hash — pin, never floating
    subsets: tuple[str, ...]  # subset selectors the harness accepts for this id
    # Durability of the acquisition path, per ADR-app-0054: "doi" (DOI or
    # institutional archive) > "hf" (versioned HF dataset at a pinned revision) >
    # "vendor" (vendor-hosted link — flagged, never silently relied on).
    durability: str
    # sha256 of the fetched archive, where the source IS a loose archive rather
    # than a content-addressed HF revision. None for every HF-backed entry, and
    # None where a corpus is several loose archives — then the per-artifact
    # manifest lives in the loader module (see raven_asr.datasets.xsid_audio
    # ARTIFACTS) because one field cannot hold six checksums.
    sha256: str | None = None
    # Read speech / one speaker / narrow domain corpora are PROBES, not
    # benchmarks. "low" is a publication constraint, not a footnote: such a row
    # never carries a winner mark. Mirrors the loader class attribute.
    representativeness: str = "medium"
    # False for a dialect probe. A mean spanning two dialect areas describes no
    # population, and a dialect row inside a general German average silently
    # moves that average. Enforced by tests/test_xsid_audio.py; there is no
    # cross-dataset aggregate in this repo today and this keeps it that way.
    eligible_for_aggregate: bool = True
    notes: str = ""
    # Which metric family scores this corpus. "wer" is the default and the only
    # one raven_eval_core implements today. "bleu+wer" marks a translation-shaped
    # corpus (dialect audio, Standard German reference) where WER alone punishes
    # a correct translation for not being a transliteration — declared here so
    # the corpus states its requirement rather than the scorer guessing.
    metric: str = "wer"


# The PUBLIC datasets the WER Tier-2 harness scores against. Audio is fetched by
# the harness from the source below; we never redistribute restricted audio, only
# per-utterance predictions/references land under artifacts/. See /NOTICE.
WER_DATASETS: Final[dict[str, WerDatasetSpec]] = {
    # The flozi-aligned reference corpus — three subsets in one repo, selected by
    # the `from` column. This is the dataset every published WER row in
    # BENCHMARKS.md was measured on.
    "german-mixed": WerDatasetSpec(
        id="german-mixed",
        loader="flozi_mixed_evals",
        license="Tuda-De CC-BY-4.0; MLS CC-BY-4.0; Common Voice CC0-1.0",
        source="flozi00/asr-german-mixed-evals",
        revision=FLOZI_DATASET_REVISION,
        subsets=FLOZI_SUBSETS,
        durability="hf",
        notes="single train split; subsets selected by the `from` column.",
    ),
    # avemio re-upload of the flozi00/asr-german-mixed TEST split — Common Voice
    # + MLS German interleaved in one split. Distinct from `german-mixed` above
    # (different repo, row order and references); it is the corpus the benchmark
    # page's "avemio" column is measured on, first N rows in split order.
    "avemio-german-mixed-test": WerDatasetSpec(
        id="avemio-german-mixed-test",
        loader="avemio_german_mixed_test",
        license="CC-BY-4.0 (strictest of Common Voice CC0 + MLS CC-BY-4.0; card carries no SPDX tag)",
        source="avemio/ASR-GERMAN-MIXED-TEST",
        # The repo's last commit (2025-01-07). The page's numbers were measured at
        # an unpinned HEAD that already was this commit, so pinning it claims
        # nothing the published rows do not carry.
        revision="17bcbc196567bca7eae3e94942588b5678fd748e",
        subsets=("avemio-german-mixed-test",),
        durability="hf",
        notes="single test split, no config; reference column `transkription`.",
    ),
    # FLEURS — read parallel sentences, the speech side of FLoRes.
    "fleurs": WerDatasetSpec(
        id="fleurs",
        loader="fleurs_de",
        license="CC-BY-4.0",
        source="google/fleurs",
        revision="70bb2e84b976b7e960aa89f1c648e09c59f894dd",
        subsets=("fleurs",),
        durability="hf",
        notes="config=de_de, split=test (~350 sentences); raw_transcription.",
    ),
    # MLS German — read audiobook speech (LibriVox), the register whisper-class
    # models are strongest on; the low-WER end of the German spread.
    "mls-de": WerDatasetSpec(
        id="mls-de",
        loader="mls_german",
        license="CC-BY-4.0",
        source="facebook/multilingual_librispeech",
        revision="2e83e61823b4c47dcbcb1980bb88601274127609",
        subsets=("mls-de",),
        durability="hf",
        notes="config=german (spelled out, not 'de'), split=test; `transcript`.",
    ),
    # VoxPopuli German — European-Parliament plenary speech. Spontaneous and
    # accented, so it anchors the hard end that read-speech corpora cannot.
    "voxpopuli-de": WerDatasetSpec(
        id="voxpopuli-de",
        loader="voxpopuli_de",
        license="CC0-1.0",
        source="facebook/voxpopuli",
        revision="42f01879c780b4a2e90ec0b4f616c2ece526e4f1",
        subsets=("voxpopuli-de",),
        durability="hf",
        notes="config=de, split=test; raw_text with normalized_text fallback.",
    ),
    # ── Swiss German dialect corpora ────────────────────────────────────────
    # Both are translation-shaped: Swiss German spoken, Standard German written.
    # Neither is acquired through datasets.load_dataset — they are loose files
    # behind a URL, so the pin is an explicit sha256 verified on every
    # acquisition (raven_asr/datasets/local_archive.py), per ADR-app-0054:
    # reproducibility is a property of the acquisition path, not of the licence.
    "spc-test": WerDatasetSpec(
        id="spc-test",
        loader="spc_test",
        # NOT a stated licence. The i4ds/SPC_test card carries no license tag at
        # all (Hub API cardData has no `license` key, checked 2026-09-03); MIT is
        # inherited from the upstream FHNW SPC publication. /NOTICE says so in
        # those words — do not shorten this to "MIT".
        license="MIT (inferred from upstream FHNW SPC; HF card carries no tag)",
        source="i4ds/SPC_test",
        # The Hub repo commit the shard digests were taken at. Changing this
        # without re-pinning the digests in spc_test.SHARDS is rejected by the
        # loader — a revision without matching digests verifies nothing.
        revision="48c389fb6b88c8e80f03273a677a422729183e06",
        subsets=("spc-test",),
        durability="hf",
        # Per-shard digests live next to the URLs they belong to, in
        # spc_test.SHARDS; a single field cannot carry two.
        sha256=None,
        metric="bleu+wer",
        # A dialect corpus never contributes to a cross-dataset or `overall`
        # average: a mean spanning dialect areas describes no population, and a
        # dialect row inside a general German average silently moves it.
        eligible_for_aggregate=False,
        notes=(
            "Bernese cantonal parliament, 3,332 test utterances. Two parquet "
            "shards fetched from the Hub resolve/<revision> endpoint and "
            "sha256-verified. FLAC payload is 48 kHz despite the card declaring "
            "a 16 kHz Audio() feature; the loader yields the true native rate."
        ),
    ),
    "fhnw-all-dialects": WerDatasetSpec(
        id="fhnw-all-dialects",
        loader="fhnw_all_dialects",
        license="MIT",  # verified verbatim against README.txt inside the archive
        source=(
            "https://www.dropbox.com/s/rfmjqkdjox7xstq/"
            "clickworker_collection_1.zip?dl=1"
        ),
        # No upstream revision exists to pin — a Dropbox share link has no
        # version history. That absence is the liability; the sha256 below is
        # what stands in for it.
        revision=None,
        subsets=("fhnw-all-dialects",),
        # "vendor" is the machine-readable form of an open action item: a
        # durable mirror (self-hosted, or a Zenodo deposit with a DOI) is
        # outstanding as of 2026-09-03. ADR-app-0054 decides that we keep
        # publishing the corpus meanwhile, verify the digest on every fetch, and
        # mark the number as no-longer-externally-reproducible only if the link
        # dies before the mirror exists.
        durability="vendor",
        sha256="7ca2492143b6d418ca42d6407f939ce8d2c53f66999e05906931ccefe6ff3148",
        metric="bleu+wer",
        # A dialect corpus never contributes to a cross-dataset or `overall`
        # average: a mean spanning dialect areas describes no population, and a
        # dialect row inside a general German average silently moves it.
        eligible_for_aggregate=False,
        notes=(
            "SwissText 2021 task 3, 5,750 utterances / 12.72 h across all Swiss "
            "dialect regions. public.tsv + clips.tar out of a checksum-verified "
            "zip; dialect region travels in the sample_id."
        ),
    ),
    # ── Dialect probe + control spur (flow.raven#5350) ────────────────────────
    # These two ids are a matched pair. The same person recorded both varieties
    # on the same sentences, so only the DELTA is a dialect statement; either id
    # alone is a number about one voice. Ship both or neither.
    "xsid-bar": WerDatasetSpec(
        id="xsid-bar",
        loader="xsid_audio",
        license="CC-BY-SA-4.0 + an authors' no-speech-synthesis condition (see /NOTICE)",
        source="https://zenodo.org/records/21605015",
        # Zenodo record VERSION — the pin a published number claims. Zenodo
        # versions are immutable, so this is as strong as an HF revision hash.
        revision="0.2",
        subsets=("xsid-bar",),
        durability="doi",
        sha256=None,  # six artifacts; manifest in raven_asr.datasets.xsid_audio.ARTIFACTS
        representativeness="low",
        eligible_for_aggregate=False,
        metric="bleu+wer",
        notes=(
            "Bavarian (rural Upper Bavaria) read speech, 500 test + 300 valid, "
            "scored against the parallel Standard German sentence — a "
            "translation-style task, so it is scored like the Swiss corpora "
            "rather than as dictation. DOI 10.5281/zenodo.21605015."
        ),
    ),
    "xsid-de-control": WerDatasetSpec(
        id="xsid-de-control",
        loader="xsid_audio",
        license="CC-BY-SA-4.0 + an authors' no-speech-synthesis condition (see /NOTICE)",
        source="https://zenodo.org/records/21605015",
        revision="0.2",
        subsets=("xsid-de-control",),
        durability="doi",
        sha256=None,
        representativeness="low",
        eligible_for_aggregate=False,
        notes=(
            "Standard German control: SAME speaker, SAME sentences, no dialect. "
            "Exists so xsid-bar has a factor rather than a voice. Plain "
            "dictation (metric_hint 'wer')."
        ),
    ),
}

# The dialect corpora, kept as an explicit set so the "never aggregate across
# dialects" rule is checkable rather than a convention. Two things must stay
# true and are asserted in tests/test_swiss_dialect_datasets.py:
#   * no dialect id is a `german-mixed` subset, so the "All" aggregation that
#     spans Tuda-De / MLS / Common Voice can never absorb one;
#   * each dialect id owns exactly one subset — its own — so a run against it
#     produces a per-corpus number and nothing wider. There is deliberately no
#     Swiss+Bavarian "Mundart" figure, and no dialect contribution to any
#     overall average: the varieties are different languages-in-practice and a
#     mean over them would describe no corpus that exists.
# Derived, never hand-maintained: two independently written lists of "which
# corpora are dialect corpora" is how one of them silently falls behind, and the
# failure is invisible — a forgotten id does not crash, it just quietly enters an
# average it does not belong in.
#
# In this repo the two concepts coincide: the only reason a dataset is barred
# from aggregates is that it is a dialect corpus. ``test_aggregate_exclusion_is_
# exactly_the_dialect_corpora`` pins that equivalence, so if a future dataset is
# ever excluded for a different reason, the split has to be made deliberately
# instead of happening by accident here.
DIALECT_DATASET_IDS: Final[frozenset[str]] = frozenset(
    dataset_id
    for dataset_id, spec in WER_DATASETS.items()
    if not spec.eligible_for_aggregate
)


def resolve_wer_dataset(selector: str) -> tuple[str, str]:
    """Map a ``--dataset`` argument onto ``(dataset_id, loader subset)``.

    Accepts either a dataset id from :data:`WER_DATASETS` or one of the
    ``german-mixed`` subset names (``Tuda-De``, …), which the CLI has taken since
    Etappe 4 and which must keep working. A bare dataset id selects that
    dataset's whole eval set (``"All"`` for the multi-subset corpus).
    """
    if selector in FLOZI_SUBSETS:
        return "german-mixed", selector
    spec = WER_DATASETS.get(selector)
    if spec is None:
        known = sorted({*WER_DATASETS, *FLOZI_SUBSETS})
        raise KeyError(f"unknown WER dataset {selector!r}; known: {', '.join(known)}")
    if len(spec.subsets) == 1:
        return spec.id, spec.subsets[0]
    return spec.id, "All"


@dataclass(frozen=True)
class ModelSpec:
    """Identifies a model + its adapter binding for the runner."""

    model_id: str
    adapter: str  # adapter module name under raven_asr.adapters
    label: str  # short identifier used in result directory names
    # Endpoint env-var *names* (never values): only the names live in this
    # public repo, the URLs/keys stay in the operator's env. Required for the
    # self-hosted ``vllm_openai`` adapter; hosted adapters fall back to their own
    # key name when None.
    base_url_env: str | None = None
    api_key_env: str | None = None
    # What the client can attest about the weights it measured, recorded as
    # ``model_revision`` in summary.json. For a hosted API that is the versioned
    # model name the request pins; a floating alias ("-latest") is not one. For a
    # self-hosted endpoint the client cannot see which weights are loaded, so it
    # stays None rather than asserting a pin nobody checked.
    revision: str | None = None
    # How the server wraps the transcript, when it does (raven_asr.output_formats).
    # None: the response text is the transcript. Otherwise the adapter parses it,
    # ``prediction`` holds the spoken text and ``raw_prediction`` the server's.
    output_format: str | None = None


# ── Self-hosted endpoints ────────────────────────────────────────────────────
# Every self-hosted model is reached through one of two OpenAI-compatible server
# types, each named by ONE env var holding its base URL (including ``/v1``). The
# server type is a property of the model — NeMo checkpoints run on the NeMo-style
# server, everything else on vLLM (or a shim in front of it) — so it is fixed
# here, and an operator only has to say where the two servers are.
NEMO_BENCH_URL_ENV: Final[str] = "NEMO_BENCH_URL"
VLLM_BENCH_URL_ENV: Final[str] = "VLLM_BENCH_URL"
#: Optional Bearer token, shared by both server types.
BENCH_STT_API_KEY_ENV: Final[str] = "BENCH_STT_API_KEY"

#: HF repo id -> result-directory label, for models on the NeMo-style server.
#: The id is also what the request posts as ``model`` and what the server must
#: echo back as ``x_raven.model``. Labels of models with published artifacts
#: (``primeline-parakeet``) are part of those artifacts' paths and stay as they are.
NEMO_SERVED_MODELS: Final[dict[str, str]] = {
    "nvidia/parakeet-tdt-0.6b-v3": "nvidia-parakeet-tdt-0.6b-v3",
    "nvidia/canary-1b-v2": "nvidia-canary-1b-v2",
    # library_name "nemo" on the HF card: NeMo server despite "streaming".
    "nvidia/nemotron-3.5-asr-streaming-0.6b": "nvidia-nemotron-3.5-asr-streaming-0.6b",
    "primeline/parakeet-primeline": "primeline-parakeet",
    "nvidia/nemotron-labs-unified-asr-0.6b": "nvidia-nemotron-labs-unified-asr-0.6b",
}
#: HF repo id -> result-directory label, for models on the vLLM server.
VLLM_SERVED_MODELS: Final[dict[str, str]] = {
    "ibm-granite/granite-speech-4.1-2b-plus": "granite-speech-4.1-2b-plus",
    "CohereLabs/cohere-transcribe-03-2026": "cohere-transcribe-03-2026",
    # Served by its own vLLM pin (serving/vllm-cohere2), the only recipe that is.
    "CohereLabs/cohere-transcribe-2.0-vllm": "cohere-transcribe-2.0",
    "microsoft/Phi-4-multimodal-instruct": "phi-4-multimodal",
    "OpenMOSS-Team/MOSS-Transcribe-Diarize": "moss-transcribe-diarize",
    "moonshine-ai/moonshine-streaming-small-de": "moonshine-streaming-small-de",
    "Qwen/Qwen3-ASR-1.7B": "qwen3-asr-1.7b",
    "mistralai/Voxtral-Mini-3B-2507": "voxtral-mini-3b-2507",
    "primeline/whisper-large-v3-german": "primeline-whisper-large-v3-german",
    "primeline/whisper-large-v3-turbo-german": "primeline-whisper-large-v3-turbo-german",
    "openai/whisper-large-v3": "openai-whisper-large-v3",
    "openai/whisper-large-v3-turbo": "openai-whisper-large-v3-turbo",
    "ibm-granite/granite-speech-5.0-2b": "granite-speech-5.0-2b",
    "ibm-granite/granite-speech-5.0-470m-turboctc": "granite-speech-5.0-470m-turboctc",
    "mistralai/Voxtral-Mini-4B-Realtime-2602": "voxtral-mini-4b-realtime-2602",
    "microsoft/VibeVoice-ASR-HF": "vibevoice-asr",
    # Split over two cards (precision.tensor_parallel = 2), quantized, with its
    # bf16 control (CPU offload, FLEURS-de only).
    "RedHatAI/Voxtral-Small-24B-2507-FP8-dynamic": "voxtral-small-24b-2507-fp8",
    "mistralai/Voxtral-Small-24B-2507": "voxtral-small-24b-2507-bf16-control",
    # The same, our own int8 weight-only build (serving/quantize/) and NVIDIA's
    # bf16 release as its control; both through NeMo Speech's vLLM plugin.
    "PhilflowIO/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-W8A16": "nemotron-3.5-transcribe-30b-a4b-w8a16",
    "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B": "nemotron-3.5-transcribe-30b-a4b-bf16-control",
}


#: HF repo id -> output format, for the models whose server answers with more
#: than the transcript (raven_asr.output_formats). MOSS interleaves timestamps
#: and speaker tags with the words; scored raw, each one is an inserted word.
#: VibeVoice-ASR answers with a JSON list of timed speaker turns.
OUTPUT_FORMATS: Final[dict[str, str]] = {
    "OpenMOSS-Team/MOSS-Transcribe-Diarize": "moss-timed-speakers",
    # The two prompt-conditioned Nemotron transducers (serving/nemo/server.py
    # forces both to "de-DE"); both write a locale tag after each sentence.
    "nvidia/nemotron-3.5-asr-streaming-0.6b": "nemotron-locale-tags",
    "nvidia/nemotron-labs-unified-asr-0.6b": "nemotron-locale-tags",
    "microsoft/VibeVoice-ASR-HF": "vibevoice-json",
}


def _self_hosted(model_id: str, label: str, url_env: str) -> ModelSpec:
    return ModelSpec(
        model_id=model_id,
        adapter="vllm_openai",
        label=label,
        base_url_env=url_env,
        api_key_env=BENCH_STT_API_KEY_ENV,
        output_format=OUTPUT_FORMATS.get(model_id),
    )


#: The 24 self-hosted models, keyed by HF repo id. Of these, only the models in
#: FLOZI_REFERENCE_WER carry a flozi-published anchor; the others deliberately
#: have none (no published number on that dataset to sanity-check against).
SELF_HOSTED_MODELS: Final[dict[str, ModelSpec]] = {
    **{m: _self_hosted(m, lbl, NEMO_BENCH_URL_ENV) for m, lbl in NEMO_SERVED_MODELS.items()},
    **{m: _self_hosted(m, lbl, VLLM_BENCH_URL_ENV) for m, lbl in VLLM_SERVED_MODELS.items()},
}


KNOWN_MODELS: Final[dict[str, ModelSpec]] = {
    **SELF_HOSTED_MODELS,
    "voxtral-mini-latest": ModelSpec(
        model_id="voxtral-mini-latest",
        adapter="voxtral_mistral",
        label="voxtral-mini",
    ),
    "deepgram-nova-2": ModelSpec(
        model_id="nova-2",
        adapter="deepgram",
        label="deepgram-nova-2",
    ),
    "openai-whisper-1": ModelSpec(
        model_id="whisper-1",
        adapter="openai_whisper",
        label="openai-whisper-1",
    ),
    # xAI Grok Voice Transcribe — hosted, us-east-1, USD 0.10 per audio hour on
    # the REST endpoint (docs.x.ai/developers/models/speech-to-text, 2026-09-18).
    "xai/grok-voice-transcribe-2.0": ModelSpec(
        model_id="grok-voice-transcribe-2.0",
        adapter="xai",
        label="xai-grok-voice-transcribe-2.0",
        api_key_env="XAI_API_KEY",
        revision="grok-voice-transcribe-2.0",
    ),
    # The predecessor, and xAI's default when `model` is omitted — measured on the
    # same samples so the generation step is a number, not a release note.
    "xai/grok-voice-transcribe-1.0": ModelSpec(
        model_id="grok-voice-transcribe-1.0",
        adapter="xai",
        label="xai-grok-voice-transcribe-1.0",
        api_key_env="XAI_API_KEY",
        revision="grok-voice-transcribe-1.0",
    ),
    # AssemblyAI Universal-3.6 Pro Realtime — hosted streaming over the v3
    # WebSocket, fed at real-time pace; USD 0.45 per audio hour (assemblyai.com
    # blog, 2026-09-29). The only streaming model in this table: its latency_s is
    # finalisation latency, not request wall-clock (see the adapter docstring).
    "assemblyai/universal-3-6-pro-realtime": ModelSpec(
        model_id="universal-3-6-pro",
        adapter="assemblyai_realtime",
        label="assemblyai-universal-3-6-pro-realtime",
        api_key_env="ASSEMBLYAI_API_KEY",
        revision="universal-3-6-pro",
    ),
    # Modal-hosted STT apps. Each must expose a parameterized
    # `transcribe(audio_bytes, sr)` function.
    "modal/parakeet": ModelSpec(
        model_id="primeline/parakeet-primeline",
        adapter="modal_app",
        label="modal-parakeet",
    ),
    "modal/qwen3-asr": ModelSpec(
        model_id="Qwen/Qwen3-ASR-1.7B",
        adapter="modal_app",
        label="modal-qwen3-asr",
    ),
    "modal/voxtral-2507": ModelSpec(
        model_id="mistralai/Voxtral-Mini-3B-2507",
        adapter="modal_app",
        label="modal-voxtral-2507",
    ),
    "modal/voxtral-2602": ModelSpec(
        model_id="mistralai/Voxtral-Mini-3B-2602",
        adapter="modal_app",
        label="modal-voxtral-2602",
    ),
}

# Modal App name lookup keyed by ModelSpec.label.
# Mirrors the `modal.App("…")` names in the internal STT-bench Modal deployment.
MODAL_APP_NAMES: Final[dict[str, str]] = {
    "modal-parakeet": "raven-stt-parakeet",
    "modal-qwen3-asr": "raven-stt-qwen3-asr",
    "modal-voxtral-2507": "raven-stt-voxtral",
    "modal-voxtral-2602": "raven-stt-voxtral-2602",
}
