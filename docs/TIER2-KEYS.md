# Tier-2 reproduce — keys & GPU (the price of a full re-run)

Tier-1 (`make verify`) needs nothing. Tier-2 (`make reproduce`) actually runs a
model over public audio, so it needs that model's credentials or GPU. This is
the honest cost of a from-raw-audio reproduction — documented here, not hidden.

## Install

```bash
make install                      # installs the `asr` extra (datasets, soundfile, …)
# for the Modal-hosted models additionally:
uv sync --extra dev --extra asr --extra modal
```

## Datasets (no key)

### No system FFmpeg needed on this lane

The WER loaders decode audio with **soundfile**, not `torchcodec`. That is a
deliberate constraint, not an accident: `datasets` 5.x decodes an `Audio()`
feature through `torchcodec`, which `dlopen`s the FFmpeg `libav*` shared objects
at runtime — the same trap `TIER2-DER-KEYS.md` documents for the pyannote lane.
Requiring a system FFmpeg build to run `make reproduce METRIC=wer` would be a
much steeper entry price than this lane needs, so the loaders switch decoding off
(`Audio(decode=False)`) and decode the raw bytes themselves. A side benefit: they
observe the file's **true** sample rate instead of the one the dataset card
declares, and dataset cards are wrong about this often enough to matter.

Public HF dataset `flozi00/asr-german-mixed-evals`, subsets `Tuda-De`,
`multilingual_librispeech`, `common_voice_19_0`, plus avemio, FLEURS, MLS and
VoxPopuli German, each pinned to a revision in `raven_asr.config.WER_DATASETS`
(for german-mixed `FLOZI_DATASET_REVISION`, the revision the published rows were
measured at); `--dataset-revision <hash>` overrides it, and the revision a run
actually read is recorded per result in `summary.json`.

### Local copies instead of streaming

A run reads its dataset from a **local copy** of exactly the split's files at the
pinned revision, and fetches them on first use. Hub streaming is opt-in
(`--streaming`): it saves the download for a quick `--limit` smoke run, but it
times out on long jobs, so a full run should never depend on it. Fetch ahead of
an unattended run:

```bash
python -m raven_asr.prefetch --dataset all        # or one id; make prefetch DATASET=all
```

| Env var | Moves | Default |
|---|---|---|
| `HF_HOME` (or `HF_HUB_CACHE`) | HF-hosted corpora: german-mixed, avemio, fleurs, mls-de, voxpopuli-de | `~/.cache/huggingface` |
| `RAVEN_EVAL_CACHE_DIR` | archive-backed corpora (spc-test, fhnw-all-dialects, xsid-*) under `<dir>/corpora` | `~/.cache/raven.eval` |

More specific overrides still win over `RAVEN_EVAL_CACHE_DIR`:
`RAVEN_EVAL_CORPORA_DIR` / `BENCH_CORPORA_DIR` (all archive corpora),
`SWISS_CORPORA_DIR`, `XSID_CORPORA_DIR`.

`summary.json` also carries the run manifest: the commit and dirty flag of this
checkout, the `uv.lock` hash, library versions, a hash of the resolved config and
the command line (`CHANGELOG.md`, "summary.json schema versions"). It holds no
environment variable's value: no key and no endpoint URL is written to it.

## Per-adapter requirements

| Model key (`MODEL=`)                 | Adapter          | Needs |
|--------------------------------------|------------------|-------|
| `modal/parakeet`, `modal/qwen3-asr`, `modal/voxtral-2507`, `modal/voxtral-2602` | `modal_app` | Modal token (`modal token set …`) + the app deployed on your Modal account (GPU runs there). App names in `raven_asr.config.MODAL_APP_NAMES`. |
| `openai-whisper-1`                   | `openai_whisper` | `OPENAI_API_KEY` |
| `deepgram-nova-2`                    | `deepgram`       | `DEEPGRAM_API_KEY` |
| `voxtral-mini-latest`                | `voxtral_mistral`| `MISTRAL_API_KEY` |
| `xai/grok-voice-transcribe-2.0`, `xai/grok-voice-transcribe-1.0` | `xai`            | `XAI_API_KEY` (hosted, us-east-1, **billed per hour of audio**) |
| `assemblyai/universal-3-6-pro-realtime` | `assemblyai_realtime` | `ASSEMBLYAI_API_KEY` (hosted streaming, **billed per hour of audio**, 0.45 $/h; clips are fed at real-time pace, so a run takes audio length ÷ concurrency) |
| Self-hosted, NeMo-style server: `nvidia/parakeet-tdt-0.6b-v3`, `nvidia/canary-1b-v2`, `nvidia/nemotron-3.5-asr-streaming-0.6b`, `primeline/parakeet-primeline`, `nvidia/nemotron-labs-unified-asr-0.6b` | `vllm_openai` | an OpenAI-compatible ASR server (self-host GPU); base URL including `/v1` in `NEMO_BENCH_URL` |
| Self-hosted, vLLM server (or a shim in front of one): `ibm-granite/granite-speech-4.1-2b-plus`, `CohereLabs/cohere-transcribe-03-2026`, `CohereLabs/cohere-transcribe-2.0-vllm`, `microsoft/Phi-4-multimodal-instruct`, `OpenMOSS-Team/MOSS-Transcribe-Diarize`, `moonshine-ai/moonshine-streaming-small-de`, `Qwen/Qwen3-ASR-1.7B`, `mistralai/Voxtral-Mini-3B-2507`, `primeline/whisper-large-v3-german`, `primeline/whisper-large-v3-turbo-german`, `openai/whisper-large-v3`, `openai/whisper-large-v3-turbo`, `ibm-granite/granite-speech-5.0-2b`, `ibm-granite/granite-speech-5.0-470m-turboctc`, `mistralai/Voxtral-Mini-4B-Realtime-2602`, `microsoft/VibeVoice-ASR-HF` | `vllm_openai` | an OpenAI-compatible ASR server (self-host GPU); base URL including `/v1` in `VLLM_BENCH_URL` |

Both self-hosted server types share an optional Bearer token in
`BENCH_STT_API_KEY`. `MODEL=` is the HF repo id; it is what the request posts as
`model` (multipart `POST {base}/audio/transcriptions` with `model`,
`language=de` and a 16 kHz mono WAV — the adapter resamples). If the server's JSON
answer carries `x_raven.model` and it names another model, the run **aborts**
(`reproduce` exit 3) instead of recording that model's transcripts under this
one's name; a server that sends no `x_raven.model` is warned about once and
trusted.

## Serving self-hosted models

The 14 self-hosted rows were served with the recipe in `serving/`, and you can
stand up the same servers from it. Every model has one declarative recipe in
`serving/recipes.toml` (engine, precision, context length, batching defaults,
memory budget, how long audio is chunked, and why); `serving/launch.py` turns a
recipe into the server process. Every recipe pins the Hugging Face commit it
loads (`revision`): a publisher can re-upload under the same repo id, and an
unpinned recipe would then serve other weights than the rows were measured
with. NeMo's `ASRModel.from_pretrained` takes no revision, so a NeMo recipe names
its `.nemo` file instead; the launcher downloads that file at the pin and the
server restores exactly it. Engines are pinned in
`serving/vllm/requirements.txt` (vLLM, FlashInfer with its prebuilt cubins and
JIT kernels for CUDA 13.0, transformers, librosa) and `serving/nemo/requirements.txt` (NeMo). Neither
is part of this repo's own install: each gets its own environment on the GPU host.
Every vLLM model runs on the same engine, the newest vLLM release when it was
pinned; the pin is there so a row can name what served it, and a bump is followed
by re-measuring every vLLM model. vLLM 0.33.0's CUDA 13.0 wheels need an NVIDIA
driver >= 580.

```bash
# once per engine (Python 3.12; see the header of each requirements file)
uv venv --python 3.12 /opt/raven-serving/vllm
uv pip install --python /opt/raven-serving/vllm/bin/python -r serving/vllm/requirements.txt
uv venv --python 3.12 /opt/raven-serving/nemo
uv pip install --python /opt/raven-serving/nemo/bin/python "numba==0.68.1"
uv pip install --python /opt/raven-serving/nemo/bin/python -r serving/nemo/requirements.txt

# a NeMo model: the server speaks the harness's protocol itself
CUDA_VISIBLE_DEVICES=0 RAVEN_SERVE_PORT=8001 \
  /opt/raven-serving/nemo/bin/python serving/launch.py nvidia/canary-1b-v2
export NEMO_BENCH_URL=http://127.0.0.1:8001/v1

# a vLLM (or transformers) model: the engine, plus the shim the harness talks to
CUDA_VISIBLE_DEVICES=0 RAVEN_SERVE_PORT=8000 RAVEN_SERVE_MAX_NUM_SEQS=16 \
  /opt/raven-serving/vllm/bin/python serving/launch.py Qwen/Qwen3-ASR-1.7B &
SHIM_PORT=8002 SHIM_UPSTREAM=http://127.0.0.1:8000 RAVEN_SERVE_MAX_NUM_SEQS=16 \
  /opt/raven-serving/vllm/bin/python serving/vllm/shim.py &
export VLLM_BENCH_URL=http://127.0.0.1:8002/v1
```

One recipe pins its own engine: Cohere Transcribe 2
(`CohereLabs/cohere-transcribe-2.0-vllm`) is served by no vLLM release yet, so its
recipe names `serving_env = "vllm-cohere2"` and runs in a third environment built
from `serving/vllm-cohere2/requirements.txt` (a vLLM main-branch wheel, pinned by
commit and hash). `python serving/launch.py <model> --env` names the environment
a recipe needs; the launcher refuses to start a vLLM recipe under an interpreter
whose installed vLLM is not the one that environment pins.

```bash
uv venv --python 3.12 /opt/raven-serving/vllm-cohere2
uv pip install --python /opt/raven-serving/vllm-cohere2/bin/python -r serving/vllm-cohere2/requirements.txt
# engine and shim both from that venv
CUDA_VISIBLE_DEVICES=0 RAVEN_SERVE_PORT=8000 \
  /opt/raven-serving/vllm-cohere2/bin/python serving/launch.py CohereLabs/cohere-transcribe-2.0-vllm &
SHIM_PORT=8002 SHIM_UPSTREAM=http://127.0.0.1:8000 \
  /opt/raven-serving/vllm-cohere2/bin/python serving/vllm/shim.py &
```

`python serving/launch.py <model> --print` shows the exact command without
starting anything. The launcher wants exactly as many GPUs in
`CUDA_VISIBLE_DEVICES` as the recipe's `precision.tensor_parallel` (one for
every recipe so far);
`RAVEN_SERVE_HOST`, `RAVEN_SERVE_PORT`, `RAVEN_SERVE_GPU_MEM` and
`RAVEN_SERVE_MAX_NUM_SEQS` override the host-dependent values, and
`RAVEN_SERVE_MIN_FREE_GB` makes it refuse a download that would fill the disk.
The recipes' memory defaults were sized on a 24 GB card shared with other
work; on an empty card give vLLM more.

**What a run records.** Every answer of these servers names its setup in
`x_raven`: `engine` (`vllm 0.33.0`, `nemo 3.1.0… (torch …)`), `recipe` (`id` and
a SHA-256 over that model's recipe and every file that executes it) and
`batching` (NeMo `max_batch` / `wait_ms` / `max_audio_s`, vLLM `max_num_seqs`),
`decoding` and `precision`.
The harness pins the first answer's block, writes it into every throughput pass
and into each `summary.json` result row as `serving`, and **aborts** (exit 3,
nothing recorded) when a later answer names a different one: a score over
transcripts from two setups describes neither. Before reusing any recorded rows
of a subset, the harness sends one second of silence to learn the live block
and compares it with the one the subset's passes recorded; on a difference the
rows are moved aside and the subset is measured again (next section). A server that reports no block yields `serving: null` and one
warning; one that names its recipe but not its precision runs serving code from
before precision was reported and is refused (exit 3). Hosted APIs always record
`null`.

**Precision.** Every recipe declares it, and validation refuses a recipe that
leaves any of it out:

| field | meaning | e.g. |
|---|---|---|
| `weights` | format the weights are held in while serving | `fp32`, `bf16`, `fp16`, `fp8-e4m3`, `int8`, `int4` |
| `activations` | format the computation runs in (vLLM: `--dtype`) | `bf16` |
| `scheme` | `none` for plain floating point, else the quantization scheme | `none`, `fp8-w8a16-marlin`, `int8-w8a16-marlin` |
| `checkpoint` | where the served weights come from, and the format it stores: `{source = "published", dtype}` (the repo at `revision`), `{source = "vendor", repo, revision, dtype}` (a quantized build by the model's own vendor), `{source = "third-party", repo, revision, dtype}` (a quantized build by someone else, e.g. RedHatAI), `{source = "self", recipe, dtype}` (the script or recipe that made it) | `{source = "published", dtype = "bf16"}` |
| `tensor_parallel` | GPUs one model instance is split over | `1`, `2` |
| `control` | only on a control run: the id of the quantized recipe it is the unquantized control of | `"voxtral-small-24b-2507-fp8"` |

The launcher starts vLLM with `--dtype` and `--tensor-parallel-size` from this
table (a recipe's `args` may not set them) and, for a quantized scheme, with the
environment and flags that make vLLM run the kernels the scheme names
(`serving/recipe.py`, `VLLM_SCHEMES`: `fp8-w8a16-marlin` disables the Humming
kernel vLLM 0.33.0 would otherwise pick first on an RTX 3090; `int8-w8a16-marlin`
disables Humming for the dense linears and passes `--moe-backend marlin` for the
experts, a flag a recipe's `args` may then not set); the NeMo server and the transformers
stand-in check the loaded parameters against `weights` and refuse to serve on a
mismatch. A recipe whose `weights` differ from `checkpoint.dtype` serves a cast;
no current recipe does (`primeline-whisper-large-v3-german` served its bf16
checkpoint in fp16 until #82, and those rows say so). A quantized row is published next to its control: the same model in
bf16 (with CPU offload where it does not fit), measured on FLEURS-de, and the
paired WER difference between the two. The control's recipe names the quantized
one in `precision.control`, and its table label ends in `control`.

**Reproducible to a tolerance, not bit-exact.** The servers batch concurrent
requests, and a batched forward pass can differ from a single-clip pass in the
last bits — enough to flip a character now and then. Measured on FLEURS with
Parakeet-TDT-0.6B-v3: 2 of 862 utterances changed by one character, WER
unchanged, CER +0.0008 pp. A re-run with the same recipe reproduces a
self-hosted row to that tolerance; a re-run with a different recipe hash, engine,
batching or precision is a different measurement.

The `*_URL` / `*_API_KEY` variables name **your** endpoints — this repo never
ships URLs or key values, only the env-var names the runner reads.

DER adapters keep their own key table in `docs/TIER2-DER-KEYS.md`; the
key-bearing ones there (`assemblyai-universal-3-5-pro`, `deepgram-nova-3`) are
hosted and **billed per hour of audio**. `ASSEMBLYAI_API_KEY` serves both the
DER lane and the streaming WER lane above. Same rule: names
here, values only in your environment.

Set the key in your environment before `make reproduce`. Missing-key failures
surface per-utterance in the runner log.

## Long and unattended runs

```bash
make reproduce METRIC=wer DATASET=avemio-german-mixed-test MODEL=Qwen/Qwen3-ASR-1.7B CONCURRENCY=16
# = python -m raven_asr.reproduce --metric wer --dataset <id> --model <id> --concurrency 16 --out results/reproduce
```

- `--concurrency N` (`CONCURRENCY=N`) is the number of requests in flight; the
  default is the adapter's own. Samples are pulled from the dataset only as fast
  as requests complete, and the parquet splits are read a few rows at a time, so
  memory does not grow with the size of the split: about 0.3 GiB of client memory
  on the full avemio set, which a whole-split read took to 3.8 GiB (#151).
- **Resume per utterance.** Each transcript is appended to
  `predictions_<subset>.jsonl` as it arrives. Run the same command again after an
  abort and only the utterances without a transcript (failed ones included) are
  requested; at the end the file is rewritten to one line per utterance, and the
  scores equal those of an uninterrupted run. A finished subset is marked by
  `.done_<subset>.json` and skipped. Both are reused only when the subset's own
  recorded conditions match this run: the run manifest in
  `.conditions_<subset>.json` (commit, `uv.lock`, platform, libraries, config)
  and, for a self-hosted model, the serving block its throughput passes recorded
  (engine, recipe id + hash, batching, decoding, precision). Otherwise —
  complete or half done alike — the subset's files are moved, never deleted, to
  a sibling directory `<results-dir>.superseded-<UTC timestamp>/` (with a
  `superseded.jsonl` naming the reason; the warning in the log names it too),
  and the subset is measured again. Rows from before per-subset manifests carry
  no `.conditions_` file and are therefore measured again once.
- **Exit status of `reproduce`:** `0` every utterance succeeded and the done
  marker exists · `1` incomplete (some requests failed) — run it again · `3` the
  endpoint serves a different model. On SIGTERM the run first records its
  partial pass (below), then dies by SIGTERM exactly as before.
- **Throughput is recorded per pass.** Each invocation's work on a subset is one
  line in `throughput_<subset>.jsonl`: wall time from its first request,
  requests, successes, seconds of audio transcribed, concurrency, adapter, and
  `interrupted` when it was cut short. Set `RAVEN_EVAL_HARDWARE="1x RTX 3090
  24GB"` (free text) to label the hardware; nothing is auto-detected, so an
  unset label is `null`.
- `MODEL_REV=` is DER-only. A WER model's revision is fixed in the registry: the
  versioned name of a hosted model, and none for a self-hosted endpoint, whose
  loaded weights a client cannot attest.

## Latency and throughput are NOT Tier-2 numbers

`predictions_*.jsonl` records a `latency_s` per utterance, and every
`summary.json` result carries a `throughput` block (`rtfx`, `total_audio_s`,
`total_wall_s`, `utterances_per_s`, `concurrency`, `hardware`, `comparable`, the
`passes` it adds up). Both depend on your hardware, concurrency, region and
network — they are **not** portable. Treat them as Tier-3 transparency (a
measurement of one run, published with its conditions), never as a reproduced
number. Only WER/CER cross the Tier-2 line as reproducible; `make verify` holds
the throughput block to its own arithmetic and nothing more.

## From run to committed proof

```bash
make reproduce METRIC=wer DATASET=common_voice_19_0 MODEL=modal/parakeet
make promote   RESULTS=results/reproduce/modal-parakeet RUN=$(date +%F)
make verify     # re-scores the promoted predictions with no GPU
```
