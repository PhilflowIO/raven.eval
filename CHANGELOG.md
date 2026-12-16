# Changelog

Changes to the **measurement protocol** — what a published number means: metric
definitions, normalization, aggregation, uncertainty, datasets and their pins, and
the checks that hold a number to its artifact. New rows measured under an
unchanged protocol are not listed; `BENCHMARKS.md` carries them.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). A
release is a `results-YYYY-MM-DD` tag on a published result round (see README,
"Citing a result"). Everything before the first tag is dated by commit and
untagged, so it has no fixed version to cite.

## `summary.json` schema versions

A Tier-2 run's `summary.json` carries a `schema_version`. `make verify` fails on
a summary whose version is not listed here, rather than re-scoring a format it
would have to guess at (`raven_eval_core/run_manifest.py`).

| Version | Shape |
|---|---|
| 1 | Every summary written before the field existed, identified by `schema_version` being **absent**. Model and dataset revisions, coverage counters, results. Committed artifacts in this format stay as they are: a manifest back-filled later would describe an environment nobody recorded. |
| 2 | Adds `schema_version: 2` and `run_manifest`: `git` (`sha`, `dirty`), `uv_lock_sha256`, `python`, `platform`, `libraries` (name → installed version, `null` if not installed), `gpu` (`null` when inference ran on someone else's hardware — a hosted API or a remote endpoint), `config_sha256` (the resolved config: scoring contract plus the run's pins and settings), `argv`. Never an environment variable's value or an endpoint URL. |

## [Unreleased]

### Added
- **Every WER run records how it split long audio** (#158). The same model
  scored on two serving setups can differ because one cuts long clips and the
  other does not, and until now nothing said which. A WER `summary.json` now
  carries `longform`: `mode` (`whole_clip`, `split_above`, `stream`,
  `provider`, or `unknown` for a backfill that could not tell), who cuts
  (`where`), above which length (`above_s`), the piece length and overlap, how
  a cut is placed (`boundary`, `vad`), whether a piece is decoded with the text
  of the one before, whether pieces are batched, the declaration in words and
  where it is declared (`raven_asr/longform.py`). A self-hosted model declares
  it in its serving recipe (`serving/recipes.toml` `chunking`, now a table
  instead of a sentence, so every recipe hash changes once); a Modal app, a
  hosted API and the streaming adapter in `raven_asr/longform.py`, from which
  the Modal adapter takes its routing threshold and the streaming adapter its
  chunk. The declaration is part of the hashed run config, a model without one
  does not start, and `make verify` fails a WER summary without the block.
  Committed artifacts carry a backfilled block and a `post_hoc` step
  (`longform-backfill`) naming the evidence; no score changes.
- **A recipe can pin its own engine** (#149). Until now every vLLM row answered
  to one engine (`serving/vllm/requirements.txt`, vLLM 0.33.0). A model that no
  pinned vLLM release can serve now names its own serving environment
  (`serving_env`, `serving/vllm-<name>/requirements.txt`); its rows report that
  engine in `x_raven.engine`, its recipe hash covers that environment's pins, and
  `launch.py` refuses to start a vLLM recipe under an interpreter whose vLLM is
  not the one its environment pins. Every other row stays on the shared pin. The
  first such recipe is `cohere-transcribe-2.0` (vLLM main at 3f413d24,
  vllm-project/vllm#73094). Recipes can also fix `decoding.transcript_mode`,
  which the shim then sends with every request.
- **Live-streaming capacity** (#107): `python -m raven_asr.stream` opens N live
  sessions at once (N = 1, 2, 4, …, 128) against one server, each playing
  utterances of a seeded FLEURS + avemio pool in real time in the model's own
  chunk size, and records per step the time to first partial, the final latency
  (end of audio to final transcript) at p50/p95/p99, errors and drops, GPU
  utilization and memory, and the streaming WER of the played utterances under
  the offline strict-de lens next to the offline WER of the same utterances. It
  stops one step after the first step whose p95 final latency exceeds the
  threshold (1.0 s by default) or that saw an error. Streaming recipes
  (`serving/streaming.toml`) sit on the offline recipes' weights and precision
  and add each model's documented streaming mode at one latency class (~0.5 s);
  `serving/nemo/stream_server.py` serves the NeMo models live over vLLM's
  realtime websocket protocol through NeMo's own streaming pipeline.
  moonshine-streaming-small-de streams through the vendor's own runtime
  (`moonshine-voice`, int8, CPU only; #114), its curve labelled CPU and int8.

### Changed
- **The WER lens installs without the DER stack** (#162). `pyannote.metrics`
  moved from the base dependencies to a `der` extra, and `raven_eval_core`
  loads its DER names on first use. pyannote.metrics pulls scikit-learn, which
  publishes no musllinux wheel, so a consumer that only scores text (Raven's
  STT bench on an Alpine runner) could not install the package at all. `dev`,
  `diar`, `diar-hosted`, `sortformer` and `diarizen` carry `[der]`, so every
  existing lane installs what it did before; `pip install raven-eval-core[der]`
  for DER on its own. Scores do not change.
- **strict-de scores a digit run too long to spell** (#164). Since #156 every
  digit string goes through num2words, which raises `OverflowError` past its
  largest named power — so the `13232323…` run of a model that loops aborted
  the score of the whole pair. Such a number now stays as its digits, one token
  scored like any other wrong word. No committed score changes.
- **strict-de reads every writing convention of a number or clitic the same**
  (#156). `normalize_strict_de` charged correct transcripts for the convention
  the reference used: `1940` became `eintausendneunhundertvierzig` (spoken
  `neunzehnhundertvierzig`), `geht's` became `geht s`, `am 3. Mai` became the
  cardinal `drei`, and lowercasing ran before number expansion, so `Komma`
  stayed capitalised. Numbers now go through their value (spelled numbers to
  digits with `alpha2digit`, then one canonical spelled reading: years
  1100–1999 in hundreds, ordinals by value, decimals digit by digit, clock times
  with `:` or `.`, thousands grouped by dot, space or Swiss apostrophe, dates,
  `%`, `€`), apostrophe clitics and a closed list of fused verb clitics are
  expanded, and case folding runs last. What a single canonical form cannot
  decide is listed in the `raven_eval_core.wer` docstring and left to a
  multi-reference lens (#157).

  | input | before | after |
  |---|---|---|
  | `im Jahr 1940` | `im jahr eintausendneunhundertvierzig` | `im jahr neunzehnhundertvierzig` |
  | `geht's` | `geht s` | `geht es` |
  | `am 3. Mai` | `am drei mai` | `am dritte mai` (= `am dritten Mai`) |
  | `2,5 Prozent` | `zwei Komma fünf prozent` | `zwei komma fünf prozent` |

  **The published flozi-strict numbers do not move.** The flozi lens already
  meets years, ordinals and decimals in both directions through `alpha2digit`;
  it fuses clitics (`gehts` ≠ `geht es`) and stays verbatim, because expanding
  them would move 182 predictions files by up to 0.79 pp away from flozi's
  normalization and its dataset-card anchors (`flozi_wer` docstring).

  **Every committed strict-de number was re-scored** from the committed
  predictions through promotion's own function: `wer_strict_de_pct` in 32
  `expected.json` (193 of 199 subsets change, 125 by more than 0.05 pp) and the
  streaming curves' `wer_strict_pct` / `offline_wer_strict_pct` (`--rescore`;
  the offline-predictions mapping reproduced all 26 committed steps exactly
  under the old normalizer first). The largest moves are down, on spoken and
  dialect sets where hypotheses write numbers as digits; the largest move up,
  phi-4-multimodal on `spc-test` (+1.01 pp), is one runaway utterance of
  ~500 comma-separated zeros that now reads as one word per digit. Prose in
  `BENCHMARKS.md` and the streaming READMEs follows; the strict-de paired
  interval of Grok Voice 2.0 − 1.0 on VoxPopuli now spans zero
  ([−0.05, +2.47], was [+0.00, +2.52]). The paper in `papers/2026-12-stt-benchmark-de`
  was scored with the old lens; its README now says to reproduce it at `6ada15c`.

  <details><summary>wer_strict_de_pct, before → after, every committed subset</summary>

  | artifact | subset | before % | after % | Δ pp |
  |---|---|--:|--:|--:|
  | `xai-grok-voice-transcribe-1.0` (2026-09-18-avemio-german-mixed-test-grok-voice-transcribe-1-0) | `avemio-german-mixed-test` | 6.8409 | 6.7853 | -0.0556 |
  | `xai-grok-voice-transcribe-2.0` (2026-09-18-avemio-german-mixed-test-grok-voice-transcribe-2-0) | `avemio-german-mixed-test` | 6.6185 | 6.6185 | +0.0000 |
  | `xai-grok-voice-transcribe-1.0` (2026-09-18-fhnw-all-dialects-grok-voice-transcribe-1-0) | `fhnw-all-dialects` | 40.2954 | 40.2954 | +0.0000 |
  | `xai-grok-voice-transcribe-2.0` (2026-09-18-fhnw-all-dialects-grok-voice-transcribe-2-0) | `fhnw-all-dialects` | 44.3038 | 44.3038 | +0.0000 |
  | `xai-grok-voice-transcribe-1.0` (2026-09-18-fleurs-grok-voice-transcribe-1-0) | `fleurs` | 7.5105 | 7.2996 | -0.2109 |
  | `xai-grok-voice-transcribe-2.0` (2026-09-18-fleurs-grok-voice-transcribe-2-0) | `fleurs` | 5.1899 | 5.0633 | -0.1266 |
  | `xai-grok-voice-transcribe-1.0` (2026-09-18-mls-de-grok-voice-transcribe-1-0) | `mls-de` | 8.5544 | 8.5544 | +0.0000 |
  | `xai-grok-voice-transcribe-2.0` (2026-09-18-mls-de-grok-voice-transcribe-2-0) | `mls-de` | 8.4423 | 8.4423 | +0.0000 |
  | `xai-grok-voice-transcribe-1.0` (2026-09-18-spc-test-grok-voice-transcribe-1-0) | `spc-test` | 49.8630 | 49.4521 | -0.4109 |
  | `xai-grok-voice-transcribe-2.0` (2026-09-18-spc-test-grok-voice-transcribe-2-0) | `spc-test` | 41.2329 | 41.2329 | +0.0000 |
  | `xai-grok-voice-transcribe-1.0` (2026-09-18-voxpopuli-de-grok-voice-transcribe-1-0) | `voxpopuli-de` | 11.1575 | 11.2617 | +0.1042 |
  | `xai-grok-voice-transcribe-2.0` (2026-09-18-voxpopuli-de-grok-voice-transcribe-2-0) | `voxpopuli-de` | 12.3566 | 12.4088 | +0.0522 |
  | `modal-parakeet` (2026-10-02-fhnw-all-dialects-parakeet-primeline) | `fhnw-all-dialects` | 31.0195 | 30.9768 | -0.0427 |
  | `cohere-transcribe-03-2026` (2026-11-campaign-cohere-transcribe-03-2026) | `avemio-german-mixed-test` | 3.0360 | 3.0217 | -0.0143 |
  | `cohere-transcribe-03-2026` (2026-11-campaign-cohere-transcribe-03-2026) | `fhnw-all-dialects` | 30.3574 | 30.3111 | -0.0463 |
  | `cohere-transcribe-03-2026` (2026-11-campaign-cohere-transcribe-03-2026) | `fleurs` | 4.1662 | 4.0314 | -0.1348 |
  | `cohere-transcribe-03-2026` (2026-11-campaign-cohere-transcribe-03-2026) | `mls-de` | 3.5298 | 3.4961 | -0.0337 |
  | `cohere-transcribe-03-2026` (2026-11-campaign-cohere-transcribe-03-2026) | `spc-test` | 29.9618 | 29.8893 | -0.0725 |
  | `cohere-transcribe-03-2026` (2026-11-campaign-cohere-transcribe-03-2026) | `voxpopuli-de` | 7.4920 | 7.4850 | -0.0070 |
  | `cohere-transcribe-03-2026` (2026-11-campaign-cohere-transcribe-03-2026) | `xsid-bar` | 62.0031 | 61.2375 | -0.7656 |
  | `cohere-transcribe-03-2026` (2026-11-campaign-cohere-transcribe-03-2026) | `xsid-de-control` | 7.8128 | 7.2389 | -0.5739 |
  | `granite-speech-4.1-2b-plus` (2026-11-campaign-granite-speech-4.1-2b-plus) | `avemio-german-mixed-test` | 3.9364 | 3.9226 | -0.0138 |
  | `granite-speech-4.1-2b-plus` (2026-11-campaign-granite-speech-4.1-2b-plus) | `fhnw-all-dialects` | 69.1870 | 69.1015 | -0.0855 |
  | `granite-speech-4.1-2b-plus` (2026-11-campaign-granite-speech-4.1-2b-plus) | `fleurs` | 7.2254 | 6.6941 | -0.5313 |
  | `granite-speech-4.1-2b-plus` (2026-11-campaign-granite-speech-4.1-2b-plus) | `mls-de` | 5.7088 | 5.6816 | -0.0272 |
  | `granite-speech-4.1-2b-plus` (2026-11-campaign-granite-speech-4.1-2b-plus) | `spc-test` | 246.8599 | 246.7589 | -0.1010 |
  | `granite-speech-4.1-2b-plus` (2026-11-campaign-granite-speech-4.1-2b-plus) | `voxpopuli-de` | 12.0442 | 12.0227 | -0.0215 |
  | `granite-speech-4.1-2b-plus` (2026-11-campaign-granite-speech-4.1-2b-plus) | `xsid-bar` | 67.9057 | 66.9769 | -0.9288 |
  | `granite-speech-4.1-2b-plus` (2026-11-campaign-granite-speech-4.1-2b-plus) | `xsid-de-control` | 13.1303 | 12.1337 | -0.9966 |
  | `granite-speech-5.0-2b` (2026-11-campaign-granite-speech-5.0-2b) | `avemio-german-mixed-test` | 3.1749 | 3.1572 | -0.0177 |
  | `granite-speech-5.0-2b` (2026-11-campaign-granite-speech-5.0-2b) | `fhnw-all-dialects` | 57.6036 | 57.5075 | -0.0961 |
  | `granite-speech-5.0-2b` (2026-11-campaign-granite-speech-5.0-2b) | `fleurs` | 5.6102 | 5.1329 | -0.4773 |
  | `granite-speech-5.0-2b` (2026-11-campaign-granite-speech-5.0-2b) | `mls-de` | 4.1806 | 4.1543 | -0.0263 |
  | `granite-speech-5.0-2b` (2026-11-campaign-granite-speech-5.0-2b) | `spc-test` | 67.8848 | 67.8197 | -0.0651 |
  | `granite-speech-5.0-2b` (2026-11-campaign-granite-speech-5.0-2b) | `voxpopuli-de` | 9.2712 | 9.2471 | -0.0241 |
  | `granite-speech-5.0-2b` (2026-11-campaign-granite-speech-5.0-2b) | `xsid-bar` | 64.7909 | 63.8918 | -0.8991 |
  | `granite-speech-5.0-2b` (2026-11-campaign-granite-speech-5.0-2b) | `xsid-de-control` | 9.8606 | 8.8418 | -1.0188 |
  | `granite-speech-5.0-470m-turboctc` (2026-11-campaign-granite-speech-5.0-470m-turboctc) | `avemio-german-mixed-test` | 3.1954 | 3.1811 | -0.0143 |
  | `granite-speech-5.0-470m-turboctc` (2026-11-campaign-granite-speech-5.0-470m-turboctc) | `fhnw-all-dialects` | 58.4686 | 58.3761 | -0.0925 |
  | `granite-speech-5.0-470m-turboctc` (2026-11-campaign-granite-speech-5.0-470m-turboctc) | `fleurs` | 5.1610 | 5.0741 | -0.0869 |
  | `granite-speech-5.0-470m-turboctc` (2026-11-campaign-granite-speech-5.0-470m-turboctc) | `mls-de` | 3.9927 | 3.9795 | -0.0132 |
  | `granite-speech-5.0-470m-turboctc` (2026-11-campaign-granite-speech-5.0-470m-turboctc) | `spc-test` | 67.1772 | 67.1405 | -0.0367 |
  | `granite-speech-5.0-470m-turboctc` (2026-11-campaign-granite-speech-5.0-470m-turboctc) | `voxpopuli-de` | 8.4172 | 8.4053 | -0.0119 |
  | `granite-speech-5.0-470m-turboctc` (2026-11-campaign-granite-speech-5.0-470m-turboctc) | `xsid-bar` | 64.6360 | 63.9090 | -0.7270 |
  | `granite-speech-5.0-470m-turboctc` (2026-11-campaign-granite-speech-5.0-470m-turboctc) | `xsid-de-control` | 9.1895 | 8.3764 | -0.8131 |
  | `moonshine-streaming-small-de` (2026-11-campaign-moonshine-streaming-small-de) | `avemio-german-mixed-test` | 4.5810 | 4.5712 | -0.0098 |
  | `moonshine-streaming-small-de` (2026-11-campaign-moonshine-streaming-small-de) | `fhnw-all-dialects` | 32.1800 | 32.1408 | -0.0392 |
  | `moonshine-streaming-small-de` (2026-11-campaign-moonshine-streaming-small-de) | `fleurs` | 6.9740 | 6.7690 | -0.2050 |
  | `moonshine-streaming-small-de` (2026-11-campaign-moonshine-streaming-small-de) | `mls-de` | 6.4088 | 6.3898 | -0.0190 |
  | `moonshine-streaming-small-de` (2026-11-campaign-moonshine-streaming-small-de) | `spc-test` | 34.5406 | 34.4509 | -0.0897 |
  | `moonshine-streaming-small-de` (2026-11-campaign-moonshine-streaming-small-de) | `voxpopuli-de` | 11.3301 | 11.2938 | -0.0363 |
  | `moonshine-streaming-small-de` (2026-11-campaign-moonshine-streaming-small-de) | `xsid-bar` | 64.1714 | 63.4264 | -0.7450 |
  | `moonshine-streaming-small-de` (2026-11-campaign-moonshine-streaming-small-de) | `xsid-de-control` | 12.2354 | 11.7546 | -0.4808 |
  | `moss-transcribe-diarize` (2026-11-campaign-moss-transcribe-diarize) | `avemio-german-mixed-test` | 6.8035 | 6.7652 | -0.0383 |
  | `moss-transcribe-diarize` (2026-11-campaign-moss-transcribe-diarize) | `fhnw-all-dialects` | 50.2171 | 50.1068 | -0.1103 |
  | `moss-transcribe-diarize` (2026-11-campaign-moss-transcribe-diarize) | `fleurs` | 7.3484 | 7.2448 | -0.1036 |
  | `moss-transcribe-diarize` (2026-11-campaign-moss-transcribe-diarize) | `mls-de` | 7.7104 | 7.6364 | -0.0740 |
  | `moss-transcribe-diarize` (2026-11-campaign-moss-transcribe-diarize) | `spc-test` | 52.3733 | 52.2838 | -0.0895 |
  | `moss-transcribe-diarize` (2026-11-campaign-moss-transcribe-diarize) | `voxpopuli-de` | 14.3264 | 14.3295 | +0.0031 |
  | `moss-transcribe-diarize` (2026-11-campaign-moss-transcribe-diarize) | `xsid-bar` | 68.2155 | 67.8731 | -0.3424 |
  | `moss-transcribe-diarize` (2026-11-campaign-moss-transcribe-diarize) | `xsid-de-control` | 13.7498 | 13.2713 | -0.4785 |
  | `nemotron-3.5-transcribe-30b-a4b-bf16-control` (2026-11-campaign-nemotron-3.5-transcribe-30b-a4b-bf16-control) | `fleurs` | 4.2946 | 3.5770 | -0.7176 |
  | `nemotron-3.5-transcribe-30b-a4b-w8a16` (2026-11-campaign-nemotron-3.5-transcribe-30b-a4b-w8a16) | `avemio-german-mixed-test` | 2.7174 | 2.6941 | -0.0233 |
  | `nemotron-3.5-transcribe-30b-a4b-w8a16` (2026-11-campaign-nemotron-3.5-transcribe-30b-a4b-w8a16) | `fhnw-all-dialects` | 47.4975 | 47.3729 | -0.1246 |
  | `nemotron-3.5-transcribe-30b-a4b-w8a16` (2026-11-campaign-nemotron-3.5-transcribe-30b-a4b-w8a16) | `fleurs` | 4.3695 | 3.6358 | -0.7337 |
  | `nemotron-3.5-transcribe-30b-a4b-w8a16` (2026-11-campaign-nemotron-3.5-transcribe-30b-a4b-w8a16) | `mls-de` | 3.7686 | 3.7472 | -0.0214 |
  | `nemotron-3.5-transcribe-30b-a4b-w8a16` (2026-11-campaign-nemotron-3.5-transcribe-30b-a4b-w8a16) | `spc-test` | 48.6329 | 48.2644 | -0.3685 |
  | `nemotron-3.5-transcribe-30b-a4b-w8a16` (2026-11-campaign-nemotron-3.5-transcribe-30b-a4b-w8a16) | `voxpopuli-de` | 10.4638 | 10.2287 | -0.2351 |
  | `nemotron-3.5-transcribe-30b-a4b-w8a16` (2026-11-campaign-nemotron-3.5-transcribe-30b-a4b-w8a16) | `xsid-bar` | 61.1255 | 60.2034 | -0.9221 |
  | `nemotron-3.5-transcribe-30b-a4b-w8a16` (2026-11-campaign-nemotron-3.5-transcribe-30b-a4b-w8a16) | `xsid-de-control` | 9.9122 | 8.7728 | -1.1394 |
  | `nvidia-canary-1b-v2` (2026-11-campaign-nvidia-canary-1b-v2) | `avemio-german-mixed-test` | 3.4539 | 3.4271 | -0.0268 |
  | `nvidia-canary-1b-v2` (2026-11-campaign-nvidia-canary-1b-v2) | `fhnw-all-dialects` | 52.1074 | 52.0611 | -0.0463 |
  | `nvidia-canary-1b-v2` (2026-11-campaign-nvidia-canary-1b-v2) | `fleurs` | 4.3427 | 4.1758 | -0.1669 |
  | `nvidia-canary-1b-v2` (2026-11-campaign-nvidia-canary-1b-v2) | `mls-de` | 4.5228 | 4.4596 | -0.0632 |
  | `nvidia-canary-1b-v2` (2026-11-campaign-nvidia-canary-1b-v2) | `spc-test` | 54.8539 | 54.6444 | -0.2095 |
  | `nvidia-canary-1b-v2` (2026-11-campaign-nvidia-canary-1b-v2) | `voxpopuli-de` | 9.5043 | 8.7808 | -0.7235 |
  | `nvidia-canary-1b-v2` (2026-11-campaign-nvidia-canary-1b-v2) | `xsid-bar` | 64.7221 | 64.4261 | -0.2960 |
  | `nvidia-canary-1b-v2` (2026-11-campaign-nvidia-canary-1b-v2) | `xsid-de-control` | 10.7038 | 10.4274 | -0.2764 |
  | `nvidia-nemotron-3.5-asr-streaming-0.6b` (2026-11-campaign-nvidia-nemotron-3.5-asr-streaming-0.6b) | `avemio-german-mixed-test` | 6.1758 | 6.1098 | -0.0660 |
  | `nvidia-nemotron-3.5-asr-streaming-0.6b` (2026-11-campaign-nvidia-nemotron-3.5-asr-streaming-0.6b) | `fhnw-all-dialects` | 76.4025 | 76.3100 | -0.0925 |
  | `nvidia-nemotron-3.5-asr-streaming-0.6b` (2026-11-campaign-nvidia-nemotron-3.5-asr-streaming-0.6b) | `fleurs` | 11.4879 | 10.5010 | -0.9869 |
  | `nvidia-nemotron-3.5-asr-streaming-0.6b` (2026-11-campaign-nvidia-nemotron-3.5-asr-streaming-0.6b) | `mls-de` | 9.7794 | 9.6602 | -0.1192 |
  | `nvidia-nemotron-3.5-asr-streaming-0.6b` (2026-11-campaign-nvidia-nemotron-3.5-asr-streaming-0.6b) | `spc-test` | 74.3533 | 74.2447 | -0.1086 |
  | `nvidia-nemotron-3.5-asr-streaming-0.6b` (2026-11-campaign-nvidia-nemotron-3.5-asr-streaming-0.6b) | `voxpopuli-de` | 17.9926 | 17.5690 | -0.4236 |
  | `nvidia-nemotron-3.5-asr-streaming-0.6b` (2026-11-campaign-nvidia-nemotron-3.5-asr-streaming-0.6b) | `xsid-bar` | 70.7107 | 69.8725 | -0.8382 |
  | `nvidia-nemotron-3.5-asr-streaming-0.6b` (2026-11-campaign-nvidia-nemotron-3.5-asr-streaming-0.6b) | `xsid-de-control` | 14.8511 | 13.3230 | -1.5281 |
  | `nvidia-nemotron-labs-unified-asr-0.6b` (2026-11-campaign-nvidia-nemotron-labs-unified-asr-0.6b) | `avemio-german-mixed-test` | 3.4975 | 3.4895 | -0.0080 |
  | `nvidia-nemotron-labs-unified-asr-0.6b` (2026-11-campaign-nvidia-nemotron-labs-unified-asr-0.6b) | `fhnw-all-dialects` | 36.3876 | 36.3449 | -0.0427 |
  | `nvidia-nemotron-labs-unified-asr-0.6b` (2026-11-campaign-nvidia-nemotron-labs-unified-asr-0.6b) | `fleurs` | 5.0059 | 4.7158 | -0.2901 |
  | `nvidia-nemotron-labs-unified-asr-0.6b` (2026-11-campaign-nvidia-nemotron-labs-unified-asr-0.6b) | `mls-de` | 5.8918 | 5.8638 | -0.0280 |
  | `nvidia-nemotron-labs-unified-asr-0.6b` (2026-11-campaign-nvidia-nemotron-labs-unified-asr-0.6b) | `spc-test` | 39.9579 | 39.7918 | -0.1661 |
  | `nvidia-nemotron-labs-unified-asr-0.6b` (2026-11-campaign-nvidia-nemotron-labs-unified-asr-0.6b) | `voxpopuli-de` | 9.9804 | 9.0655 | -0.9149 |
  | `nvidia-nemotron-labs-unified-asr-0.6b` (2026-11-campaign-nvidia-nemotron-labs-unified-asr-0.6b) | `xsid-bar` | 63.8100 | 63.3919 | -0.4181 |
  | `nvidia-nemotron-labs-unified-asr-0.6b` (2026-11-campaign-nvidia-nemotron-labs-unified-asr-0.6b) | `xsid-de-control` | 10.2908 | 10.0138 | -0.2770 |
  | `nvidia-parakeet-tdt-0.6b-v3` (2026-11-campaign-nvidia-parakeet-tdt-0.6b-v3) | `avemio-german-mixed-test` | 3.4601 | 3.4469 | -0.0132 |
  | `nvidia-parakeet-tdt-0.6b-v3` (2026-11-campaign-nvidia-parakeet-tdt-0.6b-v3) | `fhnw-all-dialects` | 36.2132 | 36.1740 | -0.0392 |
  | `nvidia-parakeet-tdt-0.6b-v3` (2026-11-campaign-nvidia-parakeet-tdt-0.6b-v3) | `fleurs` | 5.0059 | 4.9243 | -0.0816 |
  | `nvidia-parakeet-tdt-0.6b-v3` (2026-11-campaign-nvidia-parakeet-tdt-0.6b-v3) | `mls-de` | 6.3423 | 6.2946 | -0.0477 |
  | `nvidia-parakeet-tdt-0.6b-v3` (2026-11-campaign-nvidia-parakeet-tdt-0.6b-v3) | `spc-test` | 37.0028 | 36.6887 | -0.3141 |
  | `nvidia-parakeet-tdt-0.6b-v3` (2026-11-campaign-nvidia-parakeet-tdt-0.6b-v3) | `voxpopuli-de` | 9.6687 | 8.7734 | -0.8953 |
  | `nvidia-parakeet-tdt-0.6b-v3` (2026-11-campaign-nvidia-parakeet-tdt-0.6b-v3) | `xsid-bar` | 63.7068 | 63.1506 | -0.5562 |
  | `nvidia-parakeet-tdt-0.6b-v3` (2026-11-campaign-nvidia-parakeet-tdt-0.6b-v3) | `xsid-de-control` | 9.5853 | 9.0486 | -0.5367 |
  | `openai-whisper-large-v3-turbo` (2026-11-campaign-openai-whisper-large-v3-turbo) | `avemio-german-mixed-test` | 3.6841 | 3.6715 | -0.0126 |
  | `openai-whisper-large-v3-turbo` (2026-11-campaign-openai-whisper-large-v3-turbo) | `fhnw-all-dialects` | 26.6054 | 26.5592 | -0.0462 |
  | `openai-whisper-large-v3-turbo` (2026-11-campaign-openai-whisper-large-v3-turbo) | `fleurs` | 4.6262 | 4.4431 | -0.1831 |
  | `openai-whisper-large-v3-turbo` (2026-11-campaign-openai-whisper-large-v3-turbo) | `mls-de` | 5.4831 | 5.4501 | -0.0330 |
  | `openai-whisper-large-v3-turbo` (2026-11-campaign-openai-whisper-large-v3-turbo) | `spc-test` | 30.0231 | 29.9425 | -0.0806 |
  | `openai-whisper-large-v3-turbo` (2026-11-campaign-openai-whisper-large-v3-turbo) | `voxpopuli-de` | 20.2945 | 20.3200 | +0.0255 |
  | `openai-whisper-large-v3-turbo` (2026-11-campaign-openai-whisper-large-v3-turbo) | `xsid-bar` | 61.3147 | 60.5136 | -0.8011 |
  | `openai-whisper-large-v3-turbo` (2026-11-campaign-openai-whisper-large-v3-turbo) | `xsid-de-control` | 8.3634 | 7.8249 | -0.5385 |
  | `openai-whisper-large-v3` (2026-11-campaign-openai-whisper-large-v3) | `avemio-german-mixed-test` | 3.3286 | 3.3154 | -0.0132 |
  | `openai-whisper-large-v3` (2026-11-campaign-openai-whisper-large-v3) | `fhnw-all-dialects` | 23.7612 | 23.7078 | -0.0534 |
  | `openai-whisper-large-v3` (2026-11-campaign-openai-whisper-large-v3) | `fleurs` | 3.9683 | 3.7855 | -0.1828 |
  | `openai-whisper-large-v3` (2026-11-campaign-openai-whisper-large-v3) | `mls-de` | 4.4687 | 4.4440 | -0.0247 |
  | `openai-whisper-large-v3` (2026-11-campaign-openai-whisper-large-v3) | `spc-test` | 29.3319 | 29.2348 | -0.0971 |
  | `openai-whisper-large-v3` (2026-11-campaign-openai-whisper-large-v3) | `voxpopuli-de` | 17.3914 | 17.4144 | +0.0230 |
  | `openai-whisper-large-v3` (2026-11-campaign-openai-whisper-large-v3) | `xsid-bar` | 60.0241 | 59.3416 | -0.6825 |
  | `openai-whisper-large-v3` (2026-11-campaign-openai-whisper-large-v3) | `xsid-de-control` | 7.6235 | 7.0838 | -0.5397 |
  | `phi-4-multimodal` (2026-11-campaign-phi-4-multimodal) | `avemio-german-mixed-test` | 4.9654 | 4.9113 | -0.0541 |
  | `phi-4-multimodal` (2026-11-campaign-phi-4-multimodal) | `fhnw-all-dialects` | 62.7260 | 62.6548 | -0.0712 |
  | `phi-4-multimodal` (2026-11-campaign-phi-4-multimodal) | `fleurs` | 5.8616 | 5.7477 | -0.1139 |
  | `phi-4-multimodal` (2026-11-campaign-phi-4-multimodal) | `mls-de` | 8.9267 | 8.8412 | -0.0855 |
  | `phi-4-multimodal` (2026-11-campaign-phi-4-multimodal) | `spc-test` | 75.2367 | 76.2432 | +1.0065 |
  | `phi-4-multimodal` (2026-11-campaign-phi-4-multimodal) | `voxpopuli-de` | 12.7141 | 12.6926 | -0.0215 |
  | `phi-4-multimodal` (2026-11-campaign-phi-4-multimodal) | `xsid-bar` | 60.4027 | 59.8242 | -0.5785 |
  | `phi-4-multimodal` (2026-11-campaign-phi-4-multimodal) | `xsid-de-control` | 9.8434 | 8.6867 | -1.1567 |
  | `primeline-parakeet` (2026-11-campaign-primeline-parakeet) | `avemio-german-mixed-test` | 3.0071 | 2.9991 | -0.0080 |
  | `primeline-parakeet` (2026-11-campaign-primeline-parakeet) | `fhnw-all-dialects` | 31.0302 | 30.9875 | -0.0427 |
  | `primeline-parakeet` (2026-11-campaign-primeline-parakeet) | `fleurs` | 4.8240 | 4.5822 | -0.2418 |
  | `primeline-parakeet` (2026-11-campaign-primeline-parakeet) | `mls-de` | 5.2902 | 5.2483 | -0.0419 |
  | `primeline-parakeet` (2026-11-campaign-primeline-parakeet) | `spc-test` | 35.7737 | 35.6925 | -0.0812 |
  | `primeline-parakeet` (2026-11-campaign-primeline-parakeet) | `voxpopuli-de` | 9.9190 | 9.9465 | +0.0275 |
  | `primeline-parakeet` (2026-11-campaign-primeline-parakeet) | `xsid-bar` | 62.8635 | 62.1855 | -0.6780 |
  | `primeline-parakeet` (2026-11-campaign-primeline-parakeet) | `xsid-de-control` | 8.4667 | 7.8421 | -0.6246 |
  | `primeline-whisper-large-v3-german` (2026-11-campaign-primeline-whisper-large-v3-german) | `avemio-german-mixed-test` | 2.8937 | 2.8806 | -0.0131 |
  | `primeline-whisper-large-v3-german` (2026-11-campaign-primeline-whisper-large-v3-german) | `fhnw-all-dialects` | 29.2147 | 29.1578 | -0.0569 |
  | `primeline-whisper-large-v3-german` (2026-11-campaign-primeline-whisper-large-v3-german) | `fleurs` | 4.9257 | 4.4485 | -0.4772 |
  | `primeline-whisper-large-v3-german` (2026-11-campaign-primeline-whisper-large-v3-german) | `mls-de` | 5.4593 | 5.4288 | -0.0305 |
  | `primeline-whisper-large-v3-german` (2026-11-campaign-primeline-whisper-large-v3-german) | `spc-test` | 31.9127 | 31.9042 | -0.0085 |
  | `primeline-whisper-large-v3-german` (2026-11-campaign-primeline-whisper-large-v3-german) | `voxpopuli-de` | 9.2834 | 9.2667 | -0.0167 |
  | `primeline-whisper-large-v3-german` (2026-11-campaign-primeline-whisper-large-v3-german) | `xsid-bar` | 62.6398 | 61.8925 | -0.7473 |
  | `primeline-whisper-large-v3-german` (2026-11-campaign-primeline-whisper-large-v3-german) | `xsid-de-control` | 9.1206 | 8.2213 | -0.8993 |
  | `primeline-whisper-large-v3-turbo-german` (2026-11-campaign-primeline-whisper-large-v3-turbo-german) | `avemio-german-mixed-test` | 2.6811 | 2.6685 | -0.0126 |
  | `primeline-whisper-large-v3-turbo-german` (2026-11-campaign-primeline-whisper-large-v3-turbo-german) | `fhnw-all-dialects` | 31.3719 | 31.3150 | -0.0569 |
  | `primeline-whisper-large-v3-turbo-german` (2026-11-campaign-primeline-whisper-large-v3-turbo-german) | `fleurs` | 4.5299 | 4.2613 | -0.2686 |
  | `primeline-whisper-large-v3-turbo-german` (2026-11-campaign-primeline-whisper-large-v3-turbo-german) | `mls-de` | 4.6369 | 4.6032 | -0.0337 |
  | `primeline-whisper-large-v3-turbo-german` (2026-11-campaign-primeline-whisper-large-v3-turbo-german) | `spc-test` | 33.4813 | 33.4036 | -0.0777 |
  | `primeline-whisper-large-v3-turbo-german` (2026-11-campaign-primeline-whisper-large-v3-turbo-german) | `voxpopuli-de` | 12.2331 | 12.2509 | +0.0178 |
  | `primeline-whisper-large-v3-turbo-german` (2026-11-campaign-primeline-whisper-large-v3-turbo-german) | `xsid-bar` | 63.1905 | 62.5474 | -0.6431 |
  | `primeline-whisper-large-v3-turbo-german` (2026-11-campaign-primeline-whisper-large-v3-turbo-german) | `xsid-de-control` | 9.0174 | 8.5315 | -0.4859 |
  | `qwen3-asr-1.7b` (2026-11-campaign-qwen3-asr-1.7b) | `avemio-german-mixed-test` | 4.0928 | 4.0745 | -0.0183 |
  | `qwen3-asr-1.7b` (2026-11-campaign-qwen3-asr-1.7b) | `fhnw-all-dialects` | 35.8857 | 35.7931 | -0.0926 |
  | `qwen3-asr-1.7b` (2026-11-campaign-qwen3-asr-1.7b) | `fleurs` | 4.3160 | 4.2400 | -0.0760 |
  | `qwen3-asr-1.7b` (2026-11-campaign-qwen3-asr-1.7b) | `mls-de` | 5.7826 | 5.7366 | -0.0460 |
  | `qwen3-asr-1.7b` (2026-11-campaign-qwen3-asr-1.7b) | `spc-test` | 42.6880 | 42.5573 | -0.1307 |
  | `qwen3-asr-1.7b` (2026-11-campaign-qwen3-asr-1.7b) | `voxpopuli-de` | 15.3178 | 15.3063 | -0.0115 |
  | `qwen3-asr-1.7b` (2026-11-campaign-qwen3-asr-1.7b) | `xsid-bar` | 58.2344 | 57.6181 | -0.6163 |
  | `qwen3-asr-1.7b` (2026-11-campaign-qwen3-asr-1.7b) | `xsid-de-control` | 8.7248 | 7.9111 | -0.8137 |
  | `vibevoice-asr` (2026-11-campaign-vibevoice-asr) | `avemio-german-mixed-test` | 8.4164 | 8.3985 | -0.0179 |
  | `vibevoice-asr` (2026-11-campaign-vibevoice-asr) | `fhnw-all-dialects` | 66.3783 | 66.2573 | -0.1210 |
  | `vibevoice-asr` (2026-11-campaign-vibevoice-asr) | `fleurs` | 8.8619 | 8.5601 | -0.3018 |
  | `vibevoice-asr` (2026-11-campaign-vibevoice-asr) | `mls-de` | 8.5024 | 8.4423 | -0.0601 |
  | `vibevoice-asr` (2026-11-campaign-vibevoice-asr) | `spc-test` | 65.6823 | 65.5839 | -0.0984 |
  | `vibevoice-asr` (2026-11-campaign-vibevoice-asr) | `voxpopuli-de` | 15.7571 | 15.7382 | -0.0189 |
  | `vibevoice-asr` (2026-11-campaign-vibevoice-asr) | `xsid-bar` | 64.7737 | 64.0124 | -0.7613 |
  | `vibevoice-asr` (2026-11-campaign-vibevoice-asr) | `xsid-de-control` | 12.1150 | 11.6512 | -0.4638 |
  | `voxtral-mini-3b-2507` (2026-11-campaign-voxtral-mini-3b-2507) | `avemio-german-mixed-test` | 4.6604 | 4.6352 | -0.0252 |
  | `voxtral-mini-3b-2507` (2026-11-campaign-voxtral-mini-3b-2507) | `fhnw-all-dialects` | 26.7087 | 26.6660 | -0.0427 |
  | `voxtral-mini-3b-2507` (2026-11-campaign-voxtral-mini-3b-2507) | `fleurs` | 4.3267 | 4.1491 | -0.1776 |
  | `voxtral-mini-3b-2507` (2026-11-campaign-voxtral-mini-3b-2507) | `mls-de` | 6.5738 | 6.4932 | -0.0806 |
  | `voxtral-mini-3b-2507` (2026-11-campaign-voxtral-mini-3b-2507) | `spc-test` | 33.4853 | 33.3974 | -0.0879 |
  | `voxtral-mini-3b-2507` (2026-11-campaign-voxtral-mini-3b-2507) | `voxpopuli-de` | 11.0699 | 11.0901 | +0.0202 |
  | `voxtral-mini-3b-2507` (2026-11-campaign-voxtral-mini-3b-2507) | `xsid-bar` | 59.7660 | 59.4623 | -0.3037 |
  | `voxtral-mini-3b-2507` (2026-11-campaign-voxtral-mini-3b-2507) | `xsid-de-control` | 9.6885 | 9.3244 | -0.3641 |
  | `voxtral-mini-4b-realtime-2602` (2026-11-campaign-voxtral-mini-4b-realtime-2602) | `avemio-german-mixed-test` | 4.4597 | 4.4266 | -0.0331 |
  | `voxtral-mini-4b-realtime-2602` (2026-11-campaign-voxtral-mini-4b-realtime-2602) | `fhnw-all-dialects` | 52.8905 | 52.8407 | -0.0498 |
  | `voxtral-mini-4b-realtime-2602` (2026-11-campaign-voxtral-mini-4b-realtime-2602) | `fleurs` | 5.7439 | 5.5232 | -0.2207 |
  | `voxtral-mini-4b-realtime-2602` (2026-11-campaign-voxtral-mini-4b-realtime-2602) | `mls-de` | 6.8979 | 6.8067 | -0.0912 |
  | `voxtral-mini-4b-realtime-2602` (2026-11-campaign-voxtral-mini-4b-realtime-2602) | `spc-test` | 55.9725 | 55.8901 | -0.0824 |
  | `voxtral-mini-4b-realtime-2602` (2026-11-campaign-voxtral-mini-4b-realtime-2602) | `voxpopuli-de` | 13.1779 | 13.2105 | +0.0326 |
  | `voxtral-mini-4b-realtime-2602` (2026-11-campaign-voxtral-mini-4b-realtime-2602) | `xsid-bar` | 62.9324 | 62.4267 | -0.5057 |
  | `voxtral-mini-4b-realtime-2602` (2026-11-campaign-voxtral-mini-4b-realtime-2602) | `xsid-de-control` | 11.1168 | 10.5136 | -0.6032 |
  | `voxtral-small-24b-2507-bf16-control` (2026-11-campaign-voxtral-small-24b-2507-bf16-control) | `fleurs` | 2.6580 | 2.5023 | -0.1557 |
  | `voxtral-small-24b-2507-fp8` (2026-11-campaign-voxtral-small-24b-2507-fp8) | `avemio-german-mixed-test` | 3.1097 | 3.0937 | -0.0160 |
  | `voxtral-small-24b-2507-fp8` (2026-11-campaign-voxtral-small-24b-2507-fp8) | `fhnw-all-dialects` | 24.6939 | 24.6618 | -0.0321 |
  | `voxtral-small-24b-2507-fp8` (2026-11-campaign-voxtral-small-24b-2507-fp8) | `fleurs` | 2.6687 | 2.5130 | -0.1557 |
  | `voxtral-small-24b-2507-fp8` (2026-11-campaign-voxtral-small-24b-2507-fp8) | `mls-de` | 4.3981 | 4.3414 | -0.0567 |
  | `voxtral-small-24b-2507-fp8` (2026-11-campaign-voxtral-small-24b-2507-fp8) | `spc-test` | 30.8227 | 30.7505 | -0.0722 |
  | `voxtral-small-24b-2507-fp8` (2026-11-campaign-voxtral-small-24b-2507-fp8) | `voxpopuli-de` | 10.4245 | 10.4422 | +0.0177 |
  | `voxtral-small-24b-2507-fp8` (2026-11-campaign-voxtral-small-24b-2507-fp8) | `xsid-bar` | 58.4065 | 57.8938 | -0.5127 |
  | `voxtral-small-24b-2507-fp8` (2026-11-campaign-voxtral-small-24b-2507-fp8) | `xsid-de-control` | 7.3481 | 6.9976 | -0.3505 |
  | `cohere-transcribe-2.0` (2026-12-campaign-cohere-transcribe-2.0) | `avemio-german-mixed-test` | 2.3166 | 2.3074 | -0.0092 |
  | `cohere-transcribe-2.0` (2026-12-campaign-cohere-transcribe-2.0) | `fhnw-all-dialects` | 24.4411 | 24.4126 | -0.0285 |
  | `cohere-transcribe-2.0` (2026-12-campaign-cohere-transcribe-2.0) | `fleurs` | 2.5511 | 2.4488 | -0.1023 |
  | `cohere-transcribe-2.0` (2026-12-campaign-cohere-transcribe-2.0) | `mls-de` | 2.6287 | 2.6081 | -0.0206 |
  | `cohere-transcribe-2.0` (2026-12-campaign-cohere-transcribe-2.0) | `spc-test` | 27.1826 | 27.0706 | -0.1120 |
  | `cohere-transcribe-2.0` (2026-12-campaign-cohere-transcribe-2.0) | `voxpopuli-de` | 8.6920 | 8.7244 | +0.0324 |
  | `cohere-transcribe-2.0` (2026-12-campaign-cohere-transcribe-2.0) | `xsid-bar` | 58.3376 | 57.6870 | -0.6506 |
  | `cohere-transcribe-2.0` (2026-12-campaign-cohere-transcribe-2.0) | `xsid-de-control` | 5.6273 | 5.3085 | -0.3188 |

  </details>

  <details><summary>Streaming curves, WER stream / offline, before → after</summary>

  | run | model | N | stream before | stream after | offline before | offline after |
  |---|---|--:|--:|--:|--:|--:|
  | 2026-11-09-streaming-capacity | `nvidia-nemotron-3.5-asr-streaming-0.6b` | 1 | 2.933 | 2.933 | 5.279 | 5.279 |
  | 2026-11-09-streaming-capacity | `nvidia-nemotron-3.5-asr-streaming-0.6b` | 2 | 4.608 | 4.147 | 7.527 | 7.066 |
  | 2026-11-09-streaming-capacity | `nvidia-nemotron-3.5-asr-streaming-0.6b` | 4 | 5.517 | 5.051 | 6.838 | 6.605 |
  | 2026-11-09-streaming-capacity | `nvidia-nemotron-3.5-asr-streaming-0.6b` | 8 | 5.712 | 5.36 | 6.886 | 6.651 |
  | 2026-11-09-streaming-capacity | `nvidia-nemotron-3.5-asr-streaming-0.6b` | 16 | 6.395 | 5.684 | 7.352 | 7.043 |
  | 2026-11-09-streaming-capacity | `nvidia-nemotron-3.5-asr-streaming-0.6b` | 32 | 6.772 | 6.163 | 7.949 | 7.587 |
  | 2026-11-09-streaming-capacity | `nvidia-nemotron-3.5-asr-streaming-0.6b` | 64 | 6.977 | 6.429 | 8.149 | 7.778 |
  | 2026-11-09-streaming-capacity | `nvidia-nemotron-3.5-asr-streaming-0.6b` | 128 | 7.017 | 6.536 | 8.103 | 7.763 |
  | 2026-11-09-streaming-capacity | `nvidia-nemotron-labs-unified-asr-0.6b` | 1 | 4.692 | 4.692 | 2.933 | 2.933 |
  | 2026-11-09-streaming-capacity | `nvidia-nemotron-labs-unified-asr-0.6b` | 2 | 5.684 | 5.223 | 9.063 | 9.063 |
  | 2026-11-09-streaming-capacity | `nvidia-nemotron-labs-unified-asr-0.6b` | 4 | 4.662 | 4.429 | 5.828 | 5.828 |
  | 2026-11-09-streaming-capacity | `nvidia-nemotron-labs-unified-asr-0.6b` | 8 | 4.93 | 4.812 | 4.538 | 4.538 |
  | 2026-11-09-streaming-capacity | `nvidia-nemotron-labs-unified-asr-0.6b` | 16 | 4.793 | 4.657 | 3.969 | 3.948 |
  | 2026-11-09-streaming-capacity | `nvidia-nemotron-labs-unified-asr-0.6b` | 32 | 5.426 | 5.23 | 3.693 | 3.643 |
  | 2026-11-09-streaming-capacity | `nvidia-nemotron-labs-unified-asr-0.6b` | 64 | 5.465 | 5.353 | 4.12 | 4.045 |
  | 2026-11-09-streaming-capacity | `voxtral-mini-4b-realtime-2602` | 1 | 3.226 | 3.226 | 2.346 | 2.346 |
  | 2026-11-09-streaming-capacity | `voxtral-mini-4b-realtime-2602` | 2 | 4.46 | 4.46 | 3.087 | 3.087 |
  | 2026-11-09-streaming-capacity | `voxtral-mini-4b-realtime-2602` | 4 | 5.171 | 5.171 | 4.837 | 4.837 |
  | 2026-11-09-streaming-capacity | `voxtral-mini-4b-realtime-2602` | 8 | 5.168 | 5.084 | 5.042 | 4.958 |
  | 2026-11-09-streaming-capacity | `voxtral-mini-4b-realtime-2602` | 16 | 4.496 | 4.41 | 4.475 | 4.389 |
  | 2026-11-09-streaming-capacity | `voxtral-mini-4b-realtime-2602` | 32 | 4.913 | 4.804 | 4.784 | 4.675 |
  | 2026-11-09-streaming-capacity | `voxtral-mini-4b-realtime-2602` | 64 | 5.448 | 5.208 | 5.448 | 5.208 |
  | 2026-11-10-streaming-capacity-moonshine | `moonshine-streaming-small-de` | 1 | 4.106 | 4.106 | 3.519 | 3.519 |
  | 2026-11-10-streaming-capacity-moonshine | `moonshine-streaming-small-de` | 2 | 5.991 | 5.991 | 4.147 | 4.147 |
  | 2026-11-10-streaming-capacity-moonshine | `moonshine-streaming-small-de` | 4 | 6.766 | 6.766 | 5.363 | 5.363 |
  | 2026-11-10-streaming-capacity-moonshine | `moonshine-streaming-small-de` | 8 | 6.684 | 6.684 | 5.024 | 4.98 |

  </details>
- **A failed live pipeline step reaches its sessions as an error** (#124). When
  a step of the NeMo stream server failed — every step of the #119 preflight ran
  out of CUDA memory — each utterance it carried ended with an ordinary
  `transcription.done` holding whatever text it had, before its audio ended; the
  step looked perfect (0 errors, WER 99.98 %) and only `/health` knew. The server
  now sends the protocol's `error` event (`out_of_memory` or `pipeline_error`),
  frees those streams' pipeline state and cache slots, empties the CUDA cache
  after an out of memory, and keeps serving every other session; `/health` counts
  the failed steps and is unhealthy only when that cleanup failed. The harness
  counts such utterances as errors and their sessions as drops. The change moves
  the hash of every `nemo-pipeline` stream recipe; the published 2026-11-09
  Nemotron curves keep the hash they were measured under.
- **The Nemotron prompt models' locale tag is not scored inside a transcript
  either** (#98). nemotron-3.5-asr-streaming and nemotron-labs-unified write
  `<de-DE>` after every sentence; the NeMo server removed only the last one, so
  the inner tags reached `prediction` (2,321 of 3,394 mls-de lines on the 2026-11
  campaign). A new output format, `nemotron-locale-tags`, removes every one;
  `raw_prediction` keeps them, and `raven_asr.reparse` repairs recorded runs.
- **`summary.json` keeps every subset a directory finished, not only the last
  invocation's** (#100). A model measured one subset per invocation ended with a
  one-row summary, and `promote` wrote `expected.json` for that subset only. The
  runner now adds a row for each finished subset recorded under the same run
  conditions (everything but argv, the resume rule). `raven_asr.resummarize`
  rebuilds older directories; subsets that recorded no manifest are taken only
  with `--adopt-unrecorded`, and that is written into `post_hoc`. `promote`
  refuses a predictions file without a summary row.
- **VibeVoice-ASR is told its clip's duration, and its non-speech tags are not
  scored** (#96). vLLM left the chat template's duration placeholder unfilled, so
  the model never knew how long a clip was and ran on to the output cap in invented
  `[Noise]`/`[Silence]` turns; the recipe now names a plugin that fills it as the
  model's own processor does. Separately, those tags stay out of `prediction` and
  `segments` and remain in `raw_prediction`. No VibeVoice number predates this. A
  model that loops on words keeps its words and is still counted by `wer.runaway`.

### Added
- **Cross-utterance leakage gate** (#89). After every subset the harness checks
  whether transcripts carry a 6-word run of ANOTHER clip's reference and not of
  their own (`raven_eval_core/leakage.py`). Above 2 % of the subset and more than
  5 clips, the subset is not scored, gets no done marker, `.leaked_<subset>.json`
  names examples, and `raven_asr.reproduce` exits 4. Calibrated on every finished
  round-4 result: clean sets flag at most 1.12 %, the leaked Voxtral run 73 %.
- **Nemotron-3.5-Transcribe-30B-A4B**, quantized and split over two cards (#78):
  our own int8 weight-only build
  (`PhilflowIO/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-W8A16`, made by
  `serving/quantize/nemotron_transcribe_w8a16.py`: int8 per-channel RTN on the
  decoder Linears, audio encoder and everything else bf16) served W8A16 at
  tensor-parallel 2, plus its **bf16 control** (NVIDIA's release with 16 GB per
  card offloaded to host RAM, FLEURS-de only). Both load through the
  `nemo_speechlm` plugin and are not forced to German (the card's prompt says
  "Language: as spoken"). A vLLM scheme can now pin kernels with `vllm serve`
  flags as well as the environment: the new `int8-w8a16-marlin` disables the
  Humming kernel for the dense linears and passes `--moe-backend marlin` for the
  experts, and a recipe's `args` may not set a flag a scheme owns. Every vLLM
  recipe hash changes.
- **Engine groundwork for Nemotron-3.5-Transcribe-30B-A4B** (#78; its recipes
  follow with the quantized checkpoint). NeMo Speech's `nemo_speechlm` vLLM
  plugin is installed into the one vLLM 0.33.0 environment, pinned to a fork
  commit (`PhilflowIO/Speech@2bd9dcb6`) that adapts the plugin to vLLM 0.33's
  moved chat parser (upstream: NVIDIA-NeMo/Speech#16505) and corrects vLLM's
  Marlin padding for gate-less MoE experts. A vLLM recipe names
  the plugins it needs (`vllm_plugins`), and the launcher sets `VLLM_PLUGINS`
  to exactly that list for every vLLM model, so no other model's engine loads
  the plugin. The shim gains the card's chat request for the model
  (`nemotron-transcribe` family: verbatim benchmark instruction, audio_url,
  reasoning off). `serving/quantize/nemotron_transcribe_w8a16.py` is the
  committed recipe for the int8 per-channel weight-only build of the language
  model (llm-compressor 0.15.0 model-free, CPU; audio encoder, CTC head, router,
  embeddings and lm_head unchanged bf16), with its own pinned environment. Every
  vLLM recipe hash changes (launcher and vLLM requirements).
- **Voxtral-Small-24B-2507**, quantized and split over two cards (#79):
  RedHat AI's FP8 build (`RedHatAI/Voxtral-Small-24B-2507-FP8-dynamic`,
  per-channel FP8 on the language model's MLP layers; encoder, attention and
  lm_head bf16) served weight-only (W8A16, bf16 activations) through vLLM's
  Marlin kernel at tensor-parallel 2, plus its **bf16 control** (the Mistral
  checkpoint with 14 GB per card offloaded to host RAM, FLEURS-de only). The
  precision block gains an optional `control` key naming the quantized recipe,
  and a fourth checkpoint source, `third-party`, for quantized builds by someone
  other than the model's vendor. A quantized vLLM scheme must name a kernel the
  launcher can pin; `fp8-w8a16-marlin` disables the Humming kernel that vLLM
  0.33.0 ranks first on an RTX 3090.
- Every self-hosted result names its **precision** (#81). Each serving recipe
  declares `precision = {weights, activations, scheme, checkpoint,
  tensor_parallel}` — the format the weights are served in, the format the
  computation runs in, the quantization scheme (`none` for plain floating
  point), where the weights come from (`published` / `vendor` / `self`, with the
  format the checkpoint stores, so a cast is on record) and how many GPUs one
  instance is split over — and validation refuses a recipe without it. vLLM is
  started with `--dtype` / `--tensor-parallel-size` from it, the NeMo server and
  the transformers stand-in refuse to serve weights in another format. Servers
  report it as `x_raven.precision`; it is the fifth key of the `serving` block in
  every throughput pass, `summary.json` row and promoted artifact, so a change of
  precision mid-subset aborts the run (exit 3) like any change of setup, and a
  server that names its recipe but not its precision is refused. The WER table
  has a `precision` column held to each artifact's record. The existing recipes
  were backfilled from their checkpoints at the pinned commits: NeMo models and
  moonshine fp32, Whisper large-v3 / -turbo fp16, every other model bf16, and
  primeline-whisper-large-v3-german fp16 cast from a bf16 checkpoint. Blocks
  recorded before (four or three keys) stay valid.
- Every WER is published with its **runaway count**: utterances whose hypothesis
  has more than 3x the reference's flozi-strict words (`wer.runaway` in
  `benchmark.config.yaml`), as `n_runaway`, `runaway_pct` and
  `runaway_edit_share_pct` (their share of the corpus word edits) in
  `summary.json` and `expected.json`, re-derived by `make verify`, and as the
  `loops` / `loop edits %` columns of the WER table. The WER still counts them.
  Every committed WER artifact gained the three fields (all zero); no existing
  value changed.
- The serving recipe pins **decoding and output length** for every self-hosted
  model: `decoding = {mode = "greedy", max_tokens = 1024}` for vLLM and the
  transformers stand-in, sent with every request together with temperature 0 and
  repetition penalty 1.0; for NeMo the checkpoint's own decoding config, which
  the server now refuses to serve when it differs. Servers report it as
  `x_raven.decoding` and runs record it in the `serving` block. Rows measured
  before were capped by engine defaults (4,096 tokens for Phi-4, the whole context window
  elsewhere) and are not comparable on looping models; `make reparse` cuts their
  recorded output to the cap after the fact, flagged `capped_post_hoc` and
  `"exact": false`.
- A second output format: VibeVoice-ASR answers with a JSON list of timed
  speaker turns (`[{"Start","End","Speaker","Content"}, …]`), parsed in the model
  layer like MOSS's markup (`vibevoice-json`): `prediction` is the turns'
  `Content` in order, `raw_prediction` the answer, `segments` the turns. An
  answer the output cap cut mid-turn keeps the words it has. The scoring
  contract is unchanged.

### Fixed
- **A WER run no longer reads its whole split into memory** (#151). The HF
  corpora store a split in one parquet row group, and the loaders read it through
  `datasets`, which hands out one record batch per row group: the client held the
  split before it sent its first clip (3.8 GiB on avemio-german-mixed-test and on
  voxpopuli-de) and was OOM-killed next to a vLLM server under a 7 GiB cap. The
  HF-backed loaders (german-mixed, fleurs, avemio, mls-de, voxpopuli-de) now read
  their parquet files a few rows at a time with pyarrow, off the local snapshot and
  under `--streaming` alike. Same rows, same order, same ids; the throughput
  definition is unchanged (its clock starts at the first request, as before).
- **Nemotron-3.5-Transcribe W8A16 no longer dies at weight loading** (#78). vLLM
  0.33 pads the per-card MoE intermediate size (928) to a Marlin tile (960), but
  its padding assumes gated experts and NemotronH's are gate-less; the plugin's
  runtime patch now reads the shard count off the weights. Every vLLM recipe hash
  changes (vLLM requirements).
- **Voxtral-Mini-4B-Realtime transcripts no longer mix requests** (#89). vLLM
  0.33.0 decodes this streaming model past its last audio frame; in a batch the
  realtime embedding path then hands one request's audio to another, and
  transcripts continued with other clips (20 FLEURS clips: 8-11 leaked at
  concurrency 2-8). The recipe now sets `decoding.stop_at_audio_end`: the shim
  caps each request at the frames left after the prompt (the bound
  vllm-project/vllm#54516 proposes upstream). Its `gpu_mem` moves 0.6 -> 0.7:
  at 0.6 the engine refuses to start (5.1 GiB KV cache, 16384 positions need 5.7).
- **Resume no longer keeps rows measured under another setup** (#87). A
  complete subset was reused whenever the directory's `summary.json` matched the
  run — but every invocation rewrites that summary, so after the first dataset
  of a campaign was re-measured under a new commit or serving recipe, the other
  datasets' complete rows from the old one counted as done (one model: 9,799
  new rows for one dataset, 0 for seven). Reuse is now decided per subset
  against the run manifest and the serving block that subset recorded; a
  mismatch moves its files aside (`<results-dir>.superseded-<timestamp>/`) and
  re-measures it. A half-done subset under another serving block is now
  re-measured the same way instead of aborting with exit 3.
- MOSS-Transcribe-Diarize's timestamp and speaker markup (`[4.18][S01] … [13.81]`)
  is parsed out of its output in the model layer (`raven_asr.output_formats`)
  instead of being scored as words. Prediction lines of a model with an output
  format carry `raw_prediction` (the server's output) and `segments` beside the
  spoken-text `prediction`; `summary.json` names the `output_format`. Scored raw,
  the strict-de lens put MOSS at ~100 % WER on read speech, and the published
  flozi-strict lens — which drops bracketed text itself — still lost words the
  markup glued together. Runs recorded before are re-derived without inference
  by `make reparse`, which records the step under `post_hoc`. The scoring
  contract (`benchmark.config.yaml`) is unchanged; no committed artifact moves.

### Changed
- `primeline/whisper-large-v3-german` is served in **bf16**, the format its
  `model.safetensors` stores, instead of an fp16 cast (#82). The recipe hash
  changes; earlier rows of this model carry `fp16 (cast from bf16)` and are
  superseded by its run-4 re-measurement.
- The NeMo engine moves from the 3.0.0 release to NeMo Speech commit
  `b19b1a79` (reports 3.1.0), the first that honours `target_lang` in offline
  `transcribe()`. The two prompt-conditioned Nemotron models
  (nemotron-3.5-asr-streaming-0.6b, nemotron-labs-unified-asr-0.6b) are now
  forced to German (`de-DE`) and report `language_forced = true`; before they
  auto-detected the language. Every NeMo recipe hash changes and all five NeMo
  models are re-measured in run 4.
- The vLLM serving engine moves from 0.28.0 to 0.33.0 (FlashInfer 0.7.2.post1
  with its prebuilt CUDA 13.0 kernels, torch 2.14.0, transformers 5.20.2 now
  pinned too), one engine for every vLLM model. vLLM rows measured on 0.28.0
  are not comparable to rows on 0.33.0; each row's `serving` block names its
  engine, and every vLLM model is re-measured on the new one.
- The vLLM environment adds `flashinfer-cubin` (0.7.2.post1, beside
  `flashinfer-python` and `flashinfer-jit-cache` of the same version). vLLM 0.33
  enables FlashInfer only when that package is present or a CUDA toolkit is, so
  on the GPU host every vLLM model so far started with FlashInfer disabled and
  the jit-cache unused. With it, the kernels the pins name are the ones that run;
  vLLM rows served without it are not part of a published round.
- `granite-speech-4.1-2b-plus` serves IBM's re-trained 2026-10-21 checkpoint
  (`e69efe37`), which vLLM loads from 0.33.0 on, instead of the one the
  September sweep measured. Every other vLLM and transformers recipe was
  already at its repo's newest commit.

### Fixed
- Every vLLM and transformers serving recipe pins the Hugging Face commit it
  loads (`revision`, required). IBM re-uploaded `granite-speech-4.1-2b-plus` on
  2026-10-21 as a re-trained model with renamed weights, which vLLM 0.28.0 cannot
  load; the unpinned recipe had silently followed it. Granite is pinned to the
  checkpoint the September sweep served; every other recipe to its repo's
  current main (2026-11-02), the weights the running round loads anyway.
- The four NeMo recipes pin their Hugging Face commit too. `ASRModel.from_pretrained`
  takes no revision, so each NeMo recipe now names its `.nemo` file
  (`checkpoint_file`, required); the launcher downloads it at the pin and the
  server restores that file and reports the pin in `/health` (`model_revision`).
  Pinned to the commits the November round loads. This changes how parakeet-tdt,
  canary and nemotron are loaded (`restore_from` on the same file instead of
  `from_pretrained`), so a pinned start should reproduce the current rows within
  batching tolerance before the next round relies on it.

### Added
- The serving recipe of the 14 self-hosted models is part of the repo
  (`serving/`): engine pins, one declarative recipe per model
  (`serving/recipes.toml`), the launcher, the NeMo micro-batching server and the
  OpenAI-compatible shim. The servers report `x_raven.engine`, `x_raven.recipe`
  (`id` + SHA-256 over the recipe and the files that execute it) and
  `x_raven.batching`. Each throughput pass and each `summary.json` result row
  records this as `serving` (`null` for servers that report none and for hosted
  APIs); a change of serving setup during a run, or against the passes of a
  subset being resumed, aborts like a served-model mismatch (`reproduce` exit 3).
  `promote` carries it; `make verify` holds a row's block to its passes and
  accepts artifacts without one. Self-hosted rows reproduce to character-level
  batching tolerance, not bit-exactly.
- WER runs record throughput. Every pass over a subset (a resumed subset has
  several) appends its wall time, requests, successes, transcribed audio,
  concurrency, adapter and hardware label (`RAVEN_EVAL_HARDWARE`, never
  detected) to `throughput_<subset>.jsonl` — on SIGTERM too, flagged
  `interrupted`. Each `summary.json` result gets a `throughput` block (`rtfx` =
  `total_audio_s / total_wall_s`, `utterances_per_s`, `comparable` false when
  passes ran at different concurrency or hardware); `promote` carries the passes
  into the artifact. `make verify` does not reproduce throughput — it fails a
  block whose totals or ratios contradict its passes, and accepts artifacts
  without one.
- Self-hosted WER models bind to two endpoint env vars by server type
  (`NEMO_BENCH_URL`, `VLLM_BENCH_URL`, optional `BENCH_STT_API_KEY`); five more
  are registered (Qwen3-ASR-1.7B, Voxtral-Mini-3B-2507, whisper-large-v3,
  moonshine-streaming-small-de, nemotron-3.5-asr-streaming-0.6b). The adapter
  sends 16 kHz audio and aborts the run when the server reports serving another
  model (`x_raven.model`). Replaces `VLLM_PRIMELINE_*`, `NEMO_BENCH_API_KEY` and
  `VLLM_BENCH_API_KEY`.
- WER runs resume per utterance: predictions are appended as they arrive, a
  rerun requests only missing or failed utterances, and the final file and
  scores equal an uninterrupted run's. `reproduce --concurrency`, and an exit
  status that is 0 only for a complete subset.
- WER datasets are read from a local copy at the pinned revision; streaming from
  the Hub is opt-in (`--streaming`). `python -m raven_asr.prefetch` fetches ahead
  of a run; `RAVEN_EVAL_CACHE_DIR` moves every archive-backed corpus (xSID's
  default moves from `~/.cache/raven-eval` to `~/.cache/raven.eval`).
- Every Tier-2 `summary.json`, WER and DER, embeds a run manifest and a
  `schema_version` (table above). `make verify` and `make promote` reject a
  version they do not know, and a version-2 summary without a well-formed
  manifest.
- `benchmark.config.yaml` is loaded through a strict schema
  (`raven_eval_core/contract.py`): an unknown or missing key fails the load
  instead of being read as "not set".
- `artifacts/SHA256SUMS`: a sha256 manifest over every file under `artifacts/`,
  written by `make manifest`. `make verify` (and CI) fail before re-scoring if any
  file is modified, missing or unlisted.
- The `results-YYYY-MM-DD` release convention: one tag per published result
  round, so a cited number points at fixed bytes.
- `n_dropped` / `dropped_by_reason` on every result row of a run's
  `summary.json`, and carried by promotion into `expected.json`: corpus rows the
  loader could not yield (`empty_reference`, `reference_missing`,
  `clip_missing`, `undecodable`) and that were therefore never attempted. Every
  loader counts them instead of skipping silently; an undecodable clip is a
  counted drop rather than an aborted run. Drops do not block promotion.
  `make verify` holds a committed count to its own breakdown; artifacts promoted
  before the counters existed do not carry the fields and are not failed for it.
  Measured on the full FHNW public half: 2,875 of 2,875 rows yield a clip.
- A conflict-of-interest statement above the result tables in `README.md` and
  `BENCHMARKS.md`, naming the systems Raven's own product runs.

### Changed
- A WER run resumes a finished subset only if it was measured under the same
  commit, lockfile, libraries and config as the resuming run; otherwise the
  subset is re-run. One summary holds one manifest, so it can only describe
  results that share one.

## 2026-09-19 — untagged

### Changed
- WER is aligned **per utterance** and then summed over the corpus. Before, a
  subset was concatenated into one sentence first, so errors cancelled across
  clip boundaries. Unchanged on the flozi subsets and FLEURS (largest move
  +0.001 pp); VoxPopuli and the two Swiss sets had read 0.26–0.85 pp low.
- A failed request is recorded as a prediction line and fails `make verify`;
  `n_samples` in `expected.json` binds each predictions file to its length. A WER
  over only the clips a model finished is no longer publishable.
- DER and WER share one seeded bootstrap (`raven_eval_core.bootstrap`). A paired
  comparison fails when a file exists for only one model instead of dropping it.

### Added
- A 95 % bootstrap interval over utterances on every WER (`wer.uncertainty` in
  `benchmark.config.yaml`), committed to `expected.json` and re-derived by verify.
- WER artifacts record `model_revision` and a per-result `dataset_revision` (or
  archive sha256); `flozi00/asr-german-mixed-evals` is pinned to `9c34cbcc`.
- Sortformer artifacts record the latency preset they were measured at.

## 2026-09-18 — untagged

### Added
- `wer_strict_de_pct` (the benchmark page's strict-de, length-weighted lens) and
  BLEU for every `bleu+wer` subset are written at promote and re-scored by verify.
- Dataset `avemio-german-mixed-test`.

## 2026-09-05 — untagged

### Changed
- The streaming operating point (latency preset) is pinned in
  `benchmark.config.yaml` and asserted against the adapter: the same Sortformer
  v2 checkpoint reads 8.98 or 9.82 % on CALLHOME-de depending on it.
- Training-data overlap is stated per corpus beside the rows it affects
  (DiariZen was trained on AMI and VoxConverse).

## 2026-09-04 — untagged

### Changed
- Each DER collar carries its **own** miss/FA/confusion decomposition, and both
  aggregations (corpus `Σerr/Σtotal` and file-mean) are published;
  `expected.json` holds all ten scalars and verify re-checks every one.
  `der.aggregation` joins the contract file.
- Hosted diarizers are scored with the shared turn folding, local ones without
  it; the page no longer claims an identical protocol across the two lanes.
- Every diarization dataset must declare its spoken language, passed to every
  adapter.

### Added
- Seeded 10 000-resample bootstrap intervals over files, DER by reference speaker
  count, overlap fraction and boundary offsets (`make analyse`).
- The published tables are bound to their artifacts in both directions
  (`tests/test_published_table.py`).
- The `dscore`/md-eval cross-check was executed for the first time; four defects
  fixed, collar conversion (`dscore --collar X` = pyannote collar `2X`) pinned.

## 2026-09-03 — untagged

### Added
- BLEU for translation-shaped corpora (sacrebleu, 13a, case-sensitive, exp
  smoothing, corpus aggregation); a changed BLEU signature fails verify.
- Datasets: FLEURS, MLS-de, VoxPopuli-de, the Swiss SPC and FHNW corpora, the
  Bavarian xSID probe and its Standard-German control.
- Licence and shippability are data on each diarizer spec; no winner mark on a
  non-shippable row.
- `tests/test_dataset_contract.py`: every dataset in the contract has a loader
  and vice versa.

### Changed
- One flag (`eligible_for_aggregate`) keeps every dialect corpus out of
  cross-dataset averages.
- Hosted diarizers are pinned by an explicit vendor model version, never an
  alias; word-level labels are folded into turns by one shared rule.

## 2026-09-02 — untagged

### Changed
- Every dataset and diarizer is pinned to an immutable 40-hex revision, enforced
  by a test. AMI test split added.

## 2026-07-31 — untagged

### Added
- Initial protocol: flozi-strict corpus WER, DER at collar 0.0 and 0.25 with
  overlap scored, and `make verify` re-scoring every committed artifact.
