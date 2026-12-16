# Raven's German STT benchmark, December 2026: data and scripts

56 German speech recognition systems (commercial APIs and self-hosted open models) measured under one protocol: same test sets, same text normalization, same statistics. This folder holds the tables, figures and scripts behind the results, as of 2026-12-14, that the per-utterance model outputs in `artifacts/` don't already cover.

The benchmark runs in two stages. Stage 1 screens all 56 systems on a common subset of 198 utterances. Stage 2 re-measures the APIs of the stage-1 top group, and the 23 open models, on the four full test sets (16,023 utterances each).

Only the four public test sets are in here (avemio CV+MLS mix, FLEURS de, MLS German, VoxPopuli de), and only rows whose audio license permits publication (`audio_publishable = true` in the eval database). No customer or internal recordings, no API keys, and no API transcripts: for the commercial APIs this folder holds per-utterance WER and character-edit counts only.

## Layout

All data files are in `tables/`, all scripts in `scripts/`, the figures in `figures/`. Scripts read and write `tables/` and `figures/` only.

### Figures

| File | What it shows |
|---|---|
| `figures/fig1_subset_wer.png` | Stage 1: WER with 95 % intervals of all 56 systems on the common subset |
| `figures/fig2_stage2_full.png` | Stage 1 against stage 2: the top-group APIs on the subset and on the full test sets |
| `figures/fig3_api_price_vs_wer.png` | List price per 1,000 audio minutes against WER for the APIs |
| `figures/fig4_open_throughput_vs_wer.png` | Throughput (RTFx on RTX 3090) against WER for the open models |
| `figures/fig5_rare_words.png` | Miss rate on rare vs frequent words, open models |
| `figures/fig6_leaderboard_vs_production.png` | Difference to primeline Parakeet (German): public corpora vs the internal production case study |

### Data

| Path | What it is |
|---|---|
| `queries.sql` | Every SQL statement behind a published number, run against the read-only eval database. Stage 1 frozen to runs before 2026-12-13 (Q0–Q13); stage 2 listed by run ID (Q14). |
| `tables/utterances.csv.gz` | Output of Q5a: strict-lens WER (plus permissive and verbatim WER) and reference length per system and utterance. 56 systems on the common subset; the 23 open models on the full sets. Input of `stats.py`. |
| `tables/utterances_api_full.csv.gz` | Output of Q14: per-utterance strict-lens WER and reference length of the six stage-2 APIs on the full sets (plus the Cohere Transcribe 2.0 cross-check run), with run ID. No hypothesis text. |
| `tables/cer_units_full.csv.gz` | Per-utterance character edits and reference characters (strict-normalized) of the six stage-2 APIs and Cohere Transcribe 2.0 on the full sets. Input of the CER intervals and tests. Written by `api_full.py` from the API transcripts (not published). |
| `tables/subset_wer.csv`, `tables/subset_bootstrap.csv`, `tables/subset_meta.json` | Stage 1: point estimates, bootstrap intervals and rank ranges on the common subset. The p-value columns in `subset_bootstrap.csv` are bootstrap tail shares; the reported tests are in `permutation_tests.csv`. |
| `tables/full_wer_api.csv`, `tables/full_paired_api.csv`, `tables/full_cer.csv` | Stage 2, APIs of the top group on the full test sets: WER with bootstrap interval and per corpus, paired Δ WER to Cohere Transcribe 2.0, CER with interval and Δ CER. |
| `tables/full_wer_box.csv`, `tables/full_paired.csv` | 23 open models on the full test sets: WER, intervals, per corpus, paired differences to the best open model. |
| `tables/permutation_tests.csv` | All paired tests: stratified sign-flip permutation tests (10,000 permutations, seed 20261213) with Holm correction per family (subset vs best system, subset vs best open model, full sets vs best open model, full sets vs primeline Parakeet, stage-2 APIs vs Cohere Transcribe 2.0 on WER and on CER), with the bootstrap p-values next to them. |
| `tables/subsampling_power.csv` | How large a test subset must be: rank stability, top-1 recovery and permutation power for k = 50…800 utterances per corpus. |
| `tables/compounds_full.csv` | Pooled WER with and without compound split/merge errors for the 29 full-set systems. |
| `tables/err_box.json` | Error profile (substitutions, insertions, deletions, compound errors, near misses, rare vs frequent words) of the 23 open models per corpus, from `artifacts/`. |
| `tables/api_full_results.json` | Stage-2 APIs: aggregated error profile, numeric-entity hit rate, strict / digit-free / flozi-strict means and the score of the new run on the same 198 subset utterances; plus CER of the open models. Aggregates only; computed by `api_full.py` from the (unpublished) API transcripts. |
| `tables/err_subset.json` | Error profile on the common subset (APIs with stored hypotheses, open models for comparison). |
| `tables/numbers_sensitivity.csv`, `tables/numbers_refs.json` | How number spelling moves the score: strict vs flozi-strict vs strict without digit utterances; inventory of references with years and ordinals. |
| `tables/overlap.csv`, `tables/overlap_pairs.json` | The 26 clips shared by the CV+MLS mix and MLS, and the effect of dropping them. |
| `tables/api_price.csv` | List price per API with billing basis, note, source URL and check date ("(added)" = date the price entered the table; "unknown"/"unverified" where no price could be confirmed). |
| `tables/appendix_c.csv` | Endpoint, model id, language and flags each API was called with. |
| `tables/throughput_box.csv` | RTFx per open model (Q9), concurrency, GPUs, precision. |
| `tables/betrieb_public_vs_primeline.csv` | Paired differences to primeline Parakeet (German) on the four public corpora. |
| `tables/betrieb_production_aggregates.csv` | Production case study: aggregates only (no text, no meeting names, no track ids). **Not re-computable** (see below). |
| `tables/summ.json`, `tables/campaign_ids.json` | Run summaries of the measurement campaigns in `artifacts/` and the mapping from campaign label to database id. |
| `tables/tables.md` | Markdown versions of the result tables, written by `build_figures.py`. |

### Scripts

| Script | Recomputes | Needs |
|---|---|---|
| `stats.py` | Point estimates, bootstrap intervals and ranks for stage 1, stage 2 (WER, Δ WER, CER, Δ CER) and the open models on the full sets; overlap check | `tables/` |
| `permutation.py` | All paired permutation tests with Holm correction | `tables/` (imports `stats.py`) |
| `subsampling_and_compounds.py` | Subset-size power analysis; compound-free WER | `tables/` |
| `betrieb.py` | Differences to primeline Parakeet on the public corpora; `fig6` (public panel computed, production panels from the aggregates) | `tables/`, matplotlib |
| `err.py` | Error profile of the 23 open models | `artifacts/2026-1[12]-campaign-*` |
| `number_spelling.py` | Number-spelling sensitivity, open-model rows | `artifacts/2026-1[12]-campaign-*` |
| `build_figures.py` | `fig1` to `fig5` and `tables.md` | `tables/`, matplotlib |
| `api_full.py` | CER of the open models (from `artifacts/`); for the stage-2 APIs the WER/CER means, the digit-free strict mean and the same-198 score of the new run, from the per-utterance files. Keeps the transcript-based API fields of `api_full_results.json` as committed. | `artifacts/`, `tables/`; run `err.py` first (writes `refs.json`) |
| `err_api.py`, `api_full_export.py` | API error profile on the common subset; Q14 export. Committed for transparency; they need the API transcripts (Q13) or database access and can't run from a clone. | not public |

## Reproduce

From the repository root, after `uv sync`. No GPU, no API key, no database; a few minutes on a laptop CPU.

**Check out the commit the published numbers were computed at, `6ada15c`, first** (`git worktree add ../raven.eval-stt-2026-12 6ada15c`). The strict lens used for these numbers is `normalize_strict_de` as it was then: digits spelled with `num2words`, years as cardinals, ordinals as cardinals, clitics split. Issue #156 later changed that lens so that every written convention of the same number or clitic scores the same, so `err.py`, `number_spelling.py` and `api_full.py` on a later commit compute the corrected lens, not the published numbers. The database tables (`utterances*.csv.gz`) were scored by the original lens and do not change.

```
uv run python papers/2026-12-stt-benchmark-de/scripts/stats.py                       # estimates, intervals, ranks, CER
uv run python papers/2026-12-stt-benchmark-de/scripts/permutation.py                 # paired permutation tests, Holm
uv run python papers/2026-12-stt-benchmark-de/scripts/subsampling_and_compounds.py   # subset-size power analysis, compounds
uv run python papers/2026-12-stt-benchmark-de/scripts/err.py                         # error profile, open models, from artifacts/
uv run python papers/2026-12-stt-benchmark-de/scripts/number_spelling.py             # number spelling, open models
uv run python papers/2026-12-stt-benchmark-de/scripts/api_full.py                    # open-model CER, API same-198 score and means (after err.py)
uv run --with matplotlib python papers/2026-12-stt-benchmark-de/scripts/build_figures.py   # fig1 to fig5
uv run --with matplotlib python papers/2026-12-stt-benchmark-de/scripts/betrieb.py         # public vs production, fig6
git status papers/2026-12-stt-benchmark-de    # shows whether anything changed
```

All random steps use fixed seeds (20261213; 20261214 for the subsampling), so the committed CSVs and JSONs are reproduced as committed. Two exceptions that are not changes in content: the PNGs differ in embedded metadata but are pixel-identical, and `api_full_results.json` can differ in the last floating-point digit (about 1e-14), because the committed file was written with Python ≥ 3.12, whose `sum()` rounds differently from 3.11. Without the API hypotheses, `number_spelling.py` and `api_full.py` keep the committed API rows and rewrite only what the public files determine. `build_figures.py --de` also writes German variants (`*_de.png`).

Runtime on a laptop CPU: `stats.py` about 5 s, `permutation.py` about 20 s (about 3 min CPU time across cores), `err.py` 30 s, `number_spelling.py` 45 s, `api_full.py` 20 s, the figure scripts a few seconds each. `subsampling_and_compounds.py` draws 10,000 subsets and runs 5,000 permutation tests; it is the heaviest step (several minutes of CPU); `--compounds-only` skips the power analysis.

## What cannot be recomputed from this folder

- **API rows of the error and number-spelling analyses** (error profiles on the full sets and on the common subset, number-spelling sensitivity, and the numeric-entity hit rate of the stage-2 APIs): they need the API transcripts, which are not redistributed because not every provider's terms allow it. Their per-utterance WER and character edits are here, so the API WER and CER of stage 1 and stage 2 (including the same-198 score of the new run) can be recomputed; the aggregates of the rest are in `api_full_results.json` and `err_subset.json`.
- **Production case study** (the production numbers in `betrieb_production_aggregates.csv` and the two production panels of `fig6`): internal meeting recordings, which do not leave Raven's infrastructure, and parliament recordings without an open licence. Only aggregates are here; `fig6` is also committed as rendered.
- **Systems without stored hypotheses**: 14 stage-1 rows (seven APIs and the seven rented-GPU rows, all run in June 2026) have only the WER stored at run time; they can't be re-scored under another lens.

## Notes

- Two commercial providers whose terms of use prohibit publishing benchmark results were measured but are not published. Their rows are not in any file here; `queries.sql` selects only the published models. The scripts can re-apply an unpublished exclusion list (one model id per line) via the environment variable `RAVEN_EXCLUDED_MODELS`; the committed tables don't need it.
- The original strict lens spells digits out with `num2words` and is therefore not neutral to how a system writes years and ordinals; `numbers_sensitivity.csv` measures the effect. The current lens is not (#156); see Reproduce.
- Some file names, labels and script output still carry the numbering of an earlier write-up (for example "T2" in `tables.md` or "Table 4" inside `fig6`); the descriptions above are authoritative.
- `tables/refs.json` (written by `err.py`) and the API transcript dumps are git-ignored (`.gitignore` in this folder).
