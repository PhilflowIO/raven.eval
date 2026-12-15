# A Single-Protocol Benchmark of 56 German Speech Recognition Systems: paper artifacts (v7, 2026-12-14)

Everything behind the numbers in the preprint "A Single-Protocol Benchmark of 56 German Speech Recognition Systems: Significance Testing, Normalization Effects and Error Analysis" (v7, 2026-12-14) that the per-utterance model outputs in `artifacts/` don't already cover.

Only the four public test sets are in here (avemio CV+MLS mix, FLEURS de, MLS German, VoxPopuli de), and only rows whose audio license permits publication (`audio_publishable = true` in the eval database). No customer or internal recordings, no API keys, and no API transcripts: for the commercial APIs this folder holds per-utterance WER and character-edit counts only.

## Layout

All data files are in `tables/`, all scripts in `scripts/`, the figures in `figures/`. Scripts read and write `tables/` and `figures/` only. Table and figure numbers below are those of the arXiv PDF.

| Figure in the paper | File |
|---|---|
| 1 Stage 1 screening | `figures/fig1_subset_wer.png` |
| 2 Stage 1 against stage 2 | `figures/fig2_stage2_full.png` |
| 3 Rare vs frequent words | `figures/fig5_rare_words.png` |
| 4 Price vs WER | `figures/fig3_api_price_vs_wer.png` |
| 5 Throughput vs WER | `figures/fig4_open_throughput_vs_wer.png` |
| 6 Leaderboard vs production | `figures/fig6_leaderboard_vs_production.png` |

The file names are those of the paper's LaTeX source, where the figure labels f1–f6 follow the file names, not the printed order.

| Path | What it is | Paper |
|---|---|---|
| `queries.sql` | Every SQL statement behind a number in the paper, run against the read-only eval database. Stage 1 frozen to runs before 2026-12-13 (Q0–Q13); stage 2 listed by run ID (Q14). | all |
| `tables/utterances.csv.gz` | Output of Q5a: strict-lens WER (plus permissive and verbatim WER) and reference length per system and utterance. 56 published systems on the common subset; the 23 open models on the full sets (16,023 utterances each). Input of `stats.py`. | Tables 2, 4 |
| `tables/utterances_api_full.csv.gz` | Output of Q14: per-utterance strict-lens WER and reference length of the six stage-2 APIs on the full sets (plus the Cohere Transcribe 2.0 cross-check run), with run ID. No hypothesis text. | Table 3, Figure 2 |
| `tables/cer_units_full.csv.gz` | Per-utterance character edits and reference characters (strict-normalized) of the six stage-2 APIs and Cohere Transcribe 2.0 on the full sets. Input of the CER intervals and tests. Written by `api_full.py` from the API transcripts (not published). | Table 3 (CER, Δ CER) |
| `tables/subset_wer.csv`, `tables/subset_bootstrap.csv`, `tables/subset_meta.json` | Stage 1: point estimates, bootstrap intervals and rank ranges on the 198-utterance common subset. The p-value columns in `subset_bootstrap.csv` are bootstrap tail shares; the paper's tests are in `permutation_tests.csv`. | Table 2, Figure 1 |
| `tables/full_wer_api.csv`, `tables/full_paired_api.csv`, `tables/full_cer.csv` | Stage 2: WER with bootstrap interval and per corpus, paired Δ WER to Cohere Transcribe 2.0, CER with interval and Δ CER. | Table 3, Figure 2 |
| `tables/full_wer_box.csv`, `tables/full_paired.csv` | 23 open models on the full sets: WER, intervals, per corpus, paired differences to the best open model. | Table 4, Figure 5 |
| `tables/permutation_tests.csv` | The paper's paired tests: stratified sign-flip permutation tests (10,000 permutations, seed 20261213) with Holm correction per family (subset vs best system, subset vs best open model, full sets vs best open model, full sets vs primeline Parakeet, stage-2 APIs vs Cohere Transcribe 2.0 on WER and on CER), with the bootstrap p-values next to them. | Tables 2–4, 11 |
| `tables/subsampling_power.csv`, `tables/compounds_full.csv` | Subset-size power analysis (rank stability, top-1 recovery, permutation power for k = 50…800 per corpus) and pooled WER with and without compound split/merge errors for the 29 full-set systems. | Section 5.2, 6.1 |
| `tables/err_box.json` | Error profile of the 23 open models per corpus (from `artifacts/`). | Table 5, Figure 3 |
| `tables/api_full_results.json` | Aggregated error profile, numeric-entity hit rate, strict / digit-free / flozi-strict means and the same-198 score of the six stage-2 APIs, plus CER of the open models. Aggregates only; computed by `api_full.py` from the (unpublished) API transcripts. | Tables 3, 4 (CER), 5, 9 |
| `tables/err_subset.json` | Error profile on the common subset (APIs with stored hypotheses, open models for comparison). | Table 7 (Appendix B) |
| `tables/numbers_sensitivity.csv`, `tables/numbers_refs.json` | Strict vs flozi-strict vs strict without digit utterances; inventory of references with years and ordinals. | Table 9 (Appendix D), Section 6.4 |
| `tables/overlap.csv`, `tables/overlap_pairs.json` | The 26 clips shared by the CV+MLS mix and MLS, and the effect of dropping them. | Section 2 |
| `tables/api_price.csv` | List price per API with billing basis, note, source URL and check date ("(added)" = date the price entered the table; "unknown"/"unverified" as in Appendix C). | Table 8 (Appendix C), price columns of Tables 2 and 3, Figure 4 |
| `tables/appendix_c.csv` | Endpoint, model id, language and flags each API was called with. | Table 8 (Appendix C) |
| `tables/throughput_box.csv` | RTFx per open model (Q9), concurrency, GPUs, precision. | Table 4, Figure 5, Section 7.2 |
| `tables/betrieb_public_vs_primeline.csv` | Paired differences to primeline Parakeet (German) on the four public corpora. | Table 11 column "Corpora", Figure 6 first panel |
| `tables/betrieb_production_aggregates.csv` | The production case-study numbers exactly as printed in the paper: aggregates only (no text, no meeting names, no track ids). **Not re-computable** (see below). | Tables 10, 11, Figure 6 |
| `tables/summ.json`, `tables/campaign_ids.json` | Run summaries of the campaigns in `artifacts/` and the mapping from campaign label to database id. | Table 6 (Appendix A) |
| `tables/tables.md` | Markdown snippets of the tables, written by `build_figures.py`. | – |
| `figures/` | The six figures as rendered for the paper (mapping above). | Figures 1–6 |

Scripts in `scripts/`:

| Script | Recomputes | Needs |
|---|---|---|
| `stats.py` | Point estimates, bootstrap intervals and ranks of Tables 2, 3 (WER, Δ WER, CER, Δ CER) and 4; overlap check | `tables/` |
| `permutation.py` | All paired permutation tests with Holm correction | `tables/` (imports `stats.py`) |
| `subsampling_and_compounds.py` | Subset-size power analysis; compound-free WER | `tables/` |
| `betrieb.py` | Table 11 column "Corpora"; Figure 6 (public panel computed, production panels from the aggregates) | `tables/`, matplotlib |
| `err.py` | Error profile of the 23 open models (open-model rows of Table 5, Figure 3) | `artifacts/2026-1[12]-campaign-*` |
| `number_spelling.py` | Open-model rows of Table 9 | `artifacts/2026-1[12]-campaign-*` |
| `build_figures.py` | Figures 1–5 and `tables.md` | `tables/`, matplotlib |
| `api_full.py` | CER column of Table 4 (open models, from `artifacts/`); for the stage-2 APIs the WER/CER means, the digit-free strict mean and the "Same 198, new run" column of Table 3, from the per-utterance files. Keeps the transcript-based API fields of `api_full_results.json` as committed. | `artifacts/`, `tables/`; run `err.py` first (writes `refs.json`) |
| `err_api.py`, `api_full_export.py` | API rows of Table 7 (common subset); Q14 export. Committed for transparency; they need the API transcripts (Q13) or database access and can't run from a clone. | not public |

## Reproduce

From the repository root, after `uv sync`. No GPU, no API key, no database; a few minutes on a laptop CPU.

**Check out the commit the paper was published at, `6ada15c`, first** (`git worktree add ../raven.eval-paper-v7 6ada15c`). The paper's strict lens is `normalize_strict_de` as it was then: digits spelled with `num2words`, years as cardinals, ordinals as cardinals, clitics split (Section 6.4, Appendix D). Issue #156 later changed that lens so that every written convention of the same number or clitic scores the same, so `err.py`, `number_spelling.py` and `api_full.py` on a later commit compute the corrected lens, not the paper's numbers. The database tables (`utterances*.csv.gz`) were scored by the paper's lens and do not change.

```
uv run python papers/2026-12-stt-benchmark-de/scripts/stats.py                       # Tables 2-4: estimates, intervals, ranks, CER
uv run python papers/2026-12-stt-benchmark-de/scripts/permutation.py                 # paired permutation tests, Holm
uv run python papers/2026-12-stt-benchmark-de/scripts/subsampling_and_compounds.py   # Section 5.2 power analysis, Section 6.1 compounds
uv run python papers/2026-12-stt-benchmark-de/scripts/err.py                         # Table 5 / Figure 3, open models, from artifacts/
uv run python papers/2026-12-stt-benchmark-de/scripts/number_spelling.py             # Table 9, open models
uv run python papers/2026-12-stt-benchmark-de/scripts/api_full.py                    # Table 4 CER, Table 3 same-198 / means (after err.py)
uv run --with matplotlib python papers/2026-12-stt-benchmark-de/scripts/build_figures.py   # Figures 1-5
uv run --with matplotlib python papers/2026-12-stt-benchmark-de/scripts/betrieb.py         # Table 11 "Corpora", Figure 6
git status papers/2026-12-stt-benchmark-de    # shows whether anything changed
```

All random steps use fixed seeds (20261213; 20261214 for the subsampling), so the committed CSVs and JSONs are reproduced as committed. Two exceptions that are not changes in content: the PNGs differ in embedded metadata but are pixel-identical, and `api_full_results.json` can differ in the last floating-point digit (about 1e-14), because the committed file was written with Python ≥ 3.12, whose `sum()` rounds differently from 3.11. Without the API hypotheses, `number_spelling.py` and `api_full.py` keep the committed API rows and rewrite only what the public files determine. `build_figures.py --de` also writes German variants (`*_de.png`).

Runtime on a laptop CPU: `stats.py` about 5 s, `permutation.py` about 20 s (about 3 min CPU time across cores), `err.py` 30 s, `number_spelling.py` 45 s, `api_full.py` 20 s, the figure scripts a few seconds each. `subsampling_and_compounds.py` draws 10,000 subsets and runs 5,000 permutation tests; it is the heaviest step (several minutes of CPU); `--compounds-only` skips the power analysis.

## What cannot be recomputed from this folder

- **API rows of the error and number-spelling analyses** (Tables 5, 7 and 9, and the "Numbers hit" column of Table 3): they need the API transcripts, which are not republished because not every provider's terms allow it. Their per-utterance WER and character edits are here, so the API WER and CER columns of Tables 2 and 3 (including "Same 198, new run") can be recomputed; the aggregates of the rest are in `api_full_results.json` and `err_subset.json`.
- **Production case study** (Appendix E, Tables 10 and 11 except the "Corpora" column, Figure 6 panels 2 and 3): internal meeting recordings, which do not leave Raven's infrastructure, and parliament recordings without an open licence. Only the printed aggregates are here, in `betrieb_production_aggregates.csv`; Figure 6 is also committed as rendered.
- **Systems without stored hypotheses**: 14 stage-1 rows (seven APIs and the seven rented-GPU rows, all run in June 2026) have only the WER stored at run time; they can't be re-scored under another lens.

## Notes

- Two commercial providers whose terms of use prohibit publishing benchmark results were measured but are not published. Their rows are not in any file here; `queries.sql` selects only the published models. The scripts can re-apply an unpublished exclusion list (one model id per line) via the environment variable `RAVEN_EXCLUDED_MODELS`; the committed tables don't need it.
- The paper's strict lens spells digits out with `num2words` and is therefore not neutral to how a system writes years and ordinals; see Section 6.4 and Appendix D of the paper. The current lens is (#156); see Reproduce.
- `tables/refs.json` (written by `err.py`) and the API transcript dumps are git-ignored (`.gitignore` in this folder).
