# Which Speech Recognizer Is Best for German? Paper artifacts (v3, 2026-12-13)

Everything behind the numbers in the preprint "Which Speech Recognizer Is Best for German? 56 Systems on Four Open Corpora, With Price and Throughput per RTX 3090" that the per-utterance model outputs in `artifacts/` don't already cover.

Only the four public test sets are in here (avemio CV+MLS mix, FLEURS de, MLS German, VoxPopuli de), and only rows whose audio license permits publication (`audio_publishable = true` in the eval database). No customer or internal recordings, no API keys.

## Layout

| Path | What it is |
|---|---|
| `queries.sql` | Every SQL statement behind a number in the paper, run against the read-only eval database. Frozen to runs before 2026-12-13. |
| `tables/utterances.csv.gz` | Output of Q5a: strict-lens WER, permissive and verbatim WER and reference length per system and utterance, 56 published systems. Input of `scripts/stats.py`. |
| `tables/subset_wer.csv`, `tables/subset_bootstrap.csv`, `tables/subset_meta.json` | Table 2: point estimates, bootstrap intervals, rank ranges, Holm-corrected paired tests (vs best system and vs best open model). |
| `tables/full_wer_box.csv`, `tables/full_paired.csv` | Table 3: 23 open models on the full test sets, bootstrap intervals, tests against the best open model. |
| `tables/throughput_box.csv` | RTFx per model (Q9), concurrency, GPUs, precision. |
| `tables/api_price.csv` | List price per API with billing basis, note, source URL and last check date. Speechmatics is excluded (unverifiable price). |
| `tables/appendix_c.csv` | Endpoint, model id, language and flags each API was called with. |
| `tables/numbers_sensitivity.csv`, `tables/numbers_refs.json` | Section 6.4 / Table 6: strict vs flozi-strict vs strict without digit utterances; inventory of references with years and ordinals. |
| `tables/overlap.csv`, `tables/overlap_pairs.json` | The 26 clips shared by the CV+MLS mix and MLS, and the effect of dropping them. |
| `tables/err_box.json`, `tables/err_subset.json` | Error analysis (Tables 4 and 5). |
| `tables/summ.json`, `tables/campaign_ids.json` | Run summaries of the campaigns in `artifacts/` and the mapping from campaign label to database id. |
| `scripts/` | `stats.py` (bootstrap, ranks, Holm), `number_spelling.py`, `err.py` / `err_api.py` (error analysis), `build_figures.py`. |
| `figures/` | The four figures as rendered for the paper. |

## Reproduce

From the repository root, with the project environment (`uv sync`):

```
uv run python papers/2026-12-stt-benchmark-de/scripts/stats.py            # Tables 2 and 3, tests
uv run python papers/2026-12-stt-benchmark-de/scripts/number_spelling.py  # Table 6 (open models; APIs need Q13)
uv run python papers/2026-12-stt-benchmark-de/scripts/err.py              # Table 4 from artifacts/
uv run --with matplotlib python papers/2026-12-stt-benchmark-de/scripts/build_figures.py
```

`stats.py` uses a fixed seed (20261213) and reproduces the committed CSVs byte for byte. `err_api.py` and the API rows of `number_spelling.py` need the API hypotheses (Q13), which are not committed because not every provider's terms allow republishing them; their per-utterance WER is in `tables/utterances.csv.gz`.

## Notes

- 14 systems have no stored hypotheses (seven APIs and the seven rented-GPU rows, all run in June 2026). Their WER is the value stored at run time; they can't be re-scored under another lens.
- Three API systems from two providers were measured but are not published: their public terms of use prohibit publishing benchmark results. They are filtered out in `queries.sql` and `scripts/stats.py`, with the reason next to the filter. Permission has been requested.
- The strict lens spells digits out with `num2words` and is therefore not neutral to how a system writes years and ordinals. See Section 6.4 of the paper and `tables/numbers_sensitivity.csv`.
