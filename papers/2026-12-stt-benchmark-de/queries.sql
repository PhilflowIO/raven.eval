-- Raven's German STT benchmark, December 2026. Every SQL statement that produced a
-- published number (as of 2026-12-14). Database: raven_eval (read-only route pg-eval),
-- stage 1 executed 2026-12-13, stage 2 (Q14) 2026-12-14. Lens: wer_strict (flow.raven api/scripts/lib/wer_metrics.py,
-- normalize_strict_de). Corpus WER = sum(edits) / sum(reference words), with
-- edits = wer_strict * ref_word_count. This also counts empty hypotheses, for
-- which the sub/ins/del_ columns are 0 by construction (Q3).
-- Row selection everywhere: successful rows, audio_publishable = true,
-- fixture_lang = 'de', the four corpora below; one row per (model_id, fixture_id):
-- the latest run (eval_runs.ts DESC), then run_idx ASC.
-- Freeze: only runs before 2026-12-13 (r.ts < '2026-12-13'), so later runs do not
-- change the published tables (stage 2, Q14, is listed by run ID instead). The newest
-- run inside the window is
-- box-cohere-transcribe-2.0, 2026-12-12 19:52 UTC (run 2026-12-12T19-52-09Z-raveneval-086140b3).
-- Excluded systems:
--   elevenlabs-scribe-v1: 323 of 400 requests failed in its only run (2026-06-08).
--   Two commercial APIs whose terms prohibit publishing benchmarks are excluded; see README.md, Notes.
-- Every statement keeps only the published models in :published_models (psql
-- variable, set below); elevenlabs-scribe-v1 is not in it.
-- Statistics (bootstrap intervals, rank ranges, Holm-corrected paired tests) are
-- computed offline by scripts/stats.py from the output of Q5a and Q14, the permutation
-- tests by scripts/permutation.py; the number-spelling analysis by
-- scripts/number_spelling.py.
-- Offline steps (error analysis, numeric-entity hit rate, CER) are in scripts/err.py,
-- scripts/err_api.py and scripts/api_full.py; their inputs are the public references committed in raven.eval
-- and the hypotheses from Q13/Q14 (not published).

\set published_models '(''aws-transcribe-de'',''azure-mai-transcribe-1-5'',''azure-mai-transcribe-2-5'',''box-cohere-transcribe-03-2026'',''box-cohere-transcribe-2.0'',''box-ibm-granite-speech-4.1-2b-plus'',''box-ibm-granite-speech-5.0-2b'',''box-ibm-granite-speech-5.0-470m-turboctc'',''box-microsoft-phi-4-multimodal'',''box-microsoft-vibevoice-asr'',''box-moonshine-streaming-small-de'',''box-nemotron-3.5-transcribe-30b-a4b-w8a16'',''box-nvidia-canary-1b-v2'',''box-nvidia-nemotron-3.5-asr-streaming-0.6b'',''box-nvidia-nemotron-labs-unified-asr-0.6b'',''box-nvidia-parakeet-tdt-0.6b-v3'',''box-openai-whisper-large-v3'',''box-openai-whisper-large-v3-turbo'',''box-openmoss-transcribe-diarize'',''box-primeline-parakeet'',''box-primeline-whisper-large-v3-german'',''box-primeline-whisper-large-v3-turbo-german'',''box-qwen3-asr-1.7b'',''box-voxtral-mini-3b-2507'',''box-voxtral-mini-4b-realtime-2602'',''box-voxtral-small-24b-2507-fp8'',''dashscope-qwen-audio-3-asr-diarize'',''dashscope-qwen-audio-3-asr-filetrans'',''dashscope-qwen3-asr-flash'',''dashscope-qwen3-asr-flash-filetrans'',''dashscope-qwen3-omni-flash'',''dashscope-qwen3-omni-turbo'',''elevenlabs-scribe-v2'',''gemini-2.5-flash'',''gemini-3-5-transcribe'',''gladia-solaria-1'',''google-chirp-3'',''groq-whisper-large-v3-turbo'',''mistral-voxtral-mini-2507'',''mistral-voxtral-mini-2602'',''mistral-voxtral-small-2507'',''modal-crisperwhisper'',''modal-openai-whisper-large-v3'',''modal-primeline-parakeet'',''modal-primeline-whisper-large-v3-german'',''modal-primeline-whisper-large-v3-turbo-german'',''modal-qwen3-asr-1.7b'',''modal-voxtral-mini-3b-2507'',''openai-gpt-4o-audio-preview'',''openai-gpt-4o-mini-transcribe'',''openai-gpt-4o-transcribe-diarize'',''openai-whisper-1'',''openrouter-chirp-3'',''reson8-prerecorded'',''speechmatics-enhanced'',''speechmatics-melia-1'')'

-- Q0  Corpus inventory, licence flag and model coverage
SELECT split_part(fixture_id,'#',1) AS corpus, dataset_license, audio_publishable,
       count(*) n, count(DISTINCT model_id) models, count(DISTINCT fixture_id) fixtures,
       sum(CASE WHEN success THEN 1 ELSE 0 END) ok
FROM eval_results WHERE fixture_lang='de' OR fixture_lang IS NULL
GROUP BY 1,2,3 HAVING count(*)>50 ORDER BY n DESC;

-- Q1  Per-model coverage, failures and measurement dates on the four corpora
SELECT model_id, min(hosting_class) hc, count(DISTINCT fixture_id) fx, count(*) n,
       sum((NOT success)::int) fails, count(DISTINCT run_id) runs, min(r.ts)::date d0, max(r.ts)::date d1
FROM eval_results e JOIN eval_runs r USING(run_id)
WHERE e.audio_publishable AND e.fixture_lang='de' AND r.ts < '2026-12-13' AND model_id IN :published_models
  AND split_part(fixture_id,'#',1) IN ('avemio-german-mixed-test','mls-german','voxpopuli-de','fleurs-de')
GROUP BY 1 ORDER BY 2,1;

-- Q2  Size of the common subset (fixtures every model transcribed successfully)
WITH f AS (SELECT model_id, fixture_id FROM eval_results
  WHERE success AND audio_publishable AND fixture_lang='de'
    AND split_part(fixture_id,'#',1) IN ('avemio-german-mixed-test','mls-german','voxpopuli-de','fleurs-de')
    AND model_id IN :published_models GROUP BY 1,2),
c AS (SELECT fixture_id, count(*) nm FROM f GROUP BY 1)
SELECT nm, split_part(fixture_id,'#',1) corpus, count(*) FROM c WHERE nm>=50 GROUP BY 1,2 ORDER BY 1 DESC,2;

-- Q3  Empty-hypothesis check (why edits come from wer_strict, not sub+ins+del_)
SELECT hosting_class, count(*) FILTER (WHERE ref_word_count=0) ref0,
       count(*) FILTER (WHERE sub+ins+del_=0 AND wer_strict>0) emptyhyp,
       count(*) FILTER (WHERE abs(wer_strict*ref_word_count - (sub+ins+del_))>0.01 AND ref_word_count>0) mismatch,
       count(*) FILTER (WHERE wer_strict IS NULL) nullw, count(*) n
FROM eval_results WHERE success AND audio_publishable AND fixture_lang='de' AND model_id IN :published_models
  AND split_part(fixture_id,'#',1) IN ('avemio-german-mixed-test','mls-german','voxpopuli-de','fleurs-de')
GROUP BY 1;

-- Q4  Point estimates: full test sets, 23 self-hosted models (macro WER over four corpora,
--     95 % interval by ratio-estimator linearisation per corpus)
WITH latest AS (
 SELECT DISTINCT ON (e.model_id, e.fixture_id) e.model_id, split_part(e.fixture_id,'#',1) corpus,
        (e.wer_strict*e.ref_word_count)::float8 err, e.ref_word_count::float8 n, r.ts
 FROM eval_results e JOIN eval_runs r USING(run_id)
 WHERE e.success AND e.audio_publishable AND e.fixture_lang='de' AND r.ts < '2026-12-13' AND e.model_id LIKE 'box-%'
   AND split_part(e.fixture_id,'#',1) IN ('avemio-german-mixed-test','mls-german','voxpopuli-de','fleurs-de')
 ORDER BY e.model_id, e.fixture_id, r.ts DESC, e.run_idx, e.provider),
c AS (SELECT model_id, corpus, count(*)::float8 k, sum(err) e, sum(n) n, sum(err)/sum(n) w, max(ts)::date d FROM latest GROUP BY 1,2),
v AS (SELECT l.model_id, l.corpus, c.k/(c.k-1)*sum((l.err - c.w*l.n)^2)/(c.n^2) var FROM latest l JOIN c USING(model_id,corpus) GROUP BY 1,2,c.k,c.n)
SELECT c.model_id, max(c.d) d,
 round((100*avg(c.w))::numeric,2) macro, round((100*1.96*sqrt(sum(v.var))/4)::numeric,2) macro_hw,
 round((100*sum(c.e)/sum(c.n))::numeric,2) pooled,
 round((100*max(c.w) FILTER (WHERE c.corpus='avemio-german-mixed-test'))::numeric,2) cvmls,
 round((100*max(c.w) FILTER (WHERE c.corpus='fleurs-de'))::numeric,2) fleurs,
 round((100*max(c.w) FILTER (WHERE c.corpus='mls-german'))::numeric,2) mls,
 round((100*max(c.w) FILTER (WHERE c.corpus='voxpopuli-de'))::numeric,2) vox,
 sum(c.k) utts, sum(c.n) words
FROM c JOIN v USING(model_id,corpus) GROUP BY 1 ORDER BY 3;

-- Q5  Stage 1 point estimates: common subset (198 utterances), all 56 published models.
--     lin_hw is the linearised half-width; the published intervals are the bootstrap of stats.py.
WITH latest AS (
 SELECT DISTINCT ON (e.model_id, e.fixture_id) e.model_id, e.hosting_class hc, e.fixture_id, split_part(e.fixture_id,'#',1) corpus,
        (e.wer_strict*e.ref_word_count)::float8 err, e.ref_word_count::float8 n, r.ts
 FROM eval_results e JOIN eval_runs r USING(run_id)
 WHERE e.success AND e.audio_publishable AND e.fixture_lang='de' AND r.ts < '2026-12-13' AND e.model_id IN :published_models
   AND split_part(e.fixture_id,'#',1) IN ('avemio-german-mixed-test','mls-german','voxpopuli-de','fleurs-de')
 ORDER BY e.model_id, e.fixture_id, r.ts DESC, e.run_idx, e.provider),
common AS (SELECT fixture_id FROM latest GROUP BY 1 HAVING count(*)=(SELECT count(DISTINCT model_id) FROM latest)),
s AS (SELECT l.* FROM latest l JOIN common USING(fixture_id)),
c AS (SELECT model_id, hc, corpus, count(*)::float8 k, sum(err) e, sum(n) n, sum(err)/sum(n) w, max(ts)::date d FROM s GROUP BY 1,2,3),
v AS (SELECT l.model_id, l.corpus, c.k/(c.k-1)*sum((l.err - c.w*l.n)^2)/(c.n^2) var FROM s l JOIN c USING(model_id,corpus) GROUP BY 1,2,c.k,c.n)
SELECT c.model_id, min(c.hc) hc, max(c.d) d,
 round((100*avg(c.w))::numeric,2) macro, round((100*1.96*sqrt(sum(v.var))/4)::numeric,2) hw,
 round((100*max(c.w) FILTER (WHERE c.corpus='avemio-german-mixed-test'))::numeric,1) cvmls,
 round((100*max(c.w) FILTER (WHERE c.corpus='fleurs-de'))::numeric,1) fleurs,
 round((100*max(c.w) FILTER (WHERE c.corpus='mls-german'))::numeric,1) mls,
 round((100*max(c.w) FILTER (WHERE c.corpus='voxpopuli-de'))::numeric,1) vox,
 sum(c.k) utts, sum(c.n) words
FROM c JOIN v USING(model_id,corpus) GROUP BY 1 ORDER BY 4;

-- Q5a Per-utterance export behind stage 1 and the open models on the full sets, the bootstrap and the tests
--     (tables/utterances.csv.gz; input of scripts/stats.py). One row per system and
--     utterance on the four public corpora; run once per model_id.
WITH latest AS (
 SELECT DISTINCT ON (e.model_id, e.fixture_id) e.model_id, e.hosting_class hc, e.fixture_id,
        e.wer_strict, e.wer_permissive, e.wer_verbatim, e.ref_word_count n, r.ts
 FROM eval_results e JOIN eval_runs r USING(run_id)
 WHERE e.success AND e.audio_publishable AND e.fixture_lang='de' AND r.ts < '2026-12-13' AND e.model_id IN :published_models
   AND split_part(e.fixture_id,'#',1) IN ('avemio-german-mixed-test','mls-german','voxpopuli-de','fleurs-de')
 ORDER BY e.model_id, e.fixture_id, r.ts DESC, e.run_idx, e.provider)
SELECT model_id, min(hc) hc, max(ts)::date last_run,
       string_agg(fixture_id||'|'||wer_strict||'|'||coalesce(wer_permissive::text,'')||'|'||coalesce(wer_verbatim::text,'')||'|'||n, ';' ORDER BY fixture_id) rows
FROM latest WHERE model_id = :'model_id' GROUP BY 1;

-- Q6  (v1 ran the bootstrap in SQL with B = 1000.) since v2 it is computed in scripts/stats.py:
--     percentile bootstrap, stratified by corpus, paired, B = 10,000 (subset) and
--     2,000 (full sets), numpy seed 20261213; two-sided p with +1 correction; Holm
--     within each family (vs best, vs best open model; full sets: vs best open
--     model). Outputs subset_bootstrap.csv, full_wer_box.csv,
--     full_paired.csv.

-- Q7  Normalisation lenses on the common subset (strict / permissive / verbatim,
--     word-weighted with the strict reference length; permissive also as a plain
--     utterance mean)
WITH latest AS (
 SELECT DISTINCT ON (e.model_id, e.fixture_id) e.model_id, e.fixture_id, split_part(e.fixture_id,'#',1) corpus,
        e.wer_strict::float8 ws, e.wer_permissive::float8 wp, e.wer_verbatim::float8 wv, e.cer::float8 cer, e.ref_word_count::float8 n
 FROM eval_results e JOIN eval_runs r USING(run_id)
 WHERE e.success AND e.audio_publishable AND e.fixture_lang='de' AND r.ts < '2026-12-13' AND e.model_id IN :published_models
   AND split_part(e.fixture_id,'#',1) IN ('avemio-german-mixed-test','mls-german','voxpopuli-de','fleurs-de')
 ORDER BY e.model_id, e.fixture_id, r.ts DESC, e.run_idx, e.provider),
common AS (SELECT fixture_id FROM latest GROUP BY 1 HAVING count(*)=(SELECT count(DISTINCT model_id) FROM latest)),
c AS (SELECT model_id, corpus, sum(ws*n)/sum(n) s, sum(wp*n)/sum(n) p, sum(wv*n)/sum(n) v, avg(wp) pu
      FROM latest JOIN common USING(fixture_id) GROUP BY 1,2)
SELECT model_id, round((100*avg(s))::numeric,2) strict, round((100*avg(p))::numeric,2) permissive,
       round((100*avg(pu))::numeric,2) perm_uttmean, round((100*avg(v))::numeric,2) verbatim
FROM c GROUP BY 1 ORDER BY 3;

-- Q8  Reconciliation of earlier internal headline figures (all publishable corpora
--     including the dialect pair and a silence probe, utterance means)
WITH latest AS (
 SELECT DISTINCT ON (e.model_id, e.fixture_id) e.model_id, split_part(e.fixture_id,'#',1) corpus,
        e.wer_permissive::float8 wp, e.wer_strict::float8 ws
 FROM eval_results e JOIN eval_runs r USING(run_id)
 WHERE e.success AND e.audio_publishable AND e.fixture_lang='de' AND r.ts < '2026-12-13'
   AND e.model_id IN ('box-cohere-transcribe-03-2026','mistral-voxtral-mini-2602','openai-gpt-4o-mini-transcribe',
                      'box-primeline-parakeet','box-voxtral-small-24b-2507-fp8','box-nemotron-3.5-transcribe-30b-a4b-w8a16')
 ORDER BY e.model_id, e.fixture_id, r.ts DESC, e.run_idx, e.provider),
c AS (SELECT model_id, corpus, avg(wp) p, avg(ws) s, count(*) k FROM latest GROUP BY 1,2)
SELECT model_id, round((100*avg(p))::numeric,2) p6, round((100*avg(s))::numeric,2) s6,
       string_agg(corpus||':'||k||':'||round((100*p)::numeric,1),' ' ORDER BY corpus)
FROM c GROUP BY 1 ORDER BY 2;

-- Q8b Scorecard view (mixes corpora including non-publishable ones; not used for numbers)
SELECT * FROM provider_model_scorecard
WHERE model_id IN ('box-cohere-transcribe-03-2026','mistral-voxtral-mini-2602') LIMIT 10;

-- Q9  Throughput per RTX 3090 (open models, fig4): corpus throughput = sum audio s / sum wall s
SELECT model_id, count(*) nds, sum(n_samples) n,
 round((sum(throughput_audio_s)/sum(throughput_wall_s))::numeric,1) rtfx_pooled,
 round(min(throughput_rtfx)::numeric,1) rmin, round(max(throughput_rtfx)::numeric,1) rmax,
 round((sum(throughput_audio_s)/3600)::numeric,2) audio_h,
 string_agg(DISTINCT throughput_concurrency::text,',') conc,
 string_agg(DISTINCT split_part(throughput_hardware,',',1),'|') hw,
 string_agg(DISTINCT precision_weights||'/'||coalesce(precision_activations,'-')||'/'||coalesce(precision_scheme,'-'),'|') prec,
 string_agg(DISTINCT precision_tensor_parallel::text,',') tp,
 min(created_at)::date d0, max(created_at)::date d1, count(DISTINCT run_id) runs
FROM eval_corpus_metrics
WHERE throughput_rtfx IS NOT NULL AND created_at < '2026-12-13' AND dataset IN ('avemio-german-mixed-test','mls-german','voxpopuli-de','fleurs-de')
GROUP BY 1 ORDER BY 4 DESC;

-- Q10 Throughput rows belong to the same runs as the WER rows
SELECT c.run_id, count(*) cm, (SELECT count(*) FROM eval_results e WHERE e.run_id=c.run_id) er,
       r.ts, r.host, r.label, r.suite, r.pricing_date, r.visibility, left(r.config::text,600) cfg
FROM eval_corpus_metrics c LEFT JOIN eval_runs r USING(run_id)
WHERE c.throughput_rtfx IS NOT NULL
GROUP BY c.run_id, r.ts, r.host, r.label, r.suite, r.pricing_date, r.visibility, r.config;

-- Q11 API cost per 1,000 audio minutes, price snapshot and FX rate per run
SELECT e.model_id, e.provider, e.cost_model_class, r.pricing_date, round(r.usd_eur_rate::numeric,3) fx,
 round(percentile_cont(0.5) WITHIN GROUP (ORDER BY e.cost_per_1000min_eur)::numeric,2) c_med,
 round(min(e.cost_per_1000min_eur)::numeric,2) cmin, round(max(e.cost_per_1000min_eur)::numeric,2) cmax,
 round((sum(e.cost_eur)/nullif(sum(e.duration_s),0)*60000)::numeric,2) c_pooled, count(*) n, max(r.ts)::date d
FROM eval_results e JOIN eval_runs r USING(run_id)
WHERE e.hosting_class='public_api' AND e.model_id IN :published_models AND e.success AND e.audio_publishable AND e.fixture_lang='de'
GROUP BY 1,2,3,4,5 ORDER BY 1,d;

-- Q12 Quantisation controls (FP8 / W8A16 against BF16 on FLEURS, paired)
SELECT model_id, dataset, control_weights, control_scheme, round((100*control_wer)::numeric,2) ctrl,
 round((100*control_quantized_wer)::numeric,2) q, round(control_delta_pp::numeric,2) d,
 round(control_ci_lo::numeric,2) lo, round(control_ci_hi::numeric,2) hi, control_n
FROM eval_corpus_metrics WHERE control_delta_pp IS NOT NULL;

-- Q13 Hypotheses of the API models on the common subset, for the error analysis.
--     Run twice: with model_id < 'e' and with model_id >= 'e'. Joined offline with
--     the public references committed in raven.eval (api_subset.json, not published).
--     26 published APIs x 198 utterances = 5,148 rows; 7 APIs (1,386 rows) have
--     no stored transcript. All 3,762 rows with a transcript reproduce the stored
--     wer_strict.
WITH latest AS (
 SELECT DISTINCT ON (e.model_id, e.fixture_id) e.model_id, e.hosting_class hc, e.fixture_id, e.transcript, e.wer_strict
 FROM eval_results e JOIN eval_runs r USING(run_id)
 WHERE e.success AND e.audio_publishable AND e.fixture_lang='de' AND r.ts < '2026-12-13' AND e.model_id IN :published_models
   AND split_part(e.fixture_id,'#',1) IN ('avemio-german-mixed-test','mls-german','voxpopuli-de','fleurs-de')
 ORDER BY e.model_id, e.fixture_id, r.ts DESC, e.run_idx, e.provider),
common AS (SELECT fixture_id FROM latest GROUP BY 1 HAVING count(*)=(SELECT count(DISTINCT model_id) FROM latest))
SELECT model_id, json_agg(json_build_array(fixture_id, wer_strict, transcript) ORDER BY fixture_id) j
FROM latest JOIN common USING(fixture_id) WHERE hc='public_api' AND model_id < 'e' GROUP BY 1;
FROM latest JOIN common USING(fixture_id) WHERE hc='public_api' AND model_id < 'e' GROUP BY 1;

-- Q14 Stage 2: the API rows of the stage-1 top group re-measured on the full four test
--     sets (runs of 2026-12-13/14, harness commit b43fe6fe94, branch
--     feat/bench-stt-concurrency). Run once per provider with its run IDs; per utterance
--     the latest successful row wins (the measurement was split into runs and retries).
--     Executed by scripts/api_full_export.py -> api_full.json.gz (not published: API
--     transcripts) and tables/utterances_api_full.csv.gz (per-utterance strict WER, input of
--     stats.py and permutation.py). Run IDs:
--       dashscope-qwen3-asr-flash, dashscope-qwen3-asr-flash-filetrans:
--         2026-12-13T17-30-36Z, 2026-12-13T17-37-15Z, 2026-12-13T17-45-44Z, 2026-12-13T21-54-56Z
--       azure-mai-transcribe-2-5: 2026-12-14T00-16-13Z, 2026-12-14T00-31-42Z, 2026-12-14T02-49-01Z
--       elevenlabs-scribe-v2:     2026-12-14T00-21-04Z, 2026-12-14T00-38-44Z, 2026-12-14T01-13-02Z
--       azure-mai-transcribe-1-5: 2026-12-14T00-30-57Z, 2026-12-14T02-25-27Z
--       reson8-prerecorded:       2026-12-14T00-25-40Z, 2026-12-14T00-38-44Z, 2026-12-14T02-21-31Z, 2026-12-14T10-31-49Z
--       box-cohere-transcribe-2.0 (cross-check): 2026-12-12T19-52-09Z-raveneval-086140b3
SELECT DISTINCT ON (fixture_id) fixture_id, wer_strict, ref_word_count, cer, transcript, run_id
FROM eval_results
WHERE provider = :'provider' AND run_id = ANY(:'run_ids'::text[]) AND success
  AND split_part(fixture_id, '#', 1) IN ('avemio-german-mixed-test','fleurs-de','mls-german','voxpopuli-de')
ORDER BY fixture_id, run_id DESC;
