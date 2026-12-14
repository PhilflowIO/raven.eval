"""Export the full-set API runs of 13/14 Dec 2026 from raven_eval (Q14 in ../queries.sql).

Stage 2 of the paper re-measures the leading APIs of the common-subset screening on
the full four test sets. Run sets per system are listed explicitly (the measurement
was split into several runs and retries); within a system the latest successful row
per utterance wins. Cohere Transcribe 2.0 is exported too, as a cross-check against
the outputs committed in raven.eval.

Outputs
  api_full.json.gz            {system: [[fixture_id, wer_strict, ref_words, cer, transcript, run_id], ...]}
                              Contains API transcripts, which are not republished (provider
                              terms); keep it local.
  utterances_api_full.csv.gz  per-utterance strict WER of the systems with a complete
                              full-set run (input of stats.py / permutation.py); publishable.

Usage: python3 api_full_export.py <file holding a libpq DSN for raven_eval>
       python3 api_full_export.py --csv-only     (rewrite the CSV from api_full.json.gz)
"""
import gzip, json, os, sys
import psycopg

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables")  # inputs and outputs live in ../tables
QWEN = ["2026-12-13T17-30-36Z", "2026-12-13T17-37-15Z", "2026-12-13T17-45-44Z", "2026-12-13T21-54-56Z"]
RUNS = {
    "dashscope-qwen3-asr-flash": QWEN,
    "dashscope-qwen3-asr-flash-filetrans": QWEN,
    "azure-mai-transcribe-2-5": ["2026-12-14T00-16-13Z", "2026-12-14T00-31-42Z", "2026-12-14T02-49-01Z"],
    "elevenlabs-scribe-v2": ["2026-12-14T00-21-04Z", "2026-12-14T00-38-44Z", "2026-12-14T01-13-02Z"],
    "azure-mai-transcribe-1-5": ["2026-12-14T00-30-57Z", "2026-12-14T02-25-27Z"],
    "reson8-prerecorded": ["2026-12-14T00-25-40Z", "2026-12-14T00-38-44Z", "2026-12-14T02-21-31Z", "2026-12-14T10-31-49Z"],
    "box-cohere-transcribe-2.0": ["2026-12-12T19-52-09Z-raveneval-086140b3"],
}
C4 = ["avemio-german-mixed-test", "fleurs-de", "mls-german", "voxpopuli-de"]
SQL = """
SELECT DISTINCT ON (fixture_id) fixture_id, wer_strict, ref_word_count, cer, transcript, run_id
FROM eval_results
WHERE provider = %s AND run_id = ANY(%s) AND success AND split_part(fixture_id, '#', 1) = ANY(%s)
ORDER BY fixture_id, run_id DESC
"""

def write_csv(data):
    with gzip.open(os.path.join(HERE, "utterances_api_full.csv.gz"), "wt") as f:
        f.write("system,fixture_id,wer_strict,ref_words,run_id\n")
        for sysid, rows in data.items():
            if len(rows) != 16023:  # an incomplete run is not part of the full-set comparison
                continue
            for fx, w, n, _cer, _tx, run in rows:
                f.write(f"{sysid},{fx},{w},{n},{run}\n")


if __name__ == "__main__":
    if sys.argv[1] == "--csv-only":
        write_csv(json.load(gzip.open(os.path.join(HERE, "api_full.json.gz"), "rt")))
        sys.exit()
    dsn = open(sys.argv[1]).read().strip()
    out = {}
    with psycopg.connect(dsn) as c:
        for sysid, runs in RUNS.items():
            rows = [list(r) for r in c.execute(SQL, (sysid, runs, C4))]
            out[sysid] = rows
            print(sysid, len(rows), "rows,", sum(r[4] is None for r in rows), "without transcript")
    with gzip.open(os.path.join(HERE, "api_full.json.gz"), "wt") as f:
        json.dump(out, f)
    write_csv(out)
