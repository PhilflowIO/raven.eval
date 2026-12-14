"""Stage 2: full-set analysis of the re-measured APIs, plus CER for every full-set system.

Inputs
  api_full.json.gz   API hypotheses on the full four test sets (api_full_export.py, Q14)
  refs.json          public references (written by err.py from raven.eval)
  raven.eval artifacts 2026-1[12]-campaign-*  outputs of the 23 open models

For every API with a complete full-set run (6 systems) it
  1. re-scores each stored hypothesis under the strict lens and checks it against the
     stored wer_strict (alignment and normalization check);
  2. computes the error profile of Table 5 (same `analyse` as err.py);
  3. computes the numeric-entity hit rate (raven.eval `entity_hit_rate`, pooled over
     the four corpora, as for the open models in Table 4);
  4. computes strict, strict digit-free and flozi-strict four-corpus means
     (same method as number_spelling.py, scope "full");
  5. computes the four-corpus mean on the 198 common-subset utterances from the new
     run, to separate API drift from subset size.
For the 6 APIs and the 23 open models it computes CER: per corpus Σ character edits /
Σ reference characters, strict-normalized text, each utterance aligned on its own
(jiwer.process_characters), four-corpus unweighted mean. The per-utterance `cer`
column stored by the harness uses the same normalization; it is compared as a check.

Output: api_full_results.json, cer_units_full.csv.gz (per-utterance character edits)

Without api_full.json.gz (a public clone: API transcripts are not republished) the script
recomputes what the published per-utterance files allow and keeps the rest of the
committed api_full_results.json: the open-model CER from artifacts/, and for the APIs the
WER and CER means, the digit-free strict mean and the same-198 score from
utterances_api_full.csv.gz and cer_units_full.csv.gz. The error profile, entity hit rate,
flozi-strict mean and re-score checks of the APIs need the transcripts and are kept.
Run err.py first: it writes refs.json.
"""
import collections, csv, glob, gzip, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables")  # inputs and outputs live in ../tables
from err import analyse, normalize_strict_de, R  # noqa: E402  (R = raven.eval artifacts dir)
import jiwer  # noqa: E402
from raven_eval_core.entities import entity_hit_rate  # noqa: E402
from raven_eval_core.flozi_wer import utterance_word_errors  # noqa: E402

C2S = {"avemio-german-mixed-test": "avemio-german-mixed-test", "fleurs-de": "fleurs", "mls-german": "mls-de", "voxpopuli-de": "voxpopuli-de"}
C4 = list(C2S)
DIGIT = re.compile(r"\d")
YEAR = re.compile(r"(?<![\d.,])(1[1-9]\d\d|20\d\d)(?![\d.,]\d)")
ORDINAL = re.compile(r"(?<![\d.,])\d{1,2}\.(?=\s+[A-Za-zÄÖÜäöü])")
CAMPAIGN = json.load(open(os.path.join(HERE, "campaign_ids.json")))
refs = json.load(open(os.path.join(HERE, "refs.json")))
common = set(json.load(open(os.path.join(HERE, "subset_meta.json")))["common_fixtures"])


def ref_of(f):
    c, i = f.split("#")
    return refs[C2S[c]][int(i)]


def strict_wer(r, h):
    r, h = normalize_strict_de(r), normalize_strict_de(h)
    if not r or not h:
        return 1.0 if r or h else 0.0
    return jiwer.wer(r, h)


def char_edits(r, h):
    r, h = normalize_strict_de(r), normalize_strict_de(h)
    if not r:
        return len(h), 0
    if not h:
        return len(r), len(r)
    o = jiwer.process_characters(r, h)
    return o.substitutions + o.deletions + o.insertions, len(r)


def macro(units, keep=lambda f: True):
    ws = []
    for c in C4:
        e = sum(v[0] for f, v in units.items() if f.startswith(c + "#") and keep(f))
        n = sum(v[1] for f, v in units.items() if f.startswith(c + "#") and keep(f))
        ws.append(e / n)
    return 100 * sum(ws) / 4, [100 * w for w in ws]


def profile(pairs_by_fx, freq):
    """pairs_by_fx: {fixture: (ref, hyp)} -> per-corpus and total error stats."""
    per = {}
    for c in C4:
        per[c] = dict(analyse([pairs_by_fx[f] for f in pairs_by_fx if f.startswith(c + "#")], freq))
    tot = collections.Counter()
    for v in per.values():
        tot.update(v)
    return per, dict(tot)


def ent(pairs_by_fx):
    hits = n = 0
    for c in C4:
        fx = [f for f in pairs_by_fx if f.startswith(c + "#")]
        e = entity_hit_rate([pairs_by_fx[f][0] for f in fx], [pairs_by_fx[f][1] for f in fx])
        hits += e.n_hits; n += e.n_entities
    return 100 * hits / n, n


if __name__ == "__main__":
    freq = collections.Counter()
    for s in refs:
        for x in refs[s]:
            freq.update(normalize_strict_de(x).split())
    api_path = os.path.join(HERE, "api_full.json.gz")
    public = not os.path.exists(api_path)
    api = {} if public else json.load(gzip.open(api_path, "rt"))
    out = {"api": {}, "open_cer": {}, "check": {}}
    cer_units = {}
    allfx = [f"{c}#{i}" for c in C4 for i in range(len(refs[C2S[c]]))]
    cls = {f: (bool(DIGIT.search(ref_of(f))), bool(YEAR.search(ref_of(f))) or bool(ORDINAL.search(ref_of(f)))) for f in allfx}

    for m, rows in api.items():
        by = {r[0]: r for r in rows}
        complete = len(by) == len(allfx)
        pairs = {f: (ref_of(f), by[f][4] or "") for f in by}
        # 1) re-score check
        diffs = [abs(strict_wer(*pairs[f]) - by[f][1]) for f in by]
        cer_diffs = []
        for f in by:
            e, n = char_edits(*pairs[f])
            mine = (e / n) if n else (1.0 if e else 0.0)
            if by[f][3] is not None:
                cer_diffs.append(abs(mine - by[f][3]))
        wu = {f: (by[f][1] * by[f][2], by[f][2]) for f in by}
        res = {"n": len(by), "complete": complete,
               "rescore_max_abs_diff": max(diffs), "rescore_n_diff_gt_1e-4": sum(d > 1e-4 for d in diffs),
               "cer_vs_db_max_abs_diff": max(cer_diffs) if cer_diffs else None,
               "cer_vs_db_n_diff_gt_1e-4": sum(d > 1e-4 for d in cer_diffs)}
        if complete:
            res["wer_macro"], res["wer_corpus"] = macro(wu)
            cu = {f: char_edits(*pairs[f]) for f in by}
            res["cer_macro"], res["cer_corpus"] = macro(cu)
            cer_units[m] = cu
            per, tot = profile(pairs, freq)
            res["err_total"] = tot
            res["ent_hit"], res["n_ent"] = ent(pairs)
            fl = dict(zip(allfx, utterance_word_errors([pairs[f][0] for f in allfx], [pairs[f][1] for f in allfx])))
            res["strict"] = macro(wu)[0]
            res["strict_digit_free"] = macro(wu, lambda f: not cls[f][0])[0]
            res["flozi_strict"] = macro(fl)[0]
            yo = [f for f in allfx if cls[f][1]]
            res["n_year_ordinal_utts"] = len(yo)
            res["hyp_with_digits_on_those"] = sum(bool(DIGIT.search(pairs[f][1])) for f in yo)
            res["subset_macro_new_run"], res["subset_corpus_new_run"] = macro({f: wu[f] for f in common})
        else:
            res["corpus_coverage"] = {c: sum(f.startswith(c + "#") for f in by) for c in C4}
            cov = {f: wu[f] for f in common if f in by}
            res["subset_coverage"] = len(cov)
        out["api"][m] = res
        print(m, {k: v for k, v in res.items() if k not in ("err_total",)}, flush=True)

    if public:
        prev = json.load(open(os.path.join(HERE, "api_full_results.json")))
        out["check"] = prev["check"]
        UA, CU = {}, {}
        with gzip.open(os.path.join(HERE, "utterances_api_full.csv.gz"), "rt") as f:
            for r in csv.DictReader(f):
                UA.setdefault(r["system"], {})[r["fixture_id"]] = (float(r["wer_strict"]) * int(r["ref_words"]), int(r["ref_words"]))
        with gzip.open(os.path.join(HERE, "cer_units_full.csv.gz"), "rt") as f:
            for r in csv.DictReader(f):
                CU.setdefault(r["system"], {})[r["fixture_id"]] = (int(r["char_edits"]), int(r["ref_chars"]))
        for m, res in prev["api"].items():
            if res.get("complete") and m in UA and m in CU:
                wu = UA[m]
                res["wer_macro"], res["wer_corpus"] = macro(wu)
                res["cer_macro"], res["cer_corpus"] = macro(CU[m])
                res["strict"] = macro(wu)[0]
                res["strict_digit_free"] = macro(wu, lambda f: not cls[f][0])[0]
                res["subset_macro_new_run"], res["subset_corpus_new_run"] = macro({f: wu[f] for f in common})
            out["api"][m] = res
            print(m, "wer", round(res.get("wer_macro", float("nan")), 2), "cer", round(res.get("cer_macro", float("nan")), 2),
                  "same 198", round(res.get("subset_macro_new_run", float("nan")), 2), flush=True)

    # CER for the 23 open models from the committed raven.eval outputs
    for d in sorted(glob.glob(R + "/2026-1[12]-campaign-*/*")):
        lab = d.rsplit("/", 1)[1]
        if not os.path.isdir(d) or "control" in d or lab not in CAMPAIGN:
            continue
        cu, wu = {}, {}
        for c, s in C2S.items():
            for i, l in enumerate(open(f"{d}/predictions_{s}.jsonl")):
                j = json.loads(l); f = f"{c}#{i}"
                assert j["reference"] == ref_of(f), (lab, f)
                cu[f] = char_edits(j["reference"], j.get("prediction") or "")
        cm, cc = macro(cu)
        out["open_cer"][CAMPAIGN[lab]] = {"cer_macro": cm, "cer_corpus": cc}
        print(lab, round(cm, 2), [round(x, 2) for x in cc], flush=True)
    json.dump(out, open(os.path.join(HERE, "api_full_results.json"), "w"), indent=1)
    if public:
        sys.exit(0)  # cer_units_full.csv.gz is an input here, not an output
    with gzip.open(os.path.join(HERE, "cer_units_full.csv.gz"), "wt") as f:  # input of the CER bootstrap in stats.py
        f.write("system,fixture_id,char_edits,ref_chars\n")
        for m, cu in cer_units.items():
            for fx, (e, n) in sorted(cu.items()):
                f.write(f"{m},{fx},{e},{n}\n")
