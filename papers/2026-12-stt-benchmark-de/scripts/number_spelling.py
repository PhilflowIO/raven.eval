"""How much does the number spelling decide the score?

The strict lens spells digits out with num2words in both reference and hypothesis.
A hypothesis that writes digits therefore matches a digit reference exactly, while a
hypothesis that writes the number out as spoken can miss: num2words reads "1940" as
"eintausendneunhundertvierzig" (a speaker says "neunzehnhundertvierzig") and "15." as
"fünfzehn" (spoken: "fünfzehnten"). This script measures the effect for every system
whose hypotheses are available:

  * 23 open models on RTX 3090: full test sets and common subset, outputs from
    raven.eval (artifacts/2026-1[12]-campaign-*), references from the same files;
  * 22 APIs: common subset, hypotheses from Q13 in ../queries.sql (api_subset.json).

Per system it reports the strict four-corpus mean, the same mean over utterances whose
reference contains no digit ("digit-free"), and the flozi-strict mean (raven.eval's
published lens: number words to digits, transliteration, no filler removal), each
aligned per utterance. Output: numbers_sensitivity.csv, numbers_refs.json.
"""
import csv, glob, json, os, re, sys
R = os.environ.get("RAVEN_EVAL", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
sys.path.insert(0, R)
from jiwer import process_words  # noqa: E402
from raven_eval_core.wer import normalize_strict_de  # noqa: E402
from raven_eval_core.flozi_wer import utterance_word_errors  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import EXCLUDED  # noqa: E402

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables")  # inputs and outputs live in ../tables
C2S = {"avemio-german-mixed-test": "avemio-german-mixed-test", "fleurs-de": "fleurs", "mls-german": "mls-de", "voxpopuli-de": "voxpopuli-de"}
C4 = list(C2S)
CAMPAIGN = json.load(open(os.path.join(HERE, "campaign_ids.json")))
DIGIT = re.compile(r"\d")
YEAR = re.compile(r"(?<![\d.,])(1[1-9]\d\d|20\d\d)(?![\d.,]\d)")
ORDINAL = re.compile(r"(?<![\d.,])\d{1,2}\.(?=\s+[A-Za-zÄÖÜäöü])")


def strict_edits(ref, hyp):
    r = normalize_strict_de(ref); h = normalize_strict_de(hyp)
    n = len(r.split())
    if not h:
        return n, n
    o = process_words(r, h)
    return o.substitutions + o.deletions + o.insertions, n


def load_box():
    out = {}
    for d in glob.glob(R + "/artifacts/2026-1[12]-campaign-*/*"):
        lab = d.rsplit("/", 1)[1]
        if os.path.isdir(d) and "control" not in d and lab in CAMPAIGN:
            rows = {}
            for c, s in C2S.items():
                for i, l in enumerate(open(f"{d}/predictions_{s}.jsonl")):
                    j = json.loads(l); rows[f"{c}#{i}"] = (j["reference"], j.get("prediction") or "")
            out[CAMPAIGN[lab]] = rows
    return out


def macro(units, keep):
    ws = []
    for c in C4:
        e = sum(units[f][0] for f in units if f.startswith(c + "#") and keep(f))
        n = sum(units[f][1] for f in units if f.startswith(c + "#") and keep(f))
        ws.append(e / n)
    return 100 * sum(ws) / 4


if __name__ == "__main__":
    box = load_box()
    refs = {f: rh[0] for f, rh in box["box-cohere-transcribe-03-2026"].items()}
    common = json.load(open(os.path.join(HERE, "subset_meta.json")))["common_fixtures"]
    ap = os.path.join(HERE, "api_subset.json")  # Q13 output; not committed (API hypotheses are not republished)
    api = json.load(open(ap)) if os.path.exists(ap) else {}  # model -> [[fixture, wer_strict, transcript], ...]
    systems = {}
    for m, rows in box.items():
        systems[(m, "full")] = rows
        systems[(m, "subset")] = {f: rows[f] for f in common}
    for m, rows in api.items():
        if m in EXCLUDED:  # Two commercial APIs whose terms prohibit publishing benchmarks are excluded; see paper §Method.
            continue
        if any(t is None for _, _, t in rows):
            continue
        systems[(m, "subset")] = {f: (refs[f], t or "") for f, _, t in rows}

    cls = {f: (bool(DIGIT.search(r)), bool(YEAR.search(r)), bool(ORDINAL.search(r))) for f, r in refs.items()}
    inv = {}
    for scope, fx in (("full", list(refs)), ("subset", common)):
        for c in C4:
            fs = [f for f in fx if f.startswith(c + "#")]
            inv[f"{scope}:{c}"] = {"utterances": len(fs), "digit": sum(cls[f][0] for f in fs), "year": sum(cls[f][1] for f in fs),
                                   "ordinal": sum(cls[f][2] for f in fs), "year_or_ordinal": sum(cls[f][1] or cls[f][2] for f in fs)}
    json.dump(inv, open(os.path.join(HERE, "numbers_refs.json"), "w"), indent=1)

    out = []
    for (m, scope), rows in sorted(systems.items()):
        fx = list(rows)
        su = {f: strict_edits(*rows[f]) for f in fx}
        fl = dict(zip(fx, utterance_word_errors([rows[f][0] for f in fx], [rows[f][1] for f in fx])))
        nd = lambda f: not cls[f][0]
        yo = [f for f in fx if cls[f][1] or cls[f][2]]
        # digits written by the system on utterances whose reference has a year or ordinal
        hyp_digit = sum(bool(DIGIT.search(rows[f][1])) for f in yo)
        out.append([m, scope, f"{macro(su, lambda f: True):.3f}", f"{macro(su, nd):.3f}", f"{macro(fl, lambda f: True):.3f}",
                    len(yo), hyp_digit, sum(su[f][0] for f in yo), sum(su[f][1] for f in yo)])
        print(out[-1], flush=True)
    out_path = os.path.join(HERE, "numbers_sensitivity.csv")
    if not api and os.path.exists(out_path):
        # Without the API hypotheses (a public clone), keep the committed API rows as they
        # are, so that only the re-computable open-model rows are rewritten.
        with open(out_path, newline="") as f:
            kept = [r for r in list(csv.reader(f))[1:] if not r[0].startswith("box-")]
        out = sorted(out + kept, key=lambda r: (r[0], r[1]))
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model_id", "scope", "strict", "strict_digit_free", "flozi_strict", "n_year_ordinal_utts", "hyp_with_digits_on_those", "edits_on_those", "refwords_on_those"])
        w.writerows(out)
