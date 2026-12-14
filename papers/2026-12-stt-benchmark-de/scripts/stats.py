"""Point estimates, bootstrap intervals, rank ranges and Holm-corrected paired tests.

Input: utterances.csv.gz, one row per (system, utterance) with the stored strict-lens
WER and the strict reference length. It is the output of Q5a in ../queries.sql
(latest successful run per system and utterance, runs before 2026-12-13).

Outputs (in ../tables, next to the input):
  subset_wer.csv        Table 2 point estimates (common subset, 198 utterances)
  subset_bootstrap.csv  Table 2 intervals, rank ranges, paired tests vs the best
                        system, and vs the best open model
  full_wer_box.csv      Table 4 point estimates + linearised and bootstrap intervals
  full_paired.csv       paired tests on the full sets, best open model vs the others
  overlap.csv           sensitivity to the 26 clips shared by the CV+MLS mix and MLS

Bootstrap: percentile, stratified by corpus, paired (every system is resampled on
the same utterances in a replicate). Subset B = 10,000, full sets B = 2,000,
numpy default_rng(20261213). Two-sided p = min(1, 2 * min(P(d <= 0), P(d >= 0)))
with the +1 correction, d = replicate difference of macro WER. Holm step-down
within each family at alpha = 0.05.
"""
import csv, gzip, json, os
import numpy as np

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables")  # inputs and outputs live in ../tables
C4 = ["avemio-german-mixed-test", "fleurs-de", "mls-german", "voxpopuli-de"]
SEED = 20261213
# Two commercial APIs whose terms prohibit publishing benchmarks are excluded; see paper §Method.
# The published tables are already filtered. An optional, unpublished list of model ids
# (one per line, '#' comments) can be passed via RAVEN_EXCLUDED_MODELS to re-apply it.
def _excluded():
    p = os.environ.get("RAVEN_EXCLUDED_MODELS")
    if not p or not os.path.exists(p):
        return set()
    return {ln.strip() for ln in open(p) if ln.strip() and not ln.startswith("#")}


EXCLUDED = _excluded()

U = {}; META = {}
with gzip.open(os.path.join(HERE, "utterances.csv.gz"), "rt") as f:
    for r in csv.DictReader(f):
        if r["model_id"] in EXCLUDED:
            continue
        U.setdefault(r["model_id"], {})[r["fixture_id"]] = (float(r["wer_strict"]) * int(r["ref_words"]), int(r["ref_words"]))
        META[r["model_id"]] = (r["hosting_class"], r["last_run"])
HOST = {"self_hosted": "box", "public_api": "api"}

# Stage 2: full-set re-measurement of the leading APIs (runs of 2026-12-13/14, Q14 in
# ../queries.sql, written by api_full_export.py). Kept apart from U: Table 2 (stage 1)
# stays on the screening runs. Cohere Transcribe 2.0 in that file is a cross-check only.
UA = {}
_ua = os.path.join(HERE, "utterances_api_full.csv.gz")
if os.path.exists(_ua):
    with gzip.open(_ua, "rt") as f:
        for r in csv.DictReader(f):
            if r["system"].startswith("box-"):
                continue
            UA.setdefault(r["system"], {})[r["fixture_id"]] = (float(r["wer_strict"]) * int(r["ref_words"]), int(r["ref_words"]))
# Per-utterance character edits (api_full.py) for the CER comparison on the full sets.
CU = {}
_cu = os.path.join(HERE, "cer_units_full.csv.gz")
if os.path.exists(_cu):
    with gzip.open(_cu, "rt") as f:
        for r in csv.DictReader(f):
            CU.setdefault(r["system"], {})[r["fixture_id"]] = (int(r["char_edits"]), int(r["ref_chars"]))


def hosting(m):
    return "modal" if m.startswith("modal-") else ("box" if m.startswith("box-") else "api")


common = sorted(set.intersection(*[set(d) for d in U.values()]))
corp = lambda fx: fx.split("#")[0]


def arrays(models, fxs, src=None):
    """err[m][c], n[c] as arrays in a fixed utterance order per corpus."""
    src = U if src is None else src
    by_c = {c: [f for f in fxs if corp(f) == c] for c in C4}
    E = {m: {c: np.array([src[m][f][0] for f in by_c[c]]) for c in C4} for m in models}
    N = {c: np.array([src[models[0]][f][1] for f in by_c[c]], dtype=float) for c in C4}
    for m in models[1:]:
        for c in C4:
            assert np.array_equal(N[c], np.array([src[m][f][1] for f in by_c[c]], dtype=float)), (m, c)
    return E, N, by_c


def point(E, N, m):
    w = [E[m][c].sum() / N[c].sum() for c in C4]
    return 100 * np.mean(w), [100 * x for x in w]


def lin_hw(E, N, m):
    var = 0.0
    for c in C4:
        e, n = E[m][c], N[c]; k = len(e); w = e.sum() / n.sum()
        var += k / (k - 1) * ((e - w * n) ** 2).sum() / n.sum() ** 2
    return 100 * 1.96 * np.sqrt(var) / 4


def boot(E, N, models, B, rng, counts=None):
    """Replicate macro WER, shape (len(models), B). Counts drawn once per corpus, shared by all models.

    If `counts` is a dict, the drawn counts are stored in it (key = corpus); if it already
    holds counts, they are reused instead of drawing (same replicates for a second metric)."""
    out = np.zeros((len(models), B))
    for c in C4:
        k = len(N[c])
        if counts is not None and c in counts:
            cnt = counts[c]
        else:
            cnt = rng.multinomial(k, np.full(k, 1.0 / k), size=B).astype(float)  # B x k
            if counts is not None:
                counts[c] = cnt
        nb = cnt @ N[c]
        for i, m in enumerate(models):
            out[i] += (cnt @ E[m][c]) / nb
    return 100 * out / 4


def pval(d):
    B = len(d)
    lo = (np.sum(d <= 0) + 1) / (B + 1); hi = (np.sum(d >= 0) + 1) / (B + 1)
    return min(1.0, 2 * min(lo, hi))


def holm(ps):
    """ps: dict name -> p. Returns dict name -> Holm-adjusted p."""
    items = sorted(ps.items(), key=lambda kv: kv[1]); m = len(items); adj = {}; run = 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p)); adj[k] = run
    return adj


def write(name, header, rows):
    with open(os.path.join(HERE, name), "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    # ------------------------------------------------------------------ subset
    models = sorted(U)
    E, N, by_c = arrays(models, common)
    P = {m: point(E, N, m) for m in models}
    order = sorted(models, key=lambda m: P[m][0])
    write("subset_wer.csv", ["model_id", "hosting", "last_run", "macro_wer", "lin_hw95", "cv_mls", "fleurs", "mls", "voxpopuli"],
          [[m, hosting(m), META[m][1], f"{P[m][0]:.2f}", f"{lin_hw(E, N, m):.2f}"] + [f"{x:.1f}" for x in P[m][1]] for m in order])
    R = boot(E, N, models, 10000, rng)
    ix = {m: i for i, m in enumerate(models)}
    ranks = R.argsort(axis=0).argsort(axis=0) + 1  # rank per replicate
    best = order[0]
    best_open = min((m for m in models if hosting(m) != "api"), key=lambda m: P[m][0])
    refs = {"best": best, "open": best_open}
    tests = {}
    for key, ref in refs.items():
        ps = {m: pval(R[ix[m]] - R[ix[ref]]) for m in models if m != ref}
        adj = holm(ps)
        tests[key] = {m: (np.percentile(R[ix[m]] - R[ix[ref]], 2.5), np.percentile(R[ix[m]] - R[ix[ref]], 97.5), ps[m], adj[m]) for m in ps}
    rows = []
    for m in order:
        r = [m, f"{np.percentile(R[ix[m]], 2.5):.2f}", f"{np.percentile(R[ix[m]], 97.5):.2f}",
             int(np.percentile(ranks[ix[m]], 2.5)), int(np.ceil(np.percentile(ranks[ix[m]], 97.5)))]
        for key in refs:
            t = tests[key].get(m)
            r += ["", "", "", ""] if t is None else [f"{t[0]:.2f}", f"{t[1]:.2f}", f"{t[2]:.4f}", f"{t[3]:.4f}"]
        rows.append(r)
    hdr = ["model_id", "boot_lo", "boot_hi", "rank_lo", "rank_hi"]
    for key in refs:
        hdr += [f"d_{key}_lo", f"d_{key}_hi", f"p_{key}", f"p_{key}_holm"]
    write("subset_bootstrap.csv", hdr, rows)
    json.dump({"refs": refs, "B": 10000, "seed": SEED, "n_common": len(common), "common_fixtures": common,
               "ref_words": int(sum(N[c].sum() for c in C4))}, open(os.path.join(HERE, "subset_meta.json"), "w"))

    # --------------------------------------------------------------- full sets
    box = sorted(m for m in models if m.startswith("box-"))
    full = sorted(set.intersection(*[set(U[m]) for m in box]))
    E2, N2, by_c2 = arrays(box, full)
    P2 = {m: point(E2, N2, m) for m in box}
    counts2 = {}
    R2 = boot(E2, N2, box, 2000, rng, counts2)
    ix2 = {m: i for i, m in enumerate(box)}
    border = sorted(box, key=lambda m: P2[m][0])
    pooled = {m: 100 * sum(E2[m][c].sum() for c in C4) / sum(N2[c].sum() for c in C4) for m in box}
    write("full_wer_box.csv", ["model_id", "last_run", "macro_wer", "lin_hw95", "boot_lo", "boot_hi", "pooled_wer", "cv_mls", "fleurs", "mls", "voxpopuli", "utterances", "ref_words"],
          [[m, META[m][1], f"{P2[m][0]:.2f}", f"{lin_hw(E2, N2, m):.2f}", f"{np.percentile(R2[ix2[m]], 2.5):.2f}", f"{np.percentile(R2[ix2[m]], 97.5):.2f}",
            f"{pooled[m]:.2f}"] + [f"{x:.2f}" for x in P2[m][1]] + [len(full), int(sum(N2[c].sum() for c in C4))] for m in border])
    ref = border[0]
    ps = {m: pval(R2[ix2[m]] - R2[ix2[ref]]) for m in box if m != ref}; adj = holm(ps)
    write("full_paired.csv", ["model_id", "ref", "d_lo", "d_hi", "p", "p_holm"],
          [[m, ref, f"{np.percentile(R2[ix2[m]] - R2[ix2[ref]], 2.5):.2f}", f"{np.percentile(R2[ix2[m]] - R2[ix2[ref]], 97.5):.2f}", f"{ps[m]:.4f}", f"{adj[m]:.4f}"] for m in border[1:]])

    # ------------------------- stage 2: APIs on the full sets vs the best open model
    # Same 2,000 replicates (counts2) as the open models above, so intervals of API and
    # open rows are paired with each other. Holm over the API comparisons only.
    if UA:
        apis = sorted(UA)
        src = {**{m: U[m] for m in box}, **UA}
        E4, N4, _ = arrays([ref] + apis, full, src)
        R4 = boot(E4, N4, [ref] + apis, 2000, rng, counts2)
        assert np.allclose(R4[0], R2[ix2[ref]])
        P4 = {m: point(E4, N4, m) for m in apis}
        # CER on the same replicates: character edits / reference characters per corpus
        cer_rows = {}
        if CU:
            cref = ref if ref in CU else None
            Ec, Nc, _ = arrays([cref] + apis, full, CU)
            Rc = boot(Ec, Nc, [cref] + apis, 2000, rng, counts2)
            for i, m in enumerate([cref] + apis):
                d = Rc[i] - Rc[0]
                cer_rows[m] = (point(Ec, Nc, m)[0], np.percentile(Rc[i], 2.5), np.percentile(Rc[i], 97.5),
                               np.percentile(d, 2.5), np.percentile(d, 97.5), pval(d))
        aord = sorted(apis, key=lambda m: P4[m][0])
        write("full_wer_api.csv", ["model_id", "macro_wer", "boot_lo", "boot_hi", "cv_mls", "fleurs", "mls", "voxpopuli", "utterances", "ref_words"],
              [[m, f"{P4[m][0]:.2f}", f"{np.percentile(R4[1 + apis.index(m)], 2.5):.2f}", f"{np.percentile(R4[1 + apis.index(m)], 97.5):.2f}"]
               + [f"{x:.2f}" for x in P4[m][1]] + [len(full), int(sum(N4[c].sum() for c in C4))] for m in aord])
        ps4 = {m: pval(R4[1 + apis.index(m)] - R4[0]) for m in apis}; adj4 = holm(ps4)
        write("full_paired_api.csv", ["model_id", "ref", "delta", "d_lo", "d_hi", "p_boot", "p_boot_holm"],
              [[m, ref, f"{P4[m][0] - P2[ref][0]:.2f}", f"{np.percentile(R4[1 + apis.index(m)] - R4[0], 2.5):.2f}",
                f"{np.percentile(R4[1 + apis.index(m)] - R4[0], 97.5):.2f}", f"{ps4[m]:.4f}", f"{adj4[m]:.4f}"] for m in aord])
        if cer_rows:
            write("full_cer.csv", ["model_id", "cer_macro", "boot_lo", "boot_hi", "d_vs_ref_lo", "d_vs_ref_hi", "p_boot"],
                  [[m, f"{v[0]:.2f}", f"{v[1]:.2f}", f"{v[2]:.2f}", f"{v[3]:.2f}", f"{v[4]:.2f}", f"{v[5]:.4f}"]
                   for m, v in sorted(cer_rows.items(), key=lambda kv: kv[1][0])])

    # ------------------------------------- CV+MLS mix / MLS overlap sensitivity
    pairs = json.load(open(os.path.join(HERE, "overlap_pairs.json")))
    drop = {a for _, a, _ in pairs}
    keep = [f for f in full if f not in drop]
    E3, N3, _ = arrays(box, keep)
    rows = []
    for m in border:
        w3 = point(E3, N3, m)
        rows.append([m, f"{P2[m][0]:.3f}", f"{w3[0]:.3f}", f"{w3[0]-P2[m][0]:+.3f}", f"{P2[m][1][0]:.3f}", f"{w3[1][0]:.3f}"])
    write("overlap.csv", ["model_id", "macro_all", "macro_without_shared", "delta", "cvmls_all", "cvmls_without_shared"], rows)
    print("common", len(common), "best", best, "best_open", best_open, "full", len(full))
