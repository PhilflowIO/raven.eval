"""Paired permutation (sign-flip) tests as a cross-check of the bootstrap p-values.

Method: for a pair (m, ref) the test statistic is the observed four-corpus macro WER
difference d = macro(m) - macro(ref), macro = mean over the 4 corpora of
(sum errors / sum reference words) per corpus, exactly as stats.point. Under H0 the
two systems' labels are exchangeable within an utterance, so each permutation swaps
the two systems' error counts on every utterance independently with probability 0.5
(stratified by corpus: swaps never cross corpora, and the reference word count is
shared because it is the same utterance). A swap flips the sign of that utterance's
error difference, so a replicate is
    d* = 100/4 * sum_c (s_c . (e_m,c - e_ref,c)) / sum(n_c),  s_c in {-1,+1}^n_c.
Two-sided p = (1 + #{|d*| >= |d|}) / (1 + P). P = 10,000 permutations in every
family, so the smallest attainable p is 1/10,001 ~ 1e-4. One sign matrix per
corpus and permutation block is drawn and shared by all comparisons of a family
(as stats.boot shares its resampling counts). numpy default_rng(20261213), families
drawn in the order listed below. Holm step-down within each family with stats.holm,
alpha = 0.05.

Families:
  subset_vs_best     common subset (198 utterances, all systems), every system vs
                     refs['best'] of stats.py; bootstrap p from subset_bootstrap.csv
                     (p_best, p_best_holm)
  subset_vs_open     common subset, every system vs refs['open'] (best open model);
                     subset_bootstrap.csv (p_open, p_open_holm)
  full_vs_open       full test sets (box- models, 16,023 utterances), every box model
                     vs the best box model; full_paired.csv (p, p_holm)
  full_vs_primeline  full test sets, the 4 models of betrieb.py vs
                     box-primeline-parakeet; betrieb_public_vs_primeline.csv (p),
                     Holm over these 4 computed here
  full_api_vs_open   stage 2: the 6 APIs re-measured on the full sets vs the best
                     box model, WER; full_paired_api.csv (p_boot, p_boot_holm)
  full_api_cer_vs_open  the same 6 comparisons on CER (character edits / reference
                     characters per corpus); full_cer.csv (p_boot), Holm computed here

Input:  utterances.csv.gz (through stats.py), subset_bootstrap.csv, full_paired.csv,
        betrieb_public_vs_primeline.csv
Output: permutation_tests.csv (family, model_id, ref, delta_pp, p_perm, p_perm_holm,
        p_boot, p_boot_holm, sig_perm, sig_boot, changed). No existing file is written.
"""
import csv, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats as S

HERE = S.HERE  # inputs and outputs live in ../tables

P = 10000
BLOCK = 500
ALPHA = 0.05
OUT = "permutation_tests.csv"
PRIMELINE = "box-primeline-parakeet"
PRIMELINE_MODELS = ["box-cohere-transcribe-2.0", "box-cohere-transcribe-03-2026",
                    "box-ibm-granite-speech-5.0-470m-turboctc", "box-nvidia-parakeet-tdt-0.6b-v3"]


def read_csv(name):
    with open(os.path.join(HERE, name), newline="") as f:
        return list(csv.DictReader(f))


def perm_test(E, N, ref, models, rng):
    """Observed macro differences (pp) and two-sided sign-flip p-values for models vs ref."""
    diff = {m: {c: E[m][c] - E[ref][c] for c in S.C4} for m in models}
    tot = {c: N[c].sum() for c in S.C4}
    obs = {m: 100 / 4 * sum(diff[m][c].sum() / tot[c] for c in S.C4) for m in models}
    # Per-corpus difference matrix, one column per model: n_c x len(models).
    D = {c: np.column_stack([diff[m][c] / tot[c] for m in models]) for c in S.C4}
    hits = np.zeros(len(models), dtype=np.int64)
    thr = np.abs(np.array([obs[m] for m in models]))
    done = 0
    while done < P:
        b = min(BLOCK, P - done)
        rep = np.zeros((b, len(models)))
        for c in S.C4:
            s = rng.integers(0, 2, size=(b, len(N[c]))).astype(float) * 2 - 1
            rep += s @ D[c]
        rep *= 100 / 4
        # Tolerance guards against float rounding making the identity permutation miss itself.
        hits += (np.abs(rep) >= thr - 1e-12).sum(axis=0)
        done += b
    p = {m: (1 + int(hits[i])) / (1 + P) for i, m in enumerate(models)}
    return obs, p


def main():
    rng = np.random.default_rng(S.SEED)
    rows = []

    def emit(family, ref, obs, pp, boot):
        """boot: model -> (p_boot str, p_boot_holm float)."""
        adj = S.holm(pp)
        for m in sorted(pp, key=lambda k: (obs[k], k)):
            pb, pbh = boot[m]
            sp, sb = adj[m] < ALPHA, pbh < ALPHA
            rows.append([family, m, ref, f"{obs[m]:.2f}", f"{pp[m]:.4f}", f"{adj[m]:.4f}",
                         pb, f"{pbh:.4f}", "yes" if sp else "no", "yes" if sb else "no",
                         "yes" if sp != sb else "no"])

    # ---------------------------------------------------------------- subset
    models = sorted(S.U)
    E, N, _ = S.arrays(models, S.common)
    pt = {m: S.point(E, N, m)[0] for m in models}
    best = min(models, key=lambda m: pt[m])
    best_open = min((m for m in models if S.hosting(m) != "api"), key=lambda m: pt[m])
    sb = {r["model_id"]: r for r in read_csv("subset_bootstrap.csv")}
    for family, key, ref in [("subset_vs_best", "best", best), ("subset_vs_open", "open", best_open)]:
        others = [m for m in models if m != ref]
        obs, pp = perm_test(E, N, ref, others, rng)
        boot = {m: (sb[m][f"p_{key}"], float(sb[m][f"p_{key}_holm"])) for m in others}
        emit(family, ref, obs, pp, boot)

    # ------------------------------------------------------------- full sets
    box = sorted(m for m in models if m.startswith("box-"))
    full = sorted(set.intersection(*[set(S.U[m]) for m in box]))
    E2, N2, _ = S.arrays(box, full)
    pt2 = {m: S.point(E2, N2, m)[0] for m in box}
    ref2 = min(box, key=lambda m: pt2[m])
    fp = {r["model_id"]: r for r in read_csv("full_paired.csv")}
    assert all(r["ref"] == ref2 for r in fp.values()), "full_paired.csv uses another reference"
    others = [m for m in box if m != ref2]
    obs, pp = perm_test(E2, N2, ref2, others, rng)
    emit("full_vs_open", ref2, obs, pp, {m: (fp[m]["p"], float(fp[m]["p_holm"])) for m in others})

    bt = {r["model_id"]: r for r in read_csv("betrieb_public_vs_primeline.csv")}
    assert sorted(bt) == sorted(PRIMELINE_MODELS) and all(r["ref"] == PRIMELINE for r in bt.values())
    obs, pp = perm_test(E2, N2, PRIMELINE, PRIMELINE_MODELS, rng)
    bholm = S.holm({m: float(bt[m]["p"]) for m in PRIMELINE_MODELS})
    emit("full_vs_primeline", PRIMELINE, obs, pp, {m: (bt[m]["p"], bholm[m]) for m in PRIMELINE_MODELS})

    # ------------------------------------------- stage 2: APIs on the full sets
    if S.UA:
        apis = sorted(S.UA)
        src = {**{m: S.U[m] for m in box}, **S.UA}
        E4, N4, _ = S.arrays([ref2] + apis, full, src)
        fa = {r["model_id"]: r for r in read_csv("full_paired_api.csv")}
        obs, pp = perm_test(E4, N4, ref2, apis, rng)
        emit("full_api_vs_open", ref2, obs, pp, {m: (fa[m]["p_boot"], float(fa[m]["p_boot_holm"])) for m in apis})
        Ec, Nc, _ = S.arrays([ref2] + apis, full, S.CU)
        fc = {r["model_id"]: r for r in read_csv("full_cer.csv")}
        obs, pp = perm_test(Ec, Nc, ref2, apis, rng)
        bh = S.holm({m: float(fc[m]["p_boot"]) for m in apis})
        emit("full_api_cer_vs_open", ref2, obs, pp, {m: (fc[m]["p_boot"], bh[m]) for m in apis})

    with open(os.path.join(HERE, OUT), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "model_id", "ref", "delta_pp", "p_perm", "p_perm_holm",
                    "p_boot", "p_boot_holm", "sig_perm", "sig_boot", "changed"])
        w.writerows(rows)
    print("subset", len(S.common), "best", best, "best_open", best_open, "full", len(full), "rows", len(rows),
          "changed", sum(r[-1] == "yes" for r in rows))


if __name__ == "__main__":
    main()
