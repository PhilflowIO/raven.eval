"""Subsampling power analysis and compound-free WER cross-check on the 29 full-set systems.

Inputs (all in ../tables):
  utterances.csv.gz          per-utterance strict WER for the 23 open models (stage 1/2)
  utterances_api_full.csv.gz per-utterance strict WER for the 6 stage-2 APIs
  err_box.json               per-corpus error breakdown for the 23 open models
  api_full_results.json      full-set error breakdown for the 6 stage-2 APIs

Outputs:
  subsampling_power.csv      rank stability, top-1 recovery and paired permutation power
                             across random stratified subsets of k in {50, 100, 200, 400, 800}
                             utterances per corpus
  compounds_full.csv         WER with and without compound split/merge errors for all 29
                             full-set systems
"""
import csv, gzip, json, os, sys
import numpy as np

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables")  # inputs and outputs live in ../tables
C4 = ["avemio-german-mixed-test", "fleurs-de", "mls-german", "voxpopuli-de"]
C2S = {"avemio-german-mixed-test": "avemio-german-mixed-test", "fleurs-de": "fleurs",
       "mls-german": "mls-de", "voxpopuli-de": "voxpopuli-de"}
SEED = 20261214


def kendall_tau(a, b):
    """Exact Kendall tau-a on two rankings (no ties in continuous WER)."""
    n = len(a)
    ra = np.empty(n, dtype=int); ra[np.argsort(a)] = np.arange(n)
    rb = np.empty(n, dtype=int); rb[np.argsort(b)] = np.arange(n)
    conc = disc = 0
    for i in range(n):
        d1 = ra[i + 1:] - ra[i]
        d2 = rb[i + 1:] - rb[i]
        p = d1 * d2
        conc += int(np.sum(p > 0))
        disc += int(np.sum(p < 0))
    return (conc - disc) / (n * (n - 1) / 2)


def run_subsampling():
    U = {}
    with gzip.open(os.path.join(HERE, "utterances.csv.gz"), "rt") as f:
        for r in csv.DictReader(f):
            if r["model_id"].startswith("box-"):
                U.setdefault(r["model_id"], {})[r["fixture_id"]] = (
                    float(r["wer_strict"]) * int(r["ref_words"]), int(r["ref_words"])
                )
    with gzip.open(os.path.join(HERE, "utterances_api_full.csv.gz"), "rt") as f:
        for r in csv.DictReader(f):
            if not r["system"].startswith("box-"):
                U.setdefault(r["system"], {})[r["fixture_id"]] = (
                    float(r["wer_strict"]) * int(r["ref_words"]), int(r["ref_words"])
                )

    models = sorted(U)
    assert len(models) == 29, len(models)
    all_fx = sorted(set.intersection(*[set(U[m]) for m in models]))
    assert len(all_fx) == 16023, len(all_fx)

    by_c = {c: [fx for fx in all_fx if fx.startswith(c + "#")] for c in C4}
    E = {c: np.array([[U[m][fx][0] for fx in by_c[c]] for m in models], dtype=float) for c in C4}
    N = {c: np.array([U[models[0]][fx][1] for fx in by_c[c]], dtype=float) for c in C4}

    full_macro = np.mean([E[c].sum(axis=1) / N[c].sum() for c in C4], axis=0) * 100
    idx_coh = models.index("box-cohere-transcribe-2.0")
    idx_qwen = models.index("dashscope-qwen3-asr-flash")
    api_idxs = [i for i, m in enumerate(models) if not m.startswith("box-")]

    rng = np.random.default_rng(SEED)
    KS = [50, 100, 200, 400, 800]
    R_SUB = 2000
    B_PERM = 2000

    power_rows = []
    for k in KS:
        n_total = sum(min(k, len(N[c])) for c in C4)
        coh_first = qwen_ahead = any_api_ahead = sig_vs_qwen = sig_holm_all_apis = 0
        taus, deltas = [], []

        for r in range(R_SUB):
            w_sub = np.zeros(len(models))
            diff_vecs = []
            obs_diff = np.zeros(len(api_idxs))
            for c in C4:
                kc = min(k, len(N[c]))
                sel = rng.choice(len(N[c]), size=kc, replace=False)
                nc_sum = N[c][sel].sum()
                ec = E[c][:, sel]
                wc = ec.sum(axis=1) / nc_sum
                w_sub += wc * 100 / 4
                dv = (ec[api_idxs, :] - ec[idx_coh, :][None, :]) * (100.0 / (4.0 * nc_sum))
                diff_vecs.append(dv)
                obs_diff += dv.sum(axis=1)

            if int(np.argmin(w_sub)) == idx_coh:
                coh_first += 1
            if w_sub[idx_qwen] < w_sub[idx_coh]:
                qwen_ahead += 1
            if any(w_sub[i] < w_sub[idx_coh] for i in api_idxs):
                any_api_ahead += 1
            deltas.append(w_sub[idx_qwen] - w_sub[idx_coh])
            taus.append(kendall_tau(full_macro, w_sub))

            if r < 1000:
                D_all = np.concatenate(diff_vecs, axis=1)
                signs = rng.choice([-1.0, 1.0], size=(B_PERM, D_all.shape[1]))
                perm_d = signs @ D_all.T
                pvals = (1 + np.sum(np.abs(perm_d) >= np.abs(obs_diff)[None, :], axis=0)) / (B_PERM + 1)
                q_pos = api_idxs.index(idx_qwen)
                if obs_diff[q_pos] > 0 and pvals[q_pos] < 0.05:
                    sig_vs_qwen += 1
                order_p = np.argsort(pvals)
                adj = np.empty(6)
                run_max = 0.0
                for rank_idx, j in enumerate(order_p):
                    run_max = max(run_max, pvals[j] * (6 - rank_idx))
                    adj[j] = min(1.0, run_max)
                if all(obs_diff[j] > 0 and adj[j] < 0.05 for j in range(6)):
                    sig_holm_all_apis += 1

        deltas = np.array(deltas)
        ci_hw = 0.5 * (np.percentile(deltas, 97.5) - np.percentile(deltas, 2.5))
        row = {
            "k_per_corpus": k,
            "n_utterances": n_total,
            "cohere_first_pct": round(100 * coh_first / R_SUB, 1),
            "qwen_ahead_pct": round(100 * qwen_ahead / R_SUB, 1),
            "any_api_ahead_pct": round(100 * any_api_ahead / R_SUB, 1),
            "power_vs_qwen_pct": round(100 * sig_vs_qwen / 1000, 1),
            "power_holm_all6_pct": round(100 * sig_holm_all_apis / 1000, 1),
            "delta_qwen_sd_pp": round(float(np.std(deltas, ddof=1)), 2),
            "delta_qwen_95_hw_pp": round(float(ci_hw), 2),
            "median_kendall_tau": round(float(np.median(taus)), 3),
        }
        power_rows.append(row)
        print("POWER", row, flush=True)

    with open(os.path.join(HERE, "subsampling_power.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(power_rows[0].keys()))
        w.writeheader()
        w.writerows(power_rows)


def run_compounds():
    CAMPAIGN = json.load(open(os.path.join(HERE, "campaign_ids.json")))
    err_box = json.load(open(os.path.join(HERE, "err_box.json")))
    af_api = json.load(open(os.path.join(HERE, "api_full_results.json")))["api"]

    comp_rows = []
    for lab, per in err_box.items():
        m = CAMPAIGN[lab]
        w_std, w_nocomp = [], []
        tot_e = tot_c = tot_n = 0
        for c in C4:
            st = per[C2S[c]]
            e = st["S"] + st["I"] + st["D"]
            cp = st.get("compound", 0)
            n = st["N"]
            w_std.append(100 * e / n)
            w_nocomp.append(100 * (e - cp) / n)
            tot_e += e; tot_c += cp; tot_n += n
        comp_rows.append({
            "model_id": m,
            "hosting": "open",
            "macro_wer": round(float(np.mean(w_std)), 2),
            "macro_wer_no_compound": round(float(np.mean(w_nocomp)), 2),
            "pooled_wer": round(100 * tot_e / tot_n, 2),
            "pooled_wer_no_compound": round(100 * (tot_e - tot_c) / tot_n, 2),
            "delta_pooled_compound": round(100 * (tot_e - tot_c) / tot_n - 100 * tot_e / tot_n, 2),
            "compound_share_pct": round(100 * tot_c / tot_e, 1),
        })

    for m, info in af_api.items():
        if m.startswith("box-") or not info.get("complete"):
            continue
        st = info["err_total"]
        tot_e = st["S"] + st["I"] + st["D"]
        tot_c = st.get("compound", 0)
        tot_n = st["N"]
        comp_rows.append({
            "model_id": m,
            "hosting": "api",
            "macro_wer": round(float(info["wer_macro"]), 2),
            "macro_wer_no_compound": "",
            "pooled_wer": round(100 * tot_e / tot_n, 2),
            "pooled_wer_no_compound": round(100 * (tot_e - tot_c) / tot_n, 2),
            "delta_pooled_compound": round(100 * (tot_e - tot_c) / tot_n - 100 * tot_e / tot_n, 2),
            "compound_share_pct": round(100 * tot_c / tot_e, 1),
        })

    comp_rows.sort(key=lambda r: r["pooled_wer_no_compound"])
    with open(os.path.join(HERE, "compounds_full.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
        w.writeheader()
        w.writerows(comp_rows)

    print("\nTOP 12 BY COMPOUND-FREE POOLED WER:")
    for r in comp_rows[:12]:
        print(" ", r)


if __name__ == "__main__":
    if "--compounds-only" not in sys.argv:
        run_subsampling()
    run_compounds()
