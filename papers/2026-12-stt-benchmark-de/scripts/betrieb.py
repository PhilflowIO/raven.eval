"""Appendix E (from leaderboard to production): Figure 6 and the public-corpus deltas.

Public part (re-computable): paired bootstrap of the four-corpus macro WER against
primeline Parakeet (German) on the full test sets, same data, B and seed as stats.py
-> betrieb_public_vs_primeline.csv.

Operational part (NOT re-computable from public data, typed in with their source):
  MEET  raven_eval run stt_real_meetings-r1, table eval_run_metrics
        (paired_delta_vs_parakeet_pp / _ci95_lo / _ci95_hi; flozi-strict lens,
        reference = unreviewed Cohere 03-2026 drafts; 24 tracks, 3 with looping drafts
        excluded, 21 scored, 20 informative + 1 track with a single reference word).
        Cohere 03-2026 has no row: its drafts are the reference.
  LONG  raven.eval offline load report of 2026-11-10 (five parliament sessions, 40.0 h,
        ~600 s windows = production's path for dense tracks), paired vs primeline.
        Cohere Transcribe 2.0 was not measured there.
Outputs: ../figures/fig6_leaderboard_vs_production.png,
         betrieb_public_vs_primeline.csv (public part),
         betrieb_production_aggregates.csv (the typed-in aggregates below, exactly as in
         Tables 8 and 9 and Figure 6; no text, meeting names or track ids).
"""
import csv, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats as S
import build_figures as B  # style constants; also regenerates figures 1-5

HERE = S.HERE  # inputs and outputs live in ../tables

REF = "box-primeline-parakeet"
MODELS = ["box-cohere-transcribe-2.0", "box-cohere-transcribe-03-2026",
          "box-ibm-granite-speech-5.0-470m-turboctc", "box-nvidia-parakeet-tdt-0.6b-v3"]

box = sorted(m for m in S.U if m.startswith("box-"))
full = sorted(set.intersection(*[set(S.U[m]) for m in box]))
ms = [REF] + MODELS
E, N, _ = S.arrays(ms, full)
R = S.boot(E, N, ms, 2000, np.random.default_rng(S.SEED))
PUB = {}
for i, m in enumerate(MODELS, 1):
    d = R[i] - R[0]
    PUB[m] = (S.point(E, N, m)[0] - S.point(E, N, REF)[0], np.percentile(d, 2.5), np.percentile(d, 97.5), S.pval(d))
with open(os.path.join(HERE, "betrieb_public_vs_primeline.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["model_id", "ref", "delta_pp", "d_lo", "d_hi", "p"])
    for m, (dv, lo, hi, p) in PUB.items():
        w.writerow([m, REF, f"{dv:.2f}", f"{lo:.2f}", f"{hi:.2f}", f"{p:.4f}"])

MEET = {"box-cohere-transcribe-2.0": (0.41, -0.14, 1.01),
        "box-ibm-granite-speech-5.0-470m-turboctc": (4.99, 4.29, 5.71)}
LONG = {"box-cohere-transcribe-03-2026": (13.7, 3.9, 30.3),
        "box-ibm-granite-speech-5.0-470m-turboctc": (2.2, 1.8, 2.7),
        "box-nvidia-parakeet-tdt-0.6b-v3": (12.2, 10.6, 13.7)}
# Table 8 / Table 9 aggregates (raven_eval run stt_real_meetings-r1; offline load report
# 2026-11-10). Counts of tracks are over the 20 informative meeting tracks.
TRACKS = {"total": 24, "excluded_unusable_reference": 3, "scored": 21, "informative": 20,
          "degenerate_single_word": 1, "reference_words_scored": 53387}
MEET_TABLE = {  # model: (WER %, tracks better, tracks worse, loops, tracks with loops, RTFx at 4 parallel)
    "box-primeline-parakeet": (15.6, None, None, 0, 0, 295),
    "box-cohere-transcribe-2.0": (16.6, 8, 12, 4, 2, 319),
    "box-ibm-granite-speech-5.0-470m-turboctc": (22.6, 0, 20, 0, 0, 1408)}
SHORT = {"box-cohere-transcribe-03-2026": (0.9, -0.3, 2.7),
         "box-ibm-granite-speech-5.0-470m-turboctc": (2.5, 2.3, 2.8),
         "box-nvidia-parakeet-tdt-0.6b-v3": (14.1, 12.6, 15.7)}
with open(os.path.join(HERE, "betrieb_production_aggregates.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["source", "model_id", "ref", "metric", "value", "ci95_lo", "ci95_hi"])
    for k, v in TRACKS.items():
        w.writerow(["meetings", "", "", "tracks_" + k, v, "", ""])
    for m, (wer, better, worse, loops, ltracks, rtfx) in MEET_TABLE.items():
        w.writerow(["meetings", m, "", "wer_pct_21_scored_tracks", wer, "", ""])
        if better is not None:
            w.writerow(["meetings", m, REF, "tracks_better_of_20", better, "", ""])
            w.writerow(["meetings", m, REF, "tracks_worse_of_20", worse, "", ""])
        w.writerow(["meetings", m, "", "loops_all_24_tracks", loops, "", ""])
        w.writerow(["meetings", m, "", "tracks_with_loops", ltracks, "", ""])
        w.writerow(["meetings", m, "", "rtfx_4_parallel", rtfx, "", ""])
    for m, (v, lo, hi) in MEET.items():
        w.writerow(["meetings", m, REF, "paired_delta_pp", v, lo, hi])
    for m, (v, lo, hi) in SHORT.items():
        w.writerow(["parliament_short_pieces", m, REF, "paired_delta_pp", v, lo, hi])
    for m, (v, lo, hi) in LONG.items():
        w.writerow(["parliament_10min_windows", m, REF, "paired_delta_pp", v, lo, hi])
    for m, (pieces, windows) in {"box-primeline-parakeet": (0, 0), "box-cohere-transcribe-03-2026": (36, 319),
                                 "box-ibm-granite-speech-5.0-470m-turboctc": (2, 1),
                                 "box-nvidia-parakeet-tdt-0.6b-v3": (3, 1)}.items():
        w.writerow(["parliament_short_pieces", m, "", "loops", pieces, "", ""])
        w.writerow(["parliament_10min_windows", m, "", "loops", windows, "", ""])

XMAX = 16

import matplotlib.pyplot as plt


def render_fig6(lang="en"):
    de = lang == "de"
    missing = {
        ("meet", "box-cohere-transcribe-03-2026"): "ist die Referenz" if de else "is the reference",
        ("meet", "box-nvidia-parakeet-tdt-0.6b-v3"): "nicht gemessen" if de else "not measured",
        ("long", "box-cohere-transcribe-2.0"): "nicht gemessen" if de else "not measured",
    }
    panels = [
        ("pub",
         "Vier öffentliche Korpora\n(vollständige Sätze, Tabelle 4)" if de else "Four public corpora\n(full test sets, Table 4)",
         {m: v[:3] for m, v in PUB.items()}),
        ("meet",
         "Sieben interne Meetings\n(21 bewertete Spuren, Tabelle 8)" if de else "Seven internal meetings\n(21 scored tracks, Table 8)",
         MEET),
        ("long",
         "Fünf Parlamentssitzungen, 40 h\n(~10-Min.-Fenster, Tabelle 9)" if de else "Five parliament sessions, 40 h\n(~10-min windows, Table 9)",
         LONG),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.8, 2.9), sharey=True)
    ys = {m: len(MODELS) - 1 - i for i, m in enumerate(MODELS)}
    for ax, (key, title, data) in zip(axes, panels):
        ax.axvspan(-4, 0, color="#eef3f9", zorder=0)
        ax.axvline(0, color=B.INK_SOFT, lw=.8, zorder=1)
        for m in MODELS:
            y = ys[m]
            if m not in data:
                ax.text(0.4, y, missing[(key, m)], va="center", ha="left", fontsize=6.6, color=B.FAINT, style="italic")
                continue
            v, lo, hi = data[m]
            col = B.TEAL if v < 0 else B.BLUE_DARK
            ax.plot([lo, min(hi, XMAX)], [y, y], color=col, lw=1.6, solid_capstyle="butt", zorder=2)
            ax.plot([v], [y], "o", color=col, ms=4.5, zorder=3)
            if hi > XMAX:
                ax.annotate("", xy=(XMAX, y), xytext=(XMAX - 1.2, y), arrowprops=dict(arrowstyle="->", color=col, lw=1.2))
                to_lbl = f"bis +{hi:.1f}".replace(".", ",") if de else f"to +{hi:.1f}"
                ax.text(XMAX, y + 0.28, to_lbl, ha="right", fontsize=6.2, color=B.FAINT)
            lab = f"{v:+.2f}" if key == "pub" else f"{v:+.1f}" if key == "long" else f"{v:+.2f}"
            lab = lab.replace("-", "−")
            if de:
                lab = lab.replace(".", ",")
            ax.text(v, y - 0.34, lab, ha="center", va="top", fontsize=6.4, color=B.INK_SOFT)
        ax.set_xlim(-4, XMAX)
        ax.set_ylim(-0.7, len(MODELS) - 0.4)
        ax.set_title(title, fontsize=6.8, loc="left")
        ax.set_xticks([-4, 0, 4, 8, 12, 16])
        if de:
            ax.set_xticklabels(["−4", "0", "4", "8", "12", "16"])
        ax.tick_params(axis="x", labelsize=7)
        ax.grid(axis="x", color=B.LINE, lw=.5, zorder=0)
    axes[0].set_yticks([ys[m] for m in MODELS])
    axes[0].set_yticklabels([B.NAMES[m] for m in MODELS], fontsize=7.2)
    axes[1].set_xlabel(
        "WER-Differenz zu primeline Parakeet (German) in Punkten; links der 0 = genauer als primeline"
        if de else
        "WER difference to primeline Parakeet (German), points; left of 0 = more accurate than primeline",
        fontsize=7,
    )
    fig.suptitle(
        "Abstand zu primeline Parakeet (German): öffentliche Korpora und vorläufige Betriebs-Fallstudie"
        if de else
        "Difference to primeline Parakeet (German): public corpora and a preliminary production case study",
        x=0.01, ha="left", fontsize=9.1 if de else 9.4, fontweight="bold", color=B.INK,
    )
    fn = (
        "Gepaarte Differenzen mit 95-%-Intervallen. Öffentliche Korpora: strict-Linse, gepaarter Bootstrap, öffentlich nachrechenbar. "
        "Meetings und Parlamentssitzungen: flozi-strict-Linse, nicht öffentlich, nicht nachrechenbar; Meeting-Referenz = ungeprüfte "
        "Rohentwürfe von Cohere Transcribe 03-2026 (begünstigt die Cohere-Familie); Parlamentsreferenzen sind redigierte Protokolle, "
        "daher nur Differenzen."
        if de else
        "Paired differences with 95 % intervals. Public corpora: strict lens, paired bootstrap, re-computable. "
        "Meetings and parliament sessions: flozi-strict lens, not public, not re-computable; meeting reference = unreviewed machine "
        "drafts by Cohere Transcribe 03-2026 (favours the Cohere family); parliament references are edited protocols, so only "
        "differences are shown."
    )
    fig.text(0.01, 0.005, B.wrap(fn, 150), fontsize=5.9, color=B.FAINT)
    fig.tight_layout(rect=(0, 0.07, 0.99, 0.95))
    B.save_chart(fig, "fig6_leaderboard_vs_production", lang)


for _lang in B.LANGS:
    render_fig6(_lang)

for m, v in PUB.items():
    print(m, [round(x, 2) for x in v])
