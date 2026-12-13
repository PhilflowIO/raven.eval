"""Section 8: the public-corpus differences to primeline Parakeet (German).

Paired bootstrap of the four-corpus macro WER against primeline Parakeet (German) on
the full test sets, same data, B and seed as stats.py -> betrieb_public_vs_primeline.csv
(Table 8, column "Corpora", and the first panel of Figure 5). The p-values in this file
are bootstrap tail shares; the paper's tests for these four comparisons are the
permutation tests in permutation_tests.csv (family full_vs_primeline).

Not re-computable here: the meeting and parliament measurements of Section 8. They use
internal recordings and recordings without an open licence. Their aggregates, exactly as
printed in Tables 7 and 8 and Figure 5, are in betrieb_production_aggregates.csv (no
text, no meeting names, no track ids); Figure 5 is committed as rendered
(figures/fig5_leaderboard_vs_production.png).
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats as S

REF = "box-primeline-parakeet"
MODELS = ["box-cohere-transcribe-2.0", "box-cohere-transcribe-03-2026",
          "box-ibm-granite-speech-5.0-470m-turboctc", "box-nvidia-parakeet-tdt-0.6b-v3"]

if __name__ == "__main__":
    box = sorted(m for m in S.U if m.startswith("box-"))
    full = sorted(set.intersection(*[set(S.U[m]) for m in box]))
    ms = [REF] + MODELS
    E, N, _ = S.arrays(ms, full)
    R = S.boot(E, N, ms, 2000, np.random.default_rng(S.SEED))
    with open(os.path.join(S.HERE, "betrieb_public_vs_primeline.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model_id", "ref", "delta_pp", "d_lo", "d_hi", "p"])
        for i, m in enumerate(MODELS, 1):
            d = R[i] - R[0]
            dv = S.point(E, N, m)[0] - S.point(E, N, REF)[0]
            w.writerow([m, REF, f"{dv:.2f}", f"{np.percentile(d, 2.5):.2f}", f"{np.percentile(d, 97.5):.2f}", f"{S.pval(d):.4f}"])
