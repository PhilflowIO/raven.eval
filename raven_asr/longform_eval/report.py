"""One table across models and arms from the run summaries.

    uv run python -m raven_asr.longform_eval.report --results <dir> \\
        --reference primeline-parakeet [--lens flozi-strict] [--json out.json]

Per model: whole-recording WER through production's cutting (``prod-vad``),
the same audio cut only at human-marked pauses (``oracle``), the difference
(what production's cutting costs), what the seams add (``seam_excess_pp`` at
±2 s; split/edge rates against the background and the pseudo-cut control),
reference words the VAD never sent, S/D/I and loops. Paired against
``--reference`` on the same recordings: the corpus-WER gap with a 95 %
interval from a case bootstrap (B = 2000, seed 22131) — the recording is the
unit the set was drawn in.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

B = 2000
SEED = 22131
WINDOW = "w2s"


def load(results: Path) -> dict[tuple[str, str], dict[str, Any]]:
    out = {}
    for path in sorted(results.glob("*/*/summary.json")):
        s = json.loads(path.read_text())
        out[(s["model_label"], s["arm"])] = s
    return out


def _units(summary: dict[str, Any], lens: str) -> dict[str, tuple[int, int]]:
    return {c["case_id"]: (c["lenses"][lens]["edits"], c["lenses"][lens]["ref_words"]) for c in summary["cases"]}


def paired_gap(a: dict[str, Any], b: dict[str, Any], lens: str) -> tuple[float, float, float] | None:
    """Corpus WER of ``a`` minus ``b`` (pp) with a case-bootstrap 95 % interval."""
    ua, ub = _units(a, lens), _units(b, lens)
    ids = sorted(set(ua) & set(ub))
    if not ids:
        return None

    def gap(sample: list[str]) -> float:
        ea = sum(ua[i][0] for i in sample)
        eb = sum(ub[i][0] for i in sample)
        n = sum(ua[i][1] for i in sample)
        return 100.0 * (ea - eb) / n if n else 0.0

    rng = random.Random(SEED)
    draws = sorted(gap([rng.choice(ids) for _ in ids]) for _ in range(B))
    return gap(ids), draws[int(0.025 * B)], draws[int(0.975 * B) - 1]


def table(runs: dict[tuple[str, str], dict[str, Any]], reference: str, lens: str) -> list[dict[str, Any]]:
    rows = []
    models = sorted({m for m, _ in runs}, key=lambda m: (m != reference, m))
    for m in models:
        row: dict[str, Any] = {"model": m}
        for arm in ("prod-vad", "oracle", "native"):
            s = runs.get((m, arm))
            if not s:
                continue
            c = s["corpus"][lens]
            row[f"{arm}_wer"] = c["wer_pct"]
            row[f"{arm}_sdi"] = (c["sub"], c["del"], c["ins"])
            row[f"{arm}_loops"] = s["corpus"]["loop_requests"]
            row[f"{arm}_failed"] = s["corpus"]["failed_requests"]
            if arm == "prod-vad":
                w = c.get(WINDOW, {})
                row.update(
                    hours=s["corpus"]["hours"],
                    ref_words=c["ref_words"],
                    seam_excess_pp=w.get("seam_excess_pp"),
                    split_rate=w.get("split_rate_pct"),
                    edge_rate=w.get("edge_rate_pct"),
                    splice_rate=w.get("splice_rate_pct"),
                    background_rate=w.get("background_rate_pct"),
                    pseudo_rate=w.get("pseudo_rate_pct"),
                    unsent_words=c["unsent_ref_words"],
                    unsent_lost=c["unsent_ref_words_in_error"],
                )
            ref_run = runs.get((reference, arm))
            if ref_run and m != reference:
                row[f"{arm}_gap_vs_ref"] = paired_gap(s, ref_run, lens)
        if "prod-vad_wer" in row and "oracle_wer" in row:
            row["cutting_cost_pp"] = row["prod-vad_wer"] - row["oracle_wer"]
        rows.append(row)
    return rows


def _f(v: Any, nd: int = 2) -> str:
    if v is None:
        return "–"
    if isinstance(v, tuple) and len(v) == 3 and all(isinstance(x, float) for x in v):
        return f"{v[0]:+.{nd}f} [{v[1]:+.{nd}f}, {v[2]:+.{nd}f}]"
    if isinstance(v, tuple):
        return "/".join(str(x) for x in v)
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def markdown(rows: list[dict[str, Any]]) -> str:
    cols = [
        ("model", "Modell"), ("prod-vad_wer", "WER Prod-Schnitt %"), ("oracle_wer", "WER Pausen-Schnitt %"),
        ("cutting_cost_pp", "Kosten des Schnitts pp"), ("prod-vad_gap_vs_ref", "Abstand zu Prod-Modell pp [95 %]"),
        ("seam_excess_pp", "Anteil Schnittstellen pp"), ("split_rate", "Fehlerrate an Schnitten in Sprache %"),
        ("edge_rate", "an Blockrändern %"), ("background_rate", "übrige %"), ("pseudo_rate", "Zufallsstellen %"),
        ("prod-vad_sdi", "S/D/I"), ("unsent_lost", "von VAD verworfene Wörter (verloren)"),
        ("prod-vad_loops", "Schleifen"),
    ]
    lines = ["| " + " | ".join(h for _, h in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(_f(r.get(k)) for k, _ in cols) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--reference", default="primeline-parakeet")
    ap.add_argument("--lens", default="flozi-strict")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    rows = table(load(args.results), args.reference, args.lens)
    print(markdown(rows))
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1, default=list))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
