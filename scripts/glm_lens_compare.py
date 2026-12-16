"""Re-score every committed WER artifact under the published lens and under glm-de.

For each dataset (``predictions_<subset>.jsonl``) and each system that has it,
prints corpus WER under flozi-strict (the published lens), glm-de (flozi-strict
plus the German equivalence list, ``raven_eval_core.glm_wer``) and strict-de
(``raven_eval_core.wer``), the move flozi -> glm-de, and the system's rank in the
dataset under flozi-strict and under glm-de. Below each dataset: how many
systems changed rank. No GPU, no network; reads only ``artifacts/``.

    uv run python scripts/glm_lens_compare.py                 # markdown to stdout
    uv run python scripts/glm_lens_compare.py --json out.json # also machine-readable

``--sclite DIR`` additionally runs every file through NIST SCTK from DIR. It
fails if ``csrfilt.sh`` rewrites any line differently from the Python port, if
the reference word counts differ, or if sclite counts FEWER errors than the
lens. sclite may count more: its alignment minimizes a weighted cost
(substitution 4, insertion and deletion 3 each), not the number of errors, so
on a badly reordered utterance it can prefer 8 deletions + 8 insertions (16
errors) to an alignment with 14. The lens keeps the published minimum-edit alignment;
the per-file gap is reported in the JSON (``sclite_errors``).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from raven_eval_core.flozi_wer import utterance_word_errors  # noqa: E402
from raven_eval_core.glm_wer import (  # noqa: E402
    GLM_DE_PATH,
    _pre_glm,
    apply_glm,
    load_glm,
    utterance_word_errors_glm,
)
from raven_eval_core.wer import corpus_wer_strict_de_pct  # noqa: E402

_spec = importlib.util.spec_from_file_location("verify", ROOT / "scripts" / "verify.py")
assert _spec and _spec.loader
_verify = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_verify)

_PRED_RE = re.compile(r"^predictions_(?P<subset>.+)\.jsonl$")


def _pct(units: list[tuple[int, int]]) -> float:
    return 100.0 * sum(e for e, _ in units) / sum(n for _, n in units)


def _ranks(values: dict[str, float]) -> dict[str, int]:
    order = sorted(values, key=lambda k: (values[k], k))
    return {k: i + 1 for i, k in enumerate(order)}


def _sclite_counts(refs: list[str], preds: list[str], sctk: Path) -> tuple[list[list[str]], int, int]:
    """csrfilt.sh-rewritten text of both sides, then sclite's (errors, ref words)."""
    env = dict(os.environ, PATH=f"{sctk}{os.pathsep}{os.environ['PATH']}")
    rewritten: list[list[str]] = []
    with tempfile.TemporaryDirectory() as td:
        files = []
        for name, lines in (("ref", refs), ("hyp", preds)):
            raw = Path(td, f"{name}.in.trn")
            raw.write_text("".join(f"{_pre_glm(t)} (s1_{i:06d})\n" for i, t in enumerate(lines)), encoding="utf-8")
            out = Path(td, f"{name}.trn")
            with raw.open("rb") as fin, out.open("wb") as fout:
                subprocess.run(["csrfilt.sh", "-s", "-i", "trn", str(GLM_DE_PATH)], stdin=fin, stdout=fout,
                               stderr=subprocess.DEVNULL, check=True, env=env)
            text = [" ".join(re.sub(r"\(s1_\d{6}\)\s*$", "", ln).split())
                    for ln in out.read_text(encoding="utf-8").splitlines()]
            rewritten.append(text)
            files.append(out)
        res = subprocess.run(["sclite", "-r", str(files[0]), "trn", "-h", str(files[1]), "trn", "-i", "spu_id",
                              "-o", "dtl", "stdout"], capture_output=True, check=True, env=env).stdout.decode()
    errors = re.search(r"Percent Total Error\s*=\s*[\d.]+%\s*\(\s*(\d+)\)", res)
    words = re.search(r"Ref\. words\s*=\s*\(\s*(\d+)\)", res)
    if not (errors and words):
        raise RuntimeError("could not parse sclite output")
    return rewritten, int(errors.group(1)), int(words.group(1))


def collect(sclite: Path | None) -> tuple[dict[str, dict[str, dict]], list[str]]:
    table: dict[str, dict[str, dict]] = defaultdict(dict)
    skipped: list[str] = []
    for pred in sorted(ROOT.glob("artifacts/*/*/predictions_*.jsonl")):
        if pred.parts[-3].startswith("_"):
            continue  # _demo fixtures, not published systems
        subset = _PRED_RE.match(pred.name).group("subset")  # type: ignore[union-attr]
        system = pred.parent.name
        if system in table[subset]:
            system = f"{pred.parts[-3]}/{system}"
        try:
            refs, preds = _verify.read_pairs(pred)
        except ValueError as exc:
            skipped.append(f"{pred.relative_to(ROOT)}: {exc}")
            continue
        glm_units = utterance_word_errors_glm(refs, preds)
        row = {
            "artifact": str(pred.relative_to(ROOT)),
            "n": len(refs),
            "flozi": _pct(utterance_word_errors(refs, preds)),
            "glm": _pct(glm_units),
            "strict": corpus_wer_strict_de_pct(refs, preds),
        }
        if sclite is not None:
            (ref_rw, hyp_rw), e, n = _sclite_counts(refs, preds, sclite)
            glm = load_glm(GLM_DE_PATH)
            for side, raw, got in (("ref", refs, ref_rw), ("hyp", preds, hyp_rw)):
                bad = [i for i, (t, g) in enumerate(zip(raw, got, strict=True)) if apply_glm(_pre_glm(t), glm) != g]
                if bad:
                    raise SystemExit(f"csrfilt.sh rewrites {side} line {bad[0] + 1} of {pred} differently")
            ours_e, ours_n = sum(u[0] for u in glm_units), sum(u[1] for u in glm_units)
            if n != ours_n or e < ours_e:
                raise SystemExit(f"sclite disagrees on {pred}: sclite {e}/{n}, python {ours_e}/{ours_n}")
            row["errors"] = ours_e
            row["ref_words"] = ours_n
            row["sclite_errors"] = e
        table[subset][system] = row
        print(f"  {subset:28s} {system}", file=sys.stderr, flush=True)
    return table, skipped


def render(table: dict[str, dict[str, dict]]) -> str:
    out: list[str] = []
    summary: list[tuple[str, int, int, float, str]] = []
    for subset in sorted(table):
        rows = table[subset]
        rf = _ranks({k: v["flozi"] for k, v in rows.items()})
        rg = _ranks({k: v["glm"] for k, v in rows.items()})
        rs = _ranks({k: v["strict"] for k, v in rows.items()})
        moved = sum(rf[k] != rg[k] for k in rows)
        big = max(rows, key=lambda k: abs(rows[k]["glm"] - rows[k]["flozi"]))
        summary.append((subset, len(rows), moved, rows[big]["glm"] - rows[big]["flozi"], big))
        out += [f"#### `{subset}`", "",
                "| system | flozi-strict | glm-de | Δ pp | strict-de | rank flozi → glm-de | rank strict-de |",
                "|---|---:|---:|---:|---:|---|---:|"]
        for k in sorted(rows, key=lambda k: rf[k]):
            v = rows[k]
            arrow = f"{rf[k]}" if rf[k] == rg[k] else f"**{rf[k]} → {rg[k]}**"
            out.append(f"| {k} | {v['flozi']:.2f} | {v['glm']:.2f} | {v['glm'] - v['flozi']:+.2f} | "
                       f"{v['strict']:.2f} | {arrow} | {rs[k]} |")
        out += ["", f"{moved} of {len(rows)} systems change rank flozi-strict → glm-de.", ""]
    head = ["| dataset | systems | rank changes | largest move (pp) | system |", "|---|---:|---:|---:|---|"]
    head += [f"| `{s}` | {n} | {m} | {d:+.2f} | {k} |" for s, n, m, d, k in summary]
    checked = [v for rows in table.values() for v in rows.values() if "sclite_errors" in v]
    if checked:
        gaps = sorted(100.0 * (v["sclite_errors"] - v["errors"]) / v["ref_words"] for v in checked)
        same = sum(v["sclite_errors"] == v["errors"] for v in checked)
        head += ["", f"sclite cross-check: {len(checked)} files; csrfilt.sh rewrote every line as the lens "
                 f"does; sclite counted the same errors on {same}, more on {len(checked) - same} "
                 f"(sclite WER − lens WER: median {gaps[len(gaps) // 2]:.3f} pp, max {gaps[-1]:.3f} pp)."]
    return "\n".join(head + [""] + out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--json", type=Path, help="also write the raw numbers here")
    ap.add_argument("--sclite", type=Path, help="SCTK bin dir: cross-check every file against sclite")
    args = ap.parse_args()
    table, skipped = collect(args.sclite)
    print(render(table))
    if skipped:
        print("\nNot scored (failed requests in the file):\n" + "\n".join(f"- {s}" for s in skipped))
    if args.json:
        args.json.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
