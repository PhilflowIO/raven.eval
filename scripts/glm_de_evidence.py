"""List the error regions the German equivalence list (de.glm) was seeded from.

Aligns every committed ``predictions_*.jsonl`` under the published lens
(flozi-strict, per utterance), cuts each alignment into error regions (maximal
runs of non-matching words between two matches), and counts each (reference
words, transcript words) pair across all files, with the number of systems that
produced it. ``scripts/build_glm_de.py`` quotes these counts per rule class.

    uv run python scripts/glm_de_evidence.py                # top 60 per class
    uv run python scripts/glm_de_evidence.py --top 200 --json regions.json

Classes printed: compound split/merge (same letters, different word breaks),
regions with a digit, and all other regions. Light CPU (about a minute).
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

from jiwer import process_words

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from raven_eval_core.flozi_wer import normalize_flozi  # noqa: E402


def regions() -> tuple[collections.Counter, dict]:
    pairs: collections.Counter = collections.Counter()
    systems: dict = collections.defaultdict(set)
    for f in sorted(ROOT.glob("artifacts/*/*/predictions_*.jsonl")):
        if f.parts[-3].startswith("_"):
            continue
        sysid = f"{f.parts[-3]}/{f.parent.name}"
        refs, hyps = [], []
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            j = json.loads(line)
            r = normalize_flozi(j["reference"]).lower()
            h = normalize_flozi(j.get("prediction") or "").lower()
            if r.strip() and h.strip():
                refs.append(r)
                hyps.append(h)
        if not refs:
            continue
        out = process_words(refs, hyps)
        for rw, hw, al in zip(out.references, out.hypotheses, out.alignments, strict=True):
            run: list = []

            def flush(run: list = run) -> None:
                if not run:
                    return
                rs, re_ = min(c.ref_start_idx for c in run), max(c.ref_end_idx for c in run)
                hs, he = min(c.hyp_start_idx for c in run), max(c.hyp_end_idx for c in run)
                key = (" ".join(rw[rs:re_]), " ".join(hw[hs:he]))
                if len(key[0].split()) <= 4 and len(key[1].split()) <= 4:
                    pairs[key] += 1
                    systems[key].add(sysid)
                run.clear()

            for c in al:
                if c.type == "equal":
                    flush()
                else:
                    run.append(c)
            flush()
    return pairs, systems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    pairs, systems = regions()
    total = sum(pairs.values())
    classes = {
        "compound split/merge": lambda a, b: a != b and a.replace(" ", "") == b.replace(" ", ""),
        "digit": lambda a, b: bool(re.search(r"\d", a + b)),
        "other": lambda a, b: True,
    }
    seen: set = set()
    for name, test in classes.items():
        rows = [(k, n) for k, n in pairs.most_common() if k not in seen and test(*k)]
        seen.update(k for k, _ in rows)
        print(f"\n## {name}: {sum(n for _, n in rows)} of {total} regions")
        for (a, b), n in rows[: args.top]:
            print(f"{n:6d} {len(systems[(a, b)]):3d}  {a!r} -> {b!r}")
    if args.json:
        args.json.write_text(json.dumps([[a, b, n, len(systems[(a, b)])] for (a, b), n in pairs.most_common()],
                                        ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
