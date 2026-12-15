"""The glm-de lens: flozi-strict plus a German equivalence list (raven_eval_core.glm_wer).

Three things are pinned here. The rewrite engine has sclite's semantics (first
matching rule wins, no rescan of output). A transcript that is right in either
of two written conventions scores 0, while a real error stays an error. And the
lens is runnable through NIST sclite: when SCTK is installed (CI builds it at a
pinned commit), csrfilt.sh with the committed GLM produces byte-identical text,
and sclite counts the same errors.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from raven_eval_core.flozi_wer import corpus_wer_pct, utterance_word_errors
from raven_eval_core.glm_wer import (
    GLM_DE_PATH,
    Glm,
    apply_glm,
    corpus_wer_glm_pct,
    load_glm,
    normalize_glm_de,
    utterance_word_errors_glm,
)

ROOT = Path(__file__).resolve().parents[1]


class TestEngine:
    def test_rule_rewrites_whole_words_only(self) -> None:
        g = Glm.from_text(";; t\na => b / [ ] __ [ ]\n")
        assert apply_glm("a xa a ax a", g) == "b xa b ax b"

    def test_first_matching_rule_wins(self) -> None:
        g = Glm.from_text(";; t\nso dass => sodass / [ ] __ [ ]\nso => SO / [ ] __ [ ]\n")
        assert apply_glm("so dass so", g) == "sodass SO"

    def test_output_is_not_rescanned(self) -> None:
        # sclite's rfilter1 advances past the input it consumed; a canonical form
        # that happens to be another rule's input is NOT rewritten again.
        g = Glm.from_text(";; t\nsodass => so dass / [ ] __ [ ]\nso dass => sodass / [ ] __ [ ]\n")
        assert apply_glm("sodass", g) == "so dass"

    def test_comments_and_header_are_ignored(self) -> None:
        g = Glm.from_text(
            ";;  File: x\n* name \"x\"\n* copy_no_hit = 'T'\n\n"
            "gehts => geht es / [ ] __ [ ] ;; verb + 's\n"
        )
        assert len(g.rules) == 1
        assert apply_glm("wie gehts", g) == "wie geht es"

    def test_rules_outside_whole_word_shape_are_refused(self) -> None:
        with pytest.raises(ValueError, match="whole-word"):
            Glm.from_text(";; t\nCANCELLED => CANCELED\n")

    def test_committed_glm_loads(self) -> None:
        g = load_glm(GLM_DE_PATH)
        assert len(g.rules) > 1000


def _zero(ref: str, hyp: str) -> float:
    return corpus_wer_glm_pct([ref], [hyp])


# (reference, transcript): the same spoken words in two correct conventions.
EQUIVALENT = [
    ("Im Jahr 1940 begann es.", "im Jahr neunzehn vierzig begann es"),
    ("Im Jahr 1940 begann es.", "im Jahr neunzehnhundertvierzig begann es"),
    ("Wie geht's dir?", "wie geht es dir"),
    ("Gibt's das?", "gibt es das"),
    ("Er kam fürs Essen.", "er kam für das Essen"),
    ("am 2. März", "am zweiten März"),
    ("am 1. März", "am ersten März"),
    ("zum 2. Mal", "zum zweiten Mal"),
    ("Das ist 2", "das ist zwei"),
    ("Die Zahl 0", "die Zahl null"),
    ("so dass es geht", "sodass es geht"),
    ("auf Grund der Lage", "aufgrund der Lage"),
    ("die so genannten Regeln", "die sogenannten Regeln"),
    ("13 % mehr", "13 Prozent mehr"),
    ("um 07:30 Uhr", "um 7:30 Uhr"),
    ("100 000 Euro", "100000 Euro"),
    ("1,5 Mio. Franken", "1,5 Millionen Franken"),
    ("die 70er-Jahre", "die siebziger Jahre"),
    ("in den 20er Jahren", "in den zwanziger Jahren"),
    ("z. B. heute", "zum Beispiel heute"),
    ("usw.", "und so weiter"),
    ("4-mal", "viermal"),
    ("ich hab das", "ich habe das"),
    ("das is so", "das ist so"),
    ("Dr. Meier", "Doktor Meier"),
]


class TestEquivalentConventionsScoreZero:
    @pytest.mark.parametrize(("ref", "hyp"), EQUIVALENT)
    def test_either_convention_as_hypothesis(self, ref: str, hyp: str) -> None:
        assert _zero(ref, hyp) == 0.0

    @pytest.mark.parametrize(("ref", "hyp"), EQUIVALENT)
    def test_either_convention_as_reference(self, ref: str, hyp: str) -> None:
        assert _zero(hyp, ref) == 0.0

    def test_flozi_counts_at_least_some_of_them(self) -> None:
        # The list earns its place: the published lens charges errors here.
        charged = [p for p in EQUIVALENT if corpus_wer_pct([p[0]], [p[1]]) > 0]
        assert len(charged) >= len(EQUIVALENT) - 3


class TestRealErrorsStayErrors:
    @pytest.mark.parametrize(
        ("ref", "hyp"),
        [
            ("im Jahr 1940", "im Jahr 1941"),
            ("indem er ging", "in dem er ging"),  # different words, not a spelling variant
            ("ich erstelle es", "ich er stelle es"),
            ("sowie die Kinder", "so wie die Kinder"),
            ("noch einmal", "noch 1 mal"),  # "einmal" is deliberately not mapped
            ("ein Haus", "1 Haus"),  # articles are not numerals
            ("hallo welt", "hallo erde"),
        ],
    )
    def test_error_is_charged(self, ref: str, hyp: str) -> None:
        assert _zero(ref, hyp) > 0.0


class TestCorpus:
    def test_same_as_flozi_when_no_rule_fires(self) -> None:
        refs = ["hallo welt", "wir gehen heute", "x y z"]
        hyps = ["hallo erde", "wir gehen", "x y z"]
        assert corpus_wer_glm_pct(refs, hyps) == corpus_wer_pct(refs, hyps)
        assert utterance_word_errors_glm(refs, hyps) == utterance_word_errors(refs, hyps)

    def test_units_decompose_the_corpus_number(self) -> None:
        refs = [r for r, _ in EQUIVALENT] + ["hallo welt", "ein Haus"]
        hyps = [h for _, h in EQUIVALENT] + ["hallo erde", "1 Haus"]
        units = utterance_word_errors_glm(refs, hyps)
        e = sum(u[0] for u in units)
        n = sum(u[1] for u in units)
        assert corpus_wer_glm_pct(refs, hyps) == pytest.approx(100.0 * e / n)

    def test_empty_inputs_return_zero(self) -> None:
        assert corpus_wer_glm_pct([], []) == 0.0

    def test_mismatched_lengths_raise(self) -> None:
        with pytest.raises(ValueError, match="must align"):
            corpus_wer_glm_pct(["a b"], ["a", "b"])

    def test_normalizer_is_flozi_then_glm(self) -> None:
        assert normalize_glm_de("Wie geht's, Dr. Müller?") == "wie geht es doktor müller"


def test_committed_glm_matches_generator() -> None:
    spec = importlib.util.spec_from_file_location("build_glm_de", ROOT / "scripts" / "build_glm_de.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert GLM_DE_PATH.read_text(encoding="utf-8") == mod.build(), (
        "raven_eval_core/glm/de.glm is stale: run `uv run python scripts/build_glm_de.py`"
    )


def test_analysis_exposes_the_lens() -> None:
    from raven_asr.analysis import LENSES

    assert LENSES["glm-de"] is utterance_word_errors_glm


# --- cross-check against NIST sclite ----------------------------------------

_SCTK_BIN = os.environ.get("SCTK_BIN")
# Setting SCTK_BIN (CI does) makes the cross-check mandatory: a wrong path then
# fails instead of skipping. Without it the tests run only if sclite is on PATH.
_HAVE_SCLITE = bool(_SCTK_BIN) or shutil.which("sclite") is not None
_CROSSCHECK_ARTIFACT = (
    ROOT / "artifacts" / "2026-11-campaign-openai-whisper-large-v3"
    / "openai-whisper-large-v3" / "predictions_fleurs.jsonl"
)


def _sctk_env() -> dict[str, str]:
    env = dict(os.environ)
    if _SCTK_BIN:
        env["PATH"] = f"{_SCTK_BIN}{os.pathsep}{env['PATH']}"
    return env


def _trn(lines: list[str]) -> str:
    # sclite's spu_id format: (<speaker>_<utterance>)
    return "".join(f"{t} (s1_{i:05d})\n" for i, t in enumerate(lines))


@pytest.mark.skipif(not _HAVE_SCLITE, reason="NIST SCTK not installed (CI builds it; see .github/workflows/ci.yml)")
class TestSclite:
    """The Python engine against the real thing, on one committed artifact.

    The input is flozi-normalized and lowercased text (what the lens feeds the
    GLM); csrfilt.sh rewrites it with the committed de.glm and sclite aligns it.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def flozi_text(cls) -> tuple[list[str], list[str]]:
        from raven_eval_core.glm_wer import _pre_glm

        rows = [json.loads(x) for x in _CROSSCHECK_ARTIFACT.read_text(encoding="utf-8").splitlines() if x.strip()]
        return [_pre_glm(r["reference"]) for r in rows], [_pre_glm(r["prediction"] or "") for r in rows]

    def _csrfilt(self, lines: list[str], tmp_path: Path, name: str) -> list[str]:
        src = tmp_path / f"{name}.in.trn"
        src.write_text(_trn(lines), encoding="utf-8")
        out = subprocess.run(
            ["csrfilt.sh", "-s", "-i", "trn", str(GLM_DE_PATH)],
            stdin=src.open("rb"), capture_output=True, check=True, env=_sctk_env(),
        ).stdout.decode("utf-8")
        got = []
        for line in out.splitlines():
            m = re.fullmatch(r"(.*?)\s*\(s1_\d{5}\)", line)
            assert m, line
            got.append(" ".join(m.group(1).split()))
        return got

    def test_csrfilt_rewrites_identically(self, flozi_text, tmp_path: Path) -> None:
        g = load_glm(GLM_DE_PATH)
        for side, lines in zip(("ref", "hyp"), flozi_text, strict=True):
            sclite_side = self._csrfilt(lines, tmp_path, side)
            ours = [apply_glm(t, g) for t in lines]
            diff = [(a, b) for a, b in zip(ours, sclite_side, strict=True) if a != b]
            assert not diff, diff[:5]

    def test_sclite_counts_the_same_errors(self, flozi_text, tmp_path: Path) -> None:
        refs, hyps = flozi_text
        ref_f = tmp_path / "ref.trn"
        hyp_f = tmp_path / "hyp.trn"
        ref_f.write_text(_trn(self._csrfilt(refs, tmp_path, "r")), encoding="utf-8")
        hyp_f.write_text(_trn(self._csrfilt(hyps, tmp_path, "h")), encoding="utf-8")
        proc = subprocess.run(
            ["sclite", "-r", str(ref_f), "trn", "-h", str(hyp_f), "trn", "-i", "spu_id", "-o", "dtl", "stdout"],
            capture_output=True, check=True, env=_sctk_env(),
        )
        out = proc.stdout.decode("utf-8", "replace")
        assert "Error" not in proc.stderr.decode("utf-8", "replace")
        errors = re.search(r"Percent Total Error\s*=\s*[\d.]+%\s*\(\s*(\d+)\)", out)
        words = re.search(r"Ref\. words\s*=\s*\(\s*(\d+)\)", out)
        assert errors and words, out
        rows = [json.loads(x) for x in _CROSSCHECK_ARTIFACT.read_text(encoding="utf-8").splitlines() if x.strip()]
        units = utterance_word_errors_glm([r["reference"] for r in rows], [r["prediction"] or "" for r in rows])
        # Exact counts, not rounded percentages. The words must agree. sclite's
        # alignment minimizes a weighted cost (sub 4, ins/del 3), not the error
        # count, so in general it can count MORE errors than the lens's
        # minimum-edit alignment, never fewer; on this artifact the two agree,
        # pinned so that a drift on either side is seen.
        assert int(words.group(1)) == sum(n for _, n in units)
        assert int(errors.group(1)) >= sum(e for e, _ in units)
        assert int(errors.group(1)) == sum(e for e, _ in units)
