"""The text lenses import without the ``der`` extra.

pyannote.metrics (DER) pulls scikit-learn, which publishes no musllinux wheel. A
consumer that only scores text — a WER lens on an Alpine CI runner — must be able
to install raven-eval-core without it and import ``raven_eval_core.wer``. These
tests run a fresh interpreter in which every ``pyannote`` import fails, the way it
does on an install without the extra.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

_BLOCK_PYANNOTE = textwrap.dedent(
    """
    import importlib.abc
    import sys

    class _NoPyannote(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "pyannote" or name.startswith("pyannote."):
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
            return None

    sys.meta_path.insert(0, _NoPyannote())
    """
)


def _run(body: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", _BLOCK_PYANNOTE + textwrap.dedent(body)],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )


def test_wer_scores_without_pyannote() -> None:
    proc = _run(
        """
        from raven_eval_core.wer import compute_wer
        from raven_eval_core import corpus_wer_strict_de_pct
        assert compute_wer("Am 3. Mai", "am dritten Mai").wer_strict == 0.0
        assert corpus_wer_strict_de_pct(["ein test"], ["ein test"]) == 0.0
        assert not any(m.startswith("pyannote") for m in sys.modules)
        """
    )
    assert proc.returncode == 0, proc.stderr


def test_der_names_the_extra_when_pyannote_is_missing() -> None:
    proc = _run(
        """
        try:
            from raven_eval_core import compute_der  # noqa: F401
        except ImportError as exc:
            assert "raven-eval-core[der]" in str(exc), exc
        else:
            raise SystemExit("compute_der imported without pyannote.metrics")
        """
    )
    assert proc.returncode == 0, proc.stderr


def test_der_names_resolve_with_the_extra() -> None:
    import raven_eval_core
    from raven_eval_core import der

    assert raven_eval_core.compute_der is der.compute_der
    assert raven_eval_core.DerComponents is der.DerComponents
