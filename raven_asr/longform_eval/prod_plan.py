"""Cut each recording exactly as Raven's production does, and write the cuts down.

Runs in its OWN environment: flow.raven's ``api/app`` (an export of the commit
under test) on ``PYTHONPATH`` and the planner's few dependencies, never
raven.eval's. Production's planner is the source of truth for how a recording
is cut, so it is called, not re-implemented (``raven_asr/load/vad.py`` is such
a re-implementation and has drifted from production since 2026-11-09).

    API_KEY=unused PII_REDACTION_SALT=unused PYTHONPATH=<export>/api \\
    uv run --no-project --python 3.12 --with pydantic-settings==2.16.2 \\
        --with structlog==26.1.0 --with numpy==2.5.4 --with onnxruntime==1.31.1 \\
        python raven_asr/longform_eval/prod_plan.py \\
        --manifest <set>/manifest.jsonl --out <plans dir> --flow-raven-sha <sha>

The two settings are required by flow.raven's settings class and read by
nothing the planner touches; any value works.

What it calls: ``app.providers._vad.plan_segmentation`` — Silero VAD, padded
islands, compacted blocks of at most ``stt_vad_max_block_seconds`` of speech,
islands longer than that split at their quietest instant. Not emulated: the
crosstalk veto (needs the other participants' tracks; a public recording is
one mixed track) and the gap refill (re-asks stretches that got no words back;
it needs the model's word timestamps and runs after the answer). Both are
named in every plan file.

Stretches the reference does not cover (``ignore`` in the reference file) are
muted before planning, so no model is charged for speech nobody transcribed.
The muted copy is the audio every arm of the run hears.

Output, one JSON per case: ``{case_id, audio_path, source_seconds,
speech_seconds, send_whole, blocks: [{index, pieces: [[block_start,
block_end, source_start], ...], speech_like}], planner: {...}}``.
"""

from __future__ import annotations

import argparse
import array
import asyncio
import hashlib
import json
import sys
import wave
from pathlib import Path


def mute(src: Path, dst: Path, spans: list[list[float]]) -> None:
    """Copy 16-bit mono ``src`` to ``dst`` with ``spans`` (seconds) set to silence."""
    with wave.open(str(src), "rb") as r:
        params = r.getparams()
        if params.sampwidth != 2 or params.nchannels != 1:
            raise SystemExit(f"{src}: expected 16-bit mono, got {params}")
        pcm = array.array("h", r.readframes(params.nframes))
    rate = params.framerate
    for start, end in spans:
        a = max(0, int(start * rate))
        b = min(len(pcm), int(end * rate))
        if b > a:
            pcm[a:b] = array.array("h", bytes(2 * (b - a)))
    with wave.open(str(dst), "wb") as w:
        w.setparams(params)
        w.writeframes(pcm.tobytes())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


async def plan_one(audio: Path) -> dict:
    from app.providers import _vad

    plan = await _vad.plan_segmentation(str(audio))
    if plan is None:
        # Production sends such a source whole (short, or the detector could not run).
        return {"send_whole": True, "blocks": [], "source_seconds": None, "speech_seconds": None}
    try:
        return {
            "send_whole": False,
            "source_seconds": plan.source_seconds,
            "speech_seconds": plan.speech_seconds,
            "gain_db": plan.gain_db,
            "blocks": [
                {"index": b.index, "pieces": [list(p) for p in b.pieces], "speech_like": b.speech_like}
                for b in plan.blocks
            ],
        }
    finally:
        plan.cleanup()


def planner_identity(sha: str) -> dict:
    from app.config import settings
    from app.providers import _silero_vad

    keys = sorted(k for k in type(settings).model_fields if k.startswith("stt_vad_"))
    return {
        "repo": "flow.raven",
        "commit": sha,
        "function": "app.providers._vad.plan_segmentation",
        "silero_model_sha256": sha256(Path(_silero_vad.MODEL_PATH)),
        "settings": {k: getattr(settings, k) for k in keys},
        "not_emulated": ["crosstalk veto (one mixed track)", "gap refill (needs word timestamps)"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--flow-raven-sha", required=True, help="commit of the exported api/app")
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    muted_dir = args.out / "audio"
    muted_dir.mkdir(exist_ok=True)
    identity = planner_identity(args.flow_raven_sha)
    root = args.manifest.parent
    for line in args.manifest.read_text().splitlines():
        if not line.strip():
            continue
        case = json.loads(line)
        out_file = args.out / f"{case['case_id']}.json"
        if out_file.exists():
            continue
        audio = Path(case["audio_path"])
        audio = audio if audio.is_absolute() else root / audio
        ref_path = Path(case["ref_path"])
        ref = json.loads((ref_path if ref_path.is_absolute() else root / ref_path).read_text())
        heard = audio
        if ref.get("ignore"):
            heard = muted_dir / f"{case['case_id']}.wav"
            mute(audio, heard, ref["ignore"])
        plan = asyncio.run(plan_one(heard))
        plan.update(
            case_id=case["case_id"],
            audio_path=str(heard),
            audio_sha256=sha256(heard),
            planner=identity,
        )
        out_file.write_text(json.dumps(plan, indent=1))
        print(f"{case['case_id']}: {len(plan['blocks'])} blocks", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
