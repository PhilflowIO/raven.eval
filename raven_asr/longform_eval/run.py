"""Transcribe whole recordings through one cutting strategy and score them.

    NEMO_BENCH_URL=http://127.0.0.1:18100/v1 \\
    uv run python -m raven_asr.longform_eval.run \\
        --set <set dir with manifest.jsonl> --plans <prod_plan.py output> \\
        --model primeline/parakeet-primeline --arm prod-vad --out <results dir>

Arms (how the recording is cut before the model hears it):

``prod-vad``  production's blocks, read from ``prod_plan.py``'s files: Silero
              VAD, silence removed, at most 30 s of speech per request, islands
              longer than that split at their quietest instant. What a meeting
              recording goes through in Raven today.
``oracle``    the reference's own segments, consecutive ones joined while the
              request stays ≤ 30 s and the gap between them ≤ 2 s: every cut
              falls in a pause a human marked. The short-clip condition the
              public benchmarks measure, on the same audio and reference.
``native``    the whole recording in one request; the server cuts it the way
              its recipe declares (``raven_asr.longform.declared_for``).

The difference prod-vad − oracle on the same audio and the same reference is
what production's cutting costs the model; the reference's own bias (edited
parliament protocols drop fillers and false starts) is identical on both sides.

Per arm and model the output directory gets ``predictions.jsonl`` (one line
per request: case, block, source span, text, latency, error) and
``summary.json`` (run manifest with its ``longform`` block, per-case and
corpus scores under both lenses). Requests are resumable: a rerun skips every
block already answered.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from raven_asr import longform
from raven_asr.config import KNOWN_MODELS
from raven_asr.runner import _make_adapter
from raven_eval_core.run_manifest import build_run_manifest

from .score import (
    LENSES,
    Cut,
    RefSegment,
    align,
    is_loop,
    lens_words,
    outside_sent_audio,
    seam_stats,
    timed_reference,
)

SAMPLE_RATE = 16000
ORACLE_MAX_BLOCK_S = 30.0
ORACLE_MAX_GAP_S = 2.0
ORACLE_PAD_S = 0.2
#: Two requests closer than this on the source axis meet inside running speech.
SPLIT_TOLERANCE_S = 0.05

# (block_start, block_end, source_start) — production's Piece shape.
Piece = tuple[float, float, float]


@dataclass(frozen=True)
class Block:
    index: int
    pieces: tuple[Piece, ...]

    @property
    def source_spans(self) -> list[tuple[float, float]]:
        return [(ss, ss + (be - bs)) for bs, be, ss in self.pieces]


def load_set(set_dir: Path) -> list[dict[str, Any]]:
    cases = []
    for line in (set_dir / "manifest.jsonl").read_text().splitlines():
        if line.strip():
            case = json.loads(line)
            ref_path = Path(case["ref_path"])
            case["ref"] = json.loads((ref_path if ref_path.is_absolute() else set_dir / ref_path).read_text())
            cases.append(case)
    return cases


def ref_segments(case: dict[str, Any]) -> list[RefSegment]:
    return [RefSegment(float(s["start"]), float(s["end"]), s["text"]) for s in case["ref"]["segments"]]


def oracle_blocks(segments: list[RefSegment], duration: float) -> list[Block]:
    groups: list[list[RefSegment]] = []
    for seg in segments:
        if groups:
            g = groups[-1]
            if seg.start - g[-1].end <= ORACLE_MAX_GAP_S and seg.end - g[0].start <= ORACLE_MAX_BLOCK_S:
                g.append(seg)
                continue
        groups.append([seg])
    # Pad each request into the pause, but never past the middle of it: two
    # requests that share audio would both transcribe the words in it.
    blocks = []
    for i, g in enumerate(groups):
        lo = g[0].start - ORACLE_PAD_S
        if i:
            lo = max(lo, 0.5 * (groups[i - 1][-1].end + g[0].start))
        hi = g[-1].end + ORACLE_PAD_S
        if i + 1 < len(groups):
            hi = min(hi, 0.5 * (g[-1].end + groups[i + 1][0].start))
        lo, hi = max(0.0, lo), min(duration, hi)
        blocks.append(Block(i, ((0.0, hi - lo, lo),)))
    return blocks


def prod_blocks(plan: dict[str, Any], duration: float) -> list[Block]:
    if plan["send_whole"]:
        return [Block(0, ((0.0, duration, 0.0),))]
    return [Block(b["index"], tuple(tuple(p) for p in b["pieces"])) for b in plan["blocks"]]


def cuts_of(blocks: list[Block]) -> list[Cut]:
    """Every cut point the requests introduce (see :class:`score.Cut`)."""
    cuts: list[Cut] = []
    ordered = sorted(blocks, key=lambda b: b.pieces[0][2])
    for i, b in enumerate(ordered):
        spans = b.source_spans
        for (_, a_end), (b_start, _) in pairwise(spans):
            cuts.append(Cut(0.5 * (a_end + b_start), "splice"))
        start, end = spans[0][0], spans[-1][1]
        prev_end = ordered[i - 1].source_spans[-1][1] if i else None
        if prev_end is not None and abs(start - prev_end) <= SPLIT_TOLERANCE_S:
            cuts.append(Cut(start, "split"))
        else:
            cuts.append(Cut(start, "edge"))
        nxt = ordered[i + 1].source_spans[0][0] if i + 1 < len(ordered) else None
        if nxt is None or abs(nxt - end) > SPLIT_TOLERANCE_S:
            cuts.append(Cut(end, "edge"))
    return cuts


def block_audio(pcm: np.ndarray, block: Block) -> np.ndarray:
    parts = [pcm[int(ss * SAMPLE_RATE) : int(ss * SAMPLE_RATE) + round((be - bs) * SAMPLE_RATE)]
             for bs, be, ss in block.pieces]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def longform_block(arm: str, spec: Any, plan_identity: dict[str, Any] | None) -> dict[str, Any]:
    if arm == "native":
        return longform.declared_for(spec)
    base: dict[str, Any] = {k: None for k in longform.LONGFORM_KEYS}
    if arm == "prod-vad":
        assert plan_identity is not None
        s = plan_identity["settings"]
        base.update(
            mode="split_above", where="harness", above_s=s.get("stt_vad_min_source_seconds"),
            window_s=s.get("stt_vad_max_block_seconds"), overlap_s=0.0, boundary="vad",
            vad=f"silero-vad (flow.raven {plan_identity['commit'][:10]} app.providers._vad)",
            condition_on_previous_text=False, pieces="batched",
            note=("production's planner: silence removed, <= 30 s of speech per request, long "
                  "islands split at their quietest instant; crosstalk veto and gap refill not emulated"),
            source="raven_asr/longform_eval/prod_plan.py",
        )
    else:
        base.update(
            mode="split_above", where="harness", above_s=ORACLE_MAX_BLOCK_S, window_s=ORACLE_MAX_BLOCK_S,
            overlap_s=0.0, boundary=None, condition_on_previous_text=False, pieces="batched",
            note="reference segments joined up to 30 s (gap <= 2 s); every cut in a human-marked pause",
            source="raven_asr/longform_eval/run.py",
        )
    return base


async def transcribe_blocks(
    adapter: Any, jobs: list[tuple[str, Block, np.ndarray]], done: dict[tuple[str, int], dict],
    out: Path, concurrency: int,
) -> None:
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()

    async def one(case_id: str, block: Block, audio: np.ndarray) -> None:
        async with sem:
            t0 = time.monotonic()
            row: dict[str, Any] = {"case_id": case_id, "block": block.index,
                                   "spans": block.source_spans, "audio_s": len(audio) / SAMPLE_RATE}
            for attempt in range(3):
                try:
                    res = await adapter.atranscribe(audio, SAMPLE_RATE)
                    row.update(text=res.text, latency_s=res.latency_s, error=None)
                    break
                except Exception as exc:  # noqa: BLE001 - recorded, retried, then counted
                    row.update(text="", latency_s=time.monotonic() - t0, error=f"{type(exc).__name__}: {exc}"[:300])
                    await asyncio.sleep(2 * (attempt + 1))
            async with lock:
                done[(case_id, block.index)] = row
                with out.open("a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

    await asyncio.gather(*(one(c, b, a) for c, b, a in jobs))


def score_case(case: dict[str, Any], blocks: list[Block], rows: dict[int, dict], arm: str) -> dict[str, Any]:
    ordered = sorted(blocks, key=lambda b: b.pieces[0][2])
    hyp_text = " ".join(rows[b.index]["text"] for b in ordered if rows.get(b.index))
    segments = ref_segments(case)
    cuts = cuts_of(blocks) if arm != "native" else []
    sent = [span for b in blocks for span in b.source_spans]
    out: dict[str, Any] = {
        "case_id": case["case_id"],
        "duration_s": case["duration_s"],
        "requests": len(blocks),
        "failed_requests": sum(1 for b in blocks if (rows.get(b.index) or {}).get("error")),
        "empty_requests": sum(1 for b in blocks if not (rows.get(b.index) or {}).get("text", "").strip()),
        "loop_requests": sum(1 for b in blocks if is_loop((rows.get(b.index) or {}).get("text", ""))),
        "sent_audio_s": sum(e - s for s, e in sent),
        "lenses": {},
    }
    for lens in LENSES:
        ref_words, ref_times = timed_reference(segments, lens)
        hyp_words = lens_words(hyp_text, lens)
        al = align(ref_words, ref_times, hyp_words)
        entry: dict[str, Any] = {
            "ref_words": al.n_ref, "hyp_words": len(hyp_words), "edits": al.edits,
            "sub": al.sub, "del": al.dele, "ins": al.ins, "wer_pct": al.wer_pct,
            "longest_deletion_run": al.longest_deletion_run,
        }
        if cuts:
            entry["seams"] = seam_stats(al, ref_times, cuts)
        entry.update(outside_sent_audio(al, ref_times, sent))
        out["lenses"][lens] = entry
    return out


def corpus(cases: list[dict[str, Any]]) -> dict[str, Any]:
    agg: dict[str, Any] = {}
    for lens in LENSES:
        tot = {k: sum(c["lenses"][lens][k] for c in cases) for k in ("ref_words", "edits", "sub", "del", "ins",
                                                                    "unsent_ref_words", "unsent_ref_words_in_error")}
        tot["wer_pct"] = 100.0 * tot["edits"] / tot["ref_words"] if tot["ref_words"] else None
        tot["macro_wer_pct"] = (
            sum(c["lenses"][lens]["wer_pct"] or 0.0 for c in cases) / len(cases) if cases else None
        )
        seams = [c["lenses"][lens].get("seams") for c in cases if c["lenses"][lens].get("seams")]
        if seams:
            for w in seams[0]:
                if not w.startswith("w"):
                    continue
                s = {k: sum(x[w][k] for x in seams) for k in ("seam_errors", "seam_ref_words", "background_errors",
                                                              "background_ref_words", "pseudo_errors", "pseudo_ref_words")}
                bg = s["background_errors"] / s["background_ref_words"] if s["background_ref_words"] else 0.0
                s["seam_rate_pct"] = 100.0 * s["seam_errors"] / s["seam_ref_words"] if s["seam_ref_words"] else None
                s["background_rate_pct"] = 100.0 * bg
                s["pseudo_rate_pct"] = 100.0 * s["pseudo_errors"] / s["pseudo_ref_words"] if s["pseudo_ref_words"] else None
                s["seam_excess_pp"] = 100.0 * (s["seam_errors"] - bg * s["seam_ref_words"]) / tot["ref_words"]
                for kind in ("split", "edge", "splice"):
                    e = sum(x[w]["by_kind"][kind]["errors"] for x in seams)
                    n = sum(x[w]["by_kind"][kind]["ref_words"] for x in seams)
                    s[f"{kind}_rate_pct"] = 100.0 * e / n if n else None
                    s[f"{kind}_ref_words"] = n
                tot[w] = s
        agg[lens] = tot
    for k in ("requests", "failed_requests", "empty_requests", "loop_requests"):
        agg[k] = sum(c[k] for c in cases)
    agg["hours"] = sum(c["duration_s"] for c in cases) / 3600
    return agg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--set", type=Path, required=True, help="directory with manifest.jsonl")
    ap.add_argument("--plans", type=Path, help="prod_plan.py output (arm prod-vad)")
    ap.add_argument("--model", required=True, help="HF repo id as in raven_asr.config")
    ap.add_argument("--arm", choices=("prod-vad", "oracle", "native"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--cases", help="comma-separated case ids (default: all)")
    ap.add_argument("--score-only", action="store_true", help="re-score recorded predictions, no requests")
    args = ap.parse_args(argv)

    spec = KNOWN_MODELS[args.model]
    out_dir = args.out / spec.label / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"

    cases = load_set(args.set)
    if args.cases:
        wanted = set(args.cases.split(","))
        cases = [c for c in cases if c["case_id"] in wanted]

    done: dict[tuple[str, int], dict] = {}
    if pred_path.exists():
        for line in pred_path.read_text().splitlines():
            row = json.loads(line)
            if not row.get("error"):
                done[(row["case_id"], row["block"])] = row

    plan_identity = None
    blocks_by_case: dict[str, list[Block]] = {}
    audio_by_case: dict[str, Path] = {}
    for case in cases:
        audio = Path(case["audio_path"])
        audio = audio if audio.is_absolute() else args.set / audio
        if args.arm == "prod-vad":
            plan = json.loads((args.plans / f"{case['case_id']}.json").read_text())
            plan_identity = plan["planner"]
            audio = Path(plan["audio_path"])
            blocks_by_case[case["case_id"]] = prod_blocks(plan, case["duration_s"])
        elif args.arm == "oracle":
            blocks_by_case[case["case_id"]] = oracle_blocks(ref_segments(case), case["duration_s"])
        else:
            blocks_by_case[case["case_id"]] = [Block(0, ((0.0, case["duration_s"], 0.0),))]
        audio_by_case[case["case_id"]] = audio

    started = datetime.now(UTC)
    if not args.score_only:
        adapter = _make_adapter(spec)
        for case in cases:  # one recording in memory at a time
            cid = case["case_id"]
            todo = [b for b in blocks_by_case[cid] if (cid, b.index) not in done]
            if not todo:
                continue
            pcm, sr = sf.read(audio_by_case[cid], dtype="float32")
            if sr != SAMPLE_RATE:
                raise SystemExit(f"{cid}: expected {SAMPLE_RATE} Hz, got {sr}")
            jobs = [(cid, b, block_audio(pcm, b)) for b in todo]
            asyncio.run(transcribe_blocks(adapter, jobs, done, pred_path, args.concurrency))

    scored = []
    for case in cases:
        rows = {idx: row for (cid, idx), row in done.items() if cid == case["case_id"]}
        scored.append(score_case(case, blocks_by_case[case["case_id"]], rows, args.arm))

    if problem := longform.longform_problem(longform_block(args.arm, spec, plan_identity)):
        raise SystemExit(f"malformed longform block: {problem}")
    resolved = {"model": args.model, "arm": args.arm, "set": str(args.set),
                "cases": [c["case_id"] for c in cases],
                "longform": longform_block(args.arm, spec, plan_identity)}
    summary = {
        "suite": "longform-de-22131",
        "model_id": args.model,
        "model_label": spec.label,
        "arm": args.arm,
        "longform": resolved["longform"],
        "planner": plan_identity,
        "case_set": [{"case_id": c["case_id"], "audio_sha256": c["audio_sha256"],
                      "ref_sha256": c["ref_sha256"], "source": c["source"]} for c in cases],
        "started_at": started.isoformat(),
        "run_manifest": build_run_manifest(resolved_config=resolved, libraries=("jiwer", "soundfile"), gpu=None),
        "corpus": corpus(scored),
        "cases": scored,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str))
    c = summary["corpus"]
    print(json.dumps({"model": spec.label, "arm": args.arm, "hours": round(c["hours"], 2),
                      **{lens: round(c[lens]["wer_pct"] or 0, 2) for lens in LENSES},
                      "failed": c["failed_requests"], "loops": c["loop_requests"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
