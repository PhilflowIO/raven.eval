"""Whole-recording scoring and seam localisation (raven_asr.longform_eval)."""

from __future__ import annotations

import pytest

from raven_asr.longform_eval.run import Block, cuts_of, oracle_blocks
from raven_asr.longform_eval.score import (
    Cut,
    RefSegment,
    align,
    is_loop,
    outside_sent_audio,
    seam_stats,
    timed_reference,
)


def test_reference_words_spread_evenly_over_their_segment():
    words, times = timed_reference([RefSegment(10.0, 14.0, "Der Rat tagt heute")], "flozi-strict")
    assert words == ["der", "rat", "tagt", "heute"]
    assert times == pytest.approx([10.5, 11.5, 12.5, 13.5])


def test_alignment_places_each_error_in_time():
    ref = ["a", "b", "c", "d", "e", "f", "g"]
    times = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    al = align(ref, times, ["a", "x", "c", "e", "f", "g", "z"])
    assert (al.sub, al.dele, al.ins) == (1, 1, 1)
    assert al.wer_pct == pytest.approx(300 / 7)
    kinds = sorted(al.errors)
    assert (2.0, "S") in kinds and (4.0, "D") in kinds
    # the insertion after the last reference word sits at the end
    assert (7.0, "I") in kinds


def test_empty_hypothesis_is_all_deletions():
    al = align(["a", "b"], [1.0, 2.0], [])
    assert (al.dele, al.longest_deletion_run, al.wer_pct) == (2, 2, 100.0)


def test_seam_rate_counts_only_words_near_a_cut():
    ref = [f"w{i}" for i in range(100)]
    times = [float(i) for i in range(100)]  # one word per second
    hyp = list(ref)
    hyp[50] = "x"  # one substitution right at the cut
    al = align(ref, times, hyp)
    stats = seam_stats(al, times, [Cut(50.0, "split")])
    w1 = stats["w1s"]
    assert w1["seam_ref_words"] == 3  # 49, 50, 51
    assert w1["seam_errors"] == 1
    assert w1["background_errors"] == 0
    assert w1["seam_excess_pp"] == pytest.approx(1.0)
    assert w1["by_kind"]["split"]["errors"] == 1


def test_words_the_vad_never_sent_are_counted():
    al = align(["a", "b", "c"], [1.0, 5.0, 9.0], ["a", "c"])
    out = outside_sent_audio(al, [1.0, 5.0, 9.0], [(0.0, 2.0), (8.0, 10.0)])
    assert out == {"unsent_ref_words": 1, "unsent_ref_words_in_error": 1}


def test_cuts_tell_a_split_from_an_edge_and_a_splice():
    blocks = [
        Block(0, ((0.0, 2.0, 10.0), (2.0, 5.0, 20.0))),  # splice between 12 and 20
        Block(1, ((0.0, 4.0, 23.0),)),  # starts where block 0 ended: split at 23
    ]
    kinds = sorted((c.kind, round(c.t, 2)) for c in cuts_of(blocks))
    assert kinds == [("edge", 10.0), ("edge", 27.0), ("splice", 16.0), ("split", 23.0)]


def test_oracle_joins_segments_up_to_thirty_seconds():
    segs = [RefSegment(float(s), float(s) + 9.0, "x") for s in (0, 10, 20, 30, 60)]
    blocks = oracle_blocks(segs, 100.0)
    spans = [b.source_spans[0] for b in blocks]
    assert len(blocks) == 3
    assert spans[0] == pytest.approx((0.0, 29.2))
    assert spans[2][0] == pytest.approx(59.8)


def test_a_repetition_loop_is_flagged():
    assert is_loop("und dann " * 40)
    assert not is_loop("Der Ausschuss hat den Antrag am Dienstag mit großer Mehrheit angenommen.")


def test_oracle_requests_never_share_audio():
    # the 30 s cap splits two segments only 0.1 s apart
    segs = [RefSegment(0.0, 29.0, "x"), RefSegment(29.1, 40.0, "y")]
    a, b = (blk.source_spans[0] for blk in oracle_blocks(segs, 50.0))
    assert a[1] <= b[0]
    assert a[1] == pytest.approx(29.05)
