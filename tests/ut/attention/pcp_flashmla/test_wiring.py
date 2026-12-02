# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test production compact metadata with emulated paged causal attention.

Schedule reuse, read tables, writer slots and live/padded lengths are checked.
The attention stand-in uses zero-score attention; NPU ABI and speed are untested.
"""

from types import SimpleNamespace

import pytest
import torch

from ._support import HEADS, PAGE, i32


@pytest.mark.parametrize("rank", (0, 1))
def test_rank_local_read_rows_and_write_slots_with_padding(api, rank):
    builder, calls = api
    # Global owner order can change from step to step. The runner has already
    # gathered *read tables* in this rank's local request order. The *write
    # slots* still span both ranks, including one pad per rank.
    rows = ([[4, 1], [3, 2]], [[3, 2], [4, 1]])[rank]
    lens = ((129, 3), (3, 129))[rank]
    positions = (lens[0] - 1, lens[1] - 1)
    slots = (
        rows[0][positions[0] // PAGE] * PAGE + positions[0] % PAGE,
        rows[1][positions[1] // PAGE] * PAGE + positions[1] % PAGE,
    )
    peer_slots = (730, 731)
    by_rank = (slots, peer_slots) if rank == 0 else (peer_slots, slots)
    expanded = torch.tensor([slot for pair in by_rank for slot in (*pair, -1)])
    common = SimpleNamespace(
        num_actual_tokens=2,
        num_input_tokens=3,
        causal=True,
        seq_lens=i32(lens),
        query_start_loc=i32([0, 1, 2]),
        block_table_tensor=i32(rows),
        positions=torch.tensor(positions),
        slot_mapping=expanded,
    )
    flash = builder.build(common, 2, 2, False, pcp_rank=rank, pcp_size=2)
    assert flash.query.shape == (2, HEADS, 576), "eager PCP writer counts must exclude the padded rank stride"
    assert flash.slots.tolist() == list(slots)
    assert flash.positions.tolist() == list(positions)
    assert flash.cos is None and flash.sin is None
    assert flash.cache_lens.tolist() == list(lens)
    assert flash.used_q.tolist() == [1, 1]
    assert flash.cu.tolist() == [0, 1, 2]
    assert torch.equal(flash.block_table, i32(rows))
    assert flash.current is None and not builder.buffers
    assert calls.schedule == 1

    # Consume the one generated schedule for two sequential layers with
    # different physical KV tensors. Reusing the values would give equal outputs.
    flash.query.zero_()
    backing = torch.arange(5).float()[:, None, None, None].expand(5, PAGE, 1, 576).bfloat16().contiguous()
    caches = (backing, backing + 10)
    for delta, cache in zip((0, 10), caches, strict=True):
        output, _ = flash.adapter.attention(
            flash.query,
            cache,
            block_table=flash.block_table,
            cache_seqlens=flash.cache_lens,
            cu_seqlens_q=flash.cu,
            seqused_q=flash.used_q,
            metadata=flash.schedule,
            attn_mask=flash.attn_mask,
        )
        long_value = (4 * PAGE + 1) / (PAGE + 1)
        expected = (long_value + delta, 3 + delta) if rank == 0 else (3 + delta, long_value + delta)
        torch.testing.assert_close(output[0, :, 0], torch.tensor(expected, dtype=torch.bfloat16))
    assert calls.schedule == 1
    assert calls.attention == [(flash.schedule.data_ptr(), tensor.data_ptr()) for tensor in caches]


def test_non_pcp_keeps_physical_padding_and_unexpanded_slots(api):
    builder, _ = api
    common = SimpleNamespace(
        num_actual_tokens=1,
        num_input_tokens=3,
        causal=True,
        seq_lens=i32([3]),
        query_start_loc=i32([0, 1]),
        block_table_tensor=i32([[4]]),
        positions=torch.tensor([2]),
        slot_mapping=torch.tensor([514]),
    )
    flash = builder.build(common, 1, 1, False)
    assert flash.query.shape == (3, HEADS, 576)
    assert flash.slots.tolist() == [514, -1, -1]
    assert flash.token_live.tolist() == [True, False, False]
    assert flash.cos[:, 0, 0, 0].tolist() == [2, 0, 0]
    assert flash.sin[:, 0, 0, 0].tolist() == [-2, 0, 0]


def test_mixed_decode_and_two_prefill_fragments_share_one_schedule(api):
    builder, calls = api
    # Rank 1 owns decode B and two disjoint fragments of A. The gap rows
    # around and between A's fragments were published by other ranks. The
    # per-fragment length is its end in the full, already-published history.
    common = SimpleNamespace(
        num_actual_tokens=5,
        num_input_tokens=7,
        causal=True,
        seq_lens=i32([3, 128, 132]),
        query_start_loc=i32([0, 1, 3, 5]),
        block_table_tensor=i32([[2, 0], [4, 1], [4, 1]]),
        positions=torch.tensor([2, 126, 127, 130, 131]),
        slot_mapping=torch.tensor([28, 29, 30, 31, 32, -1, -1, 258, 638, 639, 130, 131, -1, -1]),
    )
    flash = builder.build(common, 3, 5, False, pcp_rank=1, pcp_size=2)
    assert flash.query.shape == (5, HEADS, 576)
    assert flash.used_q.tolist() == [1, 2, 2]
    assert flash.cache_lens.tolist() == [3, 128, 132]
    assert flash.cu.tolist() == [0, 1, 3, 5]
    assert flash.slots.tolist() == [258, 638, 639, 130, 131]
    assert flash.block_table.tolist() == [[2, 0], [4, 1], [4, 1]]
    assert flash.current is None and calls.schedule == 1

    flash.query.zero_()
    # Full physical pages include future positions. Right alignment must
    # prevent A's first fragment from seeing them, even with the same table.
    cache = torch.zeros((5, PAGE, 1, 576), dtype=torch.bfloat16)
    cache[2, :3, 0, 0] = torch.tensor([2, 3, 4])
    cache[4, 126:128, 0, 0] = torch.tensor([128, 128])
    cache[1, :4, 0, 0] = torch.tensor([128, 128, 128, 128])
    out, _ = flash.adapter.attention(
        flash.query,
        cache,
        block_table=flash.block_table,
        cache_seqlens=flash.cache_lens,
        cu_seqlens_q=flash.cu,
        seqused_q=flash.used_q,
        metadata=flash.schedule,
        attn_mask=flash.attn_mask,
    )
    expected = torch.tensor([3, 128 / 127, 256 / 128, 640 / 131, 768 / 132], dtype=torch.bfloat16)
    torch.testing.assert_close(out[0, :, 0], expected)
    assert calls.schedule == 1 and len(calls.attention) == 1
