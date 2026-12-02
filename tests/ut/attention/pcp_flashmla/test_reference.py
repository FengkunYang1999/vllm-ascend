# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU numerical model, independent of the production implementation.

Compares right-aligned fragment masks on published latent pages with explicit
global, unabsorbed dense attention. Does not execute FlashMLA, PROLOG, HCCL,
ACLGraph, or the vLLM runner; a pass is not evidence of NPU compatibility.
"""

from dataclasses import dataclass
from math import sqrt

import pytest
import torch

HP, DN, DV, LAT, POS, PAGE = 8, 128, 128, 512, 64, 128
DTYPE = torch.float64
# Both physical page order and gaps are significant. A crosses a page for C=126.
TABLE = ((7, 1), (5, 3), (8, 2))


@dataclass(frozen=True)
class Fragment:
    req: int
    offset: int  # relative to the beginning of this round's query
    size: int
    replica: bool = False


@pytest.fixture(scope="module", autouse=True)
def bounded_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def zigzag(req, size, rank):
    """Two PCP ranks, four absolute chunks. Never invent a zero-length row."""
    width = (size + 3) // 4
    for c in (rank, 3 - rank):
        offset = width * c
        if offset < size:
            yield Fragment(req, offset, min(width, size - offset))


def model_inputs(prefixes, lengths):
    generator = torch.Generator().manual_seed(733)
    rand = lambda *shape: torch.randn(*shape, generator=generator, dtype=DTYPE)
    z = [rand(c + n, LAT) for c, n in zip(prefixes, lengths, strict=True)]
    kpos = [rand(c + n, POS) for c, n in zip(prefixes, lengths, strict=True)]
    q = [rand(n, HP, DN) for n in lengths]
    qpos = [rand(n, HP, POS) for n in lengths]
    wk, wv = rand(HP, DN, LAT) / sqrt(LAT), rand(HP, DV, LAT) / sqrt(LAT)
    return z, kpos, q, qpos, wk, wv


def slot(req, pos):
    return TABLE[req][pos // PAGE] * PAGE + pos % PAGE


def publish(schedules, prefixes, data):
    """Simulated collectives for owned rows; replicated prefix is local-only."""
    z, kp, *_ = data
    # Leave an extra gap per physical page, as in a strided view into a backing.
    backing = [torch.full((10, PAGE + 3, LAT + POS), float("nan"), dtype=DTYPE) for _ in schedules]
    caches = [t[:, :PAGE] for t in backing]

    def write(cache, where, token):
        assert where >= 0
        cache[where // PAGE, where % PAGE].copy_(token)

    def record(req, absolute):
        return torch.cat((z[req][absolute], kp[req][absolute]))

    for cache in caches:
        for req, count in enumerate(prefixes):
            for i in range(count):
                write(cache, slot(req, i), record(req, i))

    shards = []
    for rank, rows in enumerate(schedules):
        shard = []
        for f in rows:
            for i in range(f.size):
                p = prefixes[f.req] + f.offset + i
                entry = (slot(f.req, p), record(f.req, p))
                if f.replica:
                    write(caches[rank], *entry)
                else:
                    shard.append(entry)
        shards.append(shard)
    width = max(map(len, shards), default=0)
    padding = (-1, torch.full((LAT + POS,), float("nan"), dtype=DTYPE))
    padded = [rows + [padding] * (width - len(rows)) for rows in shards]
    flattened = [entry for rank in padded for entry in rank]  # rank-major gather
    valid = [s for s, _ in flattened if s >= 0]
    assert len(valid) == len(set(valid)), "duplicate global slot in rank-owned suffix"
    for cache in caches:  # even an idle producer participates and receives
        for s, row in flattened:
            if s != -1:
                write(cache, s, row)
    assert all(t[:, PAGE:].isnan().all() for t in backing)
    return caches, [[s for s, _ in rows] for rows in padded]


def dense_oracle(data, req, prefix, idx):
    """Uses original global sequences, never the page table or PCP row lengths."""
    z, kp, q, qp, wk, wv = data
    end = prefix + idx + 1
    # Explicit K,V are per-head projections of only the globally visible tokens.
    k = torch.einsum("td,hnd->thn", z[req][:end], wk)  # codespell:ignore thn
    v = torch.einsum("td,hvd->thv", z[req][:end], wv)
    scores = torch.einsum("hn,thn->ht", q[req][idx], k)
    scores += torch.einsum("hp,tp->ht", qp[req][idx], kp[req][:end])
    weights = torch.softmax(scores / sqrt(DN + POS), dim=-1)
    return torch.einsum("ht,thv->hv", weights, v)


def latent_row(cache, data, req, indices, cache_len):
    """Model the FlashMLA right-aligned mode=3 on a single logical TND row."""
    _, _, q, qp, wk, wv = data
    table = torch.tensor(TABLE[req], dtype=torch.long)
    pos = torch.arange(cache_len)
    kv = cache[table[pos // PAGE], pos % PAGE]
    assert torch.isfinite(kv).all(), "reader observed unpublished KV"
    qa = torch.einsum("qhn,hnd->qhd", q[req][indices], wk)
    packed_q = torch.cat((qa, qp[req][indices]), dim=-1)
    score = torch.einsum("qhd,td->qht", packed_q, kv) / sqrt(DN + POS)
    used = len(indices)
    visible = pos[None, :] <= cache_len - used + torch.arange(used)[:, None]
    prob = torch.softmax(score.masked_fill(~visible[:, None], -torch.inf), -1)
    latent_v = torch.einsum("qht,td->qhd", prob, kv[:, :LAT])
    return torch.einsum("qhd,hvd->qhv", latent_v, wv)


def check_outputs(caches, schedules, prefixes, lengths, data):
    tokens_seen = set()
    for cache, rows in zip(caches, schedules, strict=True):
        for f in rows:
            indices = list(range(f.offset, f.offset + f.size))
            got = latent_row(cache, data, f.req, indices, prefixes[f.req] + f.offset + f.size)
            for j, idx in enumerate(indices):
                expected = dense_oracle(data, f.req, prefixes[f.req], idx)
                torch.testing.assert_close(got[j], expected, atol=2e-12, rtol=2e-12)
                tokens_seen.add((f.req, idx))
    assert tokens_seen == {(r, i) for r, n in enumerate(lengths) for i in range(n)}


@pytest.mark.parametrize("a_prefix", [0, 100, 126])
def test_paired_prefills_ragged_owners_and_nonmonotonic_pages(a_prefix):
    prefixes, lengths = (a_prefix, 4, 3), (12, 6, 1)
    # Request C is an owner-only one-token decode mixed into a prefill batch.
    schedules = [[*zigzag(0, 12, r), *zigzag(1, 6, r)] + ([Fragment(2, 0, 1)] if r == 0 else []) for r in range(2)]
    data = model_inputs(prefixes, lengths)
    caches, slots = publish(schedules, prefixes, data)
    assert slots[0][-1] == -1 and slots[1][-1] >= 0
    assert schedules[0][:2] == [Fragment(0, 0, 3), Fragment(0, 9, 3)]
    assert caches[0].stride(0) > PAGE * (LAT + POS)
    torch.testing.assert_close(caches[0], caches[1], equal_nan=True)
    check_outputs(caches, schedules, prefixes, lengths, data)


def test_replicated_short_row_is_published_locally_once_per_rank():
    # Explicit replicated-short PCP+DCP plan; this test isolates the PCP
    # replication primitive and deliberately does not simulate DCP striping.
    prefixes, lengths = (127, 0), (2, 5)
    shared = Fragment(0, 0, 2, replica=True)
    schedules = [[shared, *zigzag(1, 5, r)] for r in range(2)]
    data = model_inputs(prefixes, lengths)
    caches, slots = publish(schedules, prefixes, data)
    for shard in slots:
        assert not {slot(0, 127), slot(0, 128)}.intersection(shard)
    check_outputs(caches, schedules, prefixes, lengths, data)


def test_idle_rank_participates_and_negative_padding_never_writes():
    prefixes, lengths = (7,), (1,)
    schedules = [[Fragment(0, 0, 1)], []]
    data = model_inputs(prefixes, lengths)
    caches, slots = publish(schedules, prefixes, data)
    assert slots == [[slot(0, 7)], [-1]]
    assert caches[1][7, 7].isfinite().all()
    assert all(cache[-1, -1].isnan().all() for cache in caches)
    check_outputs(caches, schedules, prefixes, lengths, data)


def test_shape_only_join_leaks_future_keys():
    prefixes, lengths = (100,), (12,)
    schedules = [list(zigzag(0, 12, r)) for r in range(2)]
    data = model_inputs(prefixes, lengths)
    caches, _ = publish(schedules, prefixes, data)
    before = latent_row(caches[0], data, 0, [0, 1, 2], 103)
    want = dense_oracle(data, 0, 100, 0)
    torch.testing.assert_close(before[0], want, atol=2e-12, rtol=2e-12)
    disconnected = [0, 1, 2, 9, 10, 11]
    wrong = latent_row(caches[0], data, 0, disconnected, 112)
    assert wrong.shape[1:] == before.shape[1:]
    assert not torch.allclose(wrong[0], want), "a shape-only check missed future KV"
    # Absolute position 106 belongs to the other rank and is in the future
    # of q[0]. Make it dominate that query if the row mask mistakenly exposes it.
    z, kp, q, qp, wk, _ = data
    z[0][106].copy_(torch.einsum("n,nd->d", q[0][0, 0], wk[0]) * 100)
    kp[0][106].copy_(qp[0][0, 0] * 100)
    changed_caches, _ = publish(schedules, prefixes, data)
    after = latent_row(changed_caches[0], data, 0, [0, 1, 2], 103)
    torch.testing.assert_close(before, after, atol=0, rtol=0)
    changed_wrong = latent_row(changed_caches[0], data, 0, disconnected, 112)
    assert (changed_wrong[0, 0] - wrong[0, 0]).abs().max().item() > 1
    check_outputs(changed_caches, schedules, prefixes, lengths, data)
