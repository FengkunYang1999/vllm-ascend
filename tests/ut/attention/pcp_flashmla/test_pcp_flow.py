# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contract at the boundary of the production PCP builder and layer forward.

Load named production methods by AST: importing the full worker requires CANN
and a configured distributed process group. Only external operations and layer
fixtures are simulated. This cannot test NPU ABI, collective liveness, or speed.
"""

import ast
import sys
from types import SimpleNamespace

import pytest
import torch

from ._support import HEADS, PAGE, SOURCE, i32

MLA_SOURCE = SOURCE / "attention" / "mla_v1.py"


def load_methods(owner, names, namespace):
    module = ast.parse(MLA_SOURCE.read_text(encoding="utf-8"), filename=str(MLA_SOURCE))
    cls = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == owner)
    defs = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert set(names) == {node.name for node in defs}, f"production {owner} missing a method"
    # Postpone real vLLM type annotations, preserving method bodies and decorators.
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    tree = ast.fix_missing_locations(ast.Module(body=[future, *defs], type_ignores=[]))
    env = {"torch": torch, **namespace}
    exec(compile(tree, str(MLA_SOURCE), "exec", dont_inherit=True), env)
    return type(owner, (), {name: env[name] for name in names})


@pytest.mark.parametrize("idle", [False, True], ids=["mixed-owner", "idle-owner"])
def test_forward_lowers_publishes_and_projects_padded_output(api, idle):
    state, calls = api
    flash_module = sys.modules[type(state).__module__]
    events = []
    rank = 1
    # Rank 1 of PCP3 owns one decode and the second/fifth 2-token
    # fragments of a 12-token prefill. Other ranks publish the gaps.
    if idle:
        rank_slots = [[PAGE + 1, -1], [-1, -1], [PAGE + 2, -1]]
        cu, used, flags, positions, tables = [0, 0], [0], [False], [0, 0], [[0]]
    else:
        rank_slots = [
            [PAGE, PAGE + 1, PAGE + 10, PAGE + 11, -1, -1],
            [2 * PAGE + 1, PAGE + 2, PAGE + 3, PAGE + 8, PAGE + 9, -1],
            [PAGE + 4, PAGE + 5, PAGE + 6, PAGE + 7, -1, -1],
        ]
        cu, used, flags = [0, 1, 3, 5], [2, 4, 10], [False, True, True]
        positions, tables = [1, 2, 3, 8, 9, 0], [[2], [1], [1]]
    slots = torch.tensor(rank_slots)
    padded, live = slots.size(1), cu[-1]
    common = SimpleNamespace(
        num_reqs=len(used),
        num_input_tokens=padded,
        num_actual_tokens=live,
        causal=True,
        positions=torch.tensor(positions),
        is_prefilling=torch.tensor(flags),
        slot_mapping=slots.flatten(),
        query_start_loc=i32(cu),
        query_start_loc_cpu=i32(cu),
        seq_lens=i32(used),
        _seq_lens_cpu=None,
        block_table_tensor=i32(tables),
        pcp_context=SimpleNamespace(global_batch=SimpleNamespace(is_prefilling_np=torch.tensor([True]))),
        attn_state=object(),
    )

    def kv_values(slot_row):
        v = (slot_row % PAGE + 1).bfloat16()[:, None, None].expand(-1, 1, 576).clone()
        # Make it possible to detect incorrect component offsets in publication.
        v[..., 512:] += 20
        v[slot_row < 0] = -77
        return v

    def all_gather(local, dim):
        assert dim == 0
        torch.testing.assert_close(local, kv_values(slots[rank]))
        events.append("gather")
        return torch.cat([kv_values(slots[0]), local, kv_values(slots[2])])

    group = SimpleNamespace(rank_in_group=rank, world_size=len(rank_slots), all_gather=all_gather)
    # Use the real production split, PCP plan, scratch selection, and publication
    # functions in addition to the two new orchestration entry points.
    env = dict(
        FLASHMLA_BLOCK_SIZE=flash_module.FLASHMLA_BLOCK_SIZE,
        FLASHMLA_QK_DIM=flash_module.FLASHMLA_QK_DIM,
        get_pcp_group=lambda: group,
        get_pcp_num_replicated_tokens=lambda n, sharded: 0 if sharded else n,
        split_flashmla_requests=sys.modules[type(state).__module__].split_flashmla_requests,
        get_cos_and_sin_mla=lambda p, *, use_cache: (p[:, None], -p[:, None]),
        PCPMLAPrologMetadata=SimpleNamespace,
    )
    b = load_methods(
        "AscendMLAMetadataBuilder",
        ["_build_pcp_flashmla", "_build_pcp_prolog_metadata"],
        env,
    )()
    b.is_pcp_decode_sharded = b.use_mla_rope = True
    b.use_dcp = False
    b.rope_dim, b.pcp_size, b.flashmla_state = 64, len(rank_slots), state
    b.metadata_cls = lambda **kw: SimpleNamespace(pcp_prolog=None, **kw)
    m = b._build_pcp_flashmla(common)
    assert m.pcp_flashmla_step and m.uses_pcp_sharded_layout
    assert m.num_actual_tokens == live and m.num_input_tokens == padded
    assert (m.num_decodes, m.num_prefills, m.num_decode_tokens) == ((0, 0, 0) if idle else (1, 2, 1))
    assert m.pcp_prolog.num_replicated_tokens == 0
    assert m.pcp_prolog.local_slots.tolist() == rank_slots[rank]
    assert m.pcp_prolog.global_slots.tolist() == slots.flatten().tolist()
    assert m.pcp_cos.flatten().tolist() == positions
    if idle:
        assert m.external_flashmla is None
    else:
        f = m.external_flashmla
        assert f.query.shape == (live, HEADS, 576) and f.slots.tolist() == rank_slots[rank][:live]
        assert f.cache_lens[:3].tolist() == used and f.used_q[:3].tolist() == [1, 2, 2]
        assert f.cu[:4].tolist() == cu and f.block_table[:3].tolist() == tables

    backing = torch.full((3, PAGE + 1, 1, 576), -88.0, dtype=torch.bfloat16)
    cache = backing[:, :PAGE]
    cache[2, 0] = 1  # Pre-existing token in the decode request's history.

    def scatter(*, key, value, key_cache, value_cache, slot_mapping):
        events.append("publish")
        torch.testing.assert_close(slot_mapping, slots.flatten())
        for i, s in enumerate(slot_mapping.tolist()):
            if s >= 0:
                key_cache[s // PAGE, s % PAGE].copy_(key[i])
                value_cache[s // PAGE, s % PAGE].copy_(value[i])

    env.update(
        DeviceOperator=SimpleNamespace(reshape_and_cache=scatter),
        cdiv=lambda a, b: (a + b - 1) // b,
        record_attention_compute_start=lambda: events.append("attention"),
        _EXTRA_CTX=SimpleNamespace(num_tokens=padded),
    )
    layer = load_methods(
        "AscendMLAImpl",
        ["forward", "_forward_pcp_flashmla", "_prepare_pcp_prolog_v3", "_publish_pcp_prolog_kv"],
        env,
    )()
    layer.kv_lora_rank, layer.num_heads, layer.v_head_dim = 512, HEADS, 1
    layer.use_pcp = True
    layer.layerwise_kv_cache_hook = None
    layer.get_num_actual_tokens = lambda metadata: metadata.num_actual_tokens
    layer._prolog_v3_weights = {"num_heads": HEADS + 1}
    layer._flashmla_writer_buffers = (
        torch.empty(1, PAGE, 1, 512, dtype=torch.bfloat16),
        torch.empty(1, PAGE, 1, 64, dtype=torch.bfloat16),
        torch.arange(PAGE),
    )

    def prolog(hidden, cos, sin, current, writer_slots, *, quantize_query):
        events.append("prolog")
        assert not quantize_query and hidden.size(0) == padded
        assert cos.flatten().tolist() == positions and torch.equal(sin, -cos)
        assert writer_slots.tolist() == list(range(padded))
        batch = kv_values(slots[rank])
        current[0].view(-1, 1, 512)[:padded].copy_(batch[..., :512])
        current[1].view(-1, 1, 64)[:padded].copy_(batch[..., 512:])
        # Extra physical head and padded rows must not be copied into FlashMLA's
        # real Q; nonzero sentinels would violate the uniform-score stand-in.
        ql = torch.ones(padded, HEADS + 1, 512, dtype=torch.bfloat16)
        qr = torch.ones(padded, HEADS + 1, 64, dtype=torch.bfloat16)
        ql[:live, :HEADS] = qr[:live, :HEADS] = 0
        return ql, qr

    layer._run_prolog_v3 = prolog
    # Preserve one latent value per head, giving the real outer forward its
    # expected [live, heads * v_head_dim] input without emulating model weights.
    layer._v_up_proj = lambda x: x[..., 0].transpose(0, 1).contiguous()
    projections = []

    def project(tensor, *, is_prefill):
        events.append("project")
        projections.append(is_prefill)
        assert tensor.shape == (padded, HEADS)
        assert torch.count_nonzero(tensor[live:]) == 0
        return (tensor,)

    layer.o_proj = project
    output = torch.full((padded, HEADS), torch.nan, dtype=torch.bfloat16)
    result = layer.forward("layers.0", torch.zeros(padded, 3, dtype=torch.bfloat16), cache, m, output=output)
    assert result is output
    assert projections == [not idle]
    assert torch.count_nonzero(result[live:]) == 0
    for s in slots[slots >= 0]:
        row = cache[int(s) // PAGE, int(s) % PAGE]
        assert row[0, 0].item() == int(s) % PAGE + 1
        assert row[0, 512].item() == int(s) % PAGE + 21
    assert torch.all(backing[:, PAGE] == -88), "page gap must be untouched"
    assert events == ["prolog", "gather", "publish"] + ([] if idle else ["attention"]) + ["project"]
    if idle:
        assert torch.count_nonzero(result) == 0 and not calls.attention and calls.schedule == 0
    else:
        assert calls.schedule == 1 and calls.attention == [(m.external_flashmla.schedule.data_ptr(), cache.data_ptr())]
        expected = torch.tensor([1.5, 2, 2.5, 5, 5.5], dtype=torch.bfloat16)[:, None].expand(live, HEADS)
        torch.testing.assert_close(result[:live], expected)
