# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only operator boundary for the real FlashMLA builder and adapter.

This fixture replaces external attention/schedule operations and selected imports.
It checks Python composition; it does not execute CANN, HCCL, or an NPU writer.
For a minimal torch/pytest environment, run this directory with --confcutdir set
here to avoid the parent suite's optional vLLM and device dependencies.
"""

import importlib.util
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from ._support import HEADS, PAGE, SOURCE


def metadata_record(lengths, cu, used):
    return torch.cat((lengths, cu, used))


@pytest.fixture()
def api(monkeypatch):
    def install(name, **kwargs):
        mod = ModuleType(name)
        mod.__dict__.update(kwargs)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    def unexpected(*args, **kwargs):
        pytest.fail("PCP-only decode must not partition the local owner's KV by DCP rank")

    calls = SimpleNamespace(schedule=0, attention=[])

    def schedule(lengths, *, cu_seqlens_q, seqused_q, num_heads_q, mask_mode, **kwargs):
        assert num_heads_q == HEADS and mask_mode == 3
        assert kwargs["num_heads_kv"] == 1 and kwargs["layout_q"] == "TND"
        assert kwargs["max_seqlen_q"] == kwargs["max_seqlen_kv"] == -1
        if not lengths.is_meta:
            calls.schedule += 1
        return metadata_record(lengths, cu_seqlens_q, seqused_q)

    def attention(q, cache, **kw):
        calls.attention.append((kw["metadata"].data_ptr(), cache.data_ptr()))
        table, lengths, cu, used = (kw[k] for k in ("block_table", "cache_seqlens", "cu_seqlens_q", "seqused_q"))
        assert torch.equal(kw["metadata"], metadata_record(lengths, cu, used))
        assert kw["mask_mode"] == 3 and kw["attn_mask"] is not None
        assert kw["layout_kv"] == "PA_BBND" and kw["layout_out"] == "NTD"
        assert not kw["return_softmax_lse"]
        assert torch.count_nonzero(q).item() == 0, "uniform-score stand-in only supports zero Q"
        result = torch.zeros((q.size(1), q.size(0), 512), dtype=q.dtype)
        for i, n in enumerate(used.tolist()):
            for j in range(n):
                # Right-aligned causal mask. Each request/fragment owns its own
                # row even when it shares a physical page table with another row.
                visible = int(lengths[i]) - n + j + 1
                seq = torch.arange(visible)
                values = cache[table[i, seq // PAGE].long(), seq % PAGE, 0, 0]
                result[:, int(cu[i]) + j, :] = values.float().mean().to(q.dtype)
        return result, q.new_empty((0,), dtype=torch.float32)

    install("vllm.v1.attention.backends.utils", get_dcp_local_seq_lens=unexpected)
    install(
        "vllm_ascend.attention.utils",
        get_flashmla_ops=lambda: (attention, schedule),
        MLA_FLASH_SUPPORTED_Q_HEADS=frozenset({8, 12, 64, 96}),
    )
    install(
        "vllm_ascend.ops.rotary_embedding",
        get_cos_and_sin_mla=lambda p: (
            p[:, None, None, None].expand(-1, 1, 1, 64).bfloat16(),
            -p[:, None, None, None].expand(-1, 1, 1, 64).bfloat16(),
        ),
    )
    path = SOURCE / "attention" / "flashmla.py"
    spec = importlib.util.spec_from_file_location("pcp_test_flashmla", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    impl = SimpleNamespace(
        num_heads=HEADS,
        scale=1.0,
        dtype=torch.bfloat16,
        use_mla_rope=True,
        dcp_size=1,
        dcp_rank=0,
        vllm_config=SimpleNamespace(speculative_config=None, parallel_config=SimpleNamespace()),
    )
    # Only shape and dtype are checked by the production adapter; the stand-in
    # implements causality itself. No 2048x2048 mask allocation per test needed.
    mask = torch.empty(1, dtype=torch.int8).expand(2048, 2048)
    return module.FlashMLAMetadataBuilder(impl, torch.device("cpu"), 8, mask), calls
