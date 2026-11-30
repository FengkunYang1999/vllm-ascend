# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check INT8 affine projection packing in the real A5 PrologV3 kernel."""

import pytest
import torch


@pytest.fixture
def a5_npu():
    torch_npu = pytest.importorskip("torch_npu")
    from vllm_ascend.device.device_config import check_ascend_device_type, is_950

    if not torch.npu.is_available():
        pytest.skip("requires Ascend 950")
    check_ascend_device_type()
    if not is_950():
        pytest.skip("requires Ascend 950")
    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    torch.npu.config.allow_internal_format = True
    try:
        yield torch_npu
    finally:
        torch.npu.config.allow_internal_format = previous in (b"enable", "enable")


@pytest.mark.e2e_coverage(
    arch="", feature="", parallel="", deploy="", hardware="A5", quantization="W8A8", graph_mode="eager"
)
@torch.inference_mode()
def test_static_affine_projections_match_reference_lanes(a5_npu):
    from vllm_ascend.attention.mla_prolog_bias import pack_prolog_bias
    from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

    generator = torch.Generator().manual_seed(2461)
    tokens, hidden, heads = 3, 7168, 8
    q_rank, kv_rank, rope_dim, q_dim = 1536, 512, 64, 128
    channels = q_rank + kv_rank + rope_dim
    dtype = torch.bfloat16

    def integers(shape, low=-4, high=5):
        return torch.randint(low, high, shape, generator=generator, dtype=torch.int8)

    def nz(weight):
        return a5_npu.npu_format_cast(weight.contiguous(), ACL_FORMAT_FRACTAL_NZ)

    # Independently represent a known bias using three reserved 7168-wide input
    # channels. The production packer only sees their INT32 dot product.
    factors = torch.tensor([113, -109, 57], dtype=torch.int8)
    coefficients = integers((3, channels), -127, 128)
    bias = factors.int() @ coefficients.int()
    x = integers((tokens, hidden))
    weight = integers((hidden, channels))
    weight[-3:].zero_()
    reference_x = x.clone()
    reference_x[:, -3:] = factors
    reference_weight = weight.clone()
    reference_weight[-3:] = coefficients
    packed, tail = pack_prolog_bias(weight.npu(), bias.npu(), (7168, 7680, 8192))
    packed_x = torch.cat((x.npu(), tail.expand(tokens, -1)), dim=-1)
    assert packed.shape == (7680, channels) and packed_x.shape == (tokens, 7680)

    angles = torch.randn(tokens, rope_dim // 2, generator=generator).repeat(1, 2)
    slots = torch.tensor([7, 0, 13], dtype=torch.int64)
    shared = dict(
        weight_uq_qr=nz(integers((q_rank, heads * (q_dim + rope_dim))).npu()),
        weight_uk=(torch.randn(heads, q_dim, kv_rank, generator=generator) / 32).to(dtype).npu(),
        rmsnorm_gamma_cq=torch.ones(q_rank, dtype=dtype, device="npu"),
        rmsnorm_gamma_ckv=torch.ones(kv_rank, dtype=dtype, device="npu"),
        rope_sin=angles.sin().to(dtype).npu(),
        rope_cos=angles.cos().to(dtype).npu(),
        cache_index=slots.npu(),
        dequant_scale_x=torch.ones(tokens, 1, dtype=torch.float32, device="npu"),
        dequant_scale_w_dq=torch.full((1, q_rank), 1 / 256, dtype=torch.float32, device="npu"),
        dequant_scale_w_dkv_kr=torch.full((1, kv_rank + rope_dim), 1 / 256, dtype=torch.float32, device="npu"),
        dequant_scale_w_uq_qr=torch.full((1, heads * (q_dim + rope_dim)), 1 / 64, dtype=torch.float32, device="npu"),
        rmsnorm_epsilon_cq=1e-5,
        rmsnorm_epsilon_ckv=1e-5,
        cache_mode="PA_BSND",
        weight_quant_mode=2,
        query_quant_mode=0,
        kv_cache_quant_mode=0,
        tile_size=128,
    )

    def run(token_x, weight_a):
        kv = torch.zeros(1, 128, 1, kv_rank, dtype=dtype, device="npu")
        kr = torch.zeros(1, 128, 1, rope_dim, dtype=dtype, device="npu")
        outputs = a5_npu.npu_mla_prolog_v3(
            token_x=token_x,
            weight_dq=nz(weight_a[:, :q_rank]),
            weight_dkv_kr=nz(weight_a[:, q_rank:]),
            kv_cache=kv,
            kr_cache=kr,
            **shared,
        )
        return outputs[0].cpu(), outputs[1].cpu(), kv.cpu(), kr.cpu()

    reference = run(reference_x.npu(), reference_weight.npu())
    actual = run(packed_x, packed)
    for query in reference[:2]:
        assert torch.count_nonzero(query)
    for cache in reference[2:]:
        assert cache[0, slots].flatten(1).any(dim=1).all()
    for observed, expected in zip(actual, reference):
        assert observed.dtype == expected.dtype == dtype
        torch.testing.assert_close(observed.float(), expected.float(), rtol=0.01, atol=0.015625)
