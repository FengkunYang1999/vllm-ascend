# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of the INT8 accumulator used to carry a static projection bias."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest
import torch

_MODULE_PATH = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/mla_prolog_bias.py"
_spec = spec_from_file_location("mla_prolog_bias", _MODULE_PATH)
assert _spec is not None and _spec.loader is not None
_module = module_from_spec(_spec)
_spec.loader.exec_module(_module)
pack_prolog_bias = _module.pack_prolog_bias


@pytest.mark.parametrize(
    ("bias_values", "expected_width"),
    [
        ([0, 1, -127, 127], 5),
        ([-127, 127, 128, -128], 6),
        ([16129, -16129, 16256, -16256], 6),
        ([16256, -16256, 32770, -32770], 8),
    ],
)
def test_pack_signed_bias_into_smallest_supported_width(bias_values, expected_width):
    weight = torch.tensor([[1, -2, 3, -4], [3, 1, -2, 5], [0, -2, 1, 0], [-4, 3, 1, 2]], dtype=torch.int8)
    bias = torch.tensor(bias_values, dtype=torch.int32)
    packed_weight, tail = pack_prolog_bias(weight, bias, (8, 4, 6, 5))
    assert packed_weight.shape == (expected_width, 4)
    assert packed_weight.dtype == tail.dtype == torch.int8
    assert torch.equal(packed_weight[:4], weight)
    assert tail.tolist() == [[127] * (expected_width - 5) + [1]]

    # Include the native quantizer's nonzero offset in the activation only.
    # Its effect must appear exactly once, even when the bias cancels part of it.
    zero_point = -3
    x = (torch.tensor([[0, 0, 0, 0], [1, 2, -4, 3]], dtype=torch.int32) + zero_point).to(torch.int8)
    packed_x = torch.cat((x, tail.expand(x.size(0), -1)), dim=1)
    assert torch.equal(packed_x.int() @ packed_weight.int(), x.int() @ weight.int() + bias)


@pytest.mark.parametrize("bias_value", [16257, -16257, -(2**31), 2**31 - 1])
def test_pack_rejects_insufficient_width_without_int32_overflow(bias_value):
    weight = torch.zeros(4, 1, dtype=torch.int8)
    with pytest.raises(ValueError, match="need input width"):
        pack_prolog_bias(weight, torch.tensor([bias_value], dtype=torch.int32), (4, 6))


def test_checkpoint_width_reuses_identical_tail_on_weight_reload():
    weight = torch.zeros(7168, 2, dtype=torch.int8)
    weight[:1339, 0] = 1
    weight[:2880, 1] = 1
    widths = (7168, 7680, 8192)
    bias = torch.tensor([5318, 24297], dtype=torch.int32)
    first_weight, first_tail = pack_prolog_bias(weight, bias, widths)
    new_bias = -2 * bias
    second_weight, second_tail = pack_prolog_bias(weight, new_bias, widths)
    assert first_weight.shape == second_weight.shape == (7680, 2)
    assert torch.equal(first_tail, second_tail)
    quantized_zero = torch.full((1, 7168), -1, dtype=torch.int8)
    assert (torch.cat((quantized_zero, first_tail), dim=1).int() @ first_weight.int()).tolist() == [[3979, 21417]]
    assert torch.equal((first_tail.int() @ first_weight[7168:].int()).flatten(), bias)
    assert torch.equal((first_tail.int() @ second_weight[7168:].int()).flatten(), new_bias)
