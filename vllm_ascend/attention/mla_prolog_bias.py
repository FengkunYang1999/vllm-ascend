# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch


def pack_prolog_bias(
    weight: torch.Tensor, bias: torch.Tensor, supported_input_sizes: tuple[int, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Append INT8 weight rows and constant input lanes that add bias to the INT32 accumulator.

    The input tail is identical for every bias packed to the same width, so a
    captured graph can keep its tail when the projection weights are reloaded.
    """
    if weight.ndim != 2 or weight.dtype != torch.int8:
        raise ValueError("Expected a two-dimensional INT8 projection weight.")
    if bias.dtype != torch.int32 or bias.shape != (weight.shape[1],) or bias.numel() == 0:
        raise ValueError("Expected one INT32 bias per projection output channel.")

    # Only the per-channel bias goes to CPU. Widen before taking magnitudes so
    # the most negative INT32 bias is checked against the true required width.
    limit = torch.iinfo(torch.int8).max
    bias64 = bias.detach().to(device="cpu", dtype=torch.int64)
    # The final unit lane can hold +/-127 itself, including exact multiples.
    quotient = torch.div((bias64.abs() - 1).clamp_min(0), limit, rounding_mode="floor") * bias64.sign()
    remainder = bias64 - quotient * limit
    largest_quotient = int(quotient.abs().max())
    quotient_rows = (largest_quotient + limit - 1) // limit
    input_size = weight.shape[0]
    minimum_size = input_size + quotient_rows + 1
    packed_size = min((size for size in supported_input_sizes if size >= minimum_size), default=None)
    if packed_size is None:
        raise ValueError(
            f"Cannot pack MLA projection bias: need input width >= {minimum_size}, "
            f"supported widths are {supported_input_sizes}."
        )

    pad = packed_size - input_size
    extra_weights = torch.zeros((pad, weight.shape[1]), dtype=torch.int8, device="cpu")
    for row in range(quotient_rows):
        chunk = quotient.clamp(-limit, limit)
        extra_weights[row].copy_(chunk)
        quotient.sub_(chunk)
    extra_weights[-1].copy_(remainder)
    packed_weight = torch.cat((weight, extra_weights.to(weight.device)), dim=0)
    tail = torch.full((1, pad), limit, dtype=torch.int8, device=weight.device)
    tail[0, -1] = 1
    return packed_weight, tail
