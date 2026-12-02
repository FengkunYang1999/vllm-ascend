# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paths and geometry shared by the isolated PCP FlashMLA CPU contracts."""

from pathlib import Path

import torch

SOURCE = Path(__file__).resolve().parents[4] / "vllm_ascend"
HEADS = 8
PAGE = 128


def i32(values):
    return torch.tensor(values, dtype=torch.int32)
