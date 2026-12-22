# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test A5 FlashMLA prefill and decode against FIA on a sharded PCP target."""

import os
from typing import Any
from unittest.mock import patch

import pytest
from vllm import SamplingParams
from vllm.inputs import TokensPrompt

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.utils import _check_decode_token, _check_prefill_token
from vllm_ascend.device.device_config import is_950

PCP_FLASHMLA_MODEL = "vllm-ascend/DeepSeek-V3-Pruning"


class PCPFlashMLAWorker:
    """Verify the selected backend on every target layer after generation."""

    model_runner: Any

    def check_pcp_flashmla(self, enabled: bool) -> int:
        from vllm.distributed import get_pcp_group

        config = self.model_runner.vllm_config
        assert config.parallel_config.pcp_shard_decode_requests
        assert config.speculative_config is None
        selected = {
            name: layer.impl.use_pcp_flashmla
            for name, layer in config.compilation_config.static_forward_context.items()
            if hasattr(getattr(layer, "impl", None), "use_pcp_flashmla")
        }
        assert len(selected) == config.model_config.hf_text_config.num_hidden_layers
        assert all(value is enabled for value in selected.values()), f"Unexpected PCP FlashMLA selection: {selected}"
        scheduled = {
            name
            for groups in self.model_runner.attn_groups
            for group in groups
            if getattr(group.get_metadata_builder(0), "pcp_flashmla_state", None) is not None
            for name in group.layer_names
        }
        assert scheduled == (set(selected) if enabled else set())
        return get_pcp_group().rank_in_group


@pytest.mark.skipif(not is_950(), reason="PCP FlashMLA requires Ascend 950")
@pytest.mark.parametrize("graph_mode", [None, "FULL_DECODE_ONLY"], ids=["eager", "graph"])
@pytest.mark.e2e_model(PCP_FLASHMLA_MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="chunked_prefill,logprobs",
    parallel="TP,PCP",
    deploy="pd_mix",
    hardware="A5",
    quantization="BF16",
    graph_mode="eager,full_decode_only",
)
@patch.dict(os.environ, {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_pcp_flashmla_accuracy(graph_mode: str | None) -> None:
    """Compare FIA and FlashMLA on the same BF16 target with TP2 and PCP2."""
    # Unequal head/tail fragments, mixed decode and prefill, and a prefix spanning multiple KV pages.
    prompts = [
        TokensPrompt(prompt_token_ids=list(range(start, start + size))) for start, size in ((1000, 9), (2000, 291))
    ]
    results = []
    for enabled in (False, True):
        with VllmRunner(
            PCP_FLASHMLA_MODEL,
            dtype="bfloat16",
            tensor_parallel_size=2,
            prefill_context_parallel_size=2,
            decode_context_parallel_size=1,
            distributed_executor_backend="mp",
            worker_extension_cls=f"{__name__}.PCPFlashMLAWorker",
            block_size=128,
            max_num_seqs=4,
            max_num_batched_tokens=128,
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            enforce_eager=graph_mode is None,
            compilation_config=(
                {"cudagraph_mode": graph_mode, "cudagraph_capture_sizes": [1, 2, 4]} if graph_mode else {}
            ),
            additional_config={"enable_pcp_flashmla": enabled},
            seed=0,
        ) as runner:
            outputs = runner.model.generate(
                prompts, SamplingParams(temperature=0.0, max_tokens=3, ignore_eos=True, logprobs=20)
            )
            ranks = runner.model.collective_rpc("check_pcp_flashmla", args=(enabled,))
            assert sorted(ranks) == [0, 0, 1, 1]
            assert len(outputs) == len(prompts)
            results.append([output.outputs[0] for output in outputs])

    # Use the same BF16 tolerances and decode top-k cross-check as compare_logprobs.
    atol = 0.0689
    for index, (fia, flash) in enumerate(zip(*results, strict=True)):
        assert len(fia.token_ids) == len(flash.token_ids) == 3
        _check_prefill_token(fia, flash, index, atol)
        for step in (1, 2):
            _check_decode_token(fia, flash, step, index, 2 * atol)
