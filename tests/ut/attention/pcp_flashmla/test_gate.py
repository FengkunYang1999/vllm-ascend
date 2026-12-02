# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Execute production selection methods and hardware profiles on CPU.

Only selected methods and the constructor's unsupported-attention assignment are
extracted by AST; accelerator/process/configuration boundaries are stand-ins.
Typed configuration parsing has separate coverage in test_ascend_config.py.
"""

import ast
import importlib.util
import sys
from enum import Enum
from types import ModuleType
from types import SimpleNamespace as NS

import pytest
import torch

from ._support import SOURCE

DEVICE = Enum("DEVICE", ["_310P", "A2", "A3", "A5"])


def load_module(monkeypatch, name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


class NoopOffloader:
    pass


@pytest.fixture(scope="module")
def source():
    path = SOURCE / "attention" / "mla_v1.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    impl = next(i for i in tree.body if isinstance(i, ast.ClassDef) and i.name == "AscendMLAImpl")
    methods = {i.name: i for i in impl.body if isinstance(i, ast.FunctionDef)}
    modifier_statement = next(
        i
        for i in methods["__init__"].body
        if isinstance(i, ast.Assign)
        and isinstance(i.targets[0], ast.Attribute)
        and i.targets[0].attr == "_pcp_flashmla_unsupported_attention"
    )
    widths = next(
        i
        for i in tree.body
        if isinstance(i, ast.Assign)
        and any(isinstance(n, ast.Name) and n.id == "PROLOG_V3_SUPPORTED_INPUT_SIZES" for n in i.targets)
    )
    names = (
        "_can_use_flashmla",
        "_supports_strided_mla_projection",
        "supports_prolog_v3_writer",
        "supports_prolog_v3_dtype",
        "supports_prolog_v3_projection",
    )
    selected = ast.Module(body=[widths] + [methods[n] for n in names], type_ignores=[])
    return (
        compile(selected, str(path), "exec"),
        names,
        compile(ast.Module(body=[modifier_statement], type_ignores=[]), str(path), "exec"),
    )


@pytest.fixture()
def scenario(monkeypatch, source, api):
    flash = sys.modules[type(api[0]).__module__]
    for name, attrs in {
        "vllm_ascend.device.device_config": dict(get_device_config=lambda: NS(_device_type=DEVICE.A5)),
        "vllm_ascend.device.hardware": dict(AscendDeviceType=DEVICE),
    }.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    hw = load_module(monkeypatch, "pcp_test_hardware_profile", SOURCE / "device" / "hardware_profile.py")
    state = NS(
        device=DEVICE.A5,
        sparse=False,
        offloader=NoopOffloader(),
        layout_ok=True,
        operators=True,
    )
    ascend = NS(
        mla_config=NS(enable_pcp_flashmla=False), kvpp_config=NS(size=1), sparse_kv_offload_config=NS(enabled=False)
    )
    abi = dict(
        torch=torch,
        torch_npu=NS(npu_mla_prolog_v3=object()),
        get_current_hardware_profile=lambda: hw.get_hardware_profile(state.device),
        HardwareCapability=hw.HardwareCapability,
        get_ascend_config=lambda: ascend,
        enable_sfa=lambda _: state.sparse,
        get_offloader=lambda: state.offloader,
        NoopOffloader=NoopOffloader,
        supports_component_major_mla_pd=lambda _: state.layout_ok,
        get_flashmla_ops=lambda: (object(), object()) if state.operators else None,
        MLA_FLASH_SUPPORTED_Q_HEADS={8, 12, 64, 96},
        FLASHMLA_QK_DIM=flash.FLASHMLA_QK_DIM,
        FLASHMLA_V_DIM=flash.FLASHMLA_V_DIM,
        FLASHMLA_BLOCK_SIZE=flash.FLASHMLA_BLOCK_SIZE,
    )
    compiled, names, modifier = source
    exec(compiled, abi)
    impl = type("Candidate", (NS,), {name: abi[name] for name in names})(
        vllm_config=NS(
            use_v2_model_runner=True,
            parallel_config=NS(decode_context_parallel_size=1, pipeline_parallel_size=1),
            model_config=NS(enforce_eager=True, hf_config=NS(model_type="kimi_k2")),
            cache_config=NS(block_size=128, cache_dtype="auto"),
            speculative_config=None,
            kv_transfer_config=None,
        ),
        num_heads=8,
        num_kv_heads=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        dtype=torch.bfloat16,
        fa_quant_layer=False,
        enable_kv_nz=False,
        is_pcp_decode_sharded=True,
        use_pcp=True,
        use_output_gate=False,
        use_mla_rope=True,
        q_lora_rank=1536,
        q_a_layernorm=object(),
        kv_a_layernorm=object(),
        q_proj=NS(_chunk_size=0),
        fused_qkv_a_proj=NS(input_size=7168),
        supports_prolog_v3_quantization=lambda: True,
        dcp_q_replicate_enabled=False,
    )
    modifiers = dict(
        attn_type="decoder",
        sliding_window=None,
        alibi_slopes=None,
        logits_soft_cap=None,
        kv_sharing_target_layer_name=None,
    )

    def check():
        exec(modifier, {"self": impl, **modifiers})
        return impl._can_use_flashmla()

    return NS(
        check=check,
        state=state,
        impl=impl,
        ascend=ascend,
        config=impl.vllm_config,
        modifiers=modifiers,
    )


def test_off_by_default_a5_opt_in(scenario):
    assert not scenario.check()
    scenario.ascend.mla_config.enable_pcp_flashmla = True
    assert scenario.check()
    scenario.ascend.mla_config.enable_pcp_flashmla = False
    assert not scenario.check()


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("state.device", DEVICE.A3),
        ("state.device", DEVICE.A2),
        ("state.device", DEVICE._310P),
        ("config.use_v2_model_runner", False),
        ("config.parallel_config.decode_context_parallel_size", 2),
        ("config.parallel_config.pipeline_parallel_size", 2),
        ("impl.is_pcp_decode_sharded", False),
        ("config.model_config.enforce_eager", False),
        ("config.speculative_config", NS(method="dspark")),
        ("config.speculative_config", NS(method="mtp")),
        ("config.kv_transfer_config", NS(connector="MooncakeConnector")),
        ("state.sparse", True),
        ("ascend.kvpp_config.size", 2),
        ("ascend.sparse_kv_offload_config.enabled", True),
        ("state.offloader", object()),
        ("impl.num_heads", 16),
        ("impl.num_kv_heads", 2),
        ("impl.kv_lora_rank", 256),
        ("impl.qk_rope_head_dim", 0),
        ("impl.use_mla_rope", False),
        ("impl.fused_qkv_a_proj.input_size", 9999),
        ("impl.use_output_gate", True),
        ("impl.qkv_a_gate_fused", True),
        ("impl.q_proj._chunk_size", 1),
        ("impl.dcp_q_replicate_enabled", True),
        ("impl.dtype", torch.float16),
        ("impl.enable_kv_nz", True),
        ("impl.fa_quant_layer", True),
        ("config.cache_config.block_size", 16),
        ("config.cache_config.cache_dtype", "fp8"),
        ("state.layout_ok", False),
        ("state.operators", False),
    ],
    ids=lambda v: str(v) if isinstance(v, (str, int, bool)) else None,
)
def test_unsafe_pcp_config_rejected(scenario, path, value):
    scenario.ascend.mla_config.enable_pcp_flashmla = True
    assert scenario.check()
    obj = scenario
    *parents, key = path.split(".")
    for parent in parents:
        obj = getattr(obj, parent)
    setattr(obj, key, value)
    assert not scenario.check(), path


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("sliding_window", 4096),
        ("alibi_slopes", [0.5]),
        ("logits_soft_cap", 30),
        ("attn_type", "encoder"),
        ("kv_sharing_target_layer_name", "layers.0"),
    ],
)
def test_noncausal_or_modified_attention_rejected(scenario, key, value):
    scenario.ascend.mla_config.enable_pcp_flashmla = True
    scenario.modifiers[key] = value
    assert not scenario.check()


def test_existing_non_pcp_dcp_dspark_route_does_not_need_opt_in(scenario):
    scenario.impl.use_pcp = False
    scenario.config.model_config.enforce_eager = False
    scenario.config.speculative_config = NS(method="dspark")
    scenario.config.parallel_config.decode_context_parallel_size = 8
    assert scenario.check()
    scenario.config.parallel_config.decode_context_parallel_size = 2  # 8 * 2 unsupported
    assert not scenario.check()


@pytest.mark.parametrize("pcp", [False, True])
def test_kimi_k31_uses_geometry_without_a_name_exclusion(scenario, pcp):
    scenario.impl.use_pcp = pcp
    scenario.impl.num_heads = 12
    scenario.config.model_config.hf_config.model_type = "kimi_k31"
    scenario.ascend.mla_config.enable_pcp_flashmla = pcp
    scenario.config.parallel_config.decode_context_parallel_size = 1 if pcp else 8
    assert scenario.check()
