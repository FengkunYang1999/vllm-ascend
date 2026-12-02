# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the production allocation and post-load gates without an NPU.

The shared strided-cache predicate is also extracted unchanged: it must still
reject native PCP while the two FlashMLA entry points admit their private writer.
"""

import ast
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from ._support import SOURCE


def load_function(path, name, namespace, owner=None):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    body = tree.body
    if owner is not None:
        body = next(node.body for node in body if isinstance(node, ast.ClassDef) and node.name == owner)
    function = next(node for node in body if isinstance(node, ast.FunctionDef) and node.name == name)
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), function],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[name]


class MLALayer(NS):
    pass


class MLASpec(NS):
    pass


class NoopOffloader:
    pass


@pytest.fixture()
def gates():
    spec = MLASpec(supports_single_raw_backing=True)
    prepared = Mock()
    impl = NS(
        use_pcp=False,
        is_pcp_decode_sharded=False,
        use_dcp=False,
        use_flashmla=False,
        layer_name="layer",
        supports_prolog_v3_writer=Mock(return_value=True),
        supports_strided_mla_writer=lambda: True,
        _dcp_current_kv_buffers=object(),
        _dcp_current_kv_buffers_are_sufficient=lambda: True,
        _prepare_prolog_v3_weights=prepared,
    )
    layer = MLALayer(impl=impl, get_kv_cache_spec=lambda _: spec)
    config = NS(
        use_v2_model_runner=True,
        compilation_config=NS(static_forward_context={"layer": layer}),
    )
    impl.vllm_config = config
    state = NS(offloader=NoopOffloader(), layout_supported=True)
    namespace = dict(
        MLAAttention=MLALayer,
        MLAAttentionSpec=MLASpec,
        AscendMLAAttentionSpec=MLASpec,
        SlidingWindowMLASpec=MLASpec,
        AttentionLayerBase=MLALayer,
        NoopOffloader=NoopOffloader,
        get_offloader=lambda: state.offloader,
        get_kv_cache_compression_ratio=lambda _: 1,
        supports_component_major_mla_pd=lambda _: state.layout_supported,
        get_layers_from_vllm_config=lambda *_: config.compilation_config.static_forward_context,
        enable_sfa=lambda _: False,
    )
    native = load_function(SOURCE / "attention" / "utils.py", "supports_strided_mla_cache", namespace)
    select = load_function(SOURCE / "worker" / "v2" / "attn_utils.py", "_uses_single_raw_mla_cache", namespace)
    postload = load_function(
        SOURCE / "attention" / "mla_v1.py", "_prepare_prolog_v3_weights_after_loading", namespace, "AscendMLAImpl"
    )
    return NS(
        impl=impl,
        state=state,
        spec=spec,
        prepared=prepared,
        select=lambda: select(config, "layer", spec),
        native=lambda: native(config, layer, spec),
        postload=lambda: postload(impl),
    )


@pytest.mark.parametrize(
    ("pcp", "dcp", "flash", "expected"),
    [(True, False, True, True), (True, False, False, False), (False, True, True, True), (False, False, True, True)],
    ids=["pcp-flash", "pcp-native", "existing-dcp-flash", "existing-flash"],
)
def test_single_raw_cache_selection(gates, pcp, dcp, flash, expected):
    gates.impl.use_pcp = gates.impl.is_pcp_decode_sharded = pcp
    gates.impl.use_dcp = dcp
    gates.impl.use_flashmla = flash
    assert gates.select() is expected
    if pcp:
        assert not gates.native(), "The shared native-PCP cache contract must stay excluded"


@pytest.mark.parametrize(
    ("pcp", "flash", "expected"),
    [(True, True, True), (True, False, False), (False, True, True), (False, False, True)],
    ids=["pcp-flash", "pcp-native", "existing-flash", "existing-native"],
)
def test_postload_prepares_selected_writer(gates, pcp, flash, expected):
    gates.impl.use_pcp = gates.impl.is_pcp_decode_sharded = pcp
    gates.impl.use_flashmla = flash
    gates.postload()
    assert gates.prepared.call_count == int(expected)


@pytest.mark.parametrize("excluded", ["offloader", "unsupported-writer"])
def test_pcp_postload_preserves_writer_lifecycle_guards(gates, excluded):
    gates.impl.use_pcp = gates.impl.use_flashmla = True
    if excluded == "offloader":
        gates.state.offloader = object()
    else:
        gates.impl.supports_prolog_v3_writer.return_value = False
    gates.postload()
    gates.prepared.assert_not_called()


def test_pcp_flash_preserves_cache_geometry_guard(gates):
    gates.impl.use_pcp = gates.impl.use_flashmla = True
    gates.spec.supports_single_raw_backing = False
    assert not gates.select()
