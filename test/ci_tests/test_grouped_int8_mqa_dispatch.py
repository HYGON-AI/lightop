# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Host dispatch contracts for both public grouped INT8 MQA wrappers."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lightop import gemmopt


@pytest.fixture
def dispatch(monkeypatch):
    fused = Mock(return_value=object())
    grouped = Mock(return_value=object())
    fallback = Mock(return_value=object())
    native = SimpleNamespace(
        PAGED_MQA_GROUPED_INT8_VERSION=3,
        paged_mqa_logits_grouped_int8_fused_tail=fused,
        paged_mqa_logits_grouped_int8=grouped,
    )
    # Dispatch only reads host metadata; no GPU or native launch is needed.
    q = SimpleNamespace(ndim=4, shape=(40, 1, 32, 128),
                        is_cuda=True, dtype=torch.int8)
    args = (q, object(), object(), object(), object(), 100003)
    monkeypatch.setattr(gemmopt, "op", native)
    monkeypatch.setattr(gemmopt, "paged_mqa_logits", fallback)
    gemmopt._get_grouped_int8_paged_mqa_kernel.cache_clear()
    try:
        yield SimpleNamespace(native=native, fused=fused, grouped=grouped,
                              fallback=fallback, q=q, args=args)
    finally:
        # Do not retain mocked native functions in the process-wide cache.
        gemmopt._get_grouped_int8_paged_mqa_kernel.cache_clear()


def _api(fused_tail):
    return (gemmopt.paged_mqa_logits_grouped_int8_fused_tail if fused_tail
            else gemmopt.paged_mqa_logits_grouped_int8)


def _assert_fallback(dispatch, result, args):
    dispatch.fallback.assert_called_once_with(
        *args[:5], None, args[5], clean_logits=True)
    dispatch.fused.assert_not_called()
    dispatch.grouped.assert_not_called()
    assert result is dispatch.fallback.return_value


def _assert_grouped(dispatch, result, args, width, selected):
    schedule = gemmopt.select_grouped_int8_paged_mqa_schedule(
        width, args[0].shape[0] // width)
    selected.assert_called_once_with(
        *args, schedule.persistent_ctas, schedule.waves, schedule.tiles, width)
    other = dispatch.grouped if selected is dispatch.fused else dispatch.fused
    other.assert_not_called()
    dispatch.fallback.assert_not_called()
    assert result is selected.return_value


@pytest.mark.parametrize("fused_tail", [False, True])
@pytest.mark.parametrize("capability", [
    "both", "grouped_only", "fused_only", "neither",
    "old_version", "zero_version", "missing_version",
])
def test_grouped_mqa_python_kernel_selection(dispatch, fused_tail, capability):
    if capability in ("grouped_only", "neither"):
        del dispatch.native.paged_mqa_logits_grouped_int8_fused_tail
    if capability in ("fused_only", "neither"):
        del dispatch.native.paged_mqa_logits_grouped_int8
    if capability == "old_version":
        dispatch.native.PAGED_MQA_GROUPED_INT8_VERSION = 2
    elif capability == "zero_version":
        dispatch.native.PAGED_MQA_GROUPED_INT8_VERSION = 0
    elif capability == "missing_version":
        del dispatch.native.PAGED_MQA_GROUPED_INT8_VERSION

    result = _api(fused_tail)(*dispatch.args, rows_per_request=4)
    if capability == "both" or (capability == "fused_only" and fused_tail):
        selected = dispatch.fused if fused_tail else dispatch.grouped
        _assert_grouped(dispatch, result, dispatch.args, 4, selected)
    elif capability == "grouped_only":
        _assert_grouped(dispatch, result, dispatch.args, 4, dispatch.grouped)
    else:
        _assert_fallback(dispatch, result, dispatch.args)


@pytest.mark.parametrize("fused_tail", [False, True])
def test_grouped_mqa_missing_schedule_uses_native_fallback(
        dispatch, monkeypatch, fused_tail):
    select = Mock(return_value=None)
    monkeypatch.setattr(gemmopt, "select_grouped_int8_paged_mqa_schedule", select)
    result = _api(fused_tail)(*dispatch.args, rows_per_request=4)
    select.assert_called_once_with(4, 10)
    _assert_fallback(dispatch, result, dispatch.args)


@pytest.mark.parametrize("field,value", [
    ("ndim", 3), ("is_cuda", False), ("dtype", torch.float32),
    ("shape", (0, 1, 32, 128)), ("shape", (41, 1, 32, 128)),
    ("width", 1), ("width", 0), ("width", -1),
    ("width", True), ("width", 4.0),
    ("context", 65535), ("context", 1048577),
])
def test_grouped_mqa_ineligible_metadata_uses_native_fallback(
        dispatch, monkeypatch, field, value):
    width = value if field == "width" else 4
    args = (*dispatch.args[:5], value) if field == "context" else dispatch.args
    if field not in ("width", "context"):
        setattr(dispatch.q, field, value)
    select = Mock()
    monkeypatch.setattr(gemmopt, "select_grouped_int8_paged_mqa_schedule", select)
    result = _api(True)(*args, rows_per_request=width)
    select.assert_not_called()
    _assert_fallback(dispatch, result, args)


@pytest.mark.parametrize("width", [2, 3, 4, 5, 6, 7, 13])
@pytest.mark.parametrize("requests", [1, 10])
def test_grouped_mqa_python_forwards_request_geometry(dispatch, width, requests):
    dispatch.q.shape = (width * requests, 1, 32, 128)
    result = _api(True)(*dispatch.args, rows_per_request=width)
    _assert_grouped(dispatch, result, dispatch.args, width, dispatch.fused)


@pytest.mark.parametrize("context", [65536, 1048576])
def test_grouped_mqa_python_accepts_context_boundaries(dispatch, context):
    args = (*dispatch.args[:5], context)
    result = _api(True)(*args, rows_per_request=4)
    _assert_grouped(dispatch, result, args, 4, dispatch.fused)


def test_grouped_mqa_kernel_cache_separates_fused_and_legacy(dispatch):
    resolve = gemmopt._get_grouped_int8_paged_mqa_kernel
    for _ in range(2):
        assert resolve(False) is dispatch.grouped
        assert resolve(True) is dispatch.fused
    dispatch.grouped.assert_not_called()
    dispatch.fused.assert_not_called()


@pytest.mark.parametrize("name", [
    "paged_mqa_logits_grouped_int8",
    "paged_mqa_logits_grouped_int8_fused_tail",
])
def test_grouped_mqa_attention_exports_public_wrapper(name):
    from lightop import attention
    from lightop.attention import mqa

    assert getattr(attention, name) is getattr(gemmopt, name)
    assert getattr(mqa, name) is getattr(gemmopt, name)
    assert name in attention.__all__
    assert name in mqa.__all__
