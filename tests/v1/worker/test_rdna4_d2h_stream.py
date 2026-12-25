# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for RDNA 4 D2H stream reuse in async_utils.new_d2h_stream (#69742)."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import rocm as rocm_platform_mod
from vllm.v1.worker.gpu import async_utils


@pytest.mark.parametrize(
    ("is_rocm", "on_rdna4_val", "expect_reuse"),
    [
        (True, True, True),
        (True, False, False),
        (False, False, False),
    ],
)
def test_new_d2h_stream_rdna4_reuses_current_stream(
    monkeypatch: pytest.MonkeyPatch,
    is_rocm: bool,
    on_rdna4_val: bool,
    expect_reuse: bool,
) -> None:
    sentinel_current = object()
    sentinel_new = object()

    monkeypatch.setattr(
        async_utils,
        "current_platform",
        SimpleNamespace(
            is_confidential_compute=lambda: False,
            is_rocm=lambda: is_rocm,
        ),
    )
    monkeypatch.setattr(rocm_platform_mod, "on_rdna4", lambda: on_rdna4_val)
    monkeypatch.setattr(
        torch.accelerator, "current_stream", lambda device=None: sentinel_current
    )
    monkeypatch.setattr(torch, "Stream", lambda device=None: sentinel_new)

    result = async_utils.new_d2h_stream(0)
    if expect_reuse:
        assert result is sentinel_current
    else:
        assert result is sentinel_new
