# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the ``fma`` target option."""

import pytest

from numba_cuda_mlir import compiler, cuda
from numba_cuda_mlir.mlir_optimization import _nvvm_options
from numba_cuda_mlir.types import float32, void


def contract_kernel(a, b, c, out):
    out[0] = a[0] * b[0] + c[0]


SIG = void(float32[:], float32[:], float32[:], float32[:])


def _ptx(**options):
    ptx, _ = compiler.compile_ptx(contract_kernel, SIG, cc=(10, 0), **options)
    return ptx


def test_contracts_by_default():
    assert "fma.rn.f32" in _ptx()


def test_false_keeps_the_multiply_and_the_add_apart():
    ptx = _ptx(fma=False)
    assert "fma.rn.f32" not in ptx
    assert "mul.rn.f32" in ptx
    assert "add.rn.f32" in ptx


def test_true_contracts_even_without_fastmath():
    assert "fma.rn.f32" in _ptx(fma=True)


def test_false_beats_fastmath():
    ptx = _ptx(fastmath=True, fma=False)
    assert "fma.rn.f32" not in ptx
    assert "mul.rn.ftz.f32" in ptx


@pytest.mark.parametrize(
    ("target_options", "expected"),
    [
        ({}, None),
        ({"fma": False}, False),
        ({"fma": True}, True),
        ({"fastmath": True}, True),
        ({"fastmath": True, "fma": False}, False),
    ],
)
def test_nvvm_options_carry_the_choice(target_options, expected):
    options = _nvvm_options("100", target_options)
    assert options.get("fma") is expected
