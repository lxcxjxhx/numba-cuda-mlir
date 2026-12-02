# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from numba_cuda_mlir import compiler, cuda, types


class _CachedStyleCompileResult:
    def __init__(self, signature):
        self.signature = signature
        self.metadata = {
            "cubin": b"\x7fELF cached cubin",
            "ptx": "// cached ptx",
            "func_name": "cached_kernel",
            "mlir_module_optimized": "module {}",
            "targetoptions": {},
        }


class _FakeDispatcher(compiler.MLIRDispatcher):
    def __init__(self, py_func):
        self.py_func = py_func
        self.targetoptions = {}
        self.compile_calls = []

    def compile(self, sig, abi_info=None, output=None):
        self.compile_calls.append((sig, abi_info, output))
        return compiler.CompileResult(_CachedStyleCompileResult(sig))


def test_compile_cubin_does_not_optimize_dispatcher_result(monkeypatch):
    """Public compile helpers should trust MLIRDispatcher.compile() to optimize."""

    def kernel(x):
        return x

    dispatcher = _FakeDispatcher(kernel)

    def fake_jit(pyfunc, **targetoptions):
        dispatcher.targetoptions.update(targetoptions)
        return dispatcher

    def fail_if_called(cres):
        raise AssertionError("compiler._compile() should not re-run optimize()")

    monkeypatch.setattr(cuda, "jit", fake_jit)
    monkeypatch.setattr(compiler, "optimize", fail_if_called, raising=False)

    sig = types.void(types.int32[:])

    assert compiler.compile_cubin(kernel, sig) == b"\x7fELF cached cubin"
    assert dispatcher.compile_calls == [(sig, None, None)]


def test_ptx_only_target_skips_the_device_query(monkeypatch):
    """An explicit target for a PTX-only compile must not touch the driver."""
    from numba_cuda_mlir import tools

    def fail_if_called(as_type=str):
        raise AssertionError("get_gpu_compute_capability() should not be called")

    monkeypatch.setattr(tools, "get_gpu_compute_capability", fail_if_called)

    target = tools.resolve_gpu_target({"chip": "sm_86", "_compile_output": "ptx"})

    assert target["chip"] == "sm_86"
    assert target["linker_arch"] == "sm_86"


def test_compile_ptx_runs_without_a_device(tmp_path):
    """compile_ptx(cc=...) works on a host that has no usable device."""
    import os
    import subprocess
    import sys
    import textwrap

    script = tmp_path / "compile_ptx_without_device.py"
    script.write_text(
        textwrap.dedent(
            """
            from numba_cuda_mlir import compiler, cuda, types


            def kernel(x):
                i = cuda.grid(1)
                if i < x.size:
                    x[i] = x[i] * 2.0


            ptx, _ = compiler.compile_ptx(
                kernel, types.void(types.float32[::1]), cc=(8, 6)
            )
            assert ".target sm_86" in ptx, ptx
            print("compiled")
            """
        )
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "compiled"
