"""Host behavior of the production barrier switch; no device/SHMEM execution."""
import importlib.util
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from types import ModuleType

import pytest


ROOT = Path(__file__).resolve().parents[2]
ENV = "DEEPEP_MEGAMOE_LAUNCH_BARRIER"


@pytest.fixture(scope="module")
def switch_binary(tmp_path_factory):
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if compiler:
        command = [compiler]
    elif importlib.util.find_spec("ziglang"):
        command = [sys.executable, "-m", "ziglang", "c++"]
    else:
        pytest.skip("Requires a C++17 host compiler")
    work = tmp_path_factory.mktemp("launch-barrier")
    (work / "shmem.h").write_text(r'''
#pragma once
#include <atomic>
#include <cstdint>
using aclrtStream = void*;
inline std::atomic<int> calls{0};
inline std::atomic<std::uintptr_t> last_stream{0};
inline void aclshmemx_barrier_all_on_stream(aclrtStream stream) {
    ++calls;
    last_stream.store(reinterpret_cast<std::uintptr_t>(stream));
}
''', encoding="utf-8")
    (work / "other.cpp").write_text(r'''
#include "bench_launch_barrier.hpp"
void OtherLaunch(aclrtStream stream) { deepep::megamoe::bench::AlignLaunch(stream); }
''', encoding="utf-8")
    (work / "main.cpp").write_text(r'''
#include <iostream>
#include <thread>
#include "bench_launch_barrier.hpp"
void OtherLaunch(aclrtStream);
int main() {
    using namespace deepep::megamoe::bench;
    try { InitializeLaunchBarrierFromEnvironment(); }
    catch (const std::invalid_argument& error) { std::cerr << error.what(); return 2; }
    const bool initial = LaunchBarrierEnabled();
    AlignLaunch(reinterpret_cast<aclrtStream>(1));
    const bool previous = SetLaunchBarrier(true);
    std::thread worker([] { OtherLaunch(reinterpret_cast<aclrtStream>(2)); });
    worker.join();
    const bool enabled_before_off = SetLaunchBarrier(false);
    AlignLaunch(reinterpret_cast<aclrtStream>(3));
#ifdef _WIN32
    _putenv_s("DEEPEP_MEGAMOE_LAUNCH_BARRIER", "1");
#else
    setenv("DEEPEP_MEGAMOE_LAUNCH_BARRIER", "1", 1);
#endif
    const bool unchanged_after_environment_edit = !LaunchBarrierEnabled();
    SetLaunchBarrier(initial);
    AlignLaunch(reinterpret_cast<aclrtStream>(4));
    std::cout << initial << ' ' << previous << ' ' << enabled_before_off << ' '
              << unchanged_after_environment_edit << ' ' << calls << ' ' << last_stream;
}
''', encoding="utf-8")
    binary = work / ("switch.exe" if os.name == "nt" else "switch")
    subprocess.run(command + ["-std=c++17", "-pthread", "-I", str(work), "-I",
                   str(ROOT / "experiments/megamoe/csrc"), str(work / "main.cpp"),
                   str(work / "other.cpp"), "-o", str(binary)], check=True,
                   capture_output=True, text=True, timeout=120)
    return binary


@pytest.mark.parametrize("value,initial", [(None, 0), ("0", 0), ("1", 1)])
def test_environment_default_override_restore_and_autograd_thread(switch_binary, value, initial):
    env = dict(os.environ)
    env.pop(ENV, None)
    if value is not None:
        env[ENV] = value
    result = subprocess.run([str(switch_binary)], env=env, check=True,
                            capture_output=True, text=True, timeout=10)
    # Separate translation unit and worker thread see the same atomic setting;
    # OFF makes no SHMEM call, ON forwards the exact launch stream.
    assert result.stdout == f"{initial} {initial} 1 1 {1 + 2 * initial} {4 if initial else 2}"


@pytest.mark.parametrize("value", ["", "ON", "2", "true"])
def test_invalid_environment_fails_before_launch(switch_binary, value):
    result = subprocess.run([str(switch_binary)], env={**os.environ, ENV: value},
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 2
    assert "must be 0 or 1" in result.stderr
    assert result.stdout == ""


@pytest.mark.parametrize("initial", [False, True])
@pytest.mark.parametrize("mode", ["host", "device"])
@pytest.mark.parametrize("fail", [False, True])
def test_benchmark_scope_restores_environment_default(monkeypatch, initial, mode, fail):
    state = [initial]
    module = ModuleType("deep_ep_experimental.megamoe")
    extension = ModuleType("_C")

    def toggle(value):
        previous, state[0] = state[0], value
        return previous

    extension._set_bench_launch_barrier = toggle
    module._C = extension
    monkeypatch.setitem(sys.modules, "deep_ep_experimental", ModuleType("deep_ep_experimental"))
    monkeypatch.setitem(sys.modules, "deep_ep_experimental.megamoe", module)
    entry = runpy.run_path(str(ROOT / "experiments/megamoe/tests/training_kernel_benchmark.py"))["device_entry"]
    try:
        with entry(mode):
            assert state[0] is (mode == "device")
            if fail:
                raise RuntimeError("test launch failure")
    except RuntimeError as error:
        assert fail and str(error) == "test launch failure"
    assert state[0] is initial
