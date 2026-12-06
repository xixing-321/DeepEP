"""Compile the production scheduling loop against deterministic host transports.

No SDK/devices. Set CXX to a C++17 compiler (a command such as 'zig c++' works).
This validates scheduling, not device visibility or numerical correctness.
"""
import os
from pathlib import Path
import shlex
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / 'experiments/megamoe/csrc/kernels/mega_moe/mega_moe_wave_a8w8.hpp'


@pytest.mark.parametrize('enabled', [0, 1])
def test_production_dispatch_pair_loop(tmp_path, enabled):
    compiler = shlex.split(os.environ['CXX']) if 'CXX' in os.environ else [
        shutil.which('g++') or shutil.which('clang++') or '']
    if not compiler[0]:
        pytest.skip('C++17 compiler required; native/device validation is separate')
    source = SOURCE.read_text(encoding='utf-8')
    function = source.split('::DispatchAndSendReadyRows()', 1)[1].split(
        '::DispatchNextWave(', 1)[0]
    guard = function[function.index('    bool pairDispatch'):function.index('    const auto buffers')]
    loop = function[function.index('    while (produced.expertIdx'):function.index(
        '    if (trainingTimer_) trainingTimer_->SetWave(MegaMoeTrainTimerSchema::NO_WAVE)')]
    (tmp_path / 'guard.inc').write_text(guard, encoding='utf-8')
    (tmp_path / 'loop.inc').write_text(loop, encoding='utf-8')
    output = tmp_path / ('dispatch_pair.exe' if os.name == 'nt' else 'dispatch_pair')
    built = subprocess.run([*compiler, '-std=c++17', '-O0',
                    f'-DDEEPEP_MEGAMOE_W8A8_DISPATCH_PAIR={enabled}',
                    '-iquote', str(tmp_path), '-iquote', str(ROOT),
                    str(Path(__file__).with_name('dispatch_pair_test.cpp')), '-o', str(output)],
                   capture_output=True, text=True, timeout=180)
    assert built.returncode == 0, built.stderr
    result = subprocess.run([str(output)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert 'PASS dispatch pair' in result.stdout


def test_pair_reaches_ordinary_image():
    # The frozen EP64 launcher does not select an EP8 _tuned entry.
    cmake = (ROOT / 'experiments/megamoe/CMakeLists.txt').read_text(encoding='utf-8')
    reset = cmake.index('list(FILTER baseline_device_flags')
    restore = cmake.index('-DDEEPEP_MEGAMOE_W8A8_DISPATCH_PAIR=${', reset)
    assert restore < cmake.index('set(megamoe_entries', reset)
    assert 'DISPATCH_PAIR' in cmake.split('foreach(item IN ITEMS', 1)[1].split(')', 1)[0]
