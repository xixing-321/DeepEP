"""Compile actual portable ownership/gate code; no framework, SDK or device."""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
BASE = {"EP16_B7": 1, "EP16_B7_TRANSPORT_MASK": 22, "INDEPENDENT_SCALE": 1,
        "DATA_STAGES": 3, "SCALE_K_BLOCKS": 16, "WEIGHT_PREFETCH": 1,
        "PIPELINED_UNPERMUTE": 0, "WEIGHT_ORDER": 0, "FORWARD_ORDER": 0, "PERSISTENT_WGRAD": 0,
        "EP16_B7_DW1_OWNER_ROTATE": 1}


@pytest.mark.parametrize("changes,rotate,host", [
    ({}, 1, 1), ({"EP16_B7_DW1_OWNER_ROTATE": 0}, 0, 1),
    ({"EP16_B7_DW1_OWNER_ROTATE": None}, 0, 1),
    ({"EP16_B7": 0}, 0, 0), ({"EP16_B7_TRANSPORT_MASK": 17}, 0, 0),
    ({"INDEPENDENT_SCALE": 0}, 0, 0), ({"DATA_STAGES": 2}, 0, 0),
    ({"SCALE_K_BLOCKS": 8}, 0, 0), ({"WEIGHT_PREFETCH": 0}, 0, 0),
    ({"PIPELINED_UNPERMUTE": 1}, 0, 0), ({"WEIGHT_ORDER": 1}, 0, 0),
    ({"FORWARD_ORDER": 1}, 0, 0), ({"PERSISTENT_WGRAD": 1}, 0, 0),
])
def test_compiled_owner_contract(tmp_path, changes, rotate, host):
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("Host C++ compiler unavailable; production helper contract NOT_RUN")
    source = Path(__file__).with_name("ep16_dw1_owner_contract.cpp")
    executable = tmp_path / "contract"
    definitions = {**BASE, **changes}
    cmd = [compiler, "-std=c++17", "-O2", "-I", str(ROOT), str(source), "-o", str(executable),
           f"-DEXPECT_ROTATE={rotate}", f"-DEXPECT_HOST={host}"]
    cmd += [f"-DDEEPEP_MEGAMOE_W8A8_{key}={value}" for key, value in definitions.items() if value is not None]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    subprocess.run([str(executable)], check=True, capture_output=True, text=True)


@pytest.mark.parametrize("changes,accepted", [
    ({}, True), ({"EP16_B7_DW1_OWNER_ROTATE": 0}, True),
    ({"EP16_B7_DW1_OWNER_ROTATE": 2}, False), ({"EP16_B7": 0}, False),
    ({"EP16_B7_TRANSPORT_MASK": 17}, False), ({"INDEPENDENT_SCALE": 0}, False),
    ({"DATA_STAGES": 2}, False), ({"SCALE_K_BLOCKS": 8}, False),
    ({"WEIGHT_PREFETCH": 0}, False), ({"PIPELINED_UNPERMUTE": 1}, False),
    ({"WEIGHT_ORDER": 1}, False), ({"FORWARD_ORDER": 1}, False), ({"PERSISTENT_WGRAD": 1}, False),
])
def test_cmake_owner_policy(tmp_path, changes, accepted):
    cmake = shutil.which("cmake")
    if not cmake:
        pytest.skip("CMake unavailable; independent CMake policy contract NOT_RUN")
    source = (ROOT / "experiments/megamoe/CMakeLists.txt").read_text()
    # Execute the actual self-contained option/validation/definition block,
    # before unrelated SDK/toolchain discovery, without cloning its policy.
    block = source.split("# Experimental candidates are fingerprinted", 1)[1].split(
        'option(DEEPEP_MEGAMOE_UDMA', 1)[0]
    script = tmp_path / "policy.cmake"
    script.write_text("# Experimental candidates are fingerprinted" + block +
                      '\nfile(WRITE "' + (tmp_path / "definitions.txt").as_posix() +
                      '" "${megamoe_definitions}")\n')
    definitions = {**BASE, **changes}
    result = subprocess.run([cmake, *[f"-DDEEPEP_MEGAMOE_W8A8_{k}={v}" for k, v in definitions.items()],
                             "-P", str(script)], capture_output=True, text=True)
    assert (result.returncode == 0) == accepted, result.stdout + result.stderr
    if accepted:
        assert ("DEEPEP_MEGAMOE_W8A8_EP16_B7_DW1_OWNER_ROTATE=" +
                str(definitions["EP16_B7_DW1_OWNER_ROTATE"])) in (tmp_path / "definitions.txt").read_text()
