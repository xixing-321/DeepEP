"""Compile actual portable ownership/gate code; no framework, SDK or device."""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
BASE = {"EP16_B7": 1, "EP16_B7_TRANSPORT_MASK": 22, "INDEPENDENT_SCALE": 1,
        "DATA_STAGES": 3, "SCALE_K_BLOCKS": 16, "WEIGHT_PREFETCH": 1,
        "PIPELINED_UNPERMUTE": 0, "WEIGHT_ORDER": 0, "FORWARD_ORDER": 0, "PERSISTENT_WGRAD": 0,
        "EP16_B7_DW1_OWNER_ROTATE": 1, "EP16_B7_UNPERMUTE": 0}


@pytest.mark.parametrize("changes,rotate,host", [
    ({}, 1, 1), ({"EP16_B7_UNPERMUTE": 1}, 1, 1),
    ({"EP16_B7_UNPERMUTE": 1, "EP16_B7_DW1_OWNER_ROTATE": 0}, 0, 1),
    ({"EP16_B7_UNPERMUTE": 1, "EP16_B7_DW1_OWNER_ROTATE": 0, "EP16_B7_TRANSPORT_MASK": 17}, 0, 0),
    ({"EP16_B7_UNPERMUTE": 1, "EP16_B7_TRANSPORT_MASK": 17}, 0, 0), ({"EP16_B7_DW1_OWNER_ROTATE": 0}, 0, 1),
    ({"EP16_B7_DW1_OWNER_ROTATE": None}, 0, 1),
    ({"EP16_B7": 0}, 0, 0), ({"EP16_B7_TRANSPORT_MASK": 17}, 0, 0),
    ({"INDEPENDENT_SCALE": 0}, 0, 0), ({"DATA_STAGES": 2}, 0, 0),
    ({"SCALE_K_BLOCKS": 8}, 0, 0), ({"WEIGHT_PREFETCH": 0}, 0, 0),
    ({"PIPELINED_UNPERMUTE": 1}, 0, 0), ({"WEIGHT_ORDER": 1}, 0, 0),
    ({"FORWARD_ORDER": 1}, 0, 0), ({"PERSISTENT_WGRAD": 1}, 0, 0),
])
def test_compiled_owner_contract(tmp_path, changes, rotate, host, world=16):
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("Host C++ compiler unavailable; production helper contract NOT_RUN")
    source = Path(__file__).with_name("ep16_dw1_owner_contract.cpp")
    executable = tmp_path / "contract"
    base = BASE if world == 16 else {k.replace("EP16", "EP32"): v for k,v in BASE.items()}
    definitions = {**base, **changes}
    cmd = [compiler, "-std=c++17", "-O2", "-I", str(ROOT), str(source), "-o", str(executable),
           f"-DEXPECT_ROTATE={rotate}", f"-DEXPECT_HOST={host}",
           f"-DTEST_WORLD={world}", f"-DTEST_GATE=UseW8A8Ep{world}B7Tuning"]
    cmd += [f"-DDEEPEP_MEGAMOE_W8A8_{key}={value}" for key, value in definitions.items() if value is not None]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    subprocess.run([str(executable)], check=True, capture_output=True, text=True)


@pytest.mark.parametrize("changes,accepted", [
    ({}, True), ({"EP16_B7_UNPERMUTE": 1}, True),
    ({"EP16_B7_UNPERMUTE": 1, "EP16_B7_DW1_OWNER_ROTATE": 0}, True),
    ({"EP16_B7_UNPERMUTE": 1, "EP16_B7_TRANSPORT_MASK": 17}, False),
    ({"EP16_B7_UNPERMUTE": 1, "EP16_B7_DW1_OWNER_ROTATE": 0, "EP16_B7_TRANSPORT_MASK": 17}, False),
    ({"EP16_B7_UNPERMUTE": 2}, False), ({"EP16_B7_DW1_OWNER_ROTATE": 0}, True),
    ({"EP16_B7_DW1_OWNER_ROTATE": 2}, False), ({"EP16_B7": 0}, False),
    ({"EP16_B7_TRANSPORT_MASK": 17}, False), ({"INDEPENDENT_SCALE": 0}, False),
    ({"DATA_STAGES": 2}, False), ({"SCALE_K_BLOCKS": 8}, False),
    ({"WEIGHT_PREFETCH": 0}, False), ({"PIPELINED_UNPERMUTE": 1}, False),
    ({"WEIGHT_ORDER": 1}, False), ({"FORWARD_ORDER": 1}, False), ({"PERSISTENT_WGRAD": 1}, False),
])
def test_cmake_owner_policy(tmp_path, changes, accepted, world=16):
    cmake = shutil.which("cmake")
    if not cmake:
        pytest.skip("CMake unavailable; independent CMake policy contract NOT_RUN")
    source = (ROOT / "experiments/megamoe/CMakeLists.txt").read_text(encoding="utf-8")
    # Execute the actual self-contained option/validation/definition block,
    # before unrelated SDK/toolchain discovery, without cloning its policy.
    block = source.split("# Experimental candidates are fingerprinted", 1)[1].split(
        'option(DEEPEP_MEGAMOE_UDMA', 1)[0]
    script = tmp_path / "policy.cmake"
    script.write_text("# Experimental candidates are fingerprinted" + block +
                      '\nfile(WRITE "' + (tmp_path / "definitions.txt").as_posix() +
                      '" "${megamoe_definitions}")\n')
    base = BASE if world == 16 else {k.replace("EP16", "EP32"): v for k,v in BASE.items()}
    definitions = {**base, **changes}
    result = subprocess.run([cmake, *[f"-DDEEPEP_MEGAMOE_W8A8_{k}={v}" for k, v in definitions.items()],
                             "-P", str(script)], capture_output=True, text=True)
    assert (result.returncode == 0) == accepted, result.stdout + result.stderr
    if accepted:
        emitted = (tmp_path / "definitions.txt").read_text(encoding="utf-8")
        for name in (f"EP{world}_B7_DW1_OWNER_ROTATE", f"EP{world}_B7_UNPERMUTE"):
            assert "DEEPEP_MEGAMOE_W8A8_" + name + "=" + str(definitions[name]) in emitted


@pytest.mark.parametrize("option,value", [
    ("EP16_B7", 0), ("INDEPENDENT_SCALE", 0), ("DATA_STAGES", 2),
    ("SCALE_K_BLOCKS", 8), ("WEIGHT_PREFETCH", 0), ("PIPELINED_UNPERMUTE", 1),
    ("WEIGHT_ORDER", 1), ("FORWARD_ORDER", 1), ("PERSISTENT_WGRAD", 1),
])
def test_compiled_full8_owner_rejects_mixed_recipe(tmp_path, option, value):
    test_compiled_owner_contract(tmp_path, {"EP16_B7_UNPERMUTE": 1, option: value}, 0, 0)


@pytest.mark.parametrize("option,value", [
    ("EP16_B7", 0), ("INDEPENDENT_SCALE", 0), ("DATA_STAGES", 2),
    ("SCALE_K_BLOCKS", 8), ("WEIGHT_PREFETCH", 0), ("PIPELINED_UNPERMUTE", 1),
    ("WEIGHT_ORDER", 1), ("FORWARD_ORDER", 1), ("PERSISTENT_WGRAD", 1),
])
def test_cmake_full8_owner_rejects_mixed_recipe(tmp_path, option, value):
    test_cmake_owner_policy(tmp_path, {"EP16_B7_UNPERMUTE": 1, option: value}, False)


def test_cmake_full8_owner_baseline_image_has_no_opt_in_flags(tmp_path):
    cmake = shutil.which("cmake")
    if not cmake:
        pytest.skip("CMake unavailable; baseline-image isolation contract NOT_RUN")
    source = (ROOT / "experiments/megamoe/CMakeLists.txt").read_text(encoding="utf-8")
    block = source.split("set(baseline_device_flags ${megamoe_device_flags})", 1)[1].split(
        "set(megamoe_entries", 1)[0]
    script = tmp_path / "baseline.cmake"
    script.write_text("set(megamoe_device_flags -DKEEP_ME=1 "
                      "-DDEEPEP_MEGAMOE_W8A8_EP16_B7=1 "
                      "-DDEEPEP_MEGAMOE_W8A8_EP16_B7_TRANSPORT_MASK=22 "
                      "-DDEEPEP_MEGAMOE_W8A8_EP16_B7_DW1_OWNER_ROTATE=1 "
                      "-DDEEPEP_MEGAMOE_W8A8_EP16_B7_UNPERMUTE=1)\n"
                      "set(baseline_device_flags ${megamoe_device_flags})" + block +
                      '\nfile(WRITE "' + (tmp_path / "flags.txt").as_posix() +
                      '" "${baseline_device_flags}")\n')
    subprocess.run([cmake, "-P", str(script)], check=True, capture_output=True, text=True)
    flags = (tmp_path / "flags.txt").read_text(encoding="utf-8").split(";")
    assert "-DKEEP_ME=1" in flags
    for name in ("EP16_B7_DW1_OWNER_ROTATE", "EP16_B7_UNPERMUTE"):
        assert "-DDEEPEP_MEGAMOE_W8A8_" + name + "=0" in flags
        assert "-DDEEPEP_MEGAMOE_W8A8_" + name + "=1" not in flags
    assert not any("EP16_B7=1" in flag or "TRANSPORT_MASK=22" in flag for flag in flags)
