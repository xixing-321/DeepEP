"""Host lifecycle mocks and frozen-model identity, separate from device checks."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
BASE = {"EP16_B7":1,"EP16_B7_TRANSPORT_MASK":22,"EP16_B7_DW1_OWNER_ROTATE":1,
        "INDEPENDENT_SCALE":1,"DATA_STAGES":3,"SCALE_K_BLOCKS":16,"WEIGHT_PREFETCH":1,
        "PIPELINED_UNPERMUTE":0,"WEIGHT_ORDER":0,"FORWARD_ORDER":0,"PERSISTENT_WGRAD":0,
        "EP16_B7_UNPERMUTE":1}


def method(source, name, result="void"):
    text = source.split("__aicore__ inline " + result + " FusedTrain::" + name, 1)[1]
    return "inline " + result + " FusedTrain::" + name + text.split("\n__aicore__", 1)[0]


def run_actual_method_mock(tmp_path, changes, remove_boundary=False, world=16):
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("Host C++ compiler unavailable; production borrow-method lifecycle NOT_RUN")
    stage = ROOT / "experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_w8a8_schedule_backward.hpp"
    source = stage.read_text(encoding="utf-8")
    methods = (method(source, "CanRunReadyDw1Tile", "bool") + method(source, "RunReadyDw1Tile") +
               method(source, "WaitDw2InputsWithDw1"))
    if remove_boundary:
        begin = methods.index("if (pendingFix && pendingExpert != dw1Expert_)")
        end = methods.index("}", begin) + 1
        methods = methods[:begin] + methods[end:]
    (tmp_path / "borrow_fix_methods.hpp").write_text(methods)
    executable = tmp_path / "borrow_fix"
    cmd = [compiler,"-std=c++17","-O2","-I",str(ROOT),"-I",str(tmp_path),
           str(Path(__file__).with_name("ep16_dw1_borrow_fix_contract.cpp")),"-o",str(executable)]
    cmd += [f"-DTEST_WORLD={world}"]
    base = BASE if world == 16 else {k.replace("EP16", "EP32"): v for k,v in BASE.items()}
    cmd += [f"-DDEEPEP_MEGAMOE_W8A8_{k}={v}" for k,v in {**base,**changes}.items()]
    compiled = subprocess.run(cmd,capture_output=True,text=True)
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    return subprocess.run([str(executable)],capture_output=True,text=True)


@pytest.mark.parametrize("changes", [{}, {"EP16_B7_UNPERMUTE":0}, {"EP16_B7_DW1_OWNER_ROTATE":0},
                                    {"EP16_B7_TRANSPORT_MASK":17}, {"DATA_STAGES":2}])
def test_actual_borrow_methods_with_host_framework_mocks(tmp_path, changes):
    executed = run_actual_method_mock(tmp_path, changes)
    assert executed.returncode == 0, executed.stdout + executed.stderr


def test_actual_methods_reject_missing_boundary_under_declared_contract(tmp_path):
    # This enforces the conservative same-expert proof boundary. It does not
    # establish that a cross-expert hardware chain would fail numerically.
    executed = run_actual_method_mock(tmp_path, {}, remove_boundary=True)
    assert executed.returncode != 0
    assert "pendingExpert" in executed.stderr or "pendingK" in executed.stderr


def test_r08_frozen_model_identity_and_scope():
    directory = Path(os.environ.get("DEEPEP_EP16_MODEL_ROOT", ROOT.parents[2] / "model")) / "r08-borrow-fix-constraints"
    receipt = json.loads((directory / "check-results.json").read_text(encoding="utf-8"))
    assert receipt["decision"] == "GO_CONSERVATIVE_SOURCE_IMPLEMENTATION_ONLY"
    assert receipt["source_base"] == "de41cd217a389478f7e526a4b4f3d0505ea20d1c"
    assert receipt["checker_commit"] == "fddbb2217ca086111889aa86d98a31b4115d9e60"
    assert len(receipt["positive_cases"]) == 6
    for name, case in receipt["positive_cases"].items():
        fixture = directory / (name + "-contract.json")
        model = json.loads(fixture.read_text(encoding="utf-8"))
        assert hashlib.sha256(fixture.read_bytes()).hexdigest() == case["fixture"]["sha256"]
        assert case["status"] == "PASS" and len(model["tasks"]) == case["checked"]["tasks"]
        assert case["checked"]["reserved_bytes"]["L0C.AIC"] == 262144
    assert len(receipt["negatives"]) == 6
    assert all(v["status"] == "REJECTED" for v in receipt["negatives"].values())
    assert receipt["whole_handoff_pair_omission"]["status"] == "NOT_PROVEN_UNSAFE_IN_THIS_PROJECTION"
    assert "pendingExpert" in receipt["required_source_condition"]
    assert receipt["reviewed_83f_status"] == "NOT_DEVICE_ELIGIBLE_SCOPE_GAP_NO_DEVICE_RUN"
    assert receipt["added_ub_l1_bytes"] == 0
    assert receipt["lowering"] == receipt["runtime"] == receipt["bitwise"] == "NOT_RUN"

    for relative, expected in receipt["source_sha256"].items():
        if relative.startswith("catlass_gmm/"):
            unchanged = ROOT / "experiments/megamoe/csrc/kernels/mega_moe" / relative
            assert hashlib.sha256(unchanged.read_bytes()).hexdigest() == expected


def test_expert_boundary_source_order_and_preserved_terminal_closures():
    stage = ROOT / "experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_w8a8_schedule_backward.hpp"
    source = stage.read_text(encoding="utf-8")
    wait = method(source, "WaitDw2InputsWithDw1")
    ready = wait.index("if (CanRunReadyDw1Tile())")
    boundary = wait.index("if (pendingFix && pendingExpert != dw1Expert_)")
    issue = wait.index("RunReadyDw1Tile(deferFix)")
    record = wait.index("pendingExpert = dw1Expert_;", issue)
    exit_flush = wait.rindex("if (pendingFix)")
    assert ready < boundary < wait.index("pendingFix = false;", boundary) < issue < record < exit_flush
    advance = method(source, "CanRunReadyDw1Tile", "bool")
    assert "++dw1Expert_;" in advance and "dw1Job_ = FirstDw1Job(dw1Expert_);" in advance
    final = method(source, "ComputeWgrad")
    assert final.index("RunWeightTile") < final.index("SetFlag<HardEvent::FIX_S>(7)")
    assert final.index("WaitFlag<HardEvent::FIX_S>(7)") < final.index("PublishFlag(DW_DONE")
