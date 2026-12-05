"""EP32 admission, reusing the measured component's portable host contracts."""
import importlib.util
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


owner = load("test_ep16_dw1_owner")
borrow = load("test_ep16_dw1_borrow_fix")
build = load("test_build").build
BASE = {k.replace("EP16", "EP32"): v for k, v in owner.BASE.items()}
BASE["EP32_B7_UNPERMUTE"] = 1


@pytest.mark.parametrize("changes,rotate,host", [
    ({}, 1, 1), ({"EP32_B7_DW1_OWNER_ROTATE": 0}, 0, 1),
    ({"EP32_B7_UNPERMUTE": 0}, 1, 1), ({"EP32_B7": 0}, 0, 0),
    ({"EP32_B7_TRANSPORT_MASK": 16}, 0, 0), ({"EP32_B7_TRANSPORT_MASK": 17}, 0, 0),
    ({"DATA_STAGES": 2}, 0, 0), ({"INDEPENDENT_SCALE": 0}, 0, 0),
    ({"SCALE_K_BLOCKS": 8}, 0, 0), ({"WEIGHT_PREFETCH": 0}, 0, 0),
    ({"PIPELINED_UNPERMUTE": 1}, 0, 0), ({"WEIGHT_ORDER": 1}, 0, 0),
    ({"FORWARD_ORDER": 1}, 0, 0), ({"PERSISTENT_WGRAD": 1}, 0, 0),
])
def test_ep32_portable_owner_and_host_gate(tmp_path, changes, rotate, host):
    owner.test_compiled_owner_contract(tmp_path, {**BASE, **changes}, rotate, host, world=32)


@pytest.mark.parametrize("changes", [{}, {"EP32_B7_DW1_OWNER_ROTATE": 0},
                                    {"EP32_B7_TRANSPORT_MASK": 17}, {"DATA_STAGES": 2}])
def test_ep32_actual_borrow_methods(tmp_path, changes):
    result = borrow.run_actual_method_mock(tmp_path, changes, world=32)
    assert result.returncode == 0, result.stdout + result.stderr


def test_ep32_borrow_boundary_negative(tmp_path):
    result = borrow.run_actual_method_mock(tmp_path, {}, remove_boundary=True, world=32)
    assert result.returncode != 0
    assert "pendingExpert" in result.stderr or "pendingK" in result.stderr


@pytest.mark.parametrize("flag", ["EP32_B7_DW1_OWNER_ROTATE", "EP32_B7_UNPERMUTE"])
@pytest.mark.parametrize("mask", range(32))
def test_ep32_component_transport_policy(tmp_path, flag, mask):
    owner.test_cmake_owner_policy(tmp_path, {flag: 1, "EP32_B7_TRANSPORT_MASK": mask}, mask == 22, world=32)


@pytest.mark.parametrize("option,value", [
    ("EP32_B7", 0), ("EP32_B7_TRANSPORT_MASK", 16), ("EP32_B7_TRANSPORT_MASK", -1),
    ("INDEPENDENT_SCALE", 0), ("DATA_STAGES", 2), ("SCALE_K_BLOCKS", 8),
    ("WEIGHT_PREFETCH", 0), ("PIPELINED_UNPERMUTE", 1), ("WEIGHT_ORDER", 1),
    ("FORWARD_ORDER", 1), ("PERSISTENT_WGRAD", 1),
    ("EP32_B7_DW1_OWNER_ROTATE", 2), ("EP32_B7_UNPERMUTE", 2),
])
def test_ep32_build_policy_rejects_mixed_recipe(build, option, value):
    env = {"DEEPEP_NPU_ARCH": "Ascend950", **{"DEEPEP_MEGAMOE_W8A8_" + k: str(v)
            for k, v in {**BASE, option: value}.items()}}
    with pytest.raises(RuntimeError, match="EP32_B7|WEIGHT_PREFETCH"):
        build.build_configuration(env)


def test_ep32_build_policy_and_fingerprint(build):
    env = {"DEEPEP_NPU_ARCH": "Ascend950", **{"DEEPEP_MEGAMOE_W8A8_" + k: str(v) for k, v in BASE.items()}}
    with pytest.raises(RuntimeError, match="ASCEND_HOME_PATH"):
        build.build_configuration(env)
    keys = {build.build_cache_key({"megamoe": {"w8a8_tuning": {**BASE,
            "EP32_B7_DW1_OWNER_ROTATE": o, "EP32_B7_UNPERMUTE": u}}})
            for o, u in ((0, 0), (1, 0), (0, 1), (1, 1))}
    assert len(keys) == 4


def test_ep32_merge_preserves_upstream_optimizations():
    manifest = json.loads((ROOT / "experiments/megamoe/docs/ep32_merged_source_identity.json").read_text(encoding="utf-8"))
    for path, expected in manifest["upstream_unchanged_files"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected
    prefix = manifest["upstream_schedule_prefix"]
    source = (ROOT / prefix["path"]).read_bytes().split(prefix["before_marker"].encode())[0]
    assert hashlib.sha256(source).hexdigest() == prefix["sha256"]
