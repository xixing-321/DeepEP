"""Bind declared UB intervals to the frozen three-token event projection.

This checks source constants and model data, not C++ lowering or hardware.
Pass the harness model/r06-constraints directory as the sole argument.
"""

import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys


def constants(text, name):
    body = text.split(f"struct {name} {{", 1)[1].split("};", 1)[0]
    result = {}
    for key, expression in re.findall(r"static constexpr uint32_t (\w+) = ([^;]+);", body):
        tree = ast.parse(expression, mode="eval")
        assert all(isinstance(n, (ast.Expression, ast.Constant, ast.Name, ast.Load,
                                  ast.BinOp, ast.Add, ast.Mult)) for n in ast.walk(tree))
        result[key] = eval(compile(tree, "<layout-expression>", "eval"), {"__builtins__": {}}, result)
    return result


def signature(hardware, initial, publisher, waiter):
    return (hardware, initial, publisher, waiter)


def run(directory):
    contract_path = directory / "full8-two-group-contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    receipt = json.loads((directory / "check-results.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(contract_path.read_bytes()).hexdigest() == receipt["fixture"]["sha256"]
    assert receipt["result"] == "PASS_BOUNDED_PROJECTION_ONLY"
    assert receipt["checked"]["tasks"] == len(contract["tasks"]) == 100
    assert all(v["status"] == "REJECTED" for v in receipt["negatives"].values())

    root = Path(__file__).resolve().parents[4]
    header = (root / "experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_w8a8_unpermute_layout.hpp").read_text(encoding="utf-8")
    old = constants(header, "W8A8UnpermuteLayout")
    full = constants(header, "W8A8UnpermuteFull8Layout")
    assert old["width"] == 8192 and old["bytes"] == 163840
    assert (full["width"], full["inputSlots"], full["routesPerGroup"], full["eventSlots"]) == (7168, 8, 4, 2)
    views = {f"input{k}": (k * full["bf16Bytes"], full["bf16Bytes"]) for k in range(8)}
    views["temp"] = (full["temp"], full["fp32Bytes"])
    for slot in range(2):
        views[f"sum{slot}"] = (full["sums"] + slot * full["fp32Bytes"], full["fp32Bytes"])
        views[f"output{slot}"] = (full["outputs"] + slot * full["bf16Bytes"], full["bf16Bytes"])
    buffer = contract["buffers"][0]
    assert views == {v["id"]: (v["offset"], v["bytes"]) for v in buffer["views"]}
    end = 0
    for start, size in sorted(views.values()):
        assert start == end and start % 32 == size % 32 == 0
        end = start + size
    assert end == full["bytes"] == buffer["bytes"] == 229376
    assert contract["capacities"]["UB.AIV"] - end == 24576

    expected = [signature("V_MTE2:0", 1, None, "t0_load0"),
                signature("V_MTE2:1", 1, None, "t0_load4"),
                signature("MTE3_V:0", 1, None, "t0_wait_output"),
                signature("MTE3_V:1", 1, None, "t1_wait_output")]
    for token in range(3):
        p = f"t{token}_"
        expected += [
            signature("MTE2_V:0", 0, p + "load3", p + "cast0"),
            signature("MTE2_V:1", 0, p + "load7", p + "cast4"),
            signature("V_MTE2:0", 0, p + "acc3", p + "shared_load"),
            signature("MTE2_V:0", 0, p + "shared_load", p + "shared_cast_sum"),
            signature(f"V_MTE3:{token % 2}", 0, p + "round_shared", p + "store"),
            signature("V_MTE2:0", 0, p + "round_shared", f"t{token+1}_load0" if token < 2 else "exit_input0"),
            signature("V_MTE2:1", 0, p + "acc7", f"t{token+1}_load4" if token < 2 else "exit_input1"),
            signature(f"MTE3_V:{token % 2}", 0, p + "store", "t2_wait_output" if token == 0 else f"exit_output{token % 2}"),
        ]
    actual = []
    for event in contract["events"]:
        pub, wait = event["publishes"], event["waits"]
        assert len(pub) <= 1 and len(wait) == 1 and event["drain_tokens"] == 0
        assert all(op["tokens"] == 1 for op in pub + wait)
        assert event["initial_tokens"] + len(pub) == len(wait)
        actual.append(signature(event["hardware_id"], event["initial_tokens"],
                                pub[0]["task"] if pub else None, wait[0]["task"]))
    assert Counter(actual) == Counter(expected)
    print("PASS: declared layout 229376B, static headroom 24576B; frozen 100-task/3-token "
          "projection, 28 event generations, group credits/shared input0/output wrap/exit drain. "
          "Lowering/device/MFU NOT_RUN; actual free UB UNKNOWN.")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
