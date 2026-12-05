"""CPU schedule/arithmetic contract; does not execute C++ lowering or devices."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from check_ep16_unpermute_full8 import constants
from check_ep16_unpermute_primitives import expand, round_bf16


def projection(count):
    tasks, events = [], []
    def task(t, op):
        tasks.append(f"t{t}_{op}")
    def event(hardware, pub, wait, initial=0):
        events.append((hardware, initial, pub, wait))
    for h, wait in (("V_MTE2:0", "t0_load0"), ("V_MTE2:1", "t0_load4"),
                    ("MTE3_V:0", "t0_wait_output"), ("MTE3_V:1", "t1_wait_output")):
        unused = not count or (h == "MTE3_V:1" and count < 2)
        exit_task = {"V_MTE2:0":"exit_input0", "V_MTE2:1":"exit_input1",
                     "MTE3_V:0":"exit_output0", "MTE3_V:1":"exit_output1"}[h]
        event(h, None, exit_task if unused else wait, 1)
    if count:
        for k in range(4): task(0, f"load{k}")
        event("MTE2_V:0", "t0_load3", "t0_cast0")
    for t in range(count):
        p = f"t{t}_"
        for k in range(4, 8): task(t, f"load{k}")
        task(t, "wait_output")
        for k in range(4):
            task(t, f"cast{k}"); task(t, f"acc{k}")
        if t + 1 < count:
            for k in range(4): task(t + 1, f"load{k}")
        for k in range(4, 8):
            task(t, f"cast{k}"); task(t, f"acc{k}")
        for op in ("round_routes", "shared_load", "shared_cast_sum", "shared_cast_temp",
                   "shared_add", "round_shared", "store"): task(t, op)
        event("V_MTE2:0", p+"acc3", f"t{t+1}_load0" if t+1 < count else p+"shared_load")
        event("MTE2_V:1", p+"load7", p+"cast4")
        event("V_MTE2:1", p+"acc7", f"t{t+1}_load4" if t+1 < count else "exit_input1")
        event("MTE2_V:0", p+"shared_load", p+"shared_cast_sum")
        event(f"V_MTE3:{t%2}", p+"round_shared", p+"store")
        event(f"MTE3_V:{t%2}", p+"store",
              f"t{t+2}_wait_output" if t+2 < count else f"exit_output{t%2}")
        if t+1 == count: event("V_MTE2:0", p+"round_shared", "exit_input0")
    tasks += ["exit_input0", "exit_input1", "exit_output0", "exit_output1"]
    return tasks, events


def replay(count, start, *, alias_shared=False, premature_return=False, missing_drain=False):
    tasks, events = projection(count)
    if premature_return:
        # The first carry is still live. An early free token must conflict
        # with the next k3 publication, even when DMA completion is immediate.
        events.append(("V_MTE2:0", 0, "t0_round_shared", "exit_input0"))
    initial, pubs, waits = Counter(), defaultdict(list), defaultdict(list)
    for hardware, credit, pub, wait in events:
        initial[hardware] += credit
        if pub: pubs[pub].append(hardware)
        waits[wait].append(hardware)
    credits = initial.copy()
    rng = np.random.default_rng(20261204 + count + start)
    routes = rng.integers(0, 65536, (count, 8, 7168), dtype=np.uint16) & 0xBFFF
    shared = rng.integers(0, 65536, (count, 7168), dtype=np.uint16) & 0xBFFF
    if count:
        routes[0, :, :2] = 0
        routes[0, 0, :2] = [0x3F80, 0x4B80]
        routes[0, 1, :2] = [0x3B80, 0x3F80]
        routes[0, 2, 1] = 0xCB80
        shared[0, :2] = [0x3B80, 0]
    ub, sums, results, actual, loaded = {}, {}, {}, {}, []
    temp = None
    for name in tasks:
        if missing_drain and name == "exit_output1": continue
        for hardware in waits[name]:
            assert credits[hardware] == 1, (name, hardware, credits)
            credits[hardware] -= 1
        if not name.startswith("exit_"):
            token_text, op = name.split("_", 1)
            t, slot = int(token_text[1:]), int(token_text[1:]) % 2
            if op.startswith("load"):
                k = int(op[4:]); ub[k] = (t, k, routes[t, k].copy())
                loaded.append(((start+t)*8+k, t, k))
            elif op.startswith("cast"):
                k = int(op[4:]); owner, route, raw = ub[k]
                assert (owner, route) == (t, k), (name, owner, route)
                temp = expand(raw)
            elif op.startswith("acc"):
                k = int(op[3:])
                sums[slot] = temp.copy() if k == 0 else sums[slot] + temp
            elif op == "round_routes": results[slot] = round_bf16(sums[slot])
            elif op == "shared_load": ub[0 if alias_shared else 8] = (t, 8, shared[t].copy())
            elif op == "shared_cast_sum": sums[slot] = expand(results[slot])
            elif op == "shared_cast_temp":
                owner, route, raw = ub[0 if alias_shared else 8]
                assert (owner, route) == (t, 8)
                temp = expand(raw)
            elif op == "shared_add": sums[slot] = sums[slot] + temp
            elif op == "round_shared": results[slot] = round_bf16(sums[slot])
            elif op == "store": actual[t] = results[slot].copy()
        for hardware in pubs[name]:
            assert credits[hardware] == 0, (name, hardware, credits)
            credits[hardware] += 1
    assert not any(credits.values()), credits
    assert sorted(loaded) == [((start+t)*8+k, t, k) for t in range(count) for k in range(8)]
    assert set(actual) == set(range(count))
    for t in range(count):
        expected = expand(routes[t, 0])
        for k in range(1, 8):
            expected = (expected.astype(np.float64) + expand(routes[t, k]).astype(np.float64)).astype(np.float32)
        expected = round_bf16((expand(round_bf16(expected)).astype(np.float64) +
                              expand(shared[t]).astype(np.float64)).astype(np.float32))
        np.testing.assert_array_equal(actual[t], expected)
    if count:
        assert actual[0][0] == 0x3F80 and actual[0][1] == 0


def run(directory):
    path = directory / "shared9-lookahead-contract.json"
    model = json.loads(path.read_text(encoding="utf-8"))
    receipt = json.loads((directory / "check-results.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt["fixture"]["sha256"] == \
        "3420871153ad03ccdbe5c2eaaec1d8cfa1a8d00c3ce99ab73a38ce89bff6f7d8"
    assert receipt["result"] == "PASS_BOUNDED_PROJECTION_ONLY"
    assert receipt["checker_commit"] == "fddbb2217ca086111889aa86d98a31b4115d9e60"
    assert len(receipt["negatives"]) == 4 and all(v["status"] == "REJECTED" for v in receipt["negatives"].values())
    root = Path(__file__).resolve().parents[4]
    header = (root / "experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_w8a8_unpermute_layout.hpp").read_text(encoding="utf-8")
    full = constants(header, "W8A8UnpermuteFull8Layout")
    # The derived layout appends shared8; it must not shift any parent view.
    assert "struct W8A8UnpermuteLookaheadLayout : W8A8UnpermuteFull8Layout" in header
    assert "shared = W8A8UnpermuteFull8Layout::bytes;" in header
    assert "bytes = shared + bf16Bytes;" in header
    views = {f"input{k}": (k*full["bf16Bytes"], full["bf16Bytes"]) for k in range(8)}
    views["temp"] = (full["temp"], full["fp32Bytes"])
    for slot in range(2):
        views[f"sum{slot}"] = (full["sums"]+slot*full["fp32Bytes"], full["fp32Bytes"])
        views[f"output{slot}"] = (full["outputs"]+slot*full["bf16Bytes"], full["bf16Bytes"])
    views["shared8"] = (full["bytes"], full["bf16Bytes"])
    assert views == {v["id"]:(v["offset"],v["bytes"]) for v in model["buffers"][0]["views"]}
    assert full["bytes"]+full["bf16Bytes"] == model["buffers"][0]["bytes"] == 243712
    assert model["capacities"]["UB.AIV"]-243712 == 10240
    tasks, events = projection(3)
    assert tasks == [t["id"] for t in model["tasks"]] and len(tasks) == receipt["checked"]["tasks"] == 100
    observed = []
    for event in model["events"]:
        pub, wait = event["publishes"], event["waits"]
        assert len(pub) <= 1 and len(wait) == 1 and event["drain_tokens"] == 0
        assert all(op["tokens"] == 1 for op in pub+wait)
        observed.append((event["hardware_id"], event["initial_tokens"],
                         pub[0]["task"] if pub else None, wait[0]["task"]))
    assert Counter(events) == Counter(observed)
    cases = [(0,0), (1,0), (2,31), (3,255), (5,256), (65,4031), (127,17)]
    for count, start in cases: replay(count, start)
    for fault in ("alias_shared", "premature_return", "missing_drain"):
        try: replay(3, 255, **{fault:True})
        except AssertionError: pass
        else: raise AssertionError("negative not rejected: " + fault)
    print(f"PASS: 243712B/static headroom10240B; frozen100-task/{len(events)}-event trace; "
          f"{len(cases)} zero/single/multitoken and offset cases, ordered TopK8/BF16 oracle; "
          "three host negative mutations rejected. Lowering/device/MFU NOT_RUN; free UB UNKNOWN.")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
