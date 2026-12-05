"""Read-only byte/address and finite DMA-fusion checks; no production/device run."""
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
H, TOPK, ROUTES, BF16 = 7168, 8, 4, 2
ROW = H*BF16
GROUP = ROW*ROUTES


def old_copies(token, group):
    return [(k*ROW, (token*TOPK+k)*ROW, ROW) for k in range(group*ROUTES,(group+1)*ROUTES)]


def bulk_copy(token, group, routes=ROUTES):
    return group*GROUP, (token*TOPK+group*ROUTES)*ROW, routes*ROW


def equivalent(copies, bulk):
    dst, src, size = bulk
    assert size == GROUP and len(copies) == ROUTES
    cursor, payload = dst, bytearray()
    for old_dst, old_src, length in copies:
        assert old_dst == cursor and old_src-src == old_dst-dst and length == ROW
        payload += bytes((old_src+i)%251 for i in range(length))
        cursor += length
    assert cursor == dst+size
    assert payload == bytes((src+i)%251 for i in range(size))
    assert dst % 32 == src % 32 == size % 32 == 0


def address_oracle():
    cases = [(0,0),(0,1),(0,2),(63,3),(255,5),(4032,64),(4095,1)]
    checked = 0
    for start,count in cases:
        assert 0 <= start <= start+count <= 4096
        issued = []
        for item in range(count):
            token = start+item
            for group in (0,1):
                equivalent(old_copies(token,group),bulk_copy(token,group)); checked += 1
            if item == 0: issued.append((token,0))
            issued.append((token,1))
            if item+1 < count:
                equivalent(old_copies(token+1,0),bulk_copy(token+1,0)); checked += 1
                issued.append((token+1,0))
        assert Counter(issued) == Counter((token,group) for token in range(start,start+count) for group in (0,1))
        assert len(issued)*GROUP == count*TOPK*ROW
        assert all((token*TOPK+(group+1)*ROUTES)*ROW <= 4096*TOPK*ROW for token,group in issued)
    try: equivalent(old_copies(1,0),bulk_copy(1,0,routes=5))
    except AssertionError: pass
    else: raise AssertionError("overlong copy span accepted")
    return len(cases),checked


def run(directory):
    directory = directory.resolve()
    workspace = directory.parents[3]
    scripts = workspace/"outputs/ep8-w8a8-mfu90-20261202/cannbot-upstream/plugins-official/ops-perf-optimize/skills/ops-perf-optimize-workflow/scripts"
    expected = "fddbb2217ca086111889aa86d98a31b4115d9e60"
    assert subprocess.check_output(["git","-C",str(scripts.parents[4]),"rev-parse","HEAD"],text=True).strip() == expected
    r07 = json.loads((directory/"check-results.json").read_text(encoding="utf-8"))
    assert {n:hashlib.sha256((scripts/n).read_bytes()).hexdigest() for n in r07["checker_dependency_sha256"]} == r07["checker_dependency_sha256"]
    sys.path.insert(0,str(scripts))
    spec = importlib.util.spec_from_file_location("bulk_bridge_frozen_checker",scripts/"validate_schedule_contract.py")
    checker = importlib.util.module_from_spec(spec); spec.loader.exec_module(checker)
    r07_path = directory/"shared9-lookahead-contract.json"
    assert hashlib.sha256(r07_path.read_bytes()).hexdigest() == r07["fixture"]["sha256"]
    model = json.loads(r07_path.read_text(encoding="utf-8"))
    assert checker.check_model(model,{}) == r07["checked"]
    rejected = 0
    for path in directory.glob("negative-*.json"):
        try: checker.check_model(json.loads(path.read_text(encoding="utf-8")),{})
        except ValueError: rejected += 1
        else: raise AssertionError("frozen negative accepted: "+path.name)
    assert rejected == 4
    d09 = directory.parent/"r09-bulk-dma-constraints"
    r09 = json.loads((d09/"check-results.json").read_text(encoding="utf-8"))
    assert r09["source_parent"] == "4f1bddd46f5d8a3c51cb0edbd5da5f8265b3de2b"
    assert r09["checker_commit"] == expected and r09["checker_dependency_sha256"] == r07["checker_dependency_sha256"]
    fusion_path = Path(r09["fixture"]["path"])
    assert hashlib.sha256(fusion_path.read_bytes()).hexdigest() == r09["fixture"]["sha256"]
    fused = json.loads(fusion_path.read_text(encoding="utf-8"))
    checked = checker.check_model(fused,{})
    assert checked == r09["checked"] and checked["tasks"] == 82
    assert len(fused["events"]) == len(model["events"]) == 24
    assert checked["reserved_bytes"]["UB.AIV"] == 243712
    fallback = r09["full8_nonlookahead"]
    fallback_path = Path(fallback["fixture"]["path"])
    assert hashlib.sha256(fallback_path.read_bytes()).hexdigest() == fallback["fixture"]["sha256"]
    assert checker.check_model(json.loads(fallback_path.read_text(encoding="utf-8")),{}) == fallback["checked"]
    assert fallback["checked"]["tasks"] == 82 and fallback["events"] == 28
    sdk = json.loads((d09/"sdk-admission.json").read_text(encoding="utf-8"))
    assert sdk["decision"] == "GO_MINIMAL_SOURCE_IMPLEMENTATION_ONLY"
    rejected09 = 0
    for path in d09.glob("negative-*.json"):
        try: checker.check_model(json.loads(path.read_text(encoding="utf-8")),{})
        except ValueError: rejected09 += 1
        else: raise AssertionError("bulk negative accepted: "+path.name)
    assert rejected09 == len(r09["negatives"]) == 5
    assert len(r09["mapping_cases"]) == 7 and all(c["status"] == "PASS" for c in r09["mapping_cases"].values())
    assert len(r09["mapping_negatives"]) == 4 and all(c["status"] == "REJECTED" for c in r09["mapping_negatives"].values())
    d08 = directory.parent/"r08-borrow-fix-constraints"
    r08 = json.loads((d08/"check-results.json").read_text(encoding="utf-8"))
    assert r08["checker_commit"] == expected and r08["checker_dependency_sha256"] == r07["checker_dependency_sha256"]
    assert len(r08["positive_cases"]) == len(r08["negatives"]) == 6
    assert "pendingExpert" in r08["required_source_condition"]
    for case in r08["positive_cases"].values():
        path = Path(case["fixture"]["path"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == case["fixture"]["sha256"]
        assert checker.check_model(json.loads(path.read_text(encoding="utf-8")),{}) == case["checked"]
    rejected08 = 0
    for path in d08.glob("negative-*.json"):
        try: checker.check_model(json.loads(path.read_text(encoding="utf-8")),{})
        except ValueError: rejected08 += 1
        else: raise AssertionError("refined R08 negative accepted: "+path.name)
    assert rejected08 == 6
    checker.check_model(json.loads((d08/"whole-handoff-pair-omitted-contract.json").read_text(encoding="utf-8")),{})
    cases,addresses = address_oracle()
    print(json.dumps({"result":"PASS_BOUNDED_HOST_FUSION_ONLY","range_cases":cases,"address_byte_checks":addresses,
        "bulk_bf16_elements":4*H,"bulk_bytes":GROUP,"fused_tasks":checked["tasks"],"unchanged_events":24,"nonlookahead_tasks_events":[82,28],
        "frozen_bulk_negatives":"5physical/4mapping REJECTED","overlong_byte_span":"REJECTED",
        "r07":"1positive/4negative PASS","refined_r08":"6positive/6negative PASS",
        "SDK_calCount_limit":"PASS_SOURCE_API_COUNT_RANGE_REVIEW_ONLY","production_implementation":"NOT_CHECKED_BY_THIS_HOST_ORACLE","lowering_device_performance":"NOT_RUN"}))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
