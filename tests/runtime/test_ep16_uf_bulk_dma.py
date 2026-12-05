"""Bulk DMA source/byte binding; no SDK execution or device correctness claim."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "experiments/megamoe/docs/ep16_uf_bulk_dma_source_identity.json"


def test_exact_bulk_extent_counts_and_preserved_legacy_protocol():
    identity = json.loads(DOC.read_text(encoding="utf-8"))
    source = (ROOT / identity["production_delta"]["path"]).read_text(encoding="utf-8")
    assert hashlib.sha256(source.encode()).hexdigest() == identity["production_delta"]["after_sha256"]
    assert source.count("Layout::routesPerGroup * width") == 2
    assert source.count("Layout::routesPerGroup * common.tokenHiddenDim") == 2
    assert "const uint32_t firstRoute = group * Layout::routesPerGroup;" in source
    assert "(uint64_t(token) * common.topK + firstRoute) * common.tokenHiddenDim" in source
    assert "uint64_t(token + 1U) * common.topK * common.tokenHiddenDim" in source
    protocol = "\n".join(line.strip() for line in source.splitlines() if any(x in line for x in
        ("SetFlag<","WaitFlag<","SyncFuncStatic<","PipeBarrier<")))
    regions = {"event_barrier_sequence":protocol,
        "legacy_two_input_load":source.split("        } else {\n            for (uint32_t k = 0; k < 2U;",1)[1].split("        WaitFlag<HardEvent::MTE3_V>(outId);",1)[0],
        "legacy_accumulation":source.split("        } else {\n            for (uint32_t k = 0; k < common.topK;",1)[1].split("        Cast(result, sum, RoundMode::CAST_RINT",1)[0],
        "shared_output_exit_wrapper":source.split("        Cast(result, sum, RoundMode::CAST_RINT",1)[1]}
    assert {k:hashlib.sha256(v.encode()).hexdigest() for k,v in regions.items()} == identity["preserved_regions_sha256"]


def test_sdk_descriptor_admission_is_source_only_and_pinned():
    identity = json.loads(DOC.read_text(encoding="utf-8"))
    directory = Path(os.environ.get("DEEPEP_EP16_MODEL_ROOT", ROOT.parents[2] / "model")) / "r09-bulk-dma-constraints"
    path = directory / "sdk-admission.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == identity["sdk_admission_sha256"]
    sdk = json.loads(path.read_text(encoding="utf-8"))
    assert sdk["decision"] == "GO_MINIMAL_SOURCE_IMPLEMENTATION_ONLY"
    c = sdk["count_chain"]
    assert c["copy_elements"] == 4*7168 == 28672
    assert c["copy_bytes"] == c["copy_elements"]*2 == 57344
    assert c["get_c0_count"] == 32//2 == 16
    assert c["block_len"] == 28672//16 == 1792 <= c["documented_check_block_len_max"] == 65535
    assert c["block_count"] == 1 <= c["documented_check_block_count_max"] == 4095
    assert c["intrinsic_burst_length_bytes"] == c["block_len"]*32 == 57344
    assert c["src_gap"] == c["dst_gap"] == c["left_padding_count"] == c["right_padding_count"] == 0
    assert not c["isDataCopyPad"] and c["isPad"]
    assert len(sdk["verified_sdk_files"]) == 8 and all(f["status"] == "MATCH" for f in sdk["verified_sdk_files"])
    assert identity["native_lowering"] == identity["device_bitwise"] == identity["performance_MFU"] == "NOT_RUN"


def test_old_four_copies_and_bulk_byte_addresses():
    path = ROOT / "experiments/megamoe/tests/w8a8/check_ep16_uf_bulk_dma_bridge.py"
    spec = importlib.util.spec_from_file_location("bulk_byte_oracle", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.address_oracle() == (7,222)
