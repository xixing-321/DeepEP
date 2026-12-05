"""Pin the source-only composition to exact measured component identities."""
from pathlib import Path
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[2]


def test_exact_forward_backward_component_identity_and_frozen_models():
    identity = json.loads((ROOT / "experiments/megamoe/docs/ep16_lookahead_borrow_fix_source_identity.json").read_text(encoding="utf-8"))
    forward = "402393edd6f96e72f6430e0c2c262bc5d7d60cb3"
    backward = "7ce4267b828f118e5f93c99610dec40d1814b8f8"
    assert identity["parent"] == identity["forward_component"] == forward
    assert identity["backward_component"] == backward
    assert len(identity["production_files"]) == 6
    counts = {forward:0, backward:0}
    # This descendant permits one explicitly pinned bulk-DMA source delta;
    # the original composition identity remains an immutable parent record.
    delta_file = ROOT / "experiments/megamoe/docs/ep16_uf_bulk_dma_source_identity.json"
    delta = json.loads(delta_file.read_text(encoding="utf-8")) if delta_file.exists() else None
    if delta:
        assert delta["parent"] == "4f1bddd46f5d8a3c51cb0edbd5da5f8265b3de2b"
        assert delta["production_delta"]["path"] == "experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_w8a8_unpermute_forward.hpp"
    merged_file = ROOT / "experiments/megamoe/docs/ep32_merged_source_identity.json"
    merged = json.loads(merged_file.read_text(encoding="utf-8")) if merged_file.exists() else None
    for path, expected in identity["production_files"].items():
        expected_hash = expected["sha256"]
        if delta and path == delta["production_delta"]["path"]:
            assert delta["production_delta"]["before_sha256"] == expected_hash
            assert delta["production_delta"]["before_git_blob"] == expected["git_blob"]
            expected_hash = delta["production_delta"]["after_sha256"]
        if merged and path in merged["adapted_component_files"]:
            adapted = merged["adapted_component_files"][path]
            assert adapted["cb348_sha256"] == expected_hash
            expected_hash = adapted["merged_sha256"]
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected_hash
        counts[expected["component_commit"]] += 1
        assert len(expected["git_blob"]) == 40
    assert counts == {forward:3, backward:3}
    for model, expected in identity["model_receipt_sha256"].items():
        receipt = Path(os.environ.get("DEEPEP_EP16_MODEL_ROOT", ROOT.parents[2] / "model")) / model / "check-results.json"
        assert hashlib.sha256(receipt.read_bytes()).hexdigest() == expected
    assert identity["combination_native"] == identity["combination_bitwise"] == "NOT_RUN"
    assert identity["combination_performance_MFU"] == "NOT_RUN"
