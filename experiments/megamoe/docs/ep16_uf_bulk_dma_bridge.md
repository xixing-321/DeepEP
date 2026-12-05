# R09 bulk input DMA: source/host/model fusion bridge

Parent `4f1bddd46f5d8a3c51cb0edbd5da5f8265b3de2b`. This R09 candidate2
changes exactly two Full8 input-copy sites in one production file:9 added and
12 removed lines. Four route copies become one current-group copy; lookahead's
next-prefix copy is similarly fused. No two-pass or VF arithmetic change is
included. Root supplied the actual SDK evidence before implementation. This
preparation performs no native build, remote/device action, harness/CURRENT
change, PR or push.

For exact H7168/K8 BF16 full8 inputs, each group contains4 route rows. Old
copy k has UB byte offset k*14336, GM byte offset (token*8+k)*14336 and
length14336. For group g, the bulk copy has UB start g*57344, GM start
(token*8+g*4)*14336, length57344 bytes /28672 BF16 elements. Both new LocalTensors cover4*width elements. The next-token prefix uses g0 and token+1 only
when hasNext; the final assigned token never requests another prefix.

The four destination intervals are adjacent and disjoint; their union is the
one proposed span. Source and destination deltas match for every byte. All
four prior input readers retire before the unchanged group credit is consumed.
Visibility is required only after the unchanged group-ready completion, or
for carried prefixes after the unchanged joint shared MTE2_V0 wait. No V
consumer observes an intermediate route DMA. Thus fusion preserves the union
of writers and all last-reader/next-reader boundaries. GM bytes moved are
identical; no logical traffic-reduction claim or latency prediction is made.

The independently owned model at `model/r09-bulk-dma-constraints/` fuses each
four-node MTE2 group in the frozen R07 projection into one union writer and
remaps existing FIFO/event endpoints. The source-local host checker reuses
that model and its physical/lifetime negatives; it creates no duplicate model. No event, buffer, view, capacity, output operation, arithmetic or
ready/credit generation is added. It reuses frozen CannBot fddbb221 and its
four recorded dependency hashes. The refined R08 protocol is also reapplied
unchanged, including pending-expert boundary and helper-exit FIX closures.
This is a finite composition/fusion bridge, not source extraction, compiler
lowering, full global execution proof, measured overlap or an optimum claim.

A deliberate5-route future-prefix span would overwrite input4 while the
current token's group1 is still live. The byte oracle rejects its excessive
span. The independent frozen bulk model also rejects a one-block overrun into
live temp, plus short coverage, early prefix-credit return, shared alias and
missing exit drain. This negative is about the proposed input
lifetime, not speculative device failure or an unrelated API limit.

Unchanged implementation constraints: same flags/exact guards,
legacy two-input path,243712-byte full8+shared8 UB reservation, cache hints,
per-route vector arithmetic, BF16 rounding positions, shared readiness,
output/store handoff and final drains. SDK source admission is recorded below. Native
lowering, device bitwise/exits and performance remain NOT_RUN; expected
microseconds UNKNOWN.

## Actual SDK admission and immutable identity

`model/r09-bulk-dma-constraints/sdk-admission.json` independently records
PASS_SDK_SOURCE_API_COUNT_RANGE_REVIEW_ONLY and GO for this minimal source
change. Eight actual CANN9.2.0 headers match their root-captured provenance;
initial interface captures require CRLF-to-LF normalization, the other captures
match raw bytes. Their hashes and the SDK admission receipt hash are pinned in
`ep16_uf_bulk_dma_source_identity.json`; SDK headers are not copied into source.

The actual count overload calls DataCopyCheck, then DataCopyParams GM->UB.
GetC0Size=32 and GetC0Count(sizeof BF16)=32/2=16. Thus28672 elements encode
blockLen1792 in uint16, below checked65535; default blockCount1 is below4095,
and gaps are0. Actual3510 dispatch computes uint32 burstLength=1792*32=57344B
and uses the sizeof(T)==2 intrinsic branch, preserving the source cache mode.
Precise booleans: isDataCopyPad=false, isPad=true, left/right padding counts0.
No narrower field was found in this SDK chain. This establishes SDK source
API/count-range admission, not compiler lowering or instruction/device PASS.

The parent composition manifest is retained unchanged as history. Its source
identity test now allows only this explicitly pinned stage-file delta, whose
parent hash must equal the original402 component hash. The new delta manifest
also pins unchanged event/barrier sequence, legacy input/accumulation regions
and the complete shared/output/exit/wrapper tail. Layout, caller, backward,
owner helper, build and host gate remain their parent blobs.

## Host results and recovery

```text
python experiments/megamoe/tests/w8a8/check_ep16_uf_bulk_dma_bridge.py ../../../model/r07-lookahead-constraints
python experiments/megamoe/tests/w8a8/check_ep16_unpermute_lookahead.py ../../../model/r07-lookahead-constraints
python experiments/megamoe/tests/w8a8/check_ep16_unpermute_full8.py ../../../model/r06-constraints
python experiments/megamoe/tests/w8a8/check_ep16_unpermute_primitives.py
python -m pytest -q tests/runtime/test_build.py tests/runtime/test_ep16_dw1_owner.py tests/runtime/test_ep16_dw1_borrow_fix.py tests/runtime/test_ep16_lookahead_borrow_composition.py tests/runtime/test_ep16_uf_bulk_dma.py -k "w8a8_candidate or ep16 or weight_prefetch or borrow or r08 or expert_boundary or declared_contract" -rs
```

Result189 PASS,60 SKIP,99 deselected; skips are inherited C++/CMake cases
because local tools are absent. The byte/address oracle passes7 ranges and222
checks including current groups, carried prefixes, zero/single/final tokens
and token4095. A5-route byte span is rejected. Independently owned bulk models
pass82 tasks/24 events for lookahead and82/28 for Full8 non-lookahead;5 physical
and4 mapping negatives are rejected. Frozen R07 and refined R08 fixtures are
reapplied without rewriting them. Existing lookahead/full8/BF16 arithmetic
oracles are unchanged and PASS. `git diff --check` PASS.

Exact source needs root/model independent review before any build decision.
No benefit is inferred from API command count or parent timing. A larger DMA
may alter queueing/cache behavior; complete-kernel matched OFF measurement,
16-rank bitwise/stress and clean exits remain separate requirements. No third
R09 candidate is proposed by this artifact.
