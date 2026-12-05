# EP16 owner borrowed-DW1 scalar FIX deferral

This refinement is a child of `83f1dfaac36a16ac5495f602ed4fd94812714542`,
retaining the isolated `de41cd217a389478f7e526a4b4f3d0505ea20d1c` owner basis
on original905. No830b range, dP58caf, full8 or lookahead is included.
83f was not device-run and is NOT_DEVICE_ELIGIBLE_SCOPE_GAP_NO_DEVICE_RUN:
its pending scope could cross experts although the inherited final-DW1 chaining
proof fences per expert. Original receipts/review/fixtures are preserved under
`model/r08-borrow-fix-constraints/before-expert-boundary/`. This is a source
scope correction, not a numerical failure. Only the scheduler changes in this
child; the original two-file production scope remains isolated.
The `FullKGemm`, ActiveMmad, owner helper, build/host gates, final DW1 loop,
shared paths, readiness producers, numerical operations and allocations are
unchanged. There is no new variant or switch: use the existing
`DEEPEP_MEGAMOE_W8A8_EP16_B7_DW1_OWNER_ROTATE=1` with exact B7/mask22 flags
and distinguish the experiment by this candidate's exact source SHA.

## Conditional source go

Before the original implementation, and again before this boundary refinement,
the model author delivered
`model/r08-borrow-fix-constraints/check-results.json` with decision
GO_CONSERVATIVE_SOURCE_IMPLEMENTATION_ONLY under frozen CannBot
`fddbb2217ca086111889aa86d98a31b4115d9e60`. Six cases cover3/0 borrowed tiles,
dW2 execution/skipping and mixed expert1K512x2 -> skip empty2 -> expert3K768x2,
with initial empty0, followed by dX/final closure. Zero-borrow cases include
empty advancement without a pending handoff event. Whole-matrix dW2 includes
RestoreStatus and SF cursor reset. Six negatives reject missing handoff WAIT,
missing UNIT_FLAG physical L0C reuse, missing L1 last-reader credit, missing
terminal visibility closure, missing exit drain and removal of expert-boundary
closure under the declared same-expert proof premise. The last rejection does
not demonstrate that a cross-expert hardware chain would fail numerically.
Complete omission of the handoff Set+Wait is explicitly NOT_PROVEN_UNSAFE in
that bounded projection; the implementation conservatively retains the pair.

## Changed lifecycle

`RunReadyDw1Tile(bool deferFix=false)` retains its original per-tile FIX_S7
Set/Wait when false. The only caller, `WaitDw2InputsWithDw1`, requests deferral
only when runtime `a.udmaStages==22` and the unchanged `UseDw1OwnerRotation`
helper admits exact EP16/M4096/H7168/F2560/K8/E8/32Cube with the strict
compile-time B7/owner recipe. Baseline, EP8, unsupported dimensions/Cube counts,
other transport masks and future default-argument callers retain the fence.

The caller tracks a local pending bit and the last ISSUED expert across its
producer-readiness loops. After CanRunReadyDw1Tile succeeds, if the pending
expert differs from its now-current expert, emit a complete FIX_S7 Set/Wait and
clear pending BEFORE another RunReadyDw1Tile. Then issue the tile and record
its expert only when deferral is eligible. This preserves the original final
DW1 loop's per-expert closure while batching same-expert/fixed-K tiles.

Readiness may advance across empty/exhausted experts and then return false;
the pending expert must retain the last issued expert through that scan. It
is drained either before the next ready expert issues or at the helper exit.
After all workers are ready, the helper emits one full FIX_S7 Set/Wait if work
is still pending, then returns. Zero-borrow emits no event. The sole callsite
and return boundary cover dW2, skipped-dW2/dX, RestoreStatus and final paths.
No pending state survives that boundary or reaches DW_DONE.

`RunWeightTile`, its persistent FullKGemm object, natural ring progression,
UNIT_FLAG, per-tile K traversal, owner residue, advancing cursor, X/dZ readiness
reads and all existing dW2/dX/final/DW_DONE/exit fences are unchanged. The final
DW1 suffix already chains tile calls before its per-expert FIX_S7. No added
UB/L1/L0 storage, event ID, reset or terminal-fence deletion is introduced.

## Meaningful host checks

```text
python -m pytest -q tests/runtime/test_build.py tests/runtime/test_ep16_dw1_owner.py tests/runtime/test_ep16_dw1_borrow_fix.py -k "w8a8_candidate or ep16 or weight_prefetch or borrow or r08 or expert_boundary or declared_contract" -rs
```

Local result43 PASS,31 SKIP,99 deselected; `git diff --check` PASS.
The model identity check binds all six positive fixture hashes and verifies
unchanged Catlass resource/MMAD/GEMM/tuning source hashes. It preserves the
receipt's explicit distinction between missing WAIT and whole-pair omission.

Four positive C++ host variants extract the actual CanRunReadyDw1Tile,
RunReadyDw1Tile and WaitDw2InputsWithDw1 methods into framework mocks: exact recipe, owner off, mask17 and wrong data
stages. They cover all32 runtime masks;1/7/16/32/33/64 Cubes; unsupported shape
fields;0/1/3/19/all-owned borrowed prefixes over multiple readiness workers;
dW2 executed/skipped; second zero-borrow scope; default nondeferred calls;
initial/interspersed empty experts, K512/K768 transitions and K-padding tails.
An unready expert1 after empty0 tests zero-borrow cursor advancement; an unready
expert3 after expert1+empty2 tests helper-exit completion for a prior issued
expert even after the current cursor changed. Mocks require pending FIX to be
completed before changing expert/K, assert exact expert-run boundary/exit fence
locations and exactly-once ordered borrow-prefix plus final-suffix job/K mapping.
A fifth compiled mutation removes the complete boundary block and must fail
the conservative mock contract; this is not a hardware-failure prediction.
Source assertions pin successful-readiness -> boundary flush/clear -> issue ->
record ordering and retain the original final per-expert/DW_DONE closures.
Framework mocks do not establish CANN pipe/UNIT_FLAG or device semantics.
These5 variants and inherited13 C++/13 CMake cases are NOT_RUN locally because
the tools are unavailable; parent build-environment execution remains needed.

## Risks and next executor

Same-expert/fixed-K UNIT_FLAG/L1/L0/SF protection is inherited from de41, not
newly proved by scalar-fence deferral. Expert boundaries now retain a complete
FIX_S7 closure; no cross-expert asynchronous chaining premise is assumed. The source's existing uninitialized
`l0CEventList[0]` reference on UNIT_FLAG paths leaves the lowered MTE1_M event ID
UNKNOWN; this patch does not change it or fabricate explicit FIX_M credits.
The finite model uses K512 and does not replace complete K4096/tail coverage.
Global producer readiness, immutable input/cache premises and full hardware
DAG remain outside this bounded proof. Scalar issue/polling overlap may improve
or regress; expected microseconds UNKNOWN. Passive per-tile Timer intervals
now end before the deferred completion on eligible paths, so they cannot be
compared as completed-tile durations; formal TIMER_OFF evidence is required.

Root decides whether to build after R07 results. Native/lowering/device exits,
all-rank bitwise, stress, performance/MFU, whole-model correctness and training
quality are NOT_RUN. No remote/device job, harness/CURRENT edit, PR or push was
performed by this preparation task. Independent model-author source review is
required before handoff to that root decision.
