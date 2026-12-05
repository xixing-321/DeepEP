# EP32 merged candidate: upstream f016 + measured EP16 cb348 mechanisms

One source candidate on `perf/ep32-w8a8-merged`, descending from frozen EP32
`679be2a`, upstream `f016ea853bc5eebb5139773c6a91383d44454de8` (including
`58caf40`) and measured EP16 `cb348e4dec76823e2c04fc97274d0a07b0227e04`.
No frozen build evidence, harness control, CURRENT, remote state or device was
changed by this source preparation. EP16 historical FW88.0342/BW89.1947% is
motivation only; EP32 MFU and device correctness are NOT_RUN.

## Actual build recipe

All names below have prefix `DEEPEP_MEGAMOE_W8A8_`.

| Switch | Combined EP32 value | Meaning |
|---|---:|---|
| EP32_B7 | 1 | Independent default-off world32 host gate |
| EP32_B7_TRANSPORT_MASK | 22 | Exact measured-mechanism transport contract |
| EP32_B7_UNPERMUTE | 1 | Full8 four-route groups, bulk input DMA |
| EP32_B7_DW1_OWNER_ROTATE | 1 | Owner residue rotation, refined borrowed FIX deferral; also enables 32-Cube forward prefix lookahead |
| INDEPENDENT_SCALE | 1 | Separate data/SF ownership |
| DATA_STAGES | 3 | Three data stages |
| SCALE_K_BLOCKS | 16 | SF window of 16 K256 blocks |
| WEIGHT_PREFETCH | 1 | Forward first-weight/scale prefetch |
| PIPELINED_UNPERMUTE, WEIGHT_ORDER, FORWARD_ORDER, PERSISTENT_WGRAD | 0 | Existing required exclusions |
| EP16_B7, EP16_B7_UNPERMUTE, EP16_B7_DW1_OWNER_ROTATE | 0 | EP16 opt-ins remain separate |
| EP16_B7_TRANSPORT_MASK | -1 | No EP16 transport selected |

There is no extra bulk/lookahead flag. Exact source plus both EP32 component
flags selects the highest measured combination. Either component flag with
mask other than22 is rejected by Python and CMake configuration. B7 alone
retains the prior explicit0..31 mask option. Other runtime contracts fall back
to the baseline image. The host gate still requires M4096/H7168/F2560/TopK8/
E_local8, shared MX, saved MX, replay X, limit10, BF16 TopK and MX dispatch;
the unchanged callers additionally require maxTokens4096/capacity32768,
sharedF2560 and no shared recompute. Device full8 requires world32 plus its
own shape/shared/output/readiness guards. Owner rotation and prefix lookahead
require32 Cubes. EP8/EP16 dispatch remains independently gated.

## Preserved and composed mechanisms

| Mechanism | Source treatment |
|---|---|
| Upstream dY token quantization overlapping X replay | Upstream scheduler prefix retained byte for byte |
| Upstream shared dZ feature MXFP8 from already rounded BF16 UB | Entire upstream shared implementation retained byte for byte |
| Upstream BF16 routed dW1 tile256x256 | Both upstream BF16 files retained byte for byte |
| Upstream58caf dP product batch load | Entire upstream vector backward retained byte for byte |
| B7 data3/SF2/window16/weight prefetch | Existing policy retained |
| Full8 unpermute, shared dedicated ninth input, next-prefix lookahead | Exact cb348 stage/layout retained; caller gains separate world32 gate |
| Bulk current/future input DMA | Exact cb348 stage retained: four adjacent route rows per57344-byte copy |
| dW1 ownership and borrowed same-expert FIX batching | Exact arithmetic/job traversal and scheduler methods retained; helper gains separate strict world32 admission |

Per-tile K traversal, TopK accumulation order, routed then shared BF16 rounding,
shared readiness, saved formats, X replay inputs, public APIs and terminal
drains are unchanged. Rotation changes the physical Cube starting residue,
not the job-to-output mapping. Deferred borrowed FIX work still flushes at
expert transitions and helper exit. Full8/lookahead UB remains243712 bytes
(10240 static bytes below the declared253952-byte capacity); no extra allocation
is introduced by EP32 admission.

The merged source manifest pins upstream whole-file/prefix preservation and
the precise deltas from the immutable cb348 component record. Historical
manifests are retained. The composition test permits only these pinned new
deltas instead of relabeling the historical EP16 source hashes.

## Local validation and Linux continuation

PASS locally: all four existing pure Python checkers (BF16/TopK rounding,
Full8 layout/events, lookahead lifetime/rounding, bulk byte/frozen-model bridge),
139 executions of the actual Python build-policy block (128 component/mask
combinations and11 mixed recipes), Python syntax compilation, upstream
whole-file/prefix preservation and `git diff --check`.

The bulk checker retains7 ranges/222 address checks,82-task/24-event lookahead
and82/28 fallback models; its5 physical/4 mapping negatives are rejected.
The existing R07 and refined R08 frozen fixtures were reapplied unchanged.
These are bounded host/source checks and do not establish EP32 global device
behavior or overlap.

Pytest/build-module import, C++ and CMake execution are NOT_RUN locally:
pytest/setuptools and a host C++/CMake toolchain are absent. No dependency was
installed. Reuse the established Linux native venv and frozen EP16 model tree:

```bash
export DEEPEP_EP16_MODEL_ROOT=/absolute/path/to/ep16-w8a8-mfu90/model
python -m pytest -q tests/runtime/test_build.py tests/runtime/test_ep16_dw1_owner.py tests/runtime/test_ep16_dw1_borrow_fix.py tests/runtime/test_ep16_lookahead_borrow_composition.py tests/runtime/test_ep16_uf_bulk_dma.py tests/runtime/test_ep32_merged.py -k 'w8a8_candidate or ep16 or ep32 or weight_prefetch or borrow or r08 or expert_boundary or declared_contract' -rs
python experiments/megamoe/tests/w8a8/check_ep16_unpermute_primitives.py
python experiments/megamoe/tests/w8a8/check_ep16_unpermute_full8.py "$DEEPEP_EP16_MODEL_ROOT/r06-constraints"
python experiments/megamoe/tests/w8a8/check_ep16_unpermute_lookahead.py "$DEEPEP_EP16_MODEL_ROOT/r07-lookahead-constraints"
python experiments/megamoe/tests/w8a8/check_ep16_uf_bulk_dma_bridge.py "$DEEPEP_EP16_MODEL_ROOT/r07-lookahead-constraints"
```

The pytest owner/borrow tests compile the actual portable helper and extracted
production methods using the existing mocks, now parameterized by TEST_WORLD.
For direct owner-contract reproduction, from this checkout:

```bash
c++ -std=c++17 -O2 -I . tests/runtime/ep16_dw1_owner_contract.cpp -o /tmp/ep32-owner \
  -DTEST_WORLD=32 -DTEST_GATE=UseW8A8Ep32B7Tuning -DEXPECT_ROTATE=1 -DEXPECT_HOST=1 \
  -DDEEPEP_MEGAMOE_W8A8_EP32_B7=1 -DDEEPEP_MEGAMOE_W8A8_EP32_B7_TRANSPORT_MASK=22 \
  -DDEEPEP_MEGAMOE_W8A8_EP32_B7_UNPERMUTE=1 -DDEEPEP_MEGAMOE_W8A8_EP32_B7_DW1_OWNER_ROTATE=1 \
  -DDEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE=1 -DDEEPEP_MEGAMOE_W8A8_DATA_STAGES=3 \
  -DDEEPEP_MEGAMOE_W8A8_SCALE_K_BLOCKS=16 -DDEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH=1 \
  -DDEEPEP_MEGAMOE_W8A8_PIPELINED_UNPERMUTE=0 -DDEEPEP_MEGAMOE_W8A8_WEIGHT_ORDER=0 \
  -DDEEPEP_MEGAMOE_W8A8_FORWARD_ORDER=0 -DDEEPEP_MEGAMOE_W8A8_PERSISTENT_WGRAD=0
/tmp/ep32-owner
```

## Build/runner handoff and remaining evidence

Root must freeze this new commit and rebuild; the679be2a artifact is historical
and cannot represent this candidate. Use f016 as the matched baseline and the
recipe above for the candidate. Candidate build-info now has two additional
EP32 component switches; baseline f016 lacks EP fields and must retain its
original defaults. Native caches/source locks and loaded-library identities
must match the new source. The BF16 test, block_weights and benchmark recipe
files are unchanged from f016. Runtime transport screening can use the same
built candidate, with tuned selection only on22.

Native compile/lowering,32-rank bitwise/stress and clean exits, performance/MFU,
full-model correctness and training quality remain NOT_RUN. Actual free UB,
the lowered inherited internal MTE1_M event ID and EP32 performance effect are
UNKNOWN. A larger DMA can change queueing/cache behavior; EP16 timing cannot
be transferred to EP32. The shared event/lifecycle finite models are reused
only in their original bounded scope. TIMER_OFF is required for formal
performance because borrowed tile passive intervals do not include deferred
completion. Resume at the Linux host suite, then native build and the root's
authorized32p validation; this source subtask submits no device work.
