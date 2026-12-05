# EP32 document forward + 778ff64 backward

[完整中文复现文档：固定源码、构建、四机启动、逐bit、原始trace与MFU复算](../../../docs/train-w8a8-notes/P1-EP32文档前向与778反向组合复现.md)

Forward donor: train-w8a8@f016ea853bc5eebb5139773c6a91383d44454de8,
P1-EP32 document blob 2ee9717f616d06f9464e308762275cf4890add56.
Backward donor: perf/ep32-w8a8-merged@778ff6467f781fdd41e54f76f10ddbf2706c1acf.

Runtime mask20 combines the document's forward MTE/MTE with the backward
donor's UDMA/MTE/UDMA. Forward uses the baseline image (data2, original
scale scheduling); backward uses the donor's tuned image (data3, independent
scale, window16, owner rotation and borrowed FIX scheduling). Build using the
unchanged 778ff64 EP32 mask22 compiled policy. This compiled mask describes
the donor tuned image. The requested Plan/forward mask is20; the backward
parameter is canonicalized to22, retaining the same backward transport bits.

The backward host parameter constructor normalizes world32/requested20 to
the donor's22. This preserves both host admission and the device whole-mask
`deferFix` gate, which would otherwise disable borrowed FIX batching for20.
Transport bits2/3/4 are identical between20 and22; forward remains MTE/MTE.
The original forward selector rejects20, so its baseline image is intentional.
The forward wave and unpermute headers are restored byte-for-byte from the
document donor. Backward device sources and shared implementation are unchanged
from778ff64; the identity manifest records their hashes. Public APIs, saved
formats, X replay, K/TopK order, clipping and BF16 rounding are unchanged.

The existing 778 full8 forward checkers describe a different configuration;
they are not claims about this document forward. The portable selector
contract verifies asymmetric image choice and negative shape/mode/transport
cases. Other shapes and modes retain the original gate behavior.

## EP32 device reproduction (2026-12-05)

Measured source: `0e43d83936c1eb87cc5f3594281e37ff4d828bda`.
Run: `ep32-doc-hybrid-mask20-r02`, four nodes with eight ranks each.
This publication adds results only; production files are identical to that
measured commit. Results do not describe later B7-forward candidates or the
current upstream head after integration.

| Direction | Kernel P50 (ms) | Kernel P95 (ms) | MFU | Event P50 (ms) |
|---|---:|---:|---:|---:|
| Forward | 5.693771500 | 5.738680250 | 82.50454870% | 6.306542635 |
| Backward | 10.510589750 | 10.707725250 | 89.38833294% | 11.587618828 |

Per rank: M4096/H7168/F2560, TopK8, eight routed experts plus **one shared
expert** (256 routed experts globally). Block32x32 MXFP8, Clipped SwiGLU10,
BF16 TopK scaling2.5, saved shared Gate/Up and backward X replay are retained.
Timer/detail OFF, warmup2/loops12 and independent Event12. Each call takes
the maximum of32 rank kernel durations, then the12 maxima yield P50/P95.
MFU uses864 TFLOP/s per rank and useful forward FLOPs
`6*4096*7168*2560*9`; backward FLOPs are twice that amount.

All32 ranks matched the f016 numerical reference for eight outputs
(Y/counts/dX/dP/dW1/dW2/shared dW1/shared dW2):256 digests equal. Each rank
recorded14 baseline-forward and14 tuned-backward calls, with12 measured
samples per direction and no unexpected image fallback. Actual source,
loaded host/device libraries and build policy were checked before/after;
four exits were0, ownership checks passed and all32 cards were released.
These are balanced-case, single-run results. Full route/boundary/reverse
regression, two-round formal ABBA, whole-model performance and training
quality remain **NOT_RUN**; neither direction reached90%.

[Portable results and raw per-rank samples](ep32_doc_forward_merged_backward_result.json)
include output digests, kernel/Event samples, max-rank statistics, native
hashes and the SHA256 of the immutable full evidence archive.

Build with the unchanged778 EP32 recipe (Timer/detail OFF, UDMA and launch
barrier ON): independent scale1, weight prefetch1, data stages3, scale K
blocks16, EP32_B7=1, compiled mask22, EP32 unpermute/owner flags1; pipeline,
weight/forward order, persistent wgrad and EP16 flags OFF. The actual forward
baseline image remains data2/original scale; the compiled tuned policy applies
to backward. Follow the P1 EP32 document setup with runtime mask20.
