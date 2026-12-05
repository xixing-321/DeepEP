// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once
#include <cstdint>

#ifndef DEEPEP_MEGAMOE_W8A8_EP16_B7
#define DEEPEP_MEGAMOE_W8A8_EP16_B7 0
#endif
#ifndef DEEPEP_MEGAMOE_W8A8_EP16_B7_TRANSPORT_MASK
#define DEEPEP_MEGAMOE_W8A8_EP16_B7_TRANSPORT_MASK -1
#endif
#ifndef DEEPEP_MEGAMOE_W8A8_EP16_B7_DW1_OWNER_ROTATE
#define DEEPEP_MEGAMOE_W8A8_EP16_B7_DW1_OWNER_ROTATE 0
#endif

#ifndef DEEPEP_MEGAMOE_W8A8_EP16_B7_UNPERMUTE
#define DEEPEP_MEGAMOE_W8A8_EP16_B7_UNPERMUTE 0
#endif

#ifndef DEEPEP_MEGAMOE_W8A8_EP32_B7
#define DEEPEP_MEGAMOE_W8A8_EP32_B7 0
#endif
#ifndef DEEPEP_MEGAMOE_W8A8_EP32_B7_TRANSPORT_MASK
#define DEEPEP_MEGAMOE_W8A8_EP32_B7_TRANSPORT_MASK -1
#endif

#ifndef DEEPEP_MEGAMOE_W8A8_EP32_B7_DW1_OWNER_ROTATE
#define DEEPEP_MEGAMOE_W8A8_EP32_B7_DW1_OWNER_ROTATE 0
#endif
#ifndef DEEPEP_MEGAMOE_W8A8_EP32_B7_UNPERMUTE
#define DEEPEP_MEGAMOE_W8A8_EP32_B7_UNPERMUTE 0
#endif

namespace deepep::megamoe {
// Opt-in policies have a separate kernel image. Other shapes, transports,
// save modes and activation contracts always use the baseline image.
inline bool UseW8A8Tuning(uint32_t world, uint32_t tokens, uint32_t hidden, uint32_t ffn,
                         uint32_t topk, uint32_t experts, uint32_t transport, float limit,
                         bool shared_mx, bool saved_mx, bool replay_x, bool bf16_dispatch,
                         bool fp32_topk)
{
    return world == 8 && tokens == 4096 && hidden == 7168 && ffn == 2560 && topk == 8 &&
           experts == 8 && transport == 22 && limit == 10.0F && shared_mx && saved_mx &&
           replay_x && !bf16_dispatch && !fp32_topk;
}
// Preserve the original EP8 gate above. EP16 is a separately selected experiment.
inline bool UseW8A8Ep16B7Tuning(uint32_t world, uint32_t tokens, uint32_t hidden, uint32_t ffn,
                              uint32_t topk, uint32_t experts, uint32_t transport, float limit,
                              bool shared_mx, bool saved_mx, bool replay_x, bool bf16_dispatch,
                              bool fp32_topk)
{
#if DEEPEP_MEGAMOE_W8A8_EP16_B7 && DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE == 1 && \
    DEEPEP_MEGAMOE_W8A8_DATA_STAGES == 3 && DEEPEP_MEGAMOE_W8A8_SCALE_K_BLOCKS == 16 && \
    DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH == 1 && !DEEPEP_MEGAMOE_W8A8_PIPELINED_UNPERMUTE && \
    !DEEPEP_MEGAMOE_W8A8_WEIGHT_ORDER && !DEEPEP_MEGAMOE_W8A8_FORWARD_ORDER && \
    !DEEPEP_MEGAMOE_W8A8_PERSISTENT_WGRAD && \
    DEEPEP_MEGAMOE_W8A8_EP16_B7_TRANSPORT_MASK >= 0 && DEEPEP_MEGAMOE_W8A8_EP16_B7_TRANSPORT_MASK <= 31 && \
    ((!DEEPEP_MEGAMOE_W8A8_EP16_B7_DW1_OWNER_ROTATE && !DEEPEP_MEGAMOE_W8A8_EP16_B7_UNPERMUTE) || \
     DEEPEP_MEGAMOE_W8A8_EP16_B7_TRANSPORT_MASK == 22)
    return world == 16 && tokens == 4096 && hidden == 7168 && ffn == 2560 && topk == 8 &&
           experts == 8 && transport == DEEPEP_MEGAMOE_W8A8_EP16_B7_TRANSPORT_MASK &&
           limit == 10.0F && shared_mx && saved_mx && replay_x && !bf16_dispatch && !fp32_topk;
#else
    return false;
#endif
}

// Preserve the original EP8 gate above. EP32 is a separately selected experiment.
inline bool UseW8A8Ep32B7Tuning(uint32_t world, uint32_t tokens, uint32_t hidden, uint32_t ffn,
                              uint32_t topk, uint32_t experts, uint32_t transport, float limit,
                              bool shared_mx, bool saved_mx, bool replay_x, bool bf16_dispatch,
                              bool fp32_topk)
{
#if DEEPEP_MEGAMOE_W8A8_EP32_B7 == 1 && DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE == 1 && \
    DEEPEP_MEGAMOE_W8A8_DATA_STAGES == 3 && DEEPEP_MEGAMOE_W8A8_SCALE_K_BLOCKS == 16 && \
    DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH == 1 && !DEEPEP_MEGAMOE_W8A8_PIPELINED_UNPERMUTE && \
    !DEEPEP_MEGAMOE_W8A8_WEIGHT_ORDER && !DEEPEP_MEGAMOE_W8A8_FORWARD_ORDER && \
    !DEEPEP_MEGAMOE_W8A8_PERSISTENT_WGRAD && \
    DEEPEP_MEGAMOE_W8A8_EP32_B7_TRANSPORT_MASK >= 0 && DEEPEP_MEGAMOE_W8A8_EP32_B7_TRANSPORT_MASK <= 31 && \
    ((!DEEPEP_MEGAMOE_W8A8_EP32_B7_DW1_OWNER_ROTATE && !DEEPEP_MEGAMOE_W8A8_EP32_B7_UNPERMUTE) || \
     DEEPEP_MEGAMOE_W8A8_EP32_B7_TRANSPORT_MASK == 22)
    return world == 32 && tokens == 4096 && hidden == 7168 && ffn == 2560 && topk == 8 &&
           experts == 8 && transport == DEEPEP_MEGAMOE_W8A8_EP32_B7_TRANSPORT_MASK &&
           limit == 10.0F && shared_mx && saved_mx && replay_x && !bf16_dispatch && !fp32_topk;
#else
    return false;
#endif
}

inline bool UseW8A8TrainingTuning(uint32_t world, uint32_t tokens, uint32_t hidden, uint32_t ffn,
                                uint32_t topk, uint32_t experts, uint32_t transport, float limit,
                                bool shared_mx, bool saved_mx, bool replay_x, bool bf16_dispatch,
                                bool fp32_topk)
{
    return UseW8A8Tuning(world, tokens, hidden, ffn, topk, experts, transport, limit,
                        shared_mx, saved_mx, replay_x, bf16_dispatch, fp32_topk) ||
           UseW8A8Ep16B7Tuning(world, tokens, hidden, ffn, topk, experts, transport, limit,
                              shared_mx, saved_mx, replay_x, bf16_dispatch, fp32_topk) ||
           UseW8A8Ep32B7Tuning(world, tokens, hidden, ffn, topk, experts, transport, limit,
                              shared_mx, saved_mx, replay_x, bf16_dispatch, fp32_topk);
}
// Forward retains requested mask20. Backward canonicalizes its unused forward
// combine bit so both admission and the donor's whole-mask FIX gate see22.
// Backward transport bits2/3/4 remain exactly UDMA/MTE/UDMA.
inline uint32_t W8A8BackwardKernelTransport(uint32_t world, uint32_t transport)
{
    return world == 32 && transport == 20 ? 22 : transport;
}

inline bool UseW8A8BackwardTrainingTuning(uint32_t world, uint32_t tokens, uint32_t hidden, uint32_t ffn,
                                        uint32_t topk, uint32_t experts, uint32_t transport, float limit,
                                        bool shared_mx, bool saved_mx, bool replay_x, bool bf16_dispatch,
                                        bool fp32_topk)
{
    const uint32_t selector_transport = W8A8BackwardKernelTransport(world, transport);
    return UseW8A8TrainingTuning(world, tokens, hidden, ffn, topk, experts, selector_transport, limit,
                                 shared_mx, saved_mx, replay_x, bf16_dispatch, fp32_topk);
}
} // namespace deepep::megamoe
