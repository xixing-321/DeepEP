// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once
#include <cstdint>

#ifndef DEEPEP_MEGAMOE_W8A8_EP16_B7_DW1_OWNER_ROTATE
#define DEEPEP_MEGAMOE_W8A8_EP16_B7_DW1_OWNER_ROTATE 0
#endif

#ifndef DEEPEP_MEGAMOE_W8A8_EP32_B7_DW1_OWNER_ROTATE
#define DEEPEP_MEGAMOE_W8A8_EP32_B7_DW1_OWNER_ROTATE 0
#endif

#ifndef DEEPEP_MEGAMOE_W8A8_EP32_B7
#define DEEPEP_MEGAMOE_W8A8_EP32_B7 0
#endif
#ifndef DEEPEP_MEGAMOE_W8A8_EP32_B7_TRANSPORT_MASK
#define DEEPEP_MEGAMOE_W8A8_EP32_B7_TRANSPORT_MASK -1
#endif

#ifndef DEEPEP_MEGAMOE_W8A8_EP16_B7
#define DEEPEP_MEGAMOE_W8A8_EP16_B7 0
#endif
#ifndef DEEPEP_MEGAMOE_W8A8_EP16_B7_TRANSPORT_MASK
#define DEEPEP_MEGAMOE_W8A8_EP16_B7_TRANSPORT_MASK -1
#endif

namespace MegaMoeTrainW8A8 {
__aicore__ inline bool UseDw1OwnerRotation(uint32_t world, uint32_t tokens, uint32_t hidden, uint32_t ffn,
                                          uint32_t topk, uint32_t experts, uint32_t blocks)
{
#if ((DEEPEP_MEGAMOE_W8A8_EP16_B7_DW1_OWNER_ROTATE && DEEPEP_MEGAMOE_W8A8_EP16_B7 && \
      DEEPEP_MEGAMOE_W8A8_EP16_B7_TRANSPORT_MASK == 22) || \
     (DEEPEP_MEGAMOE_W8A8_EP32_B7_DW1_OWNER_ROTATE && DEEPEP_MEGAMOE_W8A8_EP32_B7 && \
      DEEPEP_MEGAMOE_W8A8_EP32_B7_TRANSPORT_MASK == 22)) && \
    DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE == 1 && DEEPEP_MEGAMOE_W8A8_DATA_STAGES == 3 && \
    DEEPEP_MEGAMOE_W8A8_SCALE_K_BLOCKS == 16 && DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH == 1 && \
    !DEEPEP_MEGAMOE_W8A8_PIPELINED_UNPERMUTE && !DEEPEP_MEGAMOE_W8A8_WEIGHT_ORDER && \
    !DEEPEP_MEGAMOE_W8A8_FORWARD_ORDER && !DEEPEP_MEGAMOE_W8A8_PERSISTENT_WGRAD
    return ((DEEPEP_MEGAMOE_W8A8_EP16_B7_DW1_OWNER_ROTATE && DEEPEP_MEGAMOE_W8A8_EP16_B7 &&
              DEEPEP_MEGAMOE_W8A8_EP16_B7_TRANSPORT_MASK == 22 && world == 16) ||
             (DEEPEP_MEGAMOE_W8A8_EP32_B7_DW1_OWNER_ROTATE && DEEPEP_MEGAMOE_W8A8_EP32_B7 &&
              DEEPEP_MEGAMOE_W8A8_EP32_B7_TRANSPORT_MASK == 22 && world == 32)) && tokens == 4096 && hidden == 7168 && ffn == 2560 &&
           topk == 8 && experts == 8 && blocks == 32;
#else
    return false;
#endif
}
// Only the starting residue changes. Tile coordinates, +blocks stride and K
// traversal stay with the original scheduler. The per-expert rotation moves
// the remainder's extra tile to a different group of physical Cube owners.
__aicore__ inline uint32_t Dw1OwnerResidue(uint32_t block, uint32_t blocks, uint32_t expert, uint32_t jobs)
{
    const uint32_t rotation = (expert * (jobs % blocks)) % blocks;
    return (block + blocks - rotation) % blocks;
}
}  // namespace MegaMoeTrainW8A8
