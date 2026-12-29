// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026
#pragma once

#include "catlass/gemm/block/block_swizzle.hpp"
#include "tensor_api/tensor.h"

namespace MegaMoeImpl::GmmKernel {
// Shared by W4A8 and generic GEMM. CATLASS returns tile indices; the existing Wave stages consume element offsets.
class BlockScheduler {
public:
    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t>;
    using BlockShape = ProblemShape;
    using BlockCoord = AscendC::Te::Coord<int64_t, int64_t, int64_t>;
    struct Params {
        AscendC::Te::Shape<int64_t, int64_t> tileShape;
    };
    CATLASS_DEVICE BlockScheduler(const ProblemShape& shape, const Params& params)
        : tileM_(AscendC::Std::get<0>(params.tileShape)),
          tileN_(AscendC::Std::get<1>(params.tileShape)),
          swizzle_(
              {static_cast<uint32_t>(AscendC::Std::get<0>(shape)), static_cast<uint32_t>(AscendC::Std::get<1>(shape)),
               static_cast<uint32_t>(AscendC::Std::get<2>(shape))},
              {tileM_, tileN_})
    {
    }
    CATLASS_DEVICE uint32_t GetTileNum() const
    {
        return swizzle_.GetCoreLoops();
    }
    CATLASS_DEVICE BlockCoord GetBlockCoord(uint32_t index)
    {
        const auto coord = swizzle_.GetBlockCoord(index);
        return {coord.m() * tileM_, coord.n() * tileN_, 0};
    }
    CATLASS_DEVICE BlockShape GetBlockShape(const BlockCoord& coord)
    {
        const auto shape =
            swizzle_.GetActualBlockShape({static_cast<uint32_t>(AscendC::Std::get<0>(coord)) / tileM_,
                                          static_cast<uint32_t>(AscendC::Std::get<1>(coord)) / tileN_, 0});
        return {shape.m(), shape.n(), shape.k()};
    }

private:
    uint32_t tileM_, tileN_;
    Catlass::Gemm::Block::GemmIdentityBlockSwizzle<3, 0> swizzle_;
};

// Zero-bloat GMM1 scheduler supporting optional N-major <3, 1> weight swizzle
// using the exact same swizzle_ state (no duplicate swizzle struct, zero GMM2 impact).
class Gmm1BlockScheduler {
public:
    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t>;
    using BlockShape = ProblemShape;
    using BlockCoord = AscendC::Te::Coord<int64_t, int64_t, int64_t>;
    struct Params {
        AscendC::Te::Shape<int64_t, int64_t> tileShape;
        bool nMajor = false;
    };
    CATLASS_DEVICE Gmm1BlockScheduler(const ProblemShape& shape, const Params& params)
        : tileM_(AscendC::Std::get<0>(params.tileShape)),
          tileN_(AscendC::Std::get<1>(params.tileShape)),
          nMajor_(params.nMajor),
          swizzle_(
              {static_cast<uint32_t>(AscendC::Std::get<0>(shape)), static_cast<uint32_t>(AscendC::Std::get<1>(shape)),
               static_cast<uint32_t>(AscendC::Std::get<2>(shape))},
              {tileM_, tileN_})
    {
    }
    CATLASS_DEVICE uint32_t GetTileNum() const
    {
        return swizzle_.GetCoreLoops();
    }
    CATLASS_DEVICE BlockCoord GetBlockCoord(uint32_t index)
    {
        if (!nMajor_) {
            const auto coord = swizzle_.GetBlockCoord(index);
            return {coord.m() * tileM_, coord.n() * tileN_, 0};
        }
        const uint32_t rows = swizzle_.loopsMN.row();
        const uint32_t cols = swizzle_.loopsMN.column();
        const uint32_t innerIdx = index % (rows * cols);
        constexpr uint32_t kSwz = 3U;
        const uint32_t tileBlockLoop = (cols + kSwz - 1U) / kSwz;
        const uint32_t tileBlockIdx = innerIdx / (kSwz * rows);
        const uint32_t inTileBlockIdx = innerIdx % (kSwz * rows);
        const uint32_t nCol = (tileBlockIdx == tileBlockLoop - 1U) ? (cols - kSwz * tileBlockIdx) : kSwz;
        uint32_t mIdx = inTileBlockIdx / nCol;
        const uint32_t nIdx = tileBlockIdx * kSwz + inTileBlockIdx % nCol;
        if (tileBlockIdx & 1U) {
            mIdx = rows - mIdx - 1U;
        }
        return {mIdx * tileM_, nIdx * tileN_, 0};
    }
    CATLASS_DEVICE BlockShape GetBlockShape(const BlockCoord& coord)
    {
        const auto shape =
            swizzle_.GetActualBlockShape({static_cast<uint32_t>(AscendC::Std::get<0>(coord)) / tileM_,
                                          static_cast<uint32_t>(AscendC::Std::get<1>(coord)) / tileN_, 0});
        return {shape.m(), shape.n(), shape.k()};
    }

private:
    uint32_t tileM_, tileN_;
    bool nMajor_;
    Catlass::Gemm::Block::GemmIdentityBlockSwizzle<3, 0> swizzle_;
};
}  // namespace MegaMoeImpl::GmmKernel
