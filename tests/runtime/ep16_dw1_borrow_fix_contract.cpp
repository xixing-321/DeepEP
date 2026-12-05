// Host framework mocks execute three extracted production methods, not CANN.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <tuple>
#include <vector>
#define __aicore__
#define __gm__
#include "experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_dw1_owner.hpp"
using namespace MegaMoeTrainW8A8;
static uint32_t blocks = 32, block = 0, sets, waits, event7, pending, pendingExpert, pendingK;
static uint32_t blockedExpert = UINT32_MAX;
static int32_t stableReady = 0x7fffffff, notReady = 0;
static std::vector<size_t> fenceAt;
static uint64_t cycles;
static std::vector<int32_t> readiness;
static std::vector<uint32_t> polls, thresholds;
static std::vector<std::tuple<uint32_t,uint32_t,uint32_t>> writes;
uint32_t GetBlockNum() { return blocks; }
uint64_t GetSystemCycle() { return ++cycles; }
int32_t ReadGmByPassDCache(const int32_t* ptr) {
    if (ptr == &stableReady) return stableReady;
    if (ptr == &notReady) return 0;
    auto i = ptr - readiness.data();
    return polls[i]++ >= thresholds[i] ? 1 : 0;
}
enum class HardEvent { FIX_S };
template<HardEvent> void SetFlag(uint32_t id) { assert(id == 7 && event7 == 0); event7 = 1; ++sets; }
template<HardEvent> void WaitFlag(uint32_t id) {
    assert(id == 7 && event7 == 1); event7 = 0; pending = 0; ++waits;
    fenceAt.push_back(writes.size());
}
namespace Catlass {
struct GemmCoord {
    uint32_t x,y,z;
    GemmCoord(uint32_t a,uint32_t b,uint32_t c):x(a),y(b),z(c){}
    uint32_t m() const { return x; } uint32_t n() const { return y; }
};
struct MatrixCoord { MatrixCoord(uint32_t,uint32_t){} };
}
struct Scheduler {
    Scheduler(Catlass::GemmCoord,Catlass::MatrixCoord){}
    uint32_t GetCoreLoops() const { return 560; }
    Catlass::GemmCoord GetActualBlockShape(Catlass::GemmCoord) { return {256,256,0}; }
};
Catlass::GemmCoord WeightBlockCoord(Catlass::GemmCoord, uint32_t job) { return {job/28,job%28,0}; }
namespace MegaMoeTrainTimer { enum { AIC_BW_DW1 }; }
struct DummyTimer {};
struct MegaMoeTrainTimerPassiveScope { template<class... T> MegaMoeTrainTimerPassiveScope(T...){} };
struct Params { uint32_t e,k; };
struct MockGemm {
    void RunWeightTile(Params p,uint32_t job,bool) {
        // Conservative same-expert/fixed-K batching contract, not a CANN model.
        if (pending) assert(pendingExpert == p.e && pendingK == p.k);
        pendingExpert=p.e; pendingK=p.k;
        writes.emplace_back(p.e,job,p.k); ++pending;
    }
};
#ifndef TEST_WORLD
#define TEST_WORLD 16
#endif
struct Args {
    uint32_t world=TEST_WORLD,tokens=4096,hidden=7168,ffn=2560,topk=8,experts=8,udmaStages=22;
    bool transposeWeightGrad=false;
};
constexpr uint32_t D_WGRAD_READY=1, DZ_DONE=2, WGRAD_READY=3;
struct FusedTrain {
    Args a;
    DummyTimer* timer_=nullptr;
    MockGemm gemm;
    MockGemm* cubeGemm=&gemm;
    uint32_t dw1Expert_=0,dw1Job_=0,dw1GradReady_=0,dw1XReady_=0;
    std::vector<uint32_t> rows{0,512,0,768,0,65,4095,4096};
    uint32_t Rows(uint32_t e) { return e < rows.size() ? rows[e] : 0; }
    uint32_t VCores() { return blocks*2; }
    uint32_t DzStripes() { return 0; }
    int32_t* DzStripeReady(uint32_t,uint32_t) { return &stableReady; }
    uint32_t First(uint32_t e) {
        return UseDw1OwnerRotation(a.world,a.tokens,a.hidden,a.ffn,a.topk,a.experts,blocks) ?
            Dw1OwnerResidue(block,blocks,e,560) : block;
    }
    uint32_t FirstDw1Job(uint32_t e) { return First(e); }
    bool CanRunReadyDw1Tile();
    Params MakeDw1Params(uint32_t e,uint32_t k) { return {e,k}; }
    uint64_t FlagAddress(uint32_t section,uint32_t expert,uint32_t worker) {
        if (section != D_WGRAD_READY)
            return reinterpret_cast<uint64_t>(expert == blockedExpert ? &notReady : &stableReady);
        return reinterpret_cast<uint64_t>(readiness.data()+worker);
    }
    void RunReadyDw1Tile(bool deferFix=false);
    void WaitDw2InputsWithDw1(uint32_t);
};
#include "borrow_fix_methods.hpp"

void exercise(Args args,uint32_t budget,bool skipDw2) {
    sets=waits=event7=pending=0; writes.clear(); fenceAt.clear();
    readiness.assign(blocks,0); polls.assign(blocks,0); thresholds.assign(blocks,0);
    // Two worker waits exercise pending state across readiness producers.
    thresholds[0]=budget/2; thresholds[blocks-1]=budget-budget/2;
    FusedTrain f; f.a=args; f.dw1Job_=f.First(0);
    const bool eligible=args.udmaStages==22 && UseDw1OwnerRotation(args.world,args.tokens,args.hidden,
        args.ffn,args.topk,args.experts,blocks);
    f.WaitDw2InputsWithDw1(0);
    assert(pending == 0 && event7 == 0 && sets == waits);
    size_t expertRuns=0;
    std::vector<size_t> expectedFences;
    for(size_t i=0;i<writes.size();++i) {
        if (i == 0 || std::get<0>(writes[i]) != std::get<0>(writes[i-1])) {
            ++expertRuns;
            if (eligible && i) expectedFences.push_back(i);
        }
        if (!eligible) expectedFences.push_back(i+1);
    }
    if (eligible && !writes.empty()) expectedFences.push_back(writes.size());
    assert(sets == (eligible ? expertRuns : writes.size()));
    assert(fenceAt == expectedFences);
    // Both possible successors must see completed borrowed GM writes.
    if (!skipDw2) assert(pending == 0); // dW2, possibly RestoreStatus.
    assert(pending == 0); // dX follows even when dW2 is skipped.
    auto borrowed=writes;
    // Unchanged final suffix uses the cursor returned by the actual helper.
    for (;f.dw1Expert_ < f.a.experts;++f.dw1Expert_,f.dw1Job_=f.First(f.dw1Expert_)) {
        if (!f.Rows(f.dw1Expert_)) continue;
        for (;f.dw1Job_<560;f.dw1Job_+=blocks)
            writes.emplace_back(f.dw1Expert_,f.dw1Job_,(f.Rows(f.dw1Expert_)+63)/64*64);
    }
    std::vector<std::tuple<uint32_t,uint32_t,uint32_t>> expected;
    for(uint32_t e=0;e<f.a.experts;++e) if(f.Rows(e))
        for(uint32_t job=f.First(e);job<560;job+=blocks)
            expected.emplace_back(e,job,(f.Rows(e)+63)/64*64);
    assert(writes == expected); // Borrow prefix + final suffix, exact order and K.
    assert(std::equal(borrowed.begin(),borrowed.end(),expected.begin()));
    // A second scope must not inherit a pending bit or emit a zero-borrow fence.
    const auto previous=sets;
    std::fill(thresholds.begin(),thresholds.end(),0); std::fill(polls.begin(),polls.end(),0);
    f.WaitDw2InputsWithDw1(1);
    assert(sets == previous && pending == 0 && event7 == 0);
    // Future/direct callers using the default argument retain per-tile fencing.
    FusedTrain direct; direct.a=args; direct.dw1Expert_=1; direct.dw1Job_=direct.First(1);
    direct.RunReadyDw1Tile();
    assert(sets == previous+1 && pending == 0 && event7 == 0);
}
int main() {
    for (uint32_t count : {1U,7U,16U,32U,33U,64U}) {
        blocks=count;
        for (uint32_t mask=0;mask<32;++mask) for(bool skipped:{false,true})
            for(uint32_t budget:{0U,1U,3U,19U,2000U}) {
                Args a; a.udmaStages=mask; exercise(a,budget,skipped);
            }
    }
    blocks=32;
    // Zero borrowed tiles while actual readiness scans skip initial empty0.
    blockedExpert=1;
    for(bool skipped:{false,true}) exercise(Args{},3,skipped);
    // Advance across empty2 into unready expert3 while expert1 FIX is pending.
    // The final helper fence must retire expert1 even though no expert3 issues.
    blockedExpert=3;
    for(bool skipped:{false,true}) exercise(Args{},2000,skipped);
    blockedExpert=UINT32_MAX;
    for(uint32_t field=0;field<6;++field) {
        Args a;
        uint32_t* values[]={&a.world,&a.tokens,&a.hidden,&a.ffn,&a.topk,&a.experts};
        ++*values[field];
        for(bool skipped:{false,true}) exercise(a,3,skipped);
    }
}
