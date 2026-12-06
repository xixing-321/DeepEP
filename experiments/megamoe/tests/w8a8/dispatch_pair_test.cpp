// Host-only deterministic fixture for the extracted production loop.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <tuple>
#include <vector>
#include "csrc/kernels/common/mega_moe_wave_math.hpp"
#define __aicore__
#define __gm__
using namespace MegaMoeImpl;
constexpr bool TopkWeightsPrefetch = true;
constexpr int CombineQuantMode = 0, COMBINE_NO_QUANT = 0;
using ActivationType = uint8_t;
using QuantScaleOutType = uint8_t;
constexpr uint32_t GMM1_TILE_M = 256, INT_CACHELINE = 16;
struct Pos { uint32_t expertIdx = 0, tokenIndexInExpert = 0, globalTokenIndex = 0; };
struct Range { Pos begin, end; };
struct Timer { void SetWave(uint32_t) {} };
struct MegaMoeTrainTimer { enum { AIV_DISPATCH }; };
struct MegaMoeTrainTimerPassiveScope {
    template<class... T> MegaMoeTrainTimerPassiveScope(T...) {}
};
struct Tiling { uint32_t bs=4096, hiddenDim=5120, topK=8, udmaStages=12, maxOutputSize=32768; };
struct Workspace { int32_t* scratchReleased=nullptr; void* savedRoutesPtr=reinterpret_cast<void*>(1); };
struct Params { Tiling* tilingData; Workspace workspaceInfo; };
struct Shared { struct { uint64_t data=1; } mxW2; };
struct Job { uint32_t totalJobs=32; };
struct Config { Job blockJob; };
void WaitUntilGmFlagAtLeast(int32_t*, int32_t) { assert(false && "slots must be zero in this fixture"); }

bool gate(Tiling& tiling, uint32_t worldSize_=64, uint32_t slots=0, bool shared=true,
          bool saved=true, uint32_t blockNum_=32, uint32_t mGroupsPerWave_=7) {
    uint32_t k_=7168, moeExpertPerRank_=8;
    Shared value; Shared* shared_ = shared ? &value : nullptr;
    Params params_{&tiling};
    if (!saved) params_.workspaceInfo.savedRoutesPtr=nullptr;
#include "guard.inc"
    return pairDispatch;
}

struct Fixture {
    std::vector<uint32_t> counts;
    uint32_t owner, mode, dispatchCalls=0, sends=0, drainedGroups=0, currentWave=0;
    std::vector<uint32_t> waveGroups, sentGroups;
    std::vector<std::tuple<uint32_t,uint32_t,uint32_t>> ranges;
    std::vector<uint32_t> rows;
    std::vector<char> actions;
    uint32_t producedWaves=0, sentWaves=0;
    explicit Fixture(std::vector<uint32_t> c, uint32_t o, uint32_t m):counts(c),owner(o),mode(m) {}
    Range plan(Pos p) {
        Range r{p,p}; uint32_t groups=0;
        while (r.end.expertIdx < counts.size() && groups < 7) {
            auto remaining=counts[r.end.expertIdx]-r.end.tokenIndexInExpert;
            if (!remaining) { ++r.end.expertIdx; r.end.tokenIndexInExpert=0; continue; }
            auto n=std::min(remaining,(7-groups)*256U);
            r.end.tokenIndexInExpert+=n; r.end.globalTokenIndex+=n; groups+=(n+255)/256;
            if (r.end.tokenIndexInExpert==counts[r.end.expertIdx]) {
                ++r.end.expertIdx; r.end.tokenIndexInExpert=0;
            }
        }
        waveGroups.push_back(groups); sentGroups.push_back(0);
        return r;
    }
    bool dispatch(const Range& r,uint32_t offset,uint32_t limit) {
        ++dispatchCalls; actions.push_back('D');
        const auto owned=GetRotatedBalancedTokenRange(r.end.globalTokenIndex-r.begin.globalTokenIndex,
                                                     owner,32,r.begin.globalTokenIndex);
        const auto n=offset>=owned.count ? 0U : std::min(limit,owned.count-offset);
        ranges.emplace_back(currentWave,offset,n);
        for(uint32_t i=0;i<n;++i) rows.push_back(r.begin.globalTokenIndex+owned.start+offset+i);
        // Production call has drained its payload/metadata before yielding.
        return offset+n<owned.count;
    }
    bool send(bool blocking) {
        assert(sentWaves<producedWaves);
        actions.push_back(blocking?'F':'C'); ++sends;
        // Immediate-ready, alternating-ready, delayed-ready, final-only.
        bool ready=mode==0 || (mode==1 && dispatchCalls%3==0) || (mode==2 && currentWave>=sentWaves+2);
        if(!blocking && !ready) return false;
        auto& done=sentGroups[sentWaves]; auto remaining=waveGroups[sentWaves]-done;
        auto n=blocking?remaining:std::min(remaining,2U);
        done+=n; if(blocking) drainedGroups+=n;
        if(done==waveGroups[sentWaves]) { ++sentWaves; return true; }
        return false;
    }
};
Fixture* active;
template<class A,class B,uint32_t M,bool P,bool Q>
bool DispatchTokenRange(int,int,Job,int,Params,int,int,const Range& r,uint32_t off,uint32_t lim) {
    return active->dispatch(r,off,lim);
}

Fixture run(bool candidate,bool pairDispatch,std::vector<uint32_t> counts,uint32_t owner,uint32_t mode) {
    Fixture f(counts,owner,mode); active=&f;
    uint32_t slots=0,moeExpertPerRank_=counts.size();
    auto& producedWaves=f.producedWaves; auto& sentWaves=f.sentWaves;
    Pos produced{}; Tiling tiling; Params params_{&tiling}; Config gmmExecutionConfig_;
    Timer* trainingTimer_=nullptr;
    int tokenDispatchConfig_=0,commonConfig_=0,syncWorkspaceLayout_=0,g_winRankAddr_=0,tokenDispatchScratch_=0;
    auto PlanWave=[&](Pos p){return f.plan(p);};
    auto BindWaveScratch=[&](uint32_t w,uint32_t){f.currentWave=w;};
    auto send=[&](bool blocking){return f.send(blocking);};
    if(candidate) {
#include "loop.inc"
    } else {
        // Frozen baseline oracle: immediate service after each non-final turn.
        while(produced.expertIdx<moeExpertPerRank_) {
            auto range=PlanWave(produced); BindWaveScratch(producedWaves,produced.globalTokenIndex);
            for(uint32_t offset=0;;offset+=16) {
                if(!f.dispatch(range,offset,16)) break;
                if(sentWaves<producedWaves) send(false);
            }
            produced=range.end; ++producedWaves;
            if(sentWaves<producedWaves) send(false);
        }
        while(sentWaves<producedWaves) send(true);
    }
    assert(sentWaves==producedWaves && f.sentGroups==f.waveGroups);
    assert(f.sends<=f.dispatchCalls*2+f.waveGroups.size()); // no retry spin
    return f;
}

int main() {
    Tiling t;
    assert(gate(t)==bool(DEEPEP_MEGAMOE_W8A8_DISPATCH_PAIR));
    assert(!gate(t,32) && !gate(t,64,3) && !gate(t,64,0,false) && !gate(t,64,0,true,false));
    assert(!gate(t,64,0,true,true,24) && !gate(t,64,0,true,true,32,8));
    for(auto member:{&Tiling::bs,&Tiling::hiddenDim,&Tiling::topK,&Tiling::udmaStages,&Tiling::maxOutputSize}) {
        auto old=t.*member; t.*member=old+1; assert(!gate(t)); t.*member=old;
    }
    std::vector<std::vector<uint32_t>> cases={std::vector<uint32_t>(8,4096),{0,1,255,0,257,1025,0,4095},
        {0,0,0,0,0,0,0,0},{1},{256},{1792},{1793},{4096,0,1,8191}};
    for(const auto& counts:cases) for(uint32_t mode=0;mode<4;++mode) {
        std::vector<uint32_t> coverage(std::accumulate(counts.begin(),counts.end(),0U));
        for(uint32_t owner=0;owner<32;++owner) {
            auto base=run(false,false,counts,owner,mode);
            auto off=run(true,false,counts,owner,mode);
            auto on=run(true,true,counts,owner,mode);
            assert(off.actions==base.actions && off.ranges==base.ranges && off.rows==base.rows);
            assert(on.ranges==base.ranges && on.rows==base.rows && on.waveGroups==base.waveGroups);
            for(auto row:on.rows) ++coverage.at(row);
        }
        for(auto n:coverage) assert(n==1);
    }
    // Under no-ready conditions each opportunity is consumed exactly once.
    auto a=run(false,false,std::vector<uint32_t>(8,4096),0,3);
    auto b=run(true,true,std::vector<uint32_t>(8,4096),0,3);
    assert(a.dispatchCalls==73 && b.dispatchCalls==73);
    assert(std::count(a.actions.begin(),a.actions.end(),'C')==70);
    assert(std::count(b.actions.begin(),b.actions.end(),'C')==70);
    assert(a.drainedGroups==128 && b.drainedGroups==128);
    const char pairedPattern[]="DDCC";
    assert(std::search(b.actions.begin(),b.actions.end(),pairedPattern,pairedPattern+4)!=b.actions.end());
    std::cout<<"PASS dispatch pair: production loop, gates, coverage, delayed readiness and drains\n";
}
