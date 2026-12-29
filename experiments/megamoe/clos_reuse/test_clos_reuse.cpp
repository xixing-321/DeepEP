// Host-only regression. Define DEEPEP_CLOS_REAL_CONTEXT to use SHMEM's context types.
#include "clos_reuse.h"

#include <cassert>
#include <cstdio>
#include <map>
#include <set>
#include <string>

#ifdef DEEPEP_CLOS_REAL_CONTEXT
#include "dl_hcomm_def.h"
using SQ = shm::SqContext;
using CQ = shm::CqContext;
using Buffer = shm::RegedBufferEntity;
#else
struct Jfs {
    uint64_t sqVa, dbVa;
    uint32_t jfsID, sqDepth, wqeSize, tpID;
    uint8_t remoteEID[16];
};
struct Jfc {
    uint64_t scqVa, dbVa;
    uint32_t jfcID, cqDepth, cqeSize;
};
struct Rma {
    uint64_t addr, size;
    struct {
        struct {
            struct {
                uint32_t tokenId, tokenValue;
            } ub;
        } memInfo;
    } protectionInfo;
};
struct SQ {
    struct {
        Jfs ubJfs;
    } contextInfo;
};
struct CQ {
    struct {
        Jfc ubJfc;
    } contextInfo;
};
struct Buffer {
    struct {
        Rma rma;
    } bufferInfo;
};
#endif

namespace {
using namespace shm::transport::device::clos_reuse;

struct Route {
    unsigned net_type, local_eid_index, remote_eid_index, net_layer, port_count;
    std::string net_instance_id, plane_id;
};
struct Row {
    std::vector<Route> qp_routes;
    unsigned port_weighted_narrow_qps = 0;
};
using Routes = std::map<unsigned, Row>;

Routes MakeRoutes(unsigned ranks, unsigned rank)
{
    Routes rows;
    for (unsigned p = 0; p < ranks; ++p) {
        if (p == rank) continue;
        auto& row = rows[p];
        if (p / 8 == rank / 8) {
            row.qp_routes.assign(32, Route{0, p, rank, 0, 1, "mesh", "M"});
            continue;
        }
        row.port_weighted_narrow_qps = 8;
        for (unsigned q = 0; q < 32; ++q) {
            const bool n = q % 4 == 3;
            row.qp_routes.push_back({1, 32U + n, 64U + 2 * p + n, 1, n ? 2U : 6U, "pod", n ? "N" : "W"});
        }
    }
    return rows;
}

// Independent expected channel masks. Never seed the inputs from Keep() or TargetQp().
unsigned Mask(unsigned ranks, unsigned rank, unsigned peer)
{
    if (peer == rank) return 0;
    if (peer / 8 == rank / 8) return 0xffffffffU;
    const auto group = (rank % 8) ^ (peer % 8);
    if (ranks == 16) return 0xfU << (4 * (group ^ 2U));
    constexpr unsigned lanes[] = {0, 0x9, 0xa, 0xc};
    return lanes[(rank / 8) ^ (peer / 8)] << (4 * group);
}

struct Table {
    std::vector<SQ> sq;
    std::vector<CQ> cq;
    std::vector<Buffer> mem;
    std::vector<bool> valid;
    unsigned handles = 0;

    Table(unsigned ranks, unsigned rank, Mode mode) : sq(ranks * 32), cq(ranks * 32), mem(ranks * 32), valid(ranks * 32)
    {
        for (unsigned p = 0; p < ranks; ++p) {
            const unsigned mask = Mask(ranks, rank, p);
            assert(mask == Mask(ranks, p, rank));
            for (unsigned q = 0; q < 32; ++q) {
                const bool keep = (mask & (1U << q)) != 0;
                assert(Keep(ranks, rank, p, q) == keep);
                if (p == rank || (mode == Mode::Compose && !keep)) continue;
                const auto i = p * 32 + q;
                const bool cross = p / 8 != rank / 8;
                const auto local = (cross ? 32U : p) * 32 + q + 1;
                const auto target = (p + 1) * 8 + (cross ? 1 + (ranks == 16 ? q % 4 : unsigned(q % 4 == 3)) : 0);
                auto& s = sq[i].contextInfo.ubJfs;
                s.jfsID = local;
                s.sqVa = 10 * local;
                s.dbVa = 13 * local;
                s.sqDepth = 4096;
                s.wqeSize = 64;
                s.tpID = target * 17;
                for (unsigned b = 0; b < 16; ++b) s.remoteEID[b] = static_cast<uint8_t>(target + b);
                auto& c = cq[i].contextInfo.ubJfc;
                c.jfcID = local;
                c.scqVa = 53 * local;
                c.dbVa = 19 * local;
                c.cqDepth = 32768;
                c.cqeSize = 64;
                auto& m = mem[i].bufferInfo.rma;
                m.addr = (p + 1) * 4096;
                m.size = 4096;
                m.protectionInfo.memInfo.ub.tokenId = target * 23;
                m.protectionInfo.memInfo.ub.tokenValue = target * 31;
                valid[i] = true;
                ++handles;
            }
        }
    }

    bool Run(Mode mode, unsigned ranks, unsigned rank, Report& report)
    {
        return Prepare(mode, ranks, rank, handles, sq, cq, mem, valid, report);
    }
};

void TestRank(unsigned ranks, unsigned rank)
{
    assert(Compatible(MakeRoutes(ranks, rank), ranks, rank, 0U, 1U));
    Table full(ranks, rank, Mode::Check), reduced(ranks, rank, Mode::Compose);
    Report report;
    assert(full.Run(Mode::Check, ranks, rank, report));
    assert(report.handles == (ranks - 1) * 32 && !report.added && !report.localDiff && !report.targetDiff);
    const auto sources = reduced.valid;
    assert(reduced.Run(Mode::Compose, ranks, rank, report));
    assert(report.handles == (ranks == 16 ? 256U : 272U));
    assert(report.added == (ranks == 16 ? 224U : 720U));
    assert(reduced.valid == full.valid);
    std::set<unsigned> states;
    for (unsigned i = 0; i < full.valid.size(); ++i) {
        if (!full.valid[i]) continue;
        if (!sources[i]) {
            const auto peer = i / 32, q = i % 32;
            const auto target = TargetQp(ranks, rank, peer, q);
            assert(target < 32 && sources[peer * 32 + target]);
            assert((q % 4 == 3) == (target % 4 == 3));
        }
        assert(SameQueue(full.sq[i], reduced.sq[i], full.cq[i], reduced.cq[i]));
        assert(SameTarget(full.sq[i], reduced.sq[i], full.mem[i], reduced.mem[i]));
        states.insert(reduced.sq[i].contextInfo.ubJfs.jfsID);
    }
    assert(states.size() == 256 && states.size() == kStates);
    assert(!reduced.Run(Mode::Compose, ranks, rank, report));
}

void TestFailures(unsigned ranks)
{
    Report report;
    Table full(ranks, 0, Mode::Check);
    const unsigned i = 8 * 32 + 1;  // Not a retained channel at either scale.
    auto& eid = full.sq[i].contextInfo.ubJfs.remoteEID[15];
    auto& db = full.cq[i].contextInfo.ubJfc.dbVa;
    eid ^= 1;
    ++db;
    const auto oldEid = eid;
    const auto oldDb = db;
    const auto oldValid = full.valid;
    assert(full.Run(Mode::Check, ranks, 0, report));
    assert(report.localDiff == 1 && report.targetDiff == 1 && !report.added);
    assert(full.valid == oldValid && eid == oldEid && db == oldDb);

    Table missing(ranks, 0, Mode::Compose);
    ++missing.handles;
    assert(!missing.Run(Mode::Compose, ranks, 0, report));
    --missing.handles;
    missing.valid[8 * 32 + (ranks == 16 ? 8 : 0)] = false;
    missing.valid[i] = true;  // Same count, wrong sources.
    assert(!missing.Run(Mode::Compose, ranks, 0, report));

    auto routes = MakeRoutes(ranks, 0);
    routes[9].qp_routes[7].plane_id = "W";
    assert(!Compatible(routes, ranks, 0, 0U, 1U));
    routes = MakeRoutes(ranks, 0);
    routes[1].qp_routes.assign(32, Route{0, 32, 0, 0, 1, "mesh", "M"});
    assert(!Compatible(routes, ranks, 0, 0U, 1U));
}
}  // namespace

int main()
{
    using namespace shm::transport::device::clos_reuse;
    assert(Select(nullptr) == Mode::Off && Select("off") == Mode::Off);
    assert(Select("check") == Mode::Check && Select("compose") == Mode::Compose && Select("1") == Mode::Invalid);
    for (unsigned ranks : {16U, 32U}) {
        for (unsigned rank = 0; rank < ranks; ++rank) TestRank(ranks, rank);
        TestFailures(ranks);
    }

    // Rank 0 keeps QP 3 to peers 8, 16 and 24. Both SQ and CQ must be shared.
    Report report;
    Table split(32, 0, Mode::Compose);
    ++split.cq[16 * 32 + 3].contextInfo.ubJfc.dbVa;
    assert(!split.Run(Mode::Compose, 32, 0, report));
    --split.cq[16 * 32 + 3].contextInfo.ubJfc.dbVa;
    ++split.sq[24 * 32 + 3].contextInfo.ubJfs.sqVa;
    assert(!split.Run(Mode::Compose, 32, 0, report));
    std::puts("CLOS reuse CPU regression passed for all EP16 and EP32 ranks");
}
