// Optional Host-side CLOS channel reuse for the pinned SHMEM transport.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace shm::transport::device::clos_reuse {
enum class Mode : uint32_t { Off, Check, Compose, Invalid };
constexpr uint32_t kQps = 32;
constexpr uint32_t kBoard = 8;
constexpr uint32_t kStates = (kBoard - 1) * kQps + kQps;

inline Mode Select(const char* value)
{
    if (!value || std::strcmp(value, "off") == 0) return Mode::Off;
    if (std::strcmp(value, "check") == 0) return Mode::Check;
    if (std::strcmp(value, "compose") == 0) return Mode::Compose;
    return Mode::Invalid;
}

constexpr bool Cross(uint32_t rank, uint32_t peer)
{
    return rank / kBoard != peer / kBoard;
}

constexpr bool Narrow(uint32_t qp)
{
    return qp % 4 == 3;
}

// Both endpoints calculate the same pair. In EP16 each of the four positions
// retains its own target. In EP32 all three wide positions use one target.
constexpr uint32_t TargetQp(uint32_t ranks, uint32_t rank, uint32_t peer, uint32_t qp)
{
    const auto delta = rank ^ peer;
    const auto slot = delta % kBoard;
    if (ranks == 16) return 4 * (slot ^ 2U) + qp % 4;
    return 4 * slot + (Narrow(qp) ? 3 : delta / kBoard - 1);
}

constexpr bool Keep(uint32_t ranks, uint32_t rank, uint32_t peer, uint32_t qp)
{
    return peer != rank && (!Cross(rank, peer) || qp == TargetQp(ranks, rank, peer, qp));
}

// Use the actual routes selected by SHMEM. Reject unsupported layouts before
// any channel is created. Distinct Mesh EIDs must never supply CLOS queues.
template <class Routes, class Net>
bool Compatible(const Routes& routes, uint32_t ranks, uint32_t rank, Net mesh, Net clos)
{
    if ((ranks != 16 && ranks != 32) || rank >= ranks) return false;
    const auto root = routes.find(rank < kBoard ? kBoard : 0U);
    if (root == routes.end() || root->second.qp_routes.size() != kQps) return false;
    const auto& ref = root->second.qp_routes;
    if (ref[0].plane_id == ref[3].plane_id || ref[0].local_eid_index == ref[3].local_eid_index ||
        ref[0].net_instance_id != ref[3].net_instance_id || ref[0].net_layer != ref[3].net_layer)
        return false;

    std::array<uint32_t, kBoard> meshEids{};
    size_t used = 0;
    for (uint32_t p = 0; p < ranks; ++p) {
        if (p == rank) continue;
        const auto it = routes.find(p);
        if (it == routes.end() || it->second.qp_routes.size() != kQps) return false;
        const auto& row = it->second.qp_routes;
        if (!Cross(rank, p)) {
            const auto eid = row[0].local_eid_index;
            if (eid == ref[0].local_eid_index || eid == ref[3].local_eid_index ||
                std::find(meshEids.begin(), meshEids.begin() + used, eid) != meshEids.begin() + used)
                return false;
            meshEids[used++] = eid;
        } else if (it->second.port_weighted_narrow_qps != 8 || row[0].remote_eid_index == row[3].remote_eid_index) {
            return false;
        }
        for (uint32_t q = 0; q < kQps; ++q) {
            const auto& x = row[q];
            if (!Cross(rank, p)) {
                if (x.net_type != mesh || x.local_eid_index != row[0].local_eid_index ||
                    x.remote_eid_index != row[0].remote_eid_index)
                    return false;
                continue;
            }
            const auto plane = Narrow(q) ? 3U : 0U;
            const auto& base = ref[plane];
            if (x.net_type != clos || x.port_count != (Narrow(q) ? 2U : 6U) ||
                x.local_eid_index != base.local_eid_index || x.remote_eid_index != row[plane].remote_eid_index ||
                x.net_instance_id.empty() || x.net_instance_id != base.net_instance_id ||
                x.net_layer != base.net_layer || x.plane_id.empty() || x.plane_id != base.plane_id)
                return false;
        }
    }
    return true;
}

struct Report {
    uint32_t handles = 0;
    uint32_t added = 0;
    uint32_t localDiff = 0;
    uint32_t targetDiff = 0;
};

template <class SQ, class CQ>
bool SameQueue(const SQ& a, const SQ& b, const CQ& c, const CQ& d)
{
    const auto& x = a.contextInfo.ubJfs;
    const auto& y = b.contextInfo.ubJfs;
    const auto& z = c.contextInfo.ubJfc;
    const auto& w = d.contextInfo.ubJfc;
    return x.jfsID == y.jfsID && x.sqVa == y.sqVa && x.dbVa == y.dbVa && x.sqDepth == y.sqDepth &&
           x.wqeSize == y.wqeSize && z.jfcID == w.jfcID && z.scqVa == w.scqVa && z.dbVa == w.dbVa &&
           z.cqDepth == w.cqDepth && z.cqeSize == w.cqeSize;
}

template <class SQ, class Buffer>
bool SameTarget(const SQ& a, const SQ& b, const Buffer& c, const Buffer& d)
{
    const auto& x = a.contextInfo.ubJfs;
    const auto& y = b.contextInfo.ubJfs;
    const auto& m = c.bufferInfo.rma;
    const auto& n = d.bufferInfo.rma;
    return x.tpID == y.tpID && std::memcmp(x.remoteEID, y.remoteEID, sizeof(x.remoteEID)) == 0 && m.addr == n.addr &&
           m.size == n.size && m.protectionInfo.memInfo.ub.tokenId == n.protectionInfo.memInfo.ub.tokenId &&
           m.protectionInfo.memInfo.ub.tokenValue == n.protectionInfo.memInfo.ub.tokenValue;
}

// Run after ReadChannelContexts and before publishing any device-side table.
// Keep() defines an immutable set of sources, even as valid[] is expanded.
template <class SQ, class CQ, class Buffer>
bool Prepare(Mode mode, uint32_t ranks, uint32_t rank, size_t handleCount, std::vector<SQ>& sq, std::vector<CQ>& cq,
             std::vector<Buffer>& mem, std::vector<bool>& valid, Report& report)
{
    report = {};
    if ((mode != Mode::Check && mode != Mode::Compose) || (ranks != 16 && ranks != 32) || rank >= ranks) return false;
    const uint32_t slots = ranks * kQps;
    if (sq.size() != slots || cq.size() != slots || mem.size() != slots || valid.size() != slots) return false;

    std::array<uint32_t, kQps> local{};
    local.fill(slots);
    for (uint32_t p = 0; p < ranks; ++p) {
        for (uint32_t q = 0; q < kQps; ++q) {
            const auto id = p * kQps + q;
            const bool keep = Keep(ranks, rank, p, q);
            if (valid[id] != (mode == Mode::Check ? p != rank : keep)) return false;
            if (valid[id]) ++report.handles;
            if (!Cross(rank, p) || !keep) continue;
            if (local[q] == slots) {
                local[q] = id;
            } else if (!SameQueue(sq[local[q]], sq[id], cq[local[q]], cq[id])) {
                // EP32 uses three narrow channels per QP. All must own the same SQ and CQ.
                if (mode == Mode::Compose) return false;
                ++report.localDiff;
            }
        }
    }
    if (handleCount != report.handles || std::find(local.begin(), local.end(), slots) != local.end()) return false;

    for (uint32_t p = 0; p < ranks; ++p) {
        if (!Cross(rank, p)) continue;
        for (uint32_t q = 0; q < kQps; ++q) {
            if (Keep(ranks, rank, p, q)) continue;
            const auto dst = p * kQps + q;
            const auto src = local[q];
            const auto target = p * kQps + TargetQp(ranks, rank, p, q);
            if (mode == Mode::Check) {
                if (!SameQueue(sq[src], sq[dst], cq[src], cq[dst])) ++report.localDiff;
                if (!SameTarget(sq[target], sq[dst], mem[target], mem[dst])) ++report.targetDiff;
                continue;
            }
            sq[dst] = sq[src];
            cq[dst] = cq[src];
            auto& out = sq[dst].contextInfo.ubJfs;
            const auto& remote = sq[target].contextInfo.ubJfs;
            out.tpID = remote.tpID;
            std::memcpy(out.remoteEID, remote.remoteEID, sizeof(out.remoteEID));
            mem[dst] = mem[target];
            valid[dst] = true;
            ++report.added;
        }
    }
    return report.handles + report.added == (ranks - 1) * kQps;
}
}  // namespace shm::transport::device::clos_reuse
