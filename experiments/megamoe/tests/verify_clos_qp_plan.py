"""Check the proposed two-board and four-board CLOS channel plans without an NPU."""

import argparse
import json
from collections import Counter

QPS = range(32)
LIMIT = (
    "Plan only. This does not prove hardware TP equivalence, shared SQ/CQ "
    "identity, valid remote memory access or a physical traffic ratio."
)


def check(ok, *where):
    if not ok:
        raise AssertionError(where)


def narrow(q):
    return q % 4 == 3


def real_qps(ep, rank, peer):
    if rank == peer:
        return ()
    d = rank ^ peer
    board, slot = divmod(d, 8)
    if not board:  # Mesh: keep all 32 entries.
        return tuple(QPS)
    if ep == 16:
        first = 4 * (slot ^ 2)
        return tuple(range(first, first + 4))
    # In EP32, the board XOR chooses one of three wide slots.
    return (4 * slot + board - 1, 4 * slot + 3)


def verify_rank(ep, rank):
    remote = [p for p in range(ep) if p // 8 != rank // 8]
    rows = [real_qps(ep, rank, p) for p in range(ep)]
    real = frozenset((p, q) for p, row in enumerate(rows) for q in row)
    mesh = {(p, q) for p in range(ep) if p != rank and p not in remote for q in QPS}
    check(real & mesh == mesh and len(mesh) == 224, ep, rank, "Mesh")
    check(not rows[rank], ep, rank, "self")

    # Never select a donor from a newly composed entry.
    owners = {q: [p for p in remote if (p, q) in real] for q in QPS}
    for q, peers in owners.items():
        expected = 3 if ep == 32 and narrow(q) else 1
        check(len(peers) == len({p // 8 for p in peers}) == expected, ep, rank, q, "coverage")

    added = Counter()
    example = None
    logical = set(real)
    for p in remote:
        row = rows[p]
        check(row == real_qps(ep, p, rank), ep, rank, p, "asymmetric")
        check(len(row) == (4 if ep == 16 else 2) and sum(map(narrow, row)) == 1, ep, rank, p, "channel split")
        for q in QPS:
            if (p, q) in real:
                continue
            local = (owners[q][0], q)  # First real peer in ascending rank order.
            target = (p, row[q % 4] if ep == 16 else row[int(narrow(q))])
            check(local in real and target in real and local[0] in remote, ep, rank, p, q, "missing donor")
            check(narrow(local[1]) == narrow(q) == narrow(target[1]), ep, rank, p, q, "plane")
            if ep == 16:
                check(target[1] % 4 == q % 4, ep, rank, p, q, "wide slot")
            if ep == 32 and rank == 0 and (p, q) == (8, 5):
                check(local == (17, 5) and target == (8, 0), ep, rank, "wide example")
            logical.add((p, q))
            added["narrow" if narrow(q) else "wide"] += 1
            if rank == 0 and (p, q) == ((8, 0) if ep == 16 else (16, 7)):
                example = dict(request=(p, q), local=local, target=target)
        valid = [q for q in QPS if (p, q) in logical]
        check(len(valid) == 32 and sum(map(narrow, valid)) == 8, ep, rank, p, "logical split")

    check(logical == {(p, q) for p in range(ep) if p != rank for q in QPS}, ep, rank, "table")
    check(
        (len(real), added["wide"], added["narrow"]) == ((256, 168, 56) if ep == 16 else (272, 552, 168)),
        ep,
        rank,
        "counts",
    )
    return dict(
        mesh=len(mesh),
        clos=len(real - mesh),
        real=len(real),
        logical=len(logical),
        added=len(logical - real),
        added_by_plane=dict(added),
        source_qps=len(owners),
        logical_per_clos_peer=dict(wide=24, narrow=8),
    ), example


def verify(ep):
    check(ep in (16, 32), ep, "unsupported plan")
    counts, example = verify_rank(ep, 0)
    check(example is not None, ep, "example")
    check(example["local"] == ((10, 0) if ep == 16 else (9, 7)), ep, "local example")
    check(example["target"] == ((8, 8) if ep == 16 else (16, 3)), ep, "target example")
    for rank in range(1, ep):
        check(verify_rank(ep, rank)[0] == counts, ep, rank, "per-rank counts")
    return dict(ep=ep, ranks_checked=ep, per_rank=counts, rank0_example=example)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print only JSON; pairs are [peer, qp]")
    args = parser.parse_args()
    plans = [verify(16), verify(32)]
    if args.json:
        print(json.dumps(dict(status="PASS", scope=LIMIT, pair_order=["peer", "qp"], plans=plans), indent=2))
    else:
        print(LIMIT)
        for plan in plans:
            c, x = plan["per_rank"], plan["rank0_example"]
            print(
                f"EP{plan['ep']} PASS, all ranks. Per rank: {c['mesh']} Mesh + {c['clos']} CLOS = "
                f"{c['real']} real, {c['added']} added, {c['logical']} logical. "
                f"{c['source_qps']} source QPs, 24 wide + 8 narrow per CLOS peer."
            )
            print(f"  R0 (peer, qp) {x['request']} <- local SQ/CQ {x['local']}, target {x['target']}")
