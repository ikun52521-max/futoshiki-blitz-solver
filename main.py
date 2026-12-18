import os
import sys
sys.setrecursionlimit(10000)

# Precomputed geometry per N: peers, units
_GEO = {}

def geometry(n):
    g = _GEO.get(n)
    if g is not None:
        return g
    peers = []
    for r in range(n):
        for c in range(n):
            p = [r * n + cc for cc in range(n) if cc != c]
            p += [rr * n + c for rr in range(n) if rr != r]
            peers.append(p)
    units = []
    for r in range(n):
        units.append([r * n + c for c in range(n)])
    for c in range(n):
        units.append([r * n + c for r in range(n)])
    g = (peers, units)
    _GEO[n] = g
    return g


def solve_one(n, givens, ineqs):
    """givens: list of n*n ints (0 empty). ineqs: list of (a,b) meaning a<b.
    Returns list of n*n values."""
    peers, units = geometry(n)
    nn = n * n
    full = (1 << n) - 1
    # inequality adjacency: less_than[a] = cells that must exceed a
    # greater_than[b] = cells that must be below b
    less_than = [[] for _ in range(nn)]
    greater_than = [[] for _ in range(nn)]
    degree = [0] * nn
    for a, b in ineqs:
        less_than[a].append(b)
        greater_than[b].append(a)
        degree[a] += 1
        degree[b] += 1

    # Chain bounds: longest inequality chain ending / starting at each cell.
    # lo[i] = min possible value, hi[i] = max possible value (1-based).
    # Kahn topological order (inequalities form a DAG for a solvable puzzle).
    indeg = [0] * nn
    for a, b in ineqs:
        indeg[b] += 1
    order = [i for i in range(nn) if indeg[i] == 0]
    lo = [1] * nn
    idx = 0
    while idx < len(order):
        a = order[idx]
        idx += 1
        la = lo[a] + 1
        for b in less_than[a]:
            if lo[b] < la:
                lo[b] = la
            indeg[b] -= 1
            if indeg[b] == 0:
                order.append(b)
    hi = [n] * nn
    for a in reversed(order):
        ha = hi[a] - 1
        for b in greater_than[a]:
            if hi[b] > ha:
                hi[b] = ha

    dom0 = [0] * nn
    for i in range(nn):
        v = givens[i]
        if v:
            dom0[i] = 1 << (v - 1)
        else:
            # values lo..hi
            dom0[i] = full & (~((1 << (lo[i] - 1)) - 1)) & ((1 << hi[i]) - 1)

    # For fast min/max of a domain mask
    # min value bit index = (d & -d).bit_length()-1 ; max = d.bit_length()-1

    def propagate(dom, stack):
        # stack: cells whose domain just shrank (or initial cells)
        inq = bytearray(nn)
        for i in stack:
            inq[i] = 1
        while True:
            while stack:
                i = stack.pop()
                inq[i] = 0
                d = dom[i]
                if d == 0:
                    return False
                if d & (d - 1) == 0:
                    # singleton: remove from peers
                    for p in peers[i]:
                        pd = dom[p]
                        if pd & d:
                            nd = pd & ~d
                            if nd == 0:
                                return False
                            dom[p] = nd
                            if not inq[p]:
                                inq[p] = 1
                                stack.append(p)
                # inequality bounds from i
                # i < b  =>  b > min(i)
                lt = less_than[i]
                if lt:
                    low_mask = (1 << ((d & -d).bit_length())) - 1  # values <= min(i)
                    # keep only values > min(i): clear low_mask bits
                    keep = ~low_mask
                    for b in lt:
                        bd = dom[b]
                        nd = bd & keep
                        if nd != bd:
                            if nd == 0:
                                return False
                            dom[b] = nd
                            if not inq[b]:
                                inq[b] = 1
                                stack.append(b)
                # a < i  =>  a < max(i)
                gt = greater_than[i]
                if gt:
                    keep = (1 << (d.bit_length() - 1)) - 1  # values < max(i)
                    for a in gt:
                        ad = dom[a]
                        nd = ad & keep
                        if nd != ad:
                            if nd == 0:
                                return False
                            dom[a] = nd
                            if not inq[a]:
                                inq[a] = 1
                                stack.append(a)
            # Hidden singles in every row/column (bit trick), plus
            # missing-value detection. Repeat propagation if any assigned.
            assigned = False
            for unit in units:
                once = 0
                twice = 0
                for i in unit:
                    d = dom[i]
                    twice |= once & d
                    once |= d
                if once != full:
                    return False
                hidden = once & ~twice
                if hidden:
                    # values appearing in exactly one cell
                    for i in unit:
                        d = dom[i]
                        h = d & hidden
                        if h and d & (d - 1):
                            # this cell must take its hidden value; if it
                            # somehow holds two hidden values, contradiction
                            if h & (h - 1):
                                return False
                            dom[i] = h
                            if not inq[i]:
                                inq[i] = 1
                                stack.append(i)
                            assigned = True
            if not assigned:
                return True

    def search(dom):
        # choose MRV cell, tie-break by inequality degree
        best = -1
        best_cnt = 99
        best_deg = -1
        for i in range(nn):
            d = dom[i]
            if d & (d - 1):
                cnt = d.bit_count()
                if cnt < best_cnt or (cnt == best_cnt and degree[i] > best_deg):
                    best = i
                    best_cnt = cnt
                    best_deg = degree[i]
                    if cnt == 2 and degree[i] >= 4:
                        pass
        if best < 0:
            return dom
        d = dom[best]
        while d:
            bit = d & -d
            d ^= bit
            nd = dom[:]
            nd[best] = bit
            if propagate(nd, [best]):
                r = search(nd)
                if r is not None:
                    return r
        return None

    if not propagate(dom0, list(range(nn))):
        return givens[:]  # should not happen for valid puzzles
    sol = search(dom0)
    if sol is None:
        return givens[:]
    return [d.bit_length() for d in sol]


def solve_batch(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 0
    t = nums[pos]; pos += 1
    out_lines = []
    for _ in range(t):
        n = nums[pos]; k = nums[pos + 1]; pos += 2
        nn = n * n
        givens = nums[pos:pos + nn]; pos += nn
        ineqs = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos], nums[pos + 1], nums[pos + 2], nums[pos + 3]
            pos += 4
            ineqs.append((r1 * n + c1, r2 * n + c2))
        sol = solve_one(n, givens, ineqs)
        for r in range(n):
            out_lines.append(" ".join(map(str, sol[r * n:(r + 1) * n])))
    return "\n".join(out_lines) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    except OSError:
        names = []
    if names:
        for name in names:
            with open(os.path.join(in_dir, name), "rb") as f:
                data = f.read().decode()
            result = solve_batch(data)
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as f:
                f.write(result)
    else:
        data = sys.stdin.read()
        if data.strip():
            sys.stdout.write(solve_batch(data))


if __name__ == "__main__":
    main()
