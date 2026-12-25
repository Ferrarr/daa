import heapq
import time
from dataclasses import dataclass

SCALE = 256  # Exact fixed-point scale for zero-rounding-error integer bounds


@dataclass(frozen=True)
class TreeData:
    n: int
    parent: tuple
    children: tuple
    order: tuple
    values: tuple
    depth: tuple
    weight: tuple


def _build_tree(data):
    if hasattr(data, "children") and hasattr(data, "weight") and hasattr(data, "order"):
        return TreeData(
            n=len(data.parent),
            parent=data.parent,
            children=data.children,
            order=data.order,
            values=data.values,
            depth=data.depth,
            weight=data.weight,
        )

    n = data["n"]
    parent = data["parent"]
    values = data["values"]
    children = [[] for _ in range(n)]
    for v in range(1, n):
        children[parent[v]].append(v)

    order = [0]
    for u in order:
        order.extend(children[u])

    depth = [0] * n
    for v in order[1:]:
        depth[v] = depth[parent[v]] + 1

    weight = list(values)
    for v in reversed(order[1:]):
        weight[parent[v]] += weight[v]

    return TreeData(
        n=n,
        parent=tuple(parent),
        children=tuple(tuple(c) for c in children),
        order=tuple(order),
        values=tuple(values),
        depth=tuple(depth),
        weight=tuple(weight),
    )


def _greedy_primal_lb(children, weight):
    saved = 0
    fr = list(children[0])
    while fr:
        best_v = max(fr, key=weight.__getitem__)
        saved += weight[best_v]
        fr = [c for u in fr if u != best_v for c in children[u]]
    return saved


def _optimize_lagrangian(n, H, children, depth, weight, rev_order, tau=None, iters=220):
    if H == 0:
        return [0], [0] * n, [0] * n, 0.0

    if tau is None:
        tau = [0] * (H + 1)

    primal_lb = _greedy_primal_lb(children, weight)

    top1 = [0] * (H + 1)
    top2 = [0] * (H + 1)
    for v in range(1, n):
        d = depth[v]
        w = weight[v]
        if w > top1[d]:
            top2[d] = top1[d]
            top1[d] = w
        elif w > top2[d]:
            top2[d] = w

    lam = [float(max(tau[d], top2[d])) for d in range(H + 1)]
    lam[0] = 0.0

    best_ub = float("inf")
    best_lam = list(lam)
    dp = [0.0] * n
    take = bytearray(n)
    step_scale = 2.0
    no_improve = 0

    for _ in range(iters):
        for v in rev_order:
            ch = children[v]
            cs = 0.0
            for c in ch:
                cs += dp[c]
            val = weight[v] - lam[depth[v]]
            if val >= cs and val > 0.0:
                dp[v] = val
                take[v] = 1
            else:
                dp[v] = cs
                take[v] = 0

        ub = sum(lam[1:]) + sum(dp[c] for c in children[0])
        if ub < best_ub - 1e-9:
            best_ub = ub
            best_lam = list(lam)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 12:
                step_scale *= 0.62
                no_improve = 0

        counts = [0] * (H + 1)
        stack = list(children[0])
        while stack:
            u = stack.pop()
            if take[u]:
                counts[depth[u]] += 1
            elif dp[u] > 0.0:
                stack.extend(children[u])

        norm_sq = 0
        for d in range(1, H + 1):
            g = 1 - counts[d]
            if lam[d] > tau[d] or g < 0:
                norm_sq += g * g
        if norm_sq == 0:
            break

        gap = max(ub - primal_lb, 1.0)
        alpha = step_scale * gap / norm_sq
        for d in range(1, H + 1):
            nl = lam[d] - alpha * (1 - counts[d])
            td = float(tau[d])
            lam[d] = nl if nl > td else td

    lam_int = [0] * (H + 1)
    for d in range(1, H + 1):
        val = int(round(best_lam[d] * SCALE))
        floor_tau = tau[d] * SCALE
        lam_int[d] = val if val > floor_tau else floor_tau

    dp_int = [0] * n
    ch_dp_int = [0] * n
    for v in rev_order:
        cs = 0
        for c in children[v]:
            cs += dp_int[c]
        ch_dp_int[v] = cs
        val = weight[v] * SCALE - lam_int[depth[v]]
        if val > cs:
            dp_int[v] = val
        else:
            dp_int[v] = cs

    exact_ub = (sum(lam_int[1:]) + sum(dp_int[c] for c in children[0])) / SCALE
    return lam_int, dp_int, ch_dp_int, exact_ub


def _beam_search_exact_tree(tree, H, lam_int, ch_dp_int, beam_width=64):
    children = tree.children
    weight = tree.weight

    lam_suf = [0] * (H + 2)
    for d in range(H, 0, -1):
        lam_suf[d] = lam_suf[d + 1] + lam_int[d]

    best_saved = -1
    best_sched = []
    beam = [(0, 0, (), tuple(children[0]))]

    for d in range(1, H + 1):
        if not beam:
            break
        best_by_fr = {}
        for _, saved, sched, fr in beam:
            if not fr:
                if saved > best_saved:
                    best_saved = saved
                    best_sched = list(sched)
                continue
            if len(fr) == 1:
                tot = saved + weight[fr[0]]
                if tot > best_saved:
                    best_saved = tot
                    best_sched = list(sched) + [fr[0]]
                continue

            sum_ch = 0
            best_leaf = -1
            best_leaf_w = -1
            cands = []
            for u in fr:
                sum_ch += ch_dp_int[u]
                if not children[u]:
                    if weight[u] > best_leaf_w:
                        best_leaf_w = weight[u]
                        best_leaf = u
                elif weight[u] > 0:
                    cands.append(u)
            if best_leaf != -1 and best_leaf_w > 0:
                cands.append(best_leaf)
            if not cands:
                if saved > best_saved:
                    best_saved = saved
                    best_sched = list(sched)
                continue

            lam_rem = lam_suf[d + 1]
            for v in cands:
                nsaved = saved + weight[v]
                nfr = tuple(c for u in fr if u != v for c in children[u])
                if not nfr:
                    if nsaved > best_saved:
                        best_saved = nsaved
                        best_sched = list(sched) + [v]
                    continue
                est = nsaved * SCALE + lam_rem + (sum_ch - ch_dp_int[v])
                prev = best_by_fr.get(nfr)
                if prev is None or nsaved > prev[1]:
                    best_by_fr[nfr] = (est, nsaved, sched + (v,), nfr)

        if not best_by_fr:
            break
        candidates = list(best_by_fr.values())
        candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        beam = candidates[:beam_width]

    return best_saved, best_sched


def _solve_exact_bnb(tree, time_limit=5.0):
    t0 = time.perf_counter()
    n = tree.n
    H = max(tree.depth)
    if H == 0:
        return []

    children = tree.children
    weight = tree.weight
    values = tree.values
    rev_order = list(reversed(tree.order[1:]))

    lam_int, _, ch_dp_int, _ = _optimize_lagrangian(
        n, H, children, tree.depth, weight, rev_order, iters=220
    )

    best_saved, best_sched = _beam_search_exact_tree(
        tree, H, lam_int, ch_dp_int, beam_width=64
    )

    max_h = [0] * n
    for v in reversed(tree.order):
        mh = tree.depth[v]
        for c in children[v]:
            if max_h[c] > mh:
                mh = max_h[c]
        max_h[v] = mh

    lam_pref = [0] * (H + 2)
    for d in range(1, H + 1):
        lam_pref[d] = lam_pref[d - 1] + lam_int[d]

    nodes = 0
    timed_out = False
    cur_sched = []

    def dfs(d, fr, saved):
        nonlocal best_saved, best_sched, nodes, timed_out
        nodes += 1
        if (nodes & 4095) == 0:
            if time.perf_counter() - t0 > time_limit:
                timed_out = True
                return

        if not fr:
            if saved > best_saved:
                best_saved = saved
                best_sched = list(cur_sched)
            return

        if len(fr) == 1:
            tot = saved + weight[fr[0]]
            if tot > best_saved:
                best_saved = tot
                best_sched = list(cur_sched) + [fr[0]]
            return

        tot_w = 0
        tot_val = 0
        max_val = 0
        sum_ch = 0
        mh1 = 0
        mh2 = 0
        mh1_u = -1
        best_leaf = -1
        best_leaf_w = -1
        has_pos = False

        for u in fr:
            wu = weight[u]
            if wu > 0:
                has_pos = True
            tot_w += wu
            vu = values[u]
            tot_val += vu
            if vu > max_val:
                max_val = vu
            sum_ch += ch_dp_int[u]
            hu = max_h[u]
            if hu > mh1:
                mh2 = mh1
                mh1 = hu
                mh1_u = u
            elif hu > mh2:
                mh2 = hu
            if not children[u] and wu > best_leaf_w:
                best_leaf_w = wu
                best_leaf = u

        if not has_pos:
            if saved > best_saved:
                best_saved = saved
                best_sched = list(cur_sched)
            return

        if saved + tot_w - (tot_val - max_val) <= best_saved:
            return

        cands = []
        lam_d = lam_pref[d]
        for u in fr:
            wu = weight[u]
            if wu == 0:
                continue
            if not children[u] and u != best_leaf:
                continue

            rem_mh = mh2 if u == mh1_u else mh1
            if rem_mh <= d:
                tot = saved + wu
                if tot > best_saved:
                    best_saved = tot
                    best_sched = list(cur_sched) + [u]
                continue

            rem_bound = (lam_pref[rem_mh] - lam_d + sum_ch - ch_dp_int[u]) // SCALE
            ub_lag = saved + wu + rem_bound
            if ub_lag <= best_saved:
                continue

            ub_w = saved + tot_w - (tot_val - values[u])
            if ub_w <= best_saved:
                continue

            ub = ub_lag if ub_lag < ub_w else ub_w
            gain = wu * SCALE - ch_dp_int[u]
            cands.append((gain, ub, u))

        if not cands:
            return

        cands.sort(reverse=True)
        for _, ub, u in cands:
            if timed_out:
                return
            if ub <= best_saved:
                continue
            nfr = [c for x in fr if x != u for c in children[x]]
            cur_sched.append(u)
            dfs(d + 1, nfr, saved + weight[u])
            cur_sched.pop()

    dfs(1, list(children[0]), 0)
    return best_sched


def _build_skeleton(tree, top_k_per_depth=350):
    n = tree.n
    H = max(tree.depth)
    depth = tree.depth
    weight = tree.weight
    parent = tree.parent

    by_depth = [[] for _ in range(H + 1)]
    for v in range(1, n):
        by_depth[depth[v]].append(v)

    tau = [0] * (H + 1)
    in_skel = bytearray(n)
    in_skel[0] = 1
    for d in range(1, H + 1):
        arr = by_depth[d]
        if len(arr) <= top_k_per_depth:
            tau[d] = 0
            top = arr
        else:
            top_plus = heapq.nlargest(top_k_per_depth + 1, arr, key=weight.__getitem__)
            tau[d] = weight[top_plus[-1]]
            top = top_plus[:-1]
        for v in top:
            u = v
            while not in_skel[u]:
                in_skel[u] = 1
                u = parent[u]

    orig_id = [0]
    new_id = {0: 0}
    for v in tree.order[1:]:
        if in_skel[v]:
            new_id[v] = len(orig_id)
            orig_id.append(v)

    sn = len(orig_id)
    s_children = [[] for _ in range(sn)]
    s_depth = [0] * sn
    s_weight = [0] * sn
    for idx in range(1, sn):
        ov = orig_id[idx]
        np_ = new_id[parent[ov]]
        s_children[np_].append(idx)
        s_depth[idx] = depth[ov]
        s_weight[idx] = weight[ov]

    return (
        sn,
        H,
        orig_id,
        tuple(tuple(c) for c in s_children),
        s_depth,
        s_weight,
        tau,
    )


def _solve_large_beam(tree, top_k_per_depth=350, beam_width=64, branch_k=24, bnb_time=0.5):
    sn, H, orig_id, children, depth, weight, tau = _build_skeleton(
        tree, top_k_per_depth=top_k_per_depth
    )
    if H == 0:
        return []

    rev_order = list(range(sn - 1, 0, -1))
    lam_int, _, ch_dp_int, _ = _optimize_lagrangian(
        sn, H, children, depth, weight, rev_order, tau=tau, iters=240
    )

    tin = [0] * sn
    tout = [0] * sn
    timer = 0
    stack = [(0, False)]
    while stack:
        u, done = stack.pop()
        if done:
            tout[u] = timer
        else:
            timer += 1
            tin[u] = timer
            stack.append((u, True))
            for c in reversed(children[u]):
                stack.append((c, False))

    levels = [[] for _ in range(H + 1)]
    level_ch_sum = [0] * (H + 1)
    for v in range(1, sn):
        d = depth[v]
        levels[d].append(v)
        level_ch_sum[d] += ch_dp_int[v]
    for d in range(1, H + 1):
        levels[d].sort(
            key=lambda u: (weight[u] * SCALE - ch_dp_int[u], weight[u]),
            reverse=True,
        )

    sub_ch_cache = {}

    def get_sub_ch(v):
        res = sub_ch_cache.get(v)
        if res is not None:
            return res
        acc = {}
        st = [v]
        while st:
            x = st.pop()
            dx = depth[x]
            acc[dx] = acc.get(dx, 0) + ch_dp_int[x]
            st.extend(children[x])
        sub_ch_cache[v] = acc
        return acc

    lam_suf = [0] * (H + 2)
    for d in range(H, 0, -1):
        lam_suf[d] = lam_suf[d + 1] + lam_int[d]

    def is_killed(u, intervals):
        tu = tin[u]
        for a, b in intervals:
            if a <= tu <= b:
                return True
        return False

    best_saved = -1
    best_sched = []
    beam = [(0, 0, (), ())]

    for d in range(1, H + 1):
        if not beam:
            break
        lvl = levels[d]
        next_beam = []
        lam_rem = lam_suf[d + 1]
        for _, saved, sched, intervals in beam:
            cands = []
            for u in lvl:
                if not is_killed(u, intervals):
                    cands.append(u)
                    if len(cands) >= branch_k:
                        break
            if not cands:
                if saved > best_saved:
                    best_saved = saved
                    best_sched = list(sched)
                continue

            sum_ch = level_ch_sum[d]
            for pv in sched:
                sum_ch -= get_sub_ch(pv).get(d, 0)

            for v in cands:
                nsaved = saved + weight[v]
                est = nsaved * SCALE + lam_rem + (sum_ch - ch_dp_int[v])
                next_beam.append(
                    (est, nsaved, sched + (v,), intervals + ((tin[v], tout[v]),))
                )

        next_beam.sort(key=lambda x: (x[0], x[1]), reverse=True)
        beam = next_beam[:beam_width]

    for _, saved, sched, _ in beam:
        if saved > best_saved:
            best_saved = saved
            best_sched = list(sched)

    t_bnb = time.perf_counter()
    nodes = 0
    timed_out = False
    cur_sched = []

    def skel_dfs(d, intervals, saved):
        nonlocal best_saved, best_sched, nodes, timed_out
        nodes += 1
        if (nodes & 1023) == 0 and time.perf_counter() - t_bnb > bnb_time:
            timed_out = True
            return
        if d > H:
            if saved > best_saved:
                best_saved = saved
                best_sched = list(cur_sched)
            return

        sum_ch = level_ch_sum[d]
        for pv in cur_sched:
            sum_ch -= get_sub_ch(pv).get(d, 0)

        lam_rem = lam_suf[d + 1]
        cands = []
        for u in levels[d]:
            if not is_killed(u, intervals):
                ub = saved + weight[u] + (lam_rem + sum_ch - ch_dp_int[u]) // SCALE
                if ub > best_saved:
                    cands.append((ub, u))
                if len(cands) >= branch_k:
                    break

        if not cands:
            if saved > best_saved:
                best_saved = saved
                best_sched = list(cur_sched)
            return

        for ub, u in cands:
            if timed_out:
                return
            if ub <= best_saved:
                continue
            cur_sched.append(u)
            skel_dfs(d + 1, intervals + ((tin[u], tout[u]),), saved + weight[u])
            cur_sched.pop()

    skel_dfs(1, (), 0)
    return [orig_id[v] for v in best_sched]


def _complete_frontier_schedule(tree, schedule):
    children = tree.children
    weight = tree.weight
    fr = list(children[0])
    out = []
    idx = 0

    while fr:
        fr_set = set(fr)
        chosen = None
        if idx < len(schedule):
            cand = schedule[idx]
            idx += 1
            if cand in fr_set:
                chosen = cand
        if chosen is None:
            chosen = max(fr, key=weight.__getitem__)
        out.append(chosen)
        nfr = []
        for u in fr:
            if u != chosen:
                nfr.extend(children[u])
        fr = nfr

    return out


def lagrangian(tree):
    """Full Lagrangian + BnB solver.  Handles small and large trees."""
    t = _build_tree(tree)
    if t.n <= 1 or not t.children[0]:
        return []

    if t.n <= 5000:
        sched = _solve_exact_bnb(t, time_limit=5.0)
    else:
        sched = _solve_large_beam(
            t, top_k_per_depth=350, beam_width=64, branch_k=24, bnb_time=0.5
        )
    return _complete_frontier_schedule(t, sched)
