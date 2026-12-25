import heapq

BEAM_WIDTH = 32
CANDIDATE_LIMIT = 24
LARGE_THRESHOLD = 5000
TOP_K_PER_DEPTH = 350


def _complete_frontier_schedule(tree, schedule):
    """Replay a schedule on the real tree and legally finish any remaining
    frontier. Falls back to the heaviest frontier vertex if the schedule is
    exhausted early or contains an illegal move."""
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


def _beam_small(tree):
    children = tree.children
    weight = tree.weight
    H = max(tree.depth) if tree.depth else 0
    if H == 0:
        return []

    best_saved = -1
    best_sched = []
    beam = [(0, (), tuple(children[0]))]  # (saved, schedule, frontier)

    for _ in range(1, H + 1):
        if not beam:
            break
        next_by_fr = {}
        for saved, sched, fr in beam:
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

            ordered = sorted(fr, key=weight.__getitem__, reverse=True)
            cands = ordered[:CANDIDATE_LIMIT]
            for v in cands:
                nsaved = saved + weight[v]
                nfr = tuple(c for u in fr if u != v for c in children[u])
                if not nfr:
                    if nsaved > best_saved:
                        best_saved = nsaved
                        best_sched = list(sched) + [v]
                    continue
                prev = next_by_fr.get(nfr)
                if prev is None or nsaved > prev[0]:
                    next_by_fr[nfr] = (nsaved, sched + (v,), nfr)

        if not next_by_fr:
            break
        ranked = sorted(next_by_fr.values(), key=lambda x: x[0], reverse=True)
        beam = ranked[:BEAM_WIDTH]

    return best_sched


def _build_skeleton(tree, top_k_per_depth=TOP_K_PER_DEPTH):
    n = len(tree.parent)
    H = max(tree.depth)
    depth = tree.depth
    weight = tree.weight
    parent = tree.parent

    by_depth = [[] for _ in range(H + 1)]
    for v in range(1, n):
        by_depth[depth[v]].append(v)

    in_skel = bytearray(n)
    in_skel[0] = 1
    for d in range(1, H + 1):
        arr = by_depth[d]
        if len(arr) <= top_k_per_depth:
            top = arr
        else:
            top = heapq.nlargest(top_k_per_depth, arr, key=weight.__getitem__)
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

    return orig_id, sn, H, s_children, s_depth, s_weight


def _beam_large(tree):
    orig_id, sn, H, s_children, s_depth, s_weight = _build_skeleton(tree)
    if H == 0:
        return []

    # Euler tour intervals for O(1) ancestor checks.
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
            for c in reversed(s_children[u]):
                stack.append((c, False))

    levels = [[] for _ in range(H + 1)]
    for v in range(1, sn):
        levels[s_depth[v]].append(v)
    for d in range(1, H + 1):
        levels[d].sort(key=s_weight.__getitem__, reverse=True)

    def is_killed(u, intervals):
        tu = tin[u]
        for a, b in intervals:
            if a <= tu <= b:
                return True
        return False

    best_saved = -1
    best_sched = []
    beam = [(0, (), ())]  # (saved, schedule, intervals)

    for d in range(1, H + 1):
        if not beam:
            break
        lvl = levels[d]
        next_beam = []
        for saved, sched, intervals in beam:
            cands = []
            for u in lvl:
                if not is_killed(u, intervals):
                    cands.append(u)
                    if len(cands) >= CANDIDATE_LIMIT:
                        break
            if not cands:
                if saved > best_saved:
                    best_saved = saved
                    best_sched = list(sched)
                continue
            for v in cands:
                nsaved = saved + s_weight[v]
                next_beam.append(
                    (nsaved, sched + (v,), intervals + ((tin[v], tout[v]),))
                )

        if not next_beam:
            break
        next_beam.sort(key=lambda x: x[0], reverse=True)
        beam = next_beam[:BEAM_WIDTH]

    for saved, sched, _ in beam:
        if saved > best_saved:
            best_saved = saved
            best_sched = list(sched)

    return [orig_id[v] for v in best_sched]


def beam_search(tree):
    """Beam search; uses a top-K skeleton for large trees."""
    if len(tree.parent) <= 1 or not tree.children[0]:
        return []
    if len(tree.parent) <= LARGE_THRESHOLD:
        sched = _beam_small(tree)
    else:
        sched = _beam_large(tree)
    return _complete_frontier_schedule(tree, sched)
