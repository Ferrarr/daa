def greedy(tree):
    schedule = []
    frontier = list(tree.children[0])

    while frontier:
        best = frontier[0]
        for i in frontier[1:]:
            if tree.weight[i] > tree.weight[best]:
                best = i
            elif tree.weight[i] == tree.weight[best] and tree.size[i] > tree.size[best]:
                best = i

        schedule.append(best)

        next_frontier = []
        for u in frontier:
            if u != best:
                next_frontier.extend(tree.children[u])
        frontier = next_frontier

    return schedule
