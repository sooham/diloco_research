"""Deterministic Transformer block assignments for matched SDP and combined plans."""
from functools import cache
from itertools import combinations, groupby, permutations
from math import comb


@cache
def _four_rank_order():
    """Order two complete passes over the six pairs. Search size is independent of depth."""
    pairs = tuple(combinations(range(4), 2))
    # Adjacent blocks must run together on exactly one rank. Fix the first
    # pair by symmetry and give the last block to the complementary pair.
    paths = [p for p in permutations(pairs)
             if all(set(a) & set(b) for a, b in zip(p, p[1:]))]
    candidates = (a + b for a in paths if a[0] == pairs[0]
                  for b in paths if b[-1] == pairs[-1] and len(set(a[-1]) & set(b[0])) == 1)

    def score(order):
        masks = [[rank in group for group in order] for rank in range(4)]
        longest_run = max(len(list(run)) for mask in masks for _, run in groupby(mask))
        transitions = [sum(a and b for a, b in zip(mask, mask[1:])) for mask in masks]
        # Every rank owns six blocks. Equal depth sums would be 0+...+11 divided by two.
        depth = max(abs(sum(i for i, owns in enumerate(mask) if owns) - 33) for mask in masks)
        return longest_run, max(transitions) - min(transitions), depth

    return min(candidates, key=score)


def _remainder(layers, workers, replicas):
    """Fill an incomplete pass without enumerating a potentially huge set of groups."""
    loads = [0] * workers
    counts = [[0] * workers for _ in range(workers)]
    groups = []
    for _ in range(layers):
        group = set()
        for _ in range(replicas):
            # Least-loaded first keeps loads within one after every block.
            rank = min((i for i in range(workers) if i not in group),
                       key=lambda i: (loads[i], sum(counts[i][j] for j in group), i))
            group.add(rank)
            loads[rank] += 1
            for peer in group - {rank}:
                counts[rank][peer] += 1
                counts[peer][rank] += 1
        groups.append(group)

    # Exchanging two holders preserves both margins. Minimize the sum of
    # squared pair counts locally. Common peers are unaffected by the swap.
    while True:
        overlaps = [counts[i][j] for i, j in combinations(range(workers), 2)]
        if max(overlaps) - min(overlaps) <= 1:
            break
        best = 0
        for a, b in combinations(groups, 2):
            left, right = a - b, b - a
            for x in sorted(left):
                for y in sorted(right):
                    # Half the change in sum of squares for decrementing
                    # one pair and incrementing another is new - old + 1.
                    cost = sum(counts[y][z] - counts[x][z] + 1 for z in left if z != x)
                    cost += sum(counts[x][z] - counts[y][z] + 1 for z in right if z != y)
                    if cost < best:
                        best, move = cost, (a, b, x, y)
        if not best:
            break
        a, b, x, y = move
        for group, old, new in ((a, x, y), (b, y, x)):
            group.remove(old)
            for peer in group:
                counts[old][peer] -= 1
                counts[peer][old] -= 1
                counts[new][peer] += 1
                counts[peer][new] += 1
            group.add(new)
    return [sorted(group) for group in groups]


def balanced_block_holders(layers, workers, replicas):
    """Give every block exactly replicas owners and each worker the same block count."""
    if any(type(n) is not int or n < 1 for n in (layers, workers, replicas)) or replicas > workers:
        raise ValueError('positive integer layers, workers and replicas <= workers required')
    per_rank, remainder = divmod(layers * replicas, workers)
    if remainder:
        raise ValueError('equal workload requires layers * replicas divisible by workers')

    # Every complete pass uses each possible group once, giving identical
    # pair overlap. Only materialize combinations when they fit in the model.
    passes, extra = divmod(layers, comb(workers, replicas))
    holders = []
    if passes and (workers, replicas) == (4, 2):
        order = _four_rank_order()
        holders = [list(order[i % len(order)]) for i in range(layers - extra)]
    elif passes:
        groups = list(combinations(range(workers), replicas))
        holders = [list(group) for _ in range(passes) for group in groups]
    if extra:
        holders.extend(_remainder(extra, workers, replicas))
    if (len(holders) != layers or any(len(set(g)) != replicas for g in holders)
            or any(sum(i in g for g in holders) != per_rank for i in range(workers))):
        raise ValueError('generated assignment failed replication or workload checks')
    return holders
