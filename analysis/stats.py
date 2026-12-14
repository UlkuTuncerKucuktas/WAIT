import itertools
import random
import statistics as st


def wilcoxon_exact(diffs):
    # Two-sided; zeros are dropped and ties get mid-ranks.
    d = [x for x in diffs if x != 0]
    n = len(d)
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0 + 1
        i = j + 1
    w_obs = sum(r for r, x in zip(ranks, d) if x > 0)
    centre = sum(ranks) / 2.0
    extreme = 0
    for signs in itertools.product((0, 1), repeat=n):
        w = sum(r for r, s in zip(ranks, signs) if s)
        if abs(w - centre) >= abs(w_obs - centre) - 1e-9:
            extreme += 1
    return extreme / 2.0 ** n


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def bootstrap_median_ci(d, level=0.95, b=10000):
    rng = random.Random(20261126)
    meds = sorted(st.median(rng.choice(d) for _ in d) for _ in range(b))
    return meds[int((1 - level) / 2 * b)], meds[min(b - 1, int((1 + level) / 2 * b))]
