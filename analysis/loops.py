"""Elementary feedback loop enumeration."""

from collections import Counter
from itertools import islice

import networkx as nx

CAP = 9
MAX_LOOPS = 5_000


def graph(links):
    g = nx.DiGraph()
    for s, t, p in sorted(links):
        g.add_edge(s, t, p=p)
    return g


def loops(links, cap=CAP, limit=MAX_LOOPS):
    g = graph(links)
    sign = {(s, t): p for s, t, p in sorted(links)}
    out = set()
    for cyc in islice(nx.simple_cycles(g, length_bound=cap), limit):
        start = cyc.index(min(cyc))
        nodes = tuple(cyc[start:] + cyc[:start])
        edges = zip(nodes, nodes[1:] + nodes[:1])
        neg = sum(sign[a, b] == "-" for a, b in edges)
        loop_type = "B" if neg % 2 else "R"
        out.add((nodes, loop_type))
    return frozenset(out)


def cap_for(gold_sets, coverage=0.95):
    lengths = Counter()
    for g in gold_sets:
        for nodes, _ in loops(g, cap=None):
            lengths[len(nodes)] += 1
    total = sum(lengths.values())
    acc = 0
    for c in sorted(lengths):
        acc += lengths[c]
        if acc >= coverage * total:
            return c


def share_beyond(gold, cap=CAP):
    all_loops = loops(gold, cap=None)
    capped = loops(gold, cap)
    if not all_loops:
        return 0.0
    return 1 - len(capped) / len(all_loops)
