"""Set-level agreement, consensus, and reference evaluation metrics."""

from collections import Counter

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import average_precision_score, roc_auc_score

from analysis.common import rng

TAU0 = 0.5
TAUS = (0.3, 0.5, 0.7, 0.9, 1.0)


def recurrence(runs):
    counts = Counter(x for r in runs for x in r)
    n_runs = len(runs)
    return {x: n / n_runs for x, n in counts.items()}


def consensus(p, tau):
    return frozenset(x for x, v in p.items() if v >= tau)


def density_matched_tau(p, size):
    values = sorted(p.values(), reverse=True)
    if not values:
        return 1.0
    idx = min(round(size), len(values)) - 1
    return values[idx]


def unsigned(links):
    return frozenset((s, t) for s, t, _ in links)


def modes(runs, delta=0.5):
    if len(runs) < 2:
        return [len(runs)]
    dist = np.array([[1 - jaccard(a, b) for b in runs] for a in runs])
    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=delta,
    )
    labels = clustering.fit(dist).labels_
    return sorted(Counter(labels).values(), reverse=True)


def polarity_flip_rate(runs):
    signs = {}
    counts = Counter()
    for r in runs:
        for s, t, p in r:
            signs.setdefault((s, t), set()).add(p)
            counts[(s, t)] += 1
    seen = [k for k, c in counts.items() if c >= 2]
    if not seen:
        return 0.0
    flipped = sum(len(signs[k]) > 1 for k in seen)
    return flipped / len(seen)


def jaccard(a, b):
    union = a | b
    if not union:
        return 1.0
    return len(a & b) / len(union)


def f1(a, b):
    if not a and not b:
        return 1.0
    return 2 * len(a & b) / (len(a) + len(b))


def _jaccard_counts(inter, a, b):
    denom = a + b - inter
    return np.where(denom > 0, inter / np.maximum(denom, 1), 1.0)


def _f1_counts(inter, a, b):
    denom = a + b
    return np.where(denom > 0, 2 * inter / np.maximum(denom, 1), 1.0)


FROM_COUNTS = {
    jaccard: _jaccard_counts,
    f1: _f1_counts,
}


def pairwise(runs, fn):
    if len(runs) < 2:
        return float("nan")
    _, x = incidence(runs)
    inter = x @ x.T
    n = x.sum(axis=1)
    i, j = np.triu_indices(len(runs), k=1)
    return float(np.mean(FROM_COUNTS[fn](inter[i, j], n[i], n[j])))


def prf(pred, gold):
    tp = len(pred & gold)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(gold) if gold else 0.0
    if precision + recall:
        f1_score = 2 * precision * recall / (precision + recall)
    else:
        f1_score = 0.0
    return precision, recall, f1_score


def prf_fidelity(pred, gold, signed, pairs):
    filtered = frozenset(
        link for link in pred
        if link not in gold or link in signed or link[:2] in pairs
    )
    hit = frozenset(
        link for link in filtered
        if link in signed or link[:2] in pairs
    )
    total_stated = len(signed) + len(pairs)
    precision = len(hit) / len(filtered) if filtered else 0.0
    if total_stated:
        matched_pairs = len({link[:2] for link in hit} & pairs)
        recall = (len(hit & signed) + matched_pairs) / total_stated
    else:
        recall = 0.0
    if precision + recall:
        f1_score = 2 * precision * recall / (precision + recall)
    else:
        f1_score = 0.0
    return precision, recall, f1_score


def recall_unstated(pred, gold, signed, pairs):
    unstated = {
        link for link in gold
        if link not in signed and link[:2] not in pairs
    }
    if not unstated:
        return float("nan")
    return len(pred & unstated) / len(unstated)


def discrimination_fidelity(p, gold, signed, pairs):
    filtered = {
        link: val for link, val in p.items()
        if link not in gold or link in signed or link[:2] in pairs
    }
    stated = {
        link for link in filtered
        if link in signed or link[:2] in pairs
    }
    return discrimination(filtered, stated)


def polarity_accuracy(pred, gold):
    gold_map = {(s, t): p for s, t, p in gold}
    matched = [(s, t, p) for s, t, p in pred if (s, t) in gold_map]
    if not matched:
        return float("nan")
    correct = sum(gold_map[(s, t)] == p for s, t, p in matched)
    return correct / len(matched)


def discrimination(p, gold, pad=False):
    items = set(p) | (gold if pad else set())
    y = [x in gold for x in items]
    scores = [p.get(x, 0.0) for x in items]
    if len(set(y)) < 2:
        return float("nan"), float("nan")
    return roc_auc_score(y, scores), average_precision_score(y, scores)


def incidence(runs, min_runs=1, extra=frozenset()):
    counts = Counter(x for r in runs for x in r)
    kept = {x for x, n in counts.items() if n >= min_runs}
    units = sorted(kept | extra)
    idx = {u: j for j, u in enumerate(units)}
    x = np.zeros((len(runs), len(units)), dtype=np.float32)
    for i, r in enumerate(runs):
        for u in r:
            j = idx.get(u)
            if j is not None:
                x[i, j] = 1.0
    return units, x


def alpha(x):
    m, u = x.shape
    n1 = x.sum(axis=0)
    n = m * u
    do = (n1 * (m - n1)).sum() / (m - 1)
    de = n1.sum() * (n - n1.sum())
    if not de:
        return 1.0
    return 1 - (n - 1) * do / de


def ac1(x):
    m, _ = x.shape
    n1 = x.sum(axis=0)
    pa = ((n1 * (n1 - 1) + (m - n1) * (m - n1 - 1)) / (m * (m - 1))).mean()
    pi = (n1 / m).mean()
    pe = 2 * pi * (1 - pi)
    if pe >= 1:
        return 1.0
    return (pa - pe) / (1 - pe)


def bootstrap(runs, stat, key, b=1000, level=0.95):
    g = rng(key)
    n = len(runs)
    draws = []
    for _ in range(b):
        sample = [runs[i] for i in g.integers(n, size=n)]
        draws.append(stat(sample))
    q_lo = 100 * (1 - level) / 2
    q_hi = 100 * (1 + level) / 2
    lo, hi = np.nanpercentile(draws, [q_lo, q_hi])
    return stat(runs), float(lo), float(hi)
