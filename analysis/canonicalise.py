"""Canonicalise raw variable labels per document."""

import csv
import re
import sys
from collections import Counter
from typing import Callable

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from analysis.common import ANALYSIS_SEED, RESULTS, rng

E = "sentence-transformers/all-MiniLM-L6-v2"
DELTA = 0.10
N_AUDIT = 100

DIRECTIONAL = {
    "increased": False,
    "increase in": False,
    "increase of": False,
    "increasing": False,
    "higher": False,
    "more": False,
    "greater": False,
    "rising": False,
    "elevated": False,
    "improved": False,
    "improvement in": False,
    "decreased": True,
    "decrease in": True,
    "decrease of": True,
    "decreasing": True,
    "reduced": True,
    "reduction in": True,
    "reduction of": True,
    "reducing": True,
    "lower": True,
    "less": True,
    "fewer": True,
    "lack of": True,
    "loss of": True,
    "poor": True,
    "insufficient": True,
    "inadequate": True,
}

ALIASES = {
    "cognitive emotion regulation questionnaire - rumination subscale": "rumination",
    "cognitive emotion regulation questionnaire rumination subscale": "rumination",
    "cognitive emotion regulation": "rumination",
    "daily hassles scale": "daily hassle",
    "self-report inventory of depressive symptomatology": "depressive symptom",
    "five facet mindfulness questionnaire": "mindfulness",
    "ucla loneliness scale": "loneliness",
    "multi-dimensional scale of perceived social support": "perceived social support",
    "social support": "perceived social support",
    "perceived stress scale": "perceived stress",
    "pittsburgh sleep quality index": "sleep disturbance",
    "sedentary behavior": "physical inactivity",
    "sedentary behavior questionnaire": "physical inactivity",
    "public goods game": "prosocial behavior",
    "public goods game contribution": "prosocial behavior",
    "prosocail behavior": "prosocial behavior",
    "prosocia behavior": "prosocial behavior",
    "prososcial behavior": "prosocial behavior",
    "prospective behavior": "prosocial behavior",
    "il-6": "proinflammatory processe",
    "interleukin 6": "proinflammatory processe",
    "proinflammatory cytokine": "proinflammatory processe",
    "tnf-alpha": "proinflammatory processe",
    "tumor necrosis factor alpha": "proinflammatory processe",
    "il-10": "anti-inflammatory processe",
    "interleukin 10": "anti-inflammatory processe",
    "anti-inflammatory cytokine": "anti-inflammatory processe",
    "tumor necrosis factor alpha interleukin 6": "proinflammatory processe",
    "perinflammatory processe": "proinflammatory processe",
    "prosocia lbehavior": "prosocial behavior",
    "cerq-r": "rumination",
    "education": "education level",
    "highest completed education level": "education level",
    "behavioral dark blue": "behavioral",
    "behavioral factor": "behavioral",
    "behavioral variable": "behavioral",
    "biological factor": "biological",
    "biological variable": "biological",
    "biological yellow": "biological",
    "psychological factor": "psychological",
    "psychological light blue": "psychological",
    "psychological variable": "psychological",
    "social factor": "social",
    "social red": "social",
    "social variable": "social",
    "substance abuse": "chronic addiction",
    "cognitive impairment": "cognitive disorder",
    "desire to maintain independence": "need for autonomy",
    "diagnosis resource": "diagnostic resource",
    "diagonal resource": "diagnostic resource",
    "quality of care": "healthcare professional quality of care",
    "time shortage": "time",
    "healthcare professional time": "time",
    "healthcare system organization": "organizational structure",
    "therapy adherence": "therapy compliance",
    "healthcare professional education": "healthcare professional schooling",
    "healthcare professional s education": "healthcare professional schooling",
    "healthcare professional knowledge": "healthcare professional schooling",
    "healthcare professional s knowledge": "healthcare professional schooling",
    "healthcare professional signaling": "functioning of the healthcare professional",
    "healthcare professional s signaling ability": "functioning of the healthcare professional",
    "coordination of care": "functioning of the healthcare professional",
    "healthcare professional coordination": "functioning of the healthcare professional",
    "healthcare professional s coordination of care": "functioning of the healthcare professional",
    "ed visit": "older persons ed visit",
    "patient s ed visit": "older persons ed visit",
    "multimorbidity": "multi-morbidity",
    "healthcare professional s time": "time",
    "time for healthcare professional": "time",
    "gp s time shortage": "time",
    "gp s knowledge of geriatric problem": "healthcare professional schooling",
    "geriatric medicine education": "healthcare professional schooling",
    "gp s education": "healthcare professional schooling",
    "gp s quality of care": "healthcare professional quality of care",
    "care capacity": "capacity",
    "emergency department visit": "older persons ed visit",
    "availability of alternative": "availability of alternatives for the ed",
    "body weight": "weight",
    "food intake": "total daily energy intake",
    "knowledge of healthy bmi": "healthy bmi",
    "health awareness": "healthy bmi",
    "group-level norms towards body weight": "norm",
    "group-level norm": "norm",
    "social norm": "norm",
    "group-level social norm": "norm",
    "median bmi": "group-level bmi",
    "medbmi": "group-level bmi",
    "baseline metabolic rate": "basal metabolic rate",
    "bmr": "basal metabolic rate",
    "pal": "physical activity level",
    "discrepancy between bmi and iib": "discrepancy between bmi and individual ideal bmi",
    "discrepancy bmiandiib": "discrepancy between bmi and individual ideal bmi",
    "total monthly energy intake": "total daily energy intake",
    "tdei": "total daily energy intake",
    "total monthly energy expenditure": "total daily energy expenditure",
    "tdee": "total daily energy expenditure",
    "iib": "individual ideal bmi",
    "hb": "healthy bmi",
    "scib": "sociocultural ideal bmi",
}
assert not set(ALIASES) & set(ALIASES.values())

NOTATION = re.compile(r"→|⟶|->|<-|<->|=>|\bo-o\b|\beffect on\b", re.IGNORECASE)
_DIRECTIONAL = re.compile(
    r"^(%s)\b\s*"
    % "|".join(sorted(map(re.escape, DIRECTIONAL), key=len, reverse=True))
)


def normalise(label: str) -> tuple[str, bool]:
    s = re.sub(r"[\(\[].*?[\)\]]", " ", label.casefold())
    s = re.sub(r"[^\w\s%-]", " ", s)
    s = " ".join(s.split())
    m = _DIRECTIONAL.match(s)
    flip = False
    if m and len(s) > m.end():
        flip = DIRECTIONAL[m.group(1)]
        s = s[m.end():]
    words = s.split()
    if words:
        w = words[-1]
        if w.endswith("ies") and len(w) > 4:
            w = w[:-3] + "y"
        elif w.endswith("s") and not w.endswith(("ss", "us", "is")) and len(w) > 3:
            w = w[:-1]
        words[-1] = w
    s = " ".join(words)
    return ALIASES.get(s, s), flip


def cluster(
    labels: list[str],
    embed: Callable[[list[str]], np.ndarray],
    delta: float = DELTA,
) -> tuple[np.ndarray, np.ndarray]:
    x = embed(labels)
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    if len(labels) < 2:
        return np.zeros(len(labels), dtype=int), x
    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=delta,
    )
    ids = clustering.fit_predict(x)
    return ids, x


def canonicalise(
    raw: Counter,
    embed: Callable[[list[str]], np.ndarray],
    delta: float = DELTA,
) -> dict:
    norm = {r: normalise(r) for r in raw}
    counts = Counter()
    for r, n in raw.items():
        counts[norm[r][0]] += n

    junk = sorted({norm[r][0] for r in raw if NOTATION.search(r)})
    labels = sorted(set(counts) - set(junk))
    ids, x = cluster(labels, embed, delta)
    cid = dict(zip(labels, ids))

    names = {}
    for c in set(ids):
        members = [lab for lab in labels if cid[lab] == c]
        names[c] = max(members, key=lambda lab: (counts[lab], -len(lab)))

    for j in junk:
        cid[j] = len(names)
        names[cid[j]] = j

    mapping = {r: (cid[t], flip) for r, (t, flip) in norm.items()}
    return {
        "map": mapping,
        "names": names,
        "labels": labels,
        "ids": ids,
        "x": x,
        "counts": counts,
    }


def assign_gold(
    gold: dict[str, tuple[str, bool]],
    kappa: dict,
    embed: Callable,
    delta: float = DELTA,
) -> dict[str, tuple[int, bool]]:
    out = {}
    nxt = max(kappa["names"]) + 1
    centroids = {}
    for c in set(kappa["ids"]):
        centroids[c] = kappa["x"][kappa["ids"] == c].mean(axis=0)

    cs = list(centroids)
    cm = np.stack([centroids[c] for c in cs])
    cm = cm / np.linalg.norm(cm, axis=1, keepdims=True)

    for g, (text, flip) in gold.items():
        t, f2 = normalise(text)
        v = embed([t])[0]
        d = 1 - cm @ (v / np.linalg.norm(v))
        if d.min() <= delta:
            out[g] = (cs[int(d.argmin())], flip ^ f2)
        else:
            out[g] = (nxt, flip ^ f2)
            kappa["names"][nxt] = t
            nxt += 1
    return out


def map_links(
    links: list[tuple[str, str, str]],
    kmap: dict[str, tuple[int, bool]],
) -> frozenset[tuple[int, int, str]]:
    signs: dict[tuple[int, int], set[str]] = {}
    for s, t, p in links:
        cs, fs = kmap[s]
        ct, ft = kmap[t]
        if cs == ct:
            continue
        if fs ^ ft:
            q = "-" if p == "+" else "+"
        else:
            q = p
        signs.setdefault((cs, ct), set()).add(q)

    out = []
    for (s, t), p_set in signs.items():
        if len(p_set) == 1:
            out.append((s, t, next(iter(p_set))))
    return frozenset(out)


def audit_samples(kappa: dict, seed_key: str) -> tuple[list[tuple], list[tuple]]:
    labels = kappa["labels"]
    ids = kappa["ids"]
    x = kappa["x"]
    d = 1 - x @ x.T
    iu = np.triu_indices(len(labels), k=1)
    same = ids[iu[0]] == ids[iu[1]]

    def pairs(idx):
        return [
            (labels[i], labels[j], float(d[i, j]))
            for i, j in zip(iu[0][idx], iu[1][idx])
        ]

    merged_idx = np.flatnonzero(same)
    merged_idx = rng(seed_key).choice(
        merged_idx,
        size=min(N_AUDIT, len(merged_idx)),
        replace=False,
    )
    apart_idx = np.flatnonzero(~same)
    order = np.argsort(d[iu][apart_idx], kind="stable")[:N_AUDIT]
    apart_idx = apart_idx[order]
    return pairs(merged_idx), pairs(apart_idx)


def sentence_embedder(model: str) -> Callable[[list[str]], np.ndarray]:
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(model)

    def _encode(labels):
        return m.encode(
            labels,
            normalize_embeddings=True,
            batch_size=256,
            show_progress_bar=False,
        )

    return _encode


def write(doc: str, raw: Counter, kappa: dict, out=RESULTS) -> None:
    out_dir = out / "canon"
    out_dir.mkdir(parents=True, exist_ok=True)

    sorted_items = sorted(
        kappa["map"].items(),
        key=lambda kv: (kv[1][0], -raw[kv[0]], kv[0]),
    )
    with (out_dir / f"{doc}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["raw", "normalised", "flip", "count", "cluster", "canonical"])
        for r, (c, flip) in sorted_items:
            w.writerow([r, normalise(r)[0], int(flip), raw[r], c, kappa["names"][c]])

    merged, apart = audit_samples(kappa, f"{ANALYSIS_SEED}:canon:{doc}")
    decided = {}
    for p in out_dir.glob(f"{doc}_audit_*.csv"):
        with p.open(newline="") as f:
            for row in csv.DictReader(f):
                if row["decision"]:
                    pair_key = frozenset((row["label_a"], row["label_b"]))
                    decided[pair_key] = row["decision"]

    for name, rows in (("merges", merged), ("nonmerges", apart)):
        with (out_dir / f"{doc}_audit_{name}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["label_a", "label_b", "distance", "decision"])
            for a, b, dist in rows:
                decision = decided.get(frozenset((a, b)), "")
                w.writerow([a, b, dist, decision])


if __name__ == "__main__":
    from analysis.load import load

    records, _ = load(sys.argv[1])
    pools: dict[str, Counter] = {}
    for r in records:
        if r["variables"] is not None:
            pools.setdefault(r["document"], Counter()).update(r["variables"])

    embed = sentence_embedder(E)
    for doc, raw in sorted(pools.items()):
        kappa = canonicalise(raw, embed)
        write(doc, raw, kappa)
        print(
            doc,
            len(raw),
            "raw",
            len(kappa["labels"]),
            "normalised",
            len(kappa["names"]),
            "clusters",
        )
