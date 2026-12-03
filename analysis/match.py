"""Map expert reference diagrams through the canonical vocabulary."""

import csv
import json
from pathlib import Path

from analysis.canonicalise import assign_gold, map_links

GOLD = Path(__file__).parents[1] / "data" / "gold"

ANTONYMS: dict[str, dict[str, tuple[str, bool]]] = {
    "social_norms": {
        "Body Mass Index (BMI)": ("bmi", False),
        "Norm BMI": ("norm", False),
    },
    "depressive_symptoms": {},
    "emergency_department": {
        "Acute care demand leading to an ED visit": ("older persons' ED visits", False),
    },
}

SIGNED = {"A1", "A2", "B1"}


def gold_links(doc):
    data = json.loads((GOLD / f"{doc}.json").read_text())
    return [(e["source"], e["target"], e["polarity"]) for e in data["links"]]


def tiers(doc):
    out = {}
    with (GOLD / "provenance.csv").open() as f:
        for row in csv.DictReader(f):
            if row["document"] == doc:
                key = (row["source"], row["target"], row["polarity"])
                out[key] = row["tier"]
    return out


def gold_tiers(doc, kappa, embed):
    links = gold_links(doc)
    labels = set()
    for s, t, _ in links:
        labels.add(s)
        labels.add(t)

    gold_spec = {x: ANTONYMS[doc].get(x, (x, False)) for x in labels}
    gmap = assign_gold(gold_spec, kappa, embed)
    full = map_links(links, gmap)
    tier_map = tiers(doc)

    result = {}
    for s, t, p in links:
        for mapped in map_links([(s, t, p)], gmap):
            if mapped in full:
                result[mapped] = tier_map[(s, t, p)]
    return result


def sets(ct):
    full = frozenset(ct)
    signed = frozenset(link for link, tier in ct.items() if tier in SIGNED)
    pairs = frozenset((s, t) for (s, t, _), tier in ct.items() if tier == "B2")
    return full, signed, pairs


def gold_sets(doc, kappa, embed):
    return sets(gold_tiers(doc, kappa, embed))
