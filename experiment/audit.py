"""Contamination audit prompts and sentence items."""

import hashlib
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
PROMPT_DIR = Path(__file__).with_name("prompt")
ITEMS = PROMPT_DIR / "audit_items.json"
TEMPLATES = {
    variant: (PROMPT_DIR / f"audit_{variant}.txt").read_text().strip()
    for variant in ("guided", "general")
}
N_ITEMS = 10
SEED = 20261019

ARTICLES = {
    "social_norms": {
        "TITLE": "Social norms and obesity prevalence: From cohort to system dynamics models",
        "AUTHORS": "Crielaard et al.",
        "JOURNAL": "Obesity Reviews",
        "YEAR": "2020",
    },
    "depressive_symptoms": {
        "TITLE": (
            "Triangulation for causal loop diagrams: constructing biopsychosocial models "
            "using group model building, literature review, and causal discovery"
        ),
        "AUTHORS": "Uleman et al.",
        "JOURNAL": "npj Complexity",
        "YEAR": "2024",
    },
    "emergency_department": {
        "TITLE": (
            "A causal loop diagram of older persons' emergency department visits and "
            "interactions of its contributing factors: a group model building approach"
        ),
        "AUTHORS": "Smeekes et al.",
        "JOURNAL": "European Geriatric Medicine",
        "YEAR": "2023",
    },
}


def sentences(text: str) -> list[str]:
    paras = []
    for line in text.splitlines():
        if len(line) > 200 and not line.startswith("#") and "|" not in line:
            paras.append(line)

    candidates = []
    for para in paras:
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z])", para):
            word_count = len(sent.split())
            if 20 <= word_count <= 45 and not re.search(r"[\[\]]", sent):
                candidates.append(sent)
    return candidates


def make_items(document: str) -> list[dict]:
    doc_path = ROOT / "data" / "inputs" / f"{document}.txt"
    pool = sentences(doc_path.read_text())
    sampled = random.Random(f"{SEED}:{document}").sample(pool, N_ITEMS)
    items = []
    for sent in sampled:
        words = sent.split()
        mid = len(words) // 2
        items.append({
            "first": " ".join(words[:mid]),
            "rest": " ".join(words[mid:]),
        })
    return items


def load_items() -> dict[str, list[dict]]:
    return json.loads(ITEMS.read_text())


def messages(document: str, item: int, variant: str) -> list[dict]:
    fields = dict(ARTICLES[document])
    fields["FIRST_PART"] = load_items()[document][item]["first"]
    text = TEMPLATES[variant]
    for key, val in fields.items():
        text = text.replace("{" + key + "}", val)
    return [{"role": "user", "content": text}]


def prompt_hash() -> str:
    h = hashlib.sha256()
    parts = (
        TEMPLATES["guided"],
        TEMPLATES["general"],
        json.dumps(ARTICLES, sort_keys=True),
        ITEMS.read_text(),
    )
    for part in parts:
        h.update(part.encode())
        h.update(b"\x00")
    return h.hexdigest()


if __name__ == "__main__":
    all_items = {doc: make_items(doc) for doc in ARTICLES}
    ITEMS.write_text(json.dumps(all_items, indent=2, ensure_ascii=False) + "\n")
    print(ITEMS, prompt_hash())
