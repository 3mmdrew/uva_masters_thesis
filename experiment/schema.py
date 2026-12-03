"""Extraction prompt and output schema."""

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

PROMPT_DIR = Path(__file__).with_name("prompt")
SYSTEM = (PROMPT_DIR / "system.txt").read_text().strip()
USER_TEMPLATE = (PROMPT_DIR / "user.txt").read_text().strip()
SLOT = "{DOCUMENT}"

SIZED_ANCHOR = "that it describes or states."
SIZED_HINT = SIZED_ANCHOR + " The diagram has {n} variables."
SIZES = {
    "social_norms": 10,
    "depressive_symptoms": 14,
    "emergency_department": 33,
}
assert USER_TEMPLATE.count(SLOT) == 1


class Variable(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str


class Link(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str
    target: str
    polarity: Literal["+", "-"]


class CLD(BaseModel):
    model_config = ConfigDict(extra="forbid")
    variables: list[Variable]
    links: list[Link]


def json_schema() -> dict:
    return CLD.model_json_schema()


def user_template(sized: bool = False) -> str:
    if sized:
        return USER_TEMPLATE.replace(SIZED_ANCHOR, SIZED_HINT)
    return USER_TEMPLATE


def messages(document: str, sized_document: str | None = None) -> list[dict]:
    template = user_template(sized_document is not None)
    template = template.replace("{n}", str(SIZES.get(sized_document)))
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": template.replace(SLOT, document)},
    ]


def prompt_hash(sized: bool = False) -> str:
    h = hashlib.sha256()
    parts = (
        SYSTEM,
        user_template(sized),
        json.dumps(json_schema(), sort_keys=True),
    )
    for part in parts:
        h.update(part.encode())
        h.update(b"\x00")
    return h.hexdigest()


def check(cld: CLD) -> tuple[list[Link], set[str], dict[str, int]]:
    violations = {
        "empty_label": 0,
        "self_link": 0,
        "duplicate": 0,
        "polarity_conflict": 0,
        "undeclared_endpoint": 0,
        "isolated_variable": 0,
    }
    declared = {var.label.strip() for var in cld.variables}
    if "" in declared:
        violations["empty_label"] += 1
        declared.discard("")

    seen: dict[tuple[str, str], set[str]] = {}
    for link in cld.links:
        source = link.source.strip()
        target = link.target.strip()
        if not source or not target:
            violations["empty_label"] += 1
            continue
        if source == target:
            violations["self_link"] += 1
            continue
        signs = seen.setdefault((source, target), set())
        if link.polarity in signs:
            violations["duplicate"] += 1
        signs.add(link.polarity)

    links = []
    for (source, target), signs in seen.items():
        if len(signs) > 1:
            violations["polarity_conflict"] += 1
            continue
        polarity = next(iter(signs))
        links.append(Link(source=source, target=target, polarity=polarity))

    endpoints = set()
    for link in links:
        endpoints.add(link.source)
        endpoints.add(link.target)

    violations["undeclared_endpoint"] = len(endpoints - declared)
    violations["isolated_variable"] = len(declared - endpoints)
    return links, declared | endpoints, violations


if __name__ == "__main__":
    schema_path = PROMPT_DIR / "schema.json"
    schema_path.write_text(json.dumps(json_schema(), indent=2) + "\n")
    print(prompt_hash())
