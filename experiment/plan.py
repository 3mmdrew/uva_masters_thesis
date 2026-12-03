"""Request manifest generation and verification."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from experiment import audit, schema

ROOT = Path(__file__).parents[1]
MANIFEST = ROOT / "data" / "manifest.jsonl"
DOCUMENTS = ["social_norms", "depressive_symptoms", "emergency_department"]
MASTER_SEED = 20261015
N = 100
N_PILOT = 30
MAX_TOKENS = 50_000
AUDIT_MAX_TOKENS = 128

QWEN = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.05}
LLAMA = {"temperature": 0.6, "top_p": 0.9}
GREEDY = {"temperature": 0.0}

MODELS = {
    "qwen7b": {
        "hf": "Qwen/Qwen2.5-7B-Instruct",
        "params": 7,
        "tp": 1,
        "n_g": 10,
        "pins": QWEN,
        "stages": ["failfast", "main", "audit", "control"],
    },
    "qwen14b": {
        "hf": "Qwen/Qwen2.5-14B-Instruct",
        "params": 14,
        "tp": 1,
        "n_g": 10,
        "pins": QWEN,
        "stages": ["failfast", "main", "audit"],
    },
    "qwen32b": {
        "hf": "Qwen/Qwen2.5-32B-Instruct",
        "params": 32,
        "tp": 2,
        "n_g": 10,
        "pins": QWEN,
        "stages": ["failfast", "main", "audit", "pilot"],
    },
    "qwen72b": {
        "hf": "Qwen/Qwen2.5-72B-Instruct",
        "params": 72,
        "tp": 4,
        "n_g": 5,
        "pins": QWEN,
        "stages": ["failfast", "main", "audit"],
    },
    "llama8b": {
        "hf": "meta-llama/Llama-3.1-8B-Instruct",
        "params": 8,
        "tp": 1,
        "n_g": 10,
        "pins": LLAMA,
        "stages": ["failfast", "main", "audit"],
    },
    "llama70b": {
        "hf": "meta-llama/Llama-3.1-70B-Instruct",
        "params": 70,
        "tp": 4,
        "n_g": 5,
        "pins": LLAMA,
        "stages": ["failfast", "main", "audit"],
    },
}

SIZED = {
    "qwen14b": ["emergency_department"],
    "qwen72b": ["emergency_department"],
    "qwen32b": ["depressive_symptoms"],
}
for _m in SIZED:
    MODELS[_m]["stages"].append("sized")

N_EXTEND = 400
EXTEND = {
    m: [d for d in DOCUMENTS if (m, d) != ("llama8b", "depressive_symptoms")]
    for m in MODELS
}
for _m in EXTEND:
    MODELS[_m]["stages"].append("extend")


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def conditions(model: str, stage: str) -> list[tuple[str, dict, int]]:
    m = MODELS[model]
    if stage == "failfast":
        return [("greedy", GREEDY, 1)]
    if stage == "main":
        return [("sampled", m["pins"], N), ("greedy", GREEDY, m["n_g"])]
    if stage == "pilot":
        out = []
        for temp in (0.2, 0.5, 0.8):
            pins = dict(m["pins"])
            pins["temperature"] = temp
            out.append((f"T{temp}", pins, N_PILOT))
        return out
    if stage == "audit":
        return [("guided", GREEDY, audit.N_ITEMS), ("general", GREEDY, audit.N_ITEMS)]
    if stage == "control":
        return [("greedy", GREEDY, 10)]
    if stage == "sized":
        return [("sized", m["pins"], N), ("sized_greedy", GREEDY, m["n_g"])]
    if stage == "extend":
        return [("sampled", m["pins"], N_EXTEND)]
    raise ValueError(stage)


def _stage_documents(model: str, stage: str) -> list[str]:
    if stage == "failfast":
        return DOCUMENTS[-1:]
    if stage == "sized":
        return SIZED[model]
    if stage == "extend":
        return EXTEND[model]
    return DOCUMENTS


def requests(model: str):
    extraction_hash = schema.prompt_hash()
    hashes = {
        "audit": audit.prompt_hash(),
        "sized": schema.prompt_hash(sized=True),
    }
    for stage in MODELS[model]["stages"]:
        for doc in _stage_documents(model, stage):
            wave_id = f"{model}.{stage}.{doc}"
            wave = []
            for cond, pins, reps in conditions(model, stage):
                for rep in range(reps):
                    key = f"{model}:{doc}:{stage}:{cond}:{rep}"
                    wave.append({
                        "run_id": sha(key)[:16],
                        "wave_id": wave_id,
                        "model": model,
                        "document": doc,
                        "stage": stage,
                        "condition": cond,
                        "repetition": rep,
                        "seed": int(sha(f"{MASTER_SEED}:{key}")[:8], 16),
                        "pins": pins,
                        "max_tokens": AUDIT_MAX_TOKENS if stage == "audit" else MAX_TOKENS,
                        "prompt_hash": hashes.get(stage, extraction_hash),
                    })
            random.Random(f"{MASTER_SEED}:{wave_id}").shuffle(wave)
            for pos, row in enumerate(wave):
                item = dict(row)
                item["position"] = pos
                yield item


def check(records_dir: Path, rows: list[dict]) -> dict[str, set]:
    recs = {}
    for path in Path(records_dir).rglob("*.jsonl"):
        with path.open() as f:
            for line in f:
                rec = json.loads(line)
                recs[rec["run_id"]] = rec["prompt_hash"]

    plan_map = {r["run_id"]: r["prompt_hash"] for r in rows}
    shared = plan_map.keys() & recs.keys()
    return {
        "missing": plan_map.keys() - recs.keys(),
        "extra": recs.keys() - plan_map.keys(),
        "hash_mismatch": {k for k in shared if plan_map[k] != recs[k]},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        metavar="DIR",
        help="records directory; only models with records are checked",
    )
    args = parser.parse_args()
    if args.check:
        with MANIFEST.open() as f:
            rows = [json.loads(line) for line in f]
        present = {p.name for p in Path(args.check).iterdir() if p.is_dir()}
        selected = [r for r in rows if r["model"] in present]
        result = check(args.check, selected)
        for key, val in result.items():
            print(f"{key}: {len(val)}", sorted(val)[:5])
        raise SystemExit(bool(result["extra"] or result["hash_mismatch"]))

    count = 0
    with MANIFEST.open("w") as f:
        for model in MODELS:
            for req in requests(model):
                f.write(json.dumps(req) + "\n")
                count += 1
    print(MANIFEST, count, "requests")
