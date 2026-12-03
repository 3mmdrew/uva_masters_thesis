"""Load archived generation records and job manifests."""

import json
import sys
from collections import Counter
from pathlib import Path

from experiment import plan, schema


def load(runs: Path) -> tuple[list[dict], dict[tuple[str, str], dict]]:
    runs = Path(runs)
    present = {
        p.name for p in runs.iterdir()
        if p.is_dir() and p.name in plan.MODELS
    }
    with plan.MANIFEST.open() as f:
        expected = [json.loads(line) for line in f]
    expected = [r for r in expected if r["model"] in present]

    bad = plan.check(runs, expected)
    if bad["extra"] or bad["hash_mismatch"]:
        raise ValueError({k: sorted(v)[:5] for k, v in bad.items()})

    records = []
    jobs = {}
    for model in sorted(present):
        model_dir = runs / model
        for path in model_dir.glob("job_manifest.*.json"):
            manifest = json.loads(path.read_text())
            jobs[(manifest["slurm_job_id"], manifest["slurm_step_id"])] = manifest

        for path in sorted(model_dir.glob("*.jsonl")):
            with path.open() as f:
                for line in f:
                    rec = json.loads(line)
                    rec["links"] = None
                    rec["variables"] = None
                    if rec["valid"] and rec["stage"] != "audit":
                        cld = schema.CLD.model_validate_json(rec["text"])
                        links, variables, _ = schema.check(cld)
                        rec["links"] = [
                            (e.source, e.target, e.polarity) for e in links
                        ]
                        rec["variables"] = sorted(variables)
                    records.append(rec)
    return records, jobs


if __name__ == "__main__":
    records, jobs = load(sys.argv[1])
    counts = Counter((r["model"], r["stage"]) for r in records)
    for (model, stage), n in sorted(counts.items()):
        valid = sum(
            r["valid"] for r in records
            if r["model"] == model and r["stage"] == stage
        )
        print(f"{model:10} {stage:9} {n:5} records  {valid:5} valid")
    print(len(jobs), "job manifests")
