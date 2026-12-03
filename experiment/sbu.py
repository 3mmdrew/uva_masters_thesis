"""Project SBU cost of the full schedule from measured waves."""

import json
import sys
from pathlib import Path

from experiment.plan import MODELS, requests

SBU_PER_GPU_HOUR = 192


def measured(records_dir: Path) -> dict[str, dict]:
    out = {}
    for model_dir in Path(records_dir).iterdir():
        if model_dir.name not in MODELS:
            continue
        waves = {}
        for path in model_dir.glob("*.jsonl"):
            with path.open() as f:
                for line in f:
                    r = json.loads(line)
                    if r["stage"] == "audit":
                        continue
                    wid = r["wave_id"]
                    prev_count = waves.get(wid, (0.0, 0))[1]
                    waves[wid] = (r["wave_end"] - r["wave_start"], prev_count + 1)

        loads = []
        for p in model_dir.glob("job_manifest.*.json"):
            loads.append(json.loads(p.read_text()).get("load_seconds", 0))

        total_requests = sum(count for _, count in waves.values())
        if total_requests == 0:
            continue

        total_secs = sum(secs for secs, _ in waves.values())
        out[model_dir.name] = {
            "sec_per_request": total_secs / total_requests,
            "load_seconds": max(loads) if loads else 0,
            "requests": total_requests,
        }
    return out


def project(measurements: dict[str, dict]) -> dict[str, float]:
    ref_model, ref_stats = next(iter(measurements.items()))
    sbu = {}
    for name, cfg in MODELS.items():
        if name in measurements:
            scale = 1.0
            stats = measurements[name]
        else:
            scale = (
                cfg["params"]
                / MODELS[ref_model]["params"]
                * MODELS[ref_model]["tp"]
                / cfg["tp"]
            )
            stats = ref_stats

        sec_per_req = stats["sec_per_request"]
        load_sec = stats["load_seconds"]
        n_reqs = sum(1 for r in requests(name) if r["stage"] != "audit")
        total_sec = n_reqs * sec_per_req * scale + load_sec * scale
        sbu[name] = total_sec / 3600 * cfg["tp"] * SBU_PER_GPU_HOUR
    return sbu


if __name__ == "__main__":
    m = measured(Path(sys.argv[1]))
    print("measured:", json.dumps(m, indent=1))
    projected = project(m)
    for k, v in projected.items():
        print(f"{k:10s} {v:7.0f} SBU")
    print(f"{'total':10s} {sum(projected.values()):7.0f} SBU")
