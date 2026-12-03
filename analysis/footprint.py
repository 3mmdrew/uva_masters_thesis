"""Compute GPU-hour and SBU footprint of the generation runs."""

import sys
from pathlib import Path

import pandas as pd

from analysis.common import RESULTS
from experiment import plan

SBU_PER_GPU_HOUR = 192


def footprint(records, jobs, out=RESULTS):
    waves = {}
    step_keys = []
    for r in records:
        wkey = (r["slurm_job_id"], r["slurm_step_id"], r["wave_start"])
        waves[wkey] = r["wave_end"] - r["wave_start"]
        step_keys.append((r["slurm_job_id"], r["slurm_step_id"]))

    req_counts = pd.Series(step_keys).value_counts()
    hf_to_model = {m["hf"]: k for k, m in plan.MODELS.items()}

    rows = []
    for (job, step), j in jobs.items():
        wave_s = sum(
            s for (jb, st, _), s in waves.items() if (jb, st) == (job, step)
        )
        n_waves = sum((jb, st) == (job, step) for jb, st, _ in waves)
        load_s = j.get("stage_seconds", 0) + j["load_seconds"]
        rows.append({
            "model": hf_to_model[j["model"]],
            "tp": j["tp"],
            "requests": int(req_counts.get((job, step), 0)),
            "waves": n_waves,
            "load_hours": load_s / 3600,
            "wave_hours": wave_s / 3600,
            "gpu_hours": (load_s + wave_s) * j["tp"] / 3600,
        })

    df = pd.DataFrame(rows)
    df = df.groupby("model").agg(
        tp=("tp", "first"),
        steps=("tp", "size"),
        waves=("waves", "sum"),
        requests=("requests", "sum"),
        load_hours=("load_hours", "sum"),
        wave_hours=("wave_hours", "sum"),
        gpu_hours=("gpu_hours", "sum"),
    )
    df["sbu"] = df.gpu_hours * SBU_PER_GPU_HOUR
    out.mkdir(parents=True, exist_ok=True)
    df.reset_index().to_csv(out / "footprint.csv", index=False)
    return df


if __name__ == "__main__":
    from analysis.load import load

    records, jobs = load(sys.argv[1])
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else RESULTS
    footprint(records, jobs, out_dir)
