"""Generate and archive request waves for one model."""

import argparse
import json
import os
import time
from pathlib import Path

from experiment import audit, schema
from experiment.plan import MANIFEST, MODELS, ROOT


def parse(text: str) -> dict:
    try:
        cld = schema.CLD.model_validate_json(text)
    except ValueError as e:
        first_line = str(e).splitlines()[0][:200]
        return {"valid": False, "check": None, "error": first_line}
    _, _, violations = schema.check(cld)
    return {"valid": True, "check": violations, "error": None}


def run(engine, rows: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    job = os.environ.get("SLURM_JOB_ID")
    step = os.environ.get("SLURM_STEP_ID", "0")

    manifest = dict(engine.info)
    manifest.update({
        "slurm_job_id": job,
        "slurm_step_id": step,
        "prompt_hash": schema.prompt_hash(),
        "git": os.environ.get("GIT_COMMIT"),
    })
    (out / f"job_manifest.{job}.{step}.json").write_text(json.dumps(manifest, indent=2))

    waves: dict[str, list[dict]] = {}
    for row in rows:
        waves.setdefault(row["wave_id"], []).append(row)

    for wave_id, wave in waves.items():
        path = out / f"{wave_id}.jsonl"
        if path.exists():
            continue

        is_audit = wave[0]["stage"] == "audit"
        if is_audit:
            prompts = [
                engine.prompt_ids(audit.messages(r["document"], r["repetition"], r["condition"]))
                for r in wave
            ]
        else:
            doc_path = ROOT / "data" / "inputs" / f"{wave[0]['document']}.txt"
            doc_text = doc_path.read_text()
            sized_doc = wave[0]["document"] if wave[0]["stage"] == "sized" else None
            prompt = engine.prompt_ids(schema.messages(doc_text, sized_doc))
            prompts = [prompt] * len(wave)

        max_prompt_len = max(len(ids) for ids, _ in prompts)
        max_tokens = min(wave[0]["max_tokens"], engine.max_model_len - max_prompt_len)
        base = {
            "max_tokens": max_tokens,
            "slurm_job_id": job,
            "slurm_step_id": step,
        }

        t0 = time.time()
        if max_tokens <= 0:
            rejected = {
                "text": "",
                "finish_reason": "rejected",
                "error": "prompt longer than max_model_len",
            }
            outs = [rejected] * len(wave)
        else:
            prompt_id_list = [ids for ids, _ in prompts]
            gen_params = []
            for r in wave:
                p = dict(r["pins"])
                p["seed"] = r["seed"]
                p["max_tokens"] = max_tokens
                gen_params.append(p)
            outs = engine.generate(prompt_id_list, gen_params, constrained=not is_audit)

        wave_end = time.time()
        timing = {"wave_start": t0, "wave_end": wave_end}

        tmp = path.with_suffix(".tmp")
        with tmp.open("w") as f:
            for r, out_row, (ids, prompt_sha) in zip(wave, outs, prompts):
                if is_audit:
                    checked = {
                        "valid": out_row["finish_reason"] == "stop",
                        "check": None,
                        "error": None,
                    }
                else:
                    checked = parse(out_row["text"])

                record = dict(r)
                record.update(base)
                record["prompt_sha"] = prompt_sha
                record["prompt_tokens"] = len(ids)
                record.update(out_row)
                record.update(checked)
                record.update(timing)
                f.write(json.dumps(record, default=str) + "\n")

        tmp.rename(path)
        print(wave_id, len(wave), f"{wave_end - t0:.0f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--stages", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--documents", nargs="*", default=None)
    args = parser.parse_args()

    rows = []
    with MANIFEST.open() as f:
        for line in f:
            r = json.loads(line)
            if r["model"] != args.model or r["stage"] not in args.stages:
                continue
            if args.documents is not None and r["document"] not in args.documents:
                continue
            rows.append(r)

    assert rows, "no requests match"
    from experiment.engine import Engine

    model_cfg = MODELS[args.model]
    engine = Engine(model_cfg["hf"], model_cfg["tp"], schema.json_schema())
    run(engine, rows, Path(args.out) / args.model)
