# Running the generation pipeline on Snellius

Everything below runs from the repository root on a Snellius login node. The pipeline itself is documented in `plan.py`, `archive.py` and `engine.py`; this file is only about deploying it.

## 1. One-time setup

```bash
ssh <user>@snellius.surf.nl            # login nodes int4-int6: editing, inspection, job submission only
git init ~/thesis                                                # on Snellius
git -C ~/thesis config receive.denyCurrentBranch updateInstead  # a push updates the checkout, refused if it has local edits
git remote add snellius <user>@snellius.surf.nl:thesis           # on your laptop, in the repository
git push snellius master                                         # on your laptop
apptainer --version                                 # must work on the login node; the jobs assume it is on PATH
```

The code reaches Snellius by `git push` over the same SSH login that SURF documents for `scp` from your own machine ("Transfer files between systems or directories"); the cluster never connects to the Forgejo server, so no access token is stored there. The checkout must be a real git repository because `run.sh` records `git rev-parse HEAD` in every job manifest.

Llama 3.1 is gated on Hugging Face. Accept the licence on the model page, then store a token once:

```bash
apptainer exec "$CONTAINER" hf auth login       # older images: huggingface-cli login
```

The token lands in `~/.cache/huggingface/token`, which `env.sh` points `HF_TOKEN_PATH` at. Models live under `/scratch-shared/$USER/hf`, records under `/scratch-shared/$USER/runs`, and each job copies its records to `$HOME/runs` at the end.

Rules of the shared cluster that apply here: no model loading or generation on a login node (the login nodes kill heavy processes automatically); `squeue` is fine, `watch` with an interval under 2 s is not; quota and accounting commands only when needed; no `rsync` on a login node. Apptainer is installed system-wide, so no module is needed; it needs user namespaces, which SURF has disabled at times. After any pause, check first: `cat /proc/sys/user/max_user_namespaces` (must be above 0) and `apptainer exec $CONTAINER python3 -c "import vllm; print(vllm.__version__)"` (0.19.0).

## 2. Download the models (staging partition)

```bash
./experiment/slurm/submit.sh stage      # max 16 SBU (4 threads x 2 h)
```

This fills `/scratch-shared/$USER/hf` (about 410 GB, well inside the 8 TiB scratch quota) and prints each snapshot path. Scratch-shared is purged 14 days after a file was last modified, so rerun this if the ladder stalls for two weeks. The GPU jobs run with `HF_HUB_OFFLINE=1` and never touch the network.

SURF also hosts Llama 3.1 8B-Instruct and 70B-Instruct under `/projects/2/managed_datasets/llama3`, access by service-desk ticket with a screenshot of the Hugging Face grant. The download above is simpler and gives the Hugging Face layout vLLM expects, so the managed copy is only a fallback if the download is slow. Qwen 2.5 is not hosted.

## 3. Smoke test and Gate A

```bash
./experiment/slurm/submit.sh smoke                        # Qwen 7B, Emergency only, max 192 SBU (1 H100 x 1 h)
```

The smoke job runs the fail-fast stage (one greedy request), one full main wave (110 requests) and one contamination-audit wave (20 short unconstrained requests) through the real engine and writes to `/scratch-shared/$USER/runs-smoke/qwen7b/`. When it has finished:

```bash
cat slurm-<jobid>.out                                                     # one line per wave: id, size, seconds
python3 -c "import json;print(json.load(open('/scratch-shared/$USER/runs-smoke/qwen7b/job_manifest.<jobid>.0.json')))"
apptainer exec -B /scratch-shared "$CONTAINER" python3 -m experiment.sbu /scratch-shared/$USER/runs-smoke
```

Check three things before going on: every record in the wave file has `valid: true` (or an explainable error), no field in the job manifest that matters came back `null` (`revision`, `logprobs_mode`, `cached_tokens` in the records), and the projected total from `sbu.py` fits the grant. The projection scales the measured 7B throughput by parameter count, so treat it as an upper bound with a wide margin. If it does not fit, descope before submitting anything else. This is also the point where the prompt is frozen.

## 4. The ladder: one template per job

Before every submission, commit on your own machine and `git push snellius master` (also push to `origin`). `updateInstead` refuses the push if the cluster checkout has local edits, so `git status` there stays clean: the job manifest records only the commit hash, so uncommitted changes on the cluster would run without a trace. Never edit files in `~/thesis` on Snellius.

Every job follows the same template; `[S]` is the Snellius login node in `~/thesis`, `[M]` your own machine in the repository. Jobs of different models may queue at the same time; never two jobs of the same model.

```bash
# [S] 1. submit (state the maximum SBU first)
git log -1 --oneline && git status --short && squeue -u $USER      # expected commit, clean, no job of this model
./experiment/slurm/submit.sh MODEL
tail -F slurm-JOBID.out            # expected: "stage ... Ns", "Loading weights took ...", one line per wave, then the plan check

# [S] 2. check
sacct -j JOBID -X --format=JobID,Elapsed,State,AllocTRES%60          # COMPLETED; SBU = billing x elapsed hours
grep -E "^stage|Loading weights took|^(qwen|llama)|missing|extra|hash_mismatch|Error" slurm-JOBID.out   # extra: 0, hash_mismatch: 0
ls ~/runs/MODEL/ && du -sh ~/runs/MODEL                              # the copy to home happens only after a passed check
budget-overview | grep -E "balance|left"

# [M] 3. copy and verify locally
scp -r USER@snellius.surf.nl:runs/MODEL data/runs/
uv run python -m experiment.plan --check data/runs                   # missing waves only print; extra or wrong-hash records exit non-zero
```

| Job | `MODEL` | GPUs | Max SBU | Extra check |
|---|---|---|---|---|
| 1 | `qwen7b` | 1 | 192 | two engines (main, then the batch-invariant control): the second job manifest must show `"batch_invariant": "1"` |
| 2 | `qwen14b` | 1 | 192 | `Loading weights took` must be seconds, not ~54 s, before any 2- or 4-GPU job |
| 3 | `qwen32b` | 2 | 384 | its load time sets the walltime of the 4-GPU jobs |
| 4 | `qwen32b-pilot` | 2 | 384 | pilot waves land in `~/runs/qwen32b/`; re-copy that directory |
| 5 | `qwen72b` | 4 | 576 | `budget-overview` must show at least 576 SBU left for submit, or Slurm refuses the job (45 min walltime; the other jobs are 1 h) |
| 6 | `llama8b` | 1 | 192 | Llama decoding defaults (T 0.6, top-p 0.9) in the records' `pins` |
| 7 | `llama70b` | 4 | 576 | as job 5 |

Expected cost is far below the maximum (about 15, 20, 60, 50, 120, 15, 120 SBU): SBUs are charged for elapsed time at one-second resolution. Every job is at most one hour so that it lands on the short-job nodes; the 32B pilot is therefore its own job. GPU nodes are accounted in quarters (1 GPU, 16 cores, 180 GiB), and the three allocations sit exactly on quarter, half and full node.

Watch progress with `squeue -u $USER` and `tail -F slurm-JOBID.out` (per-wave lines appear as they happen; Python runs unbuffered). `budget-overview` includes today's jobs; `accinfo` is updated once a day.

Every job starts with the fail-fast stage, then the main stage, then the contamination audit (one short unconstrained wave per document, on the model already loaded), then any extra stage. At the end it runs the plan-versus-records check and copies its records to `$HOME/runs/<model>/` (there is no project space; home is backed up nightly and the archive is about 70 MB).

## 5. If a job times out or fails

Resubmit the same `submit.sh` line. Each wave is one file, written only when the whole wave is done, and `archive.py` skips waves whose file exists, so a resubmission continues from the first missing wave. Never have two jobs of the same model running at once: they would both generate the same missing wave. The new job gets its own `job_manifest.<jobid>.<step>.json`; records carry the job ID that produced them. Jobs are submitted with `--no-requeue`, so after a node failure Slurm does not restart the job under the same ID; resubmit it yourself.

A failed job does not copy to `~/runs`; its finished waves are on scratch. To see what is missing, copy the model directory from `/scratch-shared/$USER/runs/` to your machine (step 3 of the template, with the scratch path) and run `plan.py --check` there. Missing waves only print; a non-zero exit means a record is not in the manifest or was produced under a different prompt hash, and `run.sh` then stops before the copy to home. If a job dies at startup with "Failed to create user namespace", the node has user namespaces disabled; resubmit, it lands elsewhere.

## 6. Keeping the records

Scratch is purged and the home backup ends with the account. Copy each model's records to your machine when its job has passed (step 3 of the template); do not wait for the end of the ladder. The guides ask that `rsync` not run on the login nodes, and `scp` is enough for this size:

```bash
scp -r <user>@snellius.surf.nl:runs data/   # from your laptop; data/runs is gitignored
```

The analysis stage reads `data/runs/<model>/<wave_id>.jsonl` plus the job manifests.

## 7. Resuming after a pause

Everything the GPU jobs need is on scratch and may have been purged; everything that decides what to run is in git and in the records. To pick the ladder up again, on any day:

```bash
# [M]
cd ~/Desktop/Thesis && git status --short && git push snellius master     # clean; the cluster checkout matches
# [S] in ~/thesis
cat /proc/sys/user/max_user_namespaces                                     # above 0, or Apptainer cannot start (section 1)
./experiment/slurm/submit.sh stage      # max 16 SBU, about 15 min if the weights were purged, seconds if not; safe to run every time
tail -F slurm-JOBID.out                 # expect six snapshot paths
ls /scratch-shared/$USER/runs/          # finished waves still here? if not, nothing is lost: ~/runs and data/runs on your machine hold the passed jobs
```

Then continue with the next line of the table in section 4. A model whose waves were purged from scratch but passed earlier does not need rerunning: its records are in `~/runs/<model>/` and on your machine. If a model's job had failed and its partial waves are gone, its resubmission simply starts from the first wave again.

## 8. What each file does

| File | Role |
|---|---|
| `slurm/env.sh` | Container path, project name, Hugging Face paths; sourced by every job |
| `slurm/stage.sh` | Model download on the `staging` partition |
| `slurm/run.sh` | One model's waves on `gpu_h100`, selected by argument (`smoke`, `pilot`, `sized` and `extend` modes); the 7B job adds a second step with `VLLM_BATCH_INVARIANT=1` |
| `slurm/submit.sh` | The `sbatch` lines with GPU count, memory, walltime and maximum SBU per job |
| `plan.py` | Writes and checks `data/manifest.jsonl`, the fixed list of every request |
| `archive.py` | Runs the waves of one model and writes the records |
| `engine.py` | The only module that imports vLLM |
| `sbu.py` | Gate A: projects the cost of the full schedule from measured waves |
