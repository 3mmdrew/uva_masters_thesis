#!/bin/bash
# Download the pinned model snapshots to HF_HOME on scratch-shared (purged after 14 days idle: rerun if needed).
# Cost: 4 threads x 2 h on staging = 16 SBU max.   sbatch experiment/slurm/stage.sh
#SBATCH --partition=staging --ntasks=1 --cpus-per-task=4 --time=02:00:00 --output=slurm-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"   # sbatch runs a copy of this script from a spool directory, so paths are relative to the submit dir
source experiment/slurm/env.sh; unset HF_HUB_OFFLINE
for m in Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-14B-Instruct Qwen/Qwen2.5-32B-Instruct Qwen/Qwen2.5-72B-Instruct \
         meta-llama/Llama-3.1-8B-Instruct meta-llama/Llama-3.1-70B-Instruct; do   # Llama needs HF access; original/ holds Meta's raw checkpoints (~157 GB), unused by vLLM
  apptainer exec -B /scratch-shared "$CONTAINER" python3 -c "from huggingface_hub import snapshot_download as d; print(d('$m', ignore_patterns=['original/*']))"
done
