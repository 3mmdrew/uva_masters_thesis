#!/bin/bash
# Submission order and maximum SBU per job (192 SBU per H100-hour; SBUs are charged for elapsed time, so a job
# that finishes early costs less). Every job is at most 1 h so it lands on the short-job nodes.
# Run one line at a time; after the smoke job, run Gate A:  python -m experiment.sbu /scratch-shared/$USER/runs-smoke
set -euo pipefail
G1="--gpus-per-node=1 --cpus-per-task=16 --mem=180G --time=01:00:00"   # quarter node: 192 SBU max
G2="--gpus-per-node=2 --cpus-per-task=32 --mem=360G --time=01:00:00"   # half node:    384 SBU max
G4="--gpus-per-node=4 --cpus-per-task=64 --mem=720G --time=00:45:00"   # full node:    576 SBU max (45 min keeps the job inside the grant; the 4-GPU jobs finish well within it)
R=experiment/slurm/run.sh
case "$1" in
  stage)        sbatch experiment/slurm/stage.sh ;;                              # 16 SBU max
  smoke)        sbatch --job-name=smoke        $G1 $R qwen7b smoke ;;            # 192
  smoke32b)     sbatch --job-name=smoke32b     $G2 $R qwen32b smoke ;;           # 384; same smoke on 32B
  qwen7b)       sbatch --job-name=qwen7b       $G1 $R qwen7b ;;                  # 192 (includes the batch-invariant control step)
  qwen14b)      sbatch --job-name=qwen14b      $G1 $R qwen14b ;;                 # 192
  qwen32b)      sbatch --job-name=qwen32b      $G2 $R qwen32b ;;                 # 384
  qwen32b-pilot) sbatch --job-name=qwen32b-pilot $G2 $R qwen32b pilot ;;         # 384
  qwen72b)      sbatch --job-name=qwen72b      $G4 $R qwen72b ;;                 # 576
  llama8b)      sbatch --job-name=llama8b      $G1 $R llama8b ;;                 # 192
  llama70b)     sbatch --job-name=llama70b     $G4 $R llama70b ;;                # 576
  qwen14b-sized) sbatch --job-name=qwen14b-sized ${G1/01:00:00/00:20:00} $R qwen14b sized ;;   # 64; scale-aware arm (plan.SIZED): one wave each, short walltimes
  qwen32b-sized) sbatch --job-name=qwen32b-sized ${G2/01:00:00/00:30:00} $R qwen32b sized ;;   # 192
  qwen72b-sized) sbatch --job-name=qwen72b-sized $G4 $R qwen72b sized ;;        # 576
  qwen7b-extend)   sbatch --job-name=qwen7b-extend   ${G1/01:00:00/00:20:00} $R qwen7b extend ;;   # 64;  convergence extension: 400 sampled runs per cell (plan.EXTEND); a rerun generates only the missing waves
  qwen14b-extend)  sbatch --job-name=qwen14b-extend  ${G1/01:00:00/00:20:00} $R qwen14b extend ;;  # 64
  qwen32b-extend)  sbatch --job-name=qwen32b-extend  ${G2/01:00:00/00:30:00} $R qwen32b extend ;;  # 192
  qwen72b-extend)  sbatch --job-name=qwen72b-extend  ${G4/00:45:00/00:30:00} $R qwen72b extend ;;  # 384
  llama8b-extend)  sbatch --job-name=llama8b-extend  $G1 $R llama8b extend ;;                      # 192
  llama70b-extend) sbatch --job-name=llama70b-extend ${G4/00:45:00/00:20:00} $R llama70b extend ;; # 256
  *) echo "usage: $0 stage|smoke|smoke32b|qwen7b|qwen14b|qwen32b|qwen32b-pilot|qwen72b|llama8b|llama70b|qwen{14b,32b,72b}-sized|MODEL-extend"; exit 1 ;;
esac
