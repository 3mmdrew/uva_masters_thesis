#!/bin/bash
# One model's waves:  run.sh MODEL [smoke|pilot]
# GPUs, memory and walltime come from submit.sh. Arguments, not environment variables: sbatch on Snellius
# does not propagate the submitting shell's environment into the job.
#SBATCH --partition=gpu_h100 --nodes=1 --ntasks=1 --output=slurm-%j.out
#SBATCH --no-requeue   # after a node failure, resubmit by hand: the new job ID keeps its own manifest and resumes the missing waves
set -euo pipefail
MODEL=$1; MODE=${2:-}
trap 'rm -rf /dev/shm/$USER' EXIT   # engine.py stages the weights in RAM; tmpfs is not cleared by Slurm
cd "$SLURM_SUBMIT_DIR"
source experiment/slurm/env.sh
export GIT_COMMIT=$(git rev-parse HEAD)   # recorded in every job manifest
OUT=/scratch-shared/$USER/runs
STAGES="failfast main audit"; DOCS=""
case "$MODE" in
  smoke) OUT=$OUT-smoke; DOCS="--documents emergency_department" ;;   # one fail-fast request, one full main wave, one audit wave
  pilot) STAGES="pilot" ;;                                              # 32B temperature sweep as its own 1 h job
  sized) STAGES="sized" ;;                                              # scale-aware arm (plan.SIZED), its own job per model
  extend) STAGES="extend" ;;                                            # convergence extension (plan.EXTEND), its own job per model
esac
RUN="apptainer exec --nv --pwd $PWD -B /projects -B /scratch-shared $CONTAINER python3 -u -m experiment.archive --model $MODEL --out $OUT"
srun $RUN --stages $STAGES $DOCS
if [ "$MODEL" = qwen7b ] && [ -z "$MODE" ]; then   # batch-invariant control: its own engine instance
  VLLM_BATCH_INVARIANT=1 srun $RUN --stages control
fi
apptainer exec -B /scratch-shared "$CONTAINER" python3 -m experiment.plan --check "$OUT"   # stops before the copy on extra or wrong-prompt records; missing waves only print
mkdir -p "$HOME/runs" && rsync -r "$OUT/$MODEL" "$HOME/runs/"   # scratch is purged after 14 days; no project space, home is backed up nightly
