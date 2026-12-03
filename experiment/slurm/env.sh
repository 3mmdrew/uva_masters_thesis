# Sourced by every job.
export CONTAINER=/projects/2/managed_datasets/containers/vllm/vllm-0.19.0.sif   # pinned
export HF_HOME=/scratch-shared/$USER/hf
export HF_TOKEN_PATH=$HOME/.cache/huggingface/token   # where `hf auth login` stores the Llama access token
export HF_HUB_OFFLINE=1   # models are pre-downloaded by stage.sh; jobs never touch the network
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
