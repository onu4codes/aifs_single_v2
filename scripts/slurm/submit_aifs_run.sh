#!/bin/bash -l
#SBATCH -p general
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=100G
#SBATCH -t 01:00:00

# DATE_F is passed in by submit_job.py via --export
# and the job's working directory is set to REPO_ROOT via --chdir.

if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
fi

conda activate /net/spaces/scratch/marchakitus-scratch2/conda-envs/AIFSv2

# Checkpoint is loaded from the working directory (REPO_ROOT)
python -u scripts/inference/run_AIFS_v2.py --date "$DATE_F"