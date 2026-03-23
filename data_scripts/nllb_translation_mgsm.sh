#!/usr/bin/env bash
#SBATCH --job-name=nllb-translation-afrimgsm
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=ampere&80gb
#SBATCH --cpus-per-task=4
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail
echo "Job $SLURM_JOB_ID starting on $(hostname) at $(date)"

module load cuda/12.3.2

source ~/miniconda3/etc/profile.d/conda.sh
conda activate NEG  # adjust to your environment

python nllb_translation_afrimgsm.py
