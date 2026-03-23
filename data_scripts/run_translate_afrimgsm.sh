#!/usr/bin/env bash
#SBATCH --job-name=translate-metamath
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=ampere&80gb
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail
echo "Job $SLURM_JOB_ID starting on $(hostname) at $(date)"

module load cuda/12.3.2

source ~/miniconda3/etc/profile.d/conda.sh
conda activate NEG  # adjust to your environment

###############################################################################
# Translation: AfriMGSM Languages (17 African languages, question + answer)
###############################################################################
echo "=== AfriMGSM Translation (Question + Answer) ==="
python nllb_translation_afrimgsm_full.py
echo "AfriMGSM translation completed!"

###############################################################################
# Translation: MGSM/MSVAMP Languages (9 non-African languages, question + answer)
###############################################################################
echo "=== MGSM/MSVAMP Translation (Question + Answer) ==="
python nllb_translation_mgsm_full.py
echo "MGSM/MSVAMP translation completed!"

echo "=== All Translations Completed ==="
