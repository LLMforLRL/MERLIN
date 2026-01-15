#!/usr/bin/env bash
#SBATCH --job-name=visualize-retrieval-5-gemma2-africa
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=ampere&80gb
#SBATCH --cpus-per-task=4
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail
echo "Job $SLURM_JOB_ID started on $(hostname) at $(date)"

###############################################################################
# 1) Environment
###############################################################################
module load cuda/12.3.2
CONDA_BASE=$(conda info --base)
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate NEG          # ← あなたの Conda 環境
export TOKENIZERS_PARALLELISM=false
echo "Active env : $CONDA_DEFAULT_ENV"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

###############################################################################
# 2) Paths / variables
###############################################################################
LLM_PATH="google/gemma-2-9b-it"
MT_PATH="facebook/nllb-200-distilled-600M"

MM_MAP="/home/mila/u/uemurak/projects/MindMerger/outputs/MindMerger/Gemma2-NLLB/math/augmentation/mapping.bin"

MERLIN_MAP="/home/mila/u/uemurak/projects/MindMerger/outputs/MERLIN3/Gemma2-NLLB/math/reasoning/mapping.bin"
MERLIN_LORA="/home/mila/u/uemurak/projects/MindMerger/outputs/MERLIN3/Gemma2-NLLB/math/reasoning/lora_adapter"

SAMPLES=200          # sentences per language
OUTDIR="results_ret5"  # 画像 & CSV が入るディレクトリ

###############################################################################
# 3) Run analysis (Retrieval@1, per-layer, per-language)
###############################################################################
python visualize_retrieval_5.py \
  --model mindmerger \
         llm=$LLM_PATH \
         mt=$MT_PATH \
         map=$MM_MAP \
         label=MindMerger \
  --model merlin \
         llm=$LLM_PATH \
         mt=$MT_PATH \
         map=$MERLIN_MAP \
         lora=$MERLIN_LORA \
         label=MERLIN \
  --model llm \
         llm=$LLM_PATH \
         label=Gemma2-9B-It \
  --samples $SAMPLES \
  --outdir  $OUTDIR

echo "Outputs saved under: $OUTDIR"
echo "Job finished at $(date)"
