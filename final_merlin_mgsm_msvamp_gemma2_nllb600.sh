#!/usr/bin/env bash
#SBATCH --job-name=merlin-gemma2-nllb-mgsm-residual-1000
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=ampere&80gb
#SBATCH --cpus-per-task=4
#SBATCH --mem=160G
#SBATCH --time=3-00:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err


set -euo pipefail
echo "Job $SLURM_JOB_ID starting on $(hostname) at $(date)"
echo "SLURM_NODELIST: $SLURM_NODELIST"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

###############################################################################
# Environment
###############################################################################
module load cuda/12.3.2
echo "NVCC version:"
nvcc --version
echo "NVIDIA SMI:"
nvidia-smi

CONDA_BASE=$(conda info --base)
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate NEG # Your Conda environment name
echo "Conda environment activated: $CONDA_DEFAULT_ENV"

# export HUGGINGFACE_HUB_TOKEN=$(< ~/.cache/huggingface/token)

export MASTER_ADDR=127.0.0.1
export MASTER_PORT=$(shuf -i 20000-40000 -n1)
echo "Python version: $(python --version)"
python -c "import torch; print(f'PyTorch version: {torch.__version__}, CUDA available: {torch.cuda.is_available()}, CUDA version: {torch.version.cuda}, Device count: {torch.cuda.device_count()}')"
python -c "import transformers; print(f'Transformers version: {transformers.__version__}')"
python -c "import trl; print(f'TRL version: {trl.__version__}')"
python -c "import datasets; print(f'Datasets version: {datasets.__version__}')"


#####################################
# 3) Variables for paths
#############################################################
LLM_PATH="google/gemma-2-9b-it"
MT_PATH="facebook/nllb-200-distilled-600M"
SAVE_NAME="MERLIN/Gemma2-NLLB-MGSM-regu-1000"
TASK="math"
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=$(shuf -i 20000-40000 -n1)
# #############################################################
# # 4) Stage 1: Mapping (same as MindReasoner)
# #############################################################
echo "===== Stage 1: Mapping ====="

# deepspeed --master_port $MASTER_PORT train_merlin_mgsm.py \
#     --llm_path  $LLM_PATH \
#     --mt_path   $MT_PATH \
#     --stage_name mapping \
#     --task $TASK \
#     --augmentation False \
#     --save_name $SAVE_NAME \
#     --train_num 9000 \
#     --train_batch_size 1 \
#     --train_micro_batch_size_per_gpu 1 \
#     --epoch_num 1 \
#     --max_seq_len 512 \
#     --max_gen_len 512 \
#     --eval_batch_size 1 \
#     --mlp_type "residual" \


#############################################################
# 2) Stage 2: Question Translation  (NEW)
#############################################################
echo "===== Stage 2: Question Translation ====="

deepspeed --master_port $MASTER_PORT train_merlin_mgsm.py \
    --llm_path  $LLM_PATH \
    --mt_path   $MT_PATH \
    --stage_name question_translation \
    --task $TASK \
    --augmentation False \
    --save_name $SAVE_NAME \
    --train_num 1000 \
    --train_batch_size 1 \
    --train_micro_batch_size_per_gpu 1 \
    --epoch_num 1 \
    --max_seq_len 512 \
    --max_gen_len 512 \
    --eval_batch_size 1 \
    --init_checkpoint outputs/$SAVE_NAME/$TASK/mapping/mapping.bin \
    --mlp_type "residual" \


#############################################################
# 5) Stage 2: Augmentation (same as MindReasoner)
#############################################################
echo "===== Stage 2: Augmentation ====="

deepspeed --master_port $MASTER_PORT train_merlin_mgsm.py \
    --llm_path  $LLM_PATH \
    --mt_path   $MT_PATH \
    --stage_name augmentation \
    --task $TASK \
    --augmentation True \
    --save_name $SAVE_NAME \
    --train_num 1000 \
    --train_batch_size 1 \
    --train_micro_batch_size_per_gpu 1 \
    --epoch_num 1 \
    --max_seq_len 512 \
    --max_gen_len 512 \
    --eval_batch_size 1 \
    --init_checkpoint outputs/$SAVE_NAME/$TASK/question_translation/mapping.bin \
    --mlp_type "residual" \

#############################################################
# 6) Stage 3: Reasoning (LoRA) with *MindMerger-meSFT*
#############################################################
echo "===== Stage 3: Reasoning (LoRA, NO soft prompts) ====="

LORA_R=32
LORA_ALPHA=64
LORA_DROPOUT=0.05
LORA_BIAS="none"

LORA_TARGET_MODULES='["q_proj","v_proj"]'
# =====================================================

deepspeed --master_port $MASTER_PORT train_merlin_mgsm.py \
    --llm_path  $LLM_PATH \
    --mt_path   $MT_PATH \
    --stage_name reasoning \
    --task $TASK \
    --augmentation False \
    --save_name $SAVE_NAME \
    --train_num 1000 \
    --train_batch_size 1 \
    --train_micro_batch_size_per_gpu 1 \
    --epoch_num 1 \
    --max_seq_len 512 \
    --max_gen_len 512 \
    --eval_batch_size 1 \
    --lora_r ${LORA_R} \
    --lora_alpha ${LORA_ALPHA} \
    --lora_dropout ${LORA_DROPOUT} \
    --lora_bias ${LORA_BIAS} \
    --lora_target_modules "${LORA_TARGET_MODULES}" \
    --init_checkpoint outputs/$SAVE_NAME/$TASK/augmentation/mapping.bin \
    --mlp_type "residual" \


# Produces:
#   outputs/$SAVE_NAME/$TASK/reasoning/mapping.bin (updated mapping)
#   outputs/$SAVE_NAME/$TASK/reasoning/lora_adapter/ (LoRA adapter, but no soft prompts used)

INIT_MAPPING_CKPT="outputs/$SAVE_NAME/$TASK/reasoning/mapping.bin"
LORA_PATH="outputs/$SAVE_NAME/$TASK/reasoning/lora_adapter"

#############################################################
# 7) Evaluation
#############################################################
echo "===== Stage 4: Final Evaluation (with LoRA, no prompts) ====="

TASK="mgsm"

deepspeed --master_port $MASTER_PORT run_evaluation_merlin.py \
    --llm_path  $LLM_PATH \
    --mt_path   $MT_PATH \
    --task      $TASK \
    --save_name $SAVE_NAME \
    --init_mapping_checkpoint $INIT_MAPPING_CKPT \
    --lora_path $LORA_PATH \
    --eval_batch_size 1 \
    --max_seq_len 512 \
    --max_gen_len 512 \
    --lora_r ${LORA_R} \
    --lora_alpha ${LORA_ALPHA} \
    --lora_dropout ${LORA_DROPOUT} \
    --lora_bias ${LORA_BIAS} \
    --lora_target_modules "${LORA_TARGET_MODULES}" \
    --mlp_type "residual" \


TASK="msvamp"

deepspeed --master_port $MASTER_PORT run_evaluation_merlin.py \
    --llm_path  $LLM_PATH \
    --mt_path   $MT_PATH \
    --task      $TASK \
    --save_name $SAVE_NAME \
    --init_mapping_checkpoint $INIT_MAPPING_CKPT \
    --lora_path $LORA_PATH \
    --eval_batch_size 1 \
    --max_seq_len 512 \
    --max_gen_len 512 \
    --lora_r ${LORA_R} \
    --lora_alpha ${LORA_ALPHA} \
    --lora_dropout ${LORA_DROPOUT} \
    --lora_bias ${LORA_BIAS} \
    --lora_target_modules "${LORA_TARGET_MODULES}" \
    --mlp_type "residual" \


echo "Evaluation Completed."
