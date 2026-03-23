# MERLIN: Multi-Stage Curriculum Alignment for Multilingual Encoder-LLM Integration in Cross-Lingual Reasoning

[![arXiv](https://img.shields.io/badge/arXiv-2509.08105-b31b1b.svg)](https://arxiv.org/abs/2509.08105)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This repository contains the official implementation of **MERLIN** (**M**ultilingual **E**mbedding-Enhanced **R**easoning for **L**anguage **I**ntegration **N**etwork), a two-stage framework that integrates a multilingual encoder with a decoder-only LLM for cross-lingual reasoning.

> **MERLIN: Multi-Stage Curriculum Alignment for Multilingual Encoder-LLM Integration in Cross-Lingual Reasoning**
>
> Kosei Uemura, David Guzman, Quang Phuoc Nguyen, Jesujoba Oluwadara Alabi, En-Shiun Annie Lee, David Ifeoluwa Adelani
>
> *arXiv preprint arXiv:2509.08105*

## Overview

MERLIN improves multilingual reasoning by connecting a frozen multilingual encoder to a frozen LLM through a lightweight mapping layer, trained via a multi-stage curriculum:

- **Stage I (Model Stacking):** A two-layer residual MLP connector is trained in three successive sub-stages:
  - **I.a Mapping** -- General bilingual bitext alignment (9,000 pairs/language)
  - **I.b Question Alignment** -- Task-domain question translation pairs (1,000 pairs/language)
  - **I.c Augmentation** -- Task-specific QA pairs with LLM prompt augmentation (1,000 pairs/language)
- **Stage II (Task Specialization):** The connector is frozen; DoRA adapters are trained inside the LLM decoder on task-specific QA data (1,000 pairs/language)

<p align="center">
  <img src="assets/merlin_overview.png" alt="MERLIN Architecture" width="90%">
</p>

### Key Results

| Benchmark | MERLIN | MindMerger | Delta |
|-----------|--------|------------|-------|
| **AfriMGSM** (16 African langs) | 50.6 | 37.7 | **+12.9** |
| **MGSM** (11 langs) | 76.2 | 73.4 | **+2.8** |
| **MSVAMP** (10 langs) | 79.2 | 78.3 | **+0.9** |
| **AfriXNLI** (16 African langs) | 68.7 | 67.1 | **+1.6** |

Results with Gemma 2 9B + NLLB-600M-distilled. MERLIN outperforms GPT-4o-mini by +15.2 pp on AfriMGSM.

## Installation

### Requirements

- Python >= 3.10
- CUDA >= 12.1
- 1x GPU with >= 80GB VRAM (A100-80GB or equivalent)

### Setup

```bash
git clone https://github.com/LLMforLRL/MERLIN.git
cd MERLIN

conda create -n merlin python=3.10 -y
conda activate merlin

pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu121
pip install transformers>=4.42.0 datasets>=2.18.0 deepspeed>=0.14.0
pip install peft>=0.10.0 trl>=0.8.0 accelerate>=0.30.0
pip install tqdm
```

## Data Preparation

MERLIN expects training data under a `./datas/` directory. The required datasets depend on the target benchmark.

### For AfriMGSM (Math Reasoning, African Languages)

```
datas/
├── african_bilingual_pairs_100k/   # Stage I.a: NLLB bitext (en-{lang}/)
├── metamathqa_full_afrimgsm.jsonl  # Stage I.b: Translated MetaMathQA questions
└── evaluation/
    └── afrimgsm/                   # Test data: data_{lang}_test.tsv
```

### For MGSM / MSVAMP (Math Reasoning, 11 Languages)

```
datas/
├── bilingual_pairs_100k/           # Stage I.a: NLLB bitext (en-{lang}/)
├── metamathqa_full_mgsm.jsonl      # Stage I.b: Translated MetaMathQA questions
└── evaluation/
    ├── mgsm/                       # Test data: mgsm_{lang}.tsv
    └── msvamp/                     # Test data: test_{Lang}.jsonl
```

### For AfriXNLI (Natural Language Inference)

```
datas/
├── african_bilingual_pairs_100k/   # Stage I.a: NLLB bitext
├── afrixnli_full_20000.jsonl       # Stage I.b: Translated MultiNLI pairs
└── evaluation/
    └── afrixnli/                   # Test data: test.json
```

Stage I.b and I.c use MetaMathQA questions translated with NLLB-200-3.3B for math tracks, or MultiNLI premise-hypothesis pairs for NLI. Stage II uses a separate sample from the same translated sources.

### Generating Datasets from Scratch

The `data_scripts/` directory contains all scripts needed to reproduce the training and evaluation data for math reasoning benchmarks. Each script translates English source data into target languages using NLLB.

| Script | Purpose | Output |
|--------|---------|--------|
| `bilingual_pairs_extraction.py` | Extract general bilingual pairs from NLLB corpus (Stage I.a) | `bilingual_pairs_100k/en-{lang}/` |
| `nllb_translation_mgsm.py` | Translate MetaMathQA questions for MGSM languages (Stage I.b) | `metamathqa_full_mgsm.jsonl` |
| `nllb_translation_afrimgsm.py` | Translate MetaMathQA questions for African languages (Stage I.b) | `metamathqa_full_afrimgsm.jsonl` |
| `nllb_translation_mgsm_full.py` | Translate question + answer for MGSM/MSVAMP (Stage I.c / II) | `mgsm_translated_full_10000.jsonl` |
| `nllb_translation_afrimgsm_full.py` | Translate question + answer for AfriMGSM (Stage I.c / II) | `afrimgsm_translated_full_10000.jsonl` |

SLURM wrappers (`.sh`) are provided for cluster submission. Example:

```bash
cd data_scripts/

# Extract bilingual pairs for Stage I.a
sbatch bilingual_pairs_extraction.sh

# Translate MetaMathQA for AfriMGSM Stage I.b
sbatch nllb_translation_mgsm.sh

# Translate full Q+A for AfriMGSM/MGSM Stages I.c and II
sbatch run_translate_afrimgsm.sh
```

## Training

MERLIN training runs four sequential stages via DeepSpeed. Each stage loads the checkpoint from the previous one.

### Full Pipeline (AfriMGSM, Gemma 2 + NLLB)

```bash
LLM_PATH="google/gemma-2-9b-it"
MT_PATH="facebook/nllb-200-distilled-600M"
SAVE_NAME="MERLIN/Gemma2-NLLB-1000"
TASK="math"

# Stage I.a: Mapping (general bilingual alignment)
deepspeed train_merlin.py \
    --llm_path $LLM_PATH --mt_path $MT_PATH \
    --stage_name mapping --task $TASK \
    --augmentation False --save_name $SAVE_NAME \
    --train_num 9000 --epoch_num 1 \
    --train_batch_size 1 --train_micro_batch_size_per_gpu 1 \
    --max_seq_len 512 --max_gen_len 512 \
    --eval_batch_size 1 --mlp_type "residual"

# Stage I.b: Question Alignment
deepspeed train_merlin.py \
    --llm_path $LLM_PATH --mt_path $MT_PATH \
    --stage_name question_translation --task $TASK \
    --augmentation False --save_name $SAVE_NAME \
    --train_num 1000 --epoch_num 1 \
    --train_batch_size 1 --train_micro_batch_size_per_gpu 1 \
    --max_seq_len 512 --max_gen_len 512 \
    --eval_batch_size 1 --mlp_type "residual" \
    --init_checkpoint outputs/$SAVE_NAME/$TASK/mapping/mapping.bin

# Stage I.c: Task-Aware Augmentation
deepspeed train_merlin.py \
    --llm_path $LLM_PATH --mt_path $MT_PATH \
    --stage_name augmentation --task $TASK \
    --augmentation True --save_name $SAVE_NAME \
    --train_num 1000 --epoch_num 1 \
    --train_batch_size 1 --train_micro_batch_size_per_gpu 1 \
    --max_seq_len 512 --max_gen_len 512 \
    --eval_batch_size 1 --mlp_type "residual" \
    --init_checkpoint outputs/$SAVE_NAME/$TASK/question_translation/mapping.bin

# Stage II: Task Specialization (DoRA/LoRA fine-tuning)
deepspeed train_merlin.py \
    --llm_path $LLM_PATH --mt_path $MT_PATH \
    --stage_name reasoning --task $TASK \
    --augmentation False --save_name $SAVE_NAME \
    --train_num 1000 --epoch_num 1 \
    --train_batch_size 1 --train_micro_batch_size_per_gpu 1 \
    --max_seq_len 512 --max_gen_len 512 \
    --eval_batch_size 1 --mlp_type "residual" \
    --lora_r 32 --lora_alpha 64 --lora_dropout 0.05 \
    --lora_bias "none" --lora_target_modules '["q_proj","v_proj"]' \
    --init_checkpoint outputs/$SAVE_NAME/$TASK/augmentation/mapping.bin
```

### Output Checkpoints

After training, the following checkpoints are produced:

```
outputs/{SAVE_NAME}/{TASK}/
├── mapping/
│   └── mapping.bin                    # Stage I.a connector weights
├── question_translation/
│   └── mapping.bin                    # Stage I.b connector weights
├── augmentation/
│   └── mapping.bin                    # Stage I.c connector weights
└── reasoning/
    ├── mapping.bin                    # Final connector weights (frozen in Stage II)
    └── lora_adapter/                  # DoRA/LoRA adapter weights
```

### Provided SLURM Scripts

| Script | LLM | Encoder | Task |
|--------|-----|---------|------|
| `final_merlin_afrimgsm_gemma2_nllb600.sh` | Gemma 2 9B | NLLB-600M | AfriMGSM |
| `final_merlin_afrimgsm_metamath_mistral_afriteva.sh` | MetaMath-Mistral 7B | NLLB-600M | AfriMGSM |
| `final_merlin_mgsm_msvamp_gemma2_nllb600.sh` | Gemma 2 9B | NLLB-600M | MGSM + MSVAMP |
| `final_merlin_mgsm_msvamp_metamath_mt5_xl.sh` | MetaMath 7B | mT5-XL | MGSM + MSVAMP |

## Evaluation

```bash
INIT_MAPPING_CKPT="outputs/$SAVE_NAME/$TASK/reasoning/mapping.bin"
LORA_PATH="outputs/$SAVE_NAME/$TASK/reasoning/lora_adapter"

deepspeed run_evaluation_merlin.py \
    --llm_path $LLM_PATH --mt_path $MT_PATH \
    --task afrimgsm --save_name $SAVE_NAME \
    --init_mapping_checkpoint $INIT_MAPPING_CKPT \
    --lora_path $LORA_PATH \
    --eval_batch_size 1 --max_seq_len 512 --max_gen_len 512 \
    --lora_r 32 --lora_alpha 64 --lora_dropout 0.05 \
    --lora_bias "none" --lora_target_modules '["q_proj","v_proj"]' \
    --mlp_type "residual"
```

### Supported Evaluation Tasks

| `--task` | Benchmark | Metric |
|----------|-----------|--------|
| `afrimgsm` | AfriMGSM (16 African languages) | Exact Match |
| `mgsm` | MGSM (11 languages) | Exact Match |
| `msvamp` | MSVAMP (10 languages) | Exact Match |
| `afrixnli` | AfriXNLI (16 African languages) | Accuracy |
| `xnli` | XNLI (15 languages) | Accuracy |
| `csqa` | X-CSQA (16 languages) | Accuracy |
| `afrimmlu` | AfriMMLU | Accuracy |

Results are saved to `outputs/{SAVE_NAME}/{TASK}/evaluation/`.

## Supported Model Configurations

### LLM Backbones

| Model | HuggingFace ID |
|-------|----------------|
| Gemma 2 9B (recommended) | `google/gemma-2-9b-it` |
| MetaMath-Mistral 7B | `meta-math/MetaMath-Mistral-7B` |
| MetaMath 7B | `meta-math/MetaMath-7B-V1.0` |

### Multilingual Encoders

| Model | HuggingFace ID |
|-------|----------------|
| NLLB-600M-distilled (recommended) | `facebook/nllb-200-distilled-600M` |
| mT5-XL | `google/mt5-xl` |

NLLB-600M-distilled achieves the best overall performance, particularly for low-resource African languages, due to its broad language coverage during pre-training.

## Project Structure

```
MERLIN/
├── train_merlin.py              # Training entry point (all 4 stages)
├── run_evaluation_merlin.py     # Evaluation entry point
├── modeling_merlin.py           # MERLIN model (encoder + mapping + LLM + LoRA)
├── evaluation.py                # Evaluation metrics (math, classification, code)
├── mindmerger_tools/
│   ├── prompts.py               # Prompt templates per model family
│   ├── read_datasets.py         # Dataset loaders for all benchmarks
│   ├── input_features.py        # Tokenization utilities (MT + LLM)
│   ├── utils.py                 # Seed, saving, answer extraction
│   └── deepspeed_config.py      # DeepSpeed ZeRO configuration
├── data_scripts/                # Dataset generation and translation
│   ├── bilingual_pairs_extraction.py    # NLLB bitext extraction (Stage I.a)
│   ├── nllb_translation_mgsm.py         # MGSM question translation (Stage I.b)
│   ├── nllb_translation_afrimgsm.py     # AfriMGSM question translation (Stage I.b)
│   ├── nllb_translation_mgsm_full.py    # MGSM full Q+A translation (Stage I.c / II)
│   ├── nllb_translation_afrimgsm_full.py# AfriMGSM full Q+A translation (Stage I.c / II)
│   └── *.sh                             # SLURM wrappers
├── final_merlin_*.sh            # SLURM job scripts for reproducing results
└── README.md
```

## Citation

If you find this work useful, please cite:

```bibtex
@article{uemura2025merlin,
  title={MERLIN: Multi-Stage Curriculum Alignment for Multilingual Encoder-LLM Integration in Cross-Lingual Reasoning},
  author={Uemura, Kosei and Guzm{\'a}n, David and Nguyen, Quang Phuoc and Alabi, Jesujoba Oluwadara and Lee, En-Shiun Annie and Adelani, David Ifeoluwa},
  journal={arXiv preprint arXiv:2509.08105},
  year={2025}
}
```

## Acknowledgments

This research was supported in part by the Natural Sciences and Engineering Research Council (NSERC) of Canada. David Adelani acknowledges the funding of IVADO and the Canada First Research Excellence Fund.
