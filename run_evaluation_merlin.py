import os
import json
import torch
import argparse
import ast
import deepspeed
from torch.utils.data import DataLoader, SequentialSampler

from transformers import AutoTokenizer
from mindmerger_tools.utils import set_seed
from mindmerger_tools.read_datasets import *
from mindmerger_tools.deepspeed_config import get_train_ds_config
from mindmerger_tools.input_features import mt_input_features, llm_input_features
from modeling_merlin import MERLIN
from evaluation import evaluate_math, evaluate_classification, evaluate_code_reasoning

torch.backends.cuda.enable_flash_sdp(False)        # disable FlashAttention kernel
torch.backends.cuda.enable_mem_efficient_sdp(False) # disable xformers-style kernel
torch.backends.cuda.enable_math_sdp(True) 

# For loading LoRA adapter
try:
    from peft import PeftConfig, PeftModel
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False

def main(args):

    # ============ 1) Basic Setup ============
    set_seed(0)
    llm_path = args.llm_path
    mt_path = args.mt_path
    task = args.task
    use_lora = True  # In MERLIN, to reflect the final (reasoning) stage

    # Typical max length config
    max_seq_len = args.max_seq_len
    max_gen_len = args.max_gen_len
    eval_batch_size = args.eval_batch_size

    # Result paths
    result_path_base = f"./results/{args.save_name}/{task}/"
    os.makedirs(result_path_base, exist_ok=True)

    # ============ 2) Select Test Set(s) Based on Task ============
    # Similar logic to your existing run_evaluation
    if "afrimgsm" in task:
        test_sets = read_afrimgsms()  # your function
        task = "math"
    elif "mgsm" in task:
        test_sets = read_mgsms()
        task = "math"
    elif "global_mmlu_m" in task:
        test_sets = read_global_mmlu_m(split="test", max_per_lang=250)
        print('global_mmlu_m is selected')
    elif "mmlu_prox_m" in task:
        test_sets = read_mmlu_prox_m()
        print('mmlu_prox is selected')
    elif "afrisvamp" in task:
        test_sets = read_afrisvamp()
        task = "math"
    elif "msvamp" in task:
        test_sets = read_msvamp()
        task = "math"
    elif "csqa" in task:
        test_sets = read_x_csqa()
    elif "global_mmlu" in task:
        test_sets = read_global_mmlu(split="test", max_per_lang=250)
        print('global_mmlu is selected')
    elif "mmlu_prox" in task:
        test_sets = read_mmlu_prox()
        print('mmlu_prox is selected')
    elif "mlu" in task:
        test_sets = read_afrimmlu()
        print('mmlu is selected')
    elif 'america' in task:
        test_sets = read_americas_xnli()
    elif 'xnli' in task and not 'afri' in task:
        test_sets = read_xnli()
    elif 'math' in task:
        test_sets = read_afrimgsms()  # your function
        task = "math"
    elif 'code_reasoning_expert' in task:
        test_sets = read_code_reasoning_expert_test()
        task = "code_reasoning"
    elif 'code_reasoning_xl' in task:
        test_sets = read_code_reasoning_test()
        task = "code_reasoning"
    elif 'code_reasoning' in task:
        test_sets = read_code_reasoning_test()
        task = "code_reasoning"
    
    else:
        # fallback or custom
        test_sets = read_afrixnli()
        task = "xnli"

    # ============ 3) Tokenizers ============
    tokenizer_m2m = AutoTokenizer.from_pretrained(mt_path)
    tokenizer_llm = AutoTokenizer.from_pretrained(llm_path, use_fast=True, trust_remote_code=True)
    # Handle pad_token for models that don't have one (e.g., Qwen3-VL)
    if tokenizer_llm.pad_token is None:
        tokenizer_llm.pad_token = tokenizer_llm.eos_token
    tokenizer_llm.padding_side = "left"

    # Log some info
    print(json.dumps({
        "llm_path": llm_path,
        "mt_path": mt_path,
        "max_seq_len": max_seq_len,
        "max_gen_len": max_gen_len,
        "save_name": args.save_name,
        "task": task,
        "result_path_base": result_path_base
    }, indent=2))

    # ============ 4) Prepare DeepSpeed Config ============
    train_micro_batch_size_per_gpu = args.train_micro_batch_size_per_gpu
    train_batch_size = args.train_batch_size
    gpu_num = torch.cuda.device_count()
    gradient_accumulation = train_batch_size // (train_micro_batch_size_per_gpu * gpu_num)
    ds_config = get_train_ds_config(
        train_batch_size=train_batch_size,
        train_micro_batch_size_per_gpu=train_micro_batch_size_per_gpu,
        gradient_accumulation_steps=gradient_accumulation,
    )

    # ============ 5) Build MERLIN (with LoRA) ============
    # Get bos_token_id with fallback for models like Qwen3-VL that don't have it
    bos_token_id = tokenizer_llm.bos_token_id
    if bos_token_id is None:
        bos_token_id = tokenizer_llm.eos_token_id or tokenizer_llm.pad_token_id or 0
        print(f"Warning: bos_token_id is None, using fallback: {bos_token_id}")
    
    # We set `use_lora=True` for the final stage
    model = MERLIN(
        mt_path=mt_path,
        llm_path=llm_path,
        max_gen_len=max_gen_len,
        llm_bos_token_id=bos_token_id,
        llm_pad_token_id=tokenizer_llm.pad_token_id,
        mlp_type=args.mlp_type,
        use_lora=True,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_bias=args.lora_bias,
        target_modules=args.lora_target_modules,
        lora_layers_pattern=args.lora_layers_pattern,
        lora_layers_to_transform=args.lora_layers_to_transform,
        lora_type=args.lora_type,
        # Memory/quantization flags aligned with training
        torch_dtype=args.torch_dtype,
        gradient_checkpointing=args.gradient_checkpointing,
        disable_cache=args.disable_cache,
        use_mxfp4=args.use_mxfp4,
        mxfp4_dequantize=args.mxfp4_dequantize
    )

    # ============ 6) Load Mapping Checkpoint ============
    if args.init_mapping_checkpoint is not None:
        print(f"Loading mapping from: {args.init_mapping_checkpoint}")
        checkpoint = torch.load(args.init_mapping_checkpoint, map_location='cpu')
        model_dict = checkpoint['model_state_dict']
        model.mapping.load_state_dict(model_dict, strict=False)

    # ============ 7) Load LoRA Adapter ============
    # The final reasoning stage produces a LoRA folder, e.g. `lora_adapter/`.
    # Use the PEFT library to load the adapter into model.model_llm
    if args.lora_path is not None and PEFT_AVAILABLE:
        print(f"Loading LoRA adapter from: {args.lora_path}")
        model.model_llm = PeftModel.from_pretrained(
            model.model_llm,
            args.lora_path,
            is_trainable=False  # we only need it in eval mode
        )
    elif args.lora_path is not None:
        raise ImportError("peft is not installed. Please install via `pip install peft`.")

    # Freeze everything except LoRA (though we only do eval anyway)
    model.eval()

    # ============ 8) Initialize with DeepSpeed ============
    parameters = filter(lambda p: p.requires_grad, model.parameters())
    model, _, _, _ = deepspeed.initialize(
        config=ds_config,
        model=model,
        model_parameters=parameters,
        training_data=None
    )

    # ============ 9) Evaluate ============

    # We'll store {language -> accuracy}, then compute average
    scores_map = {}
    avg_acc = 0.0

    for lang_name, test_data in test_sets.items():
        # Wrap data in a DataLoader
        test_sampler = SequentialSampler(test_data)
        # Select dataset class based on LLM type for proper prompt formatting
        from mindmerger_tools.read_datasets import (
            Gemma2MathDataset, CodeReasoningDataset, Qwen3MathDataset, 
            MathDataset, Phi4MathDataset
        )
        if 'code_reasoning' in task:
            test_dataset = CodeReasoningDataset(test_data, task)
        elif 'qwen3' in llm_path.lower() or 'qwen-3' in llm_path.lower():
            test_dataset = Qwen3MathDataset(test_data, task)
        elif 'metamath' in llm_path.lower():
            test_dataset = MathDataset(test_data, task)
        elif 'phi' in llm_path.lower():
            test_dataset = Phi4MathDataset(test_data, task)
        else:
            test_dataset = Gemma2MathDataset(test_data, task)

        test_dloader = DataLoader(
            test_dataset,
            batch_size=eval_batch_size,
            sampler=test_sampler,
            shuffle=False,
            num_workers=1,
            drop_last=False
        )

        # Evaluate: math, classification, or code reasoning
        if task == 'math':
            acc, results_list = evaluate_math(
                model, test_dloader, tokenizer_llm, tokenizer_m2m,
                max_seq_len, max_gen_len, use_prompt=True,
                langs_map=langs_map
            )
        elif task == 'code_reasoning':
            acc, results_list = evaluate_code_reasoning(
                model, test_dloader, tokenizer_llm, tokenizer_m2m,
                max_seq_len, max_gen_len, use_prompt=True,
                langs_map=langs_map
            )
        else:
            # e.g. classification tasks
            acc, results_list = evaluate_classification(
                model, test_dloader, tokenizer_llm, tokenizer_m2m,
                max_seq_len, max_gen_len, use_prompt=True,
                langs_map=langs_map
            )

        print(f"Lang={lang_name}, Accuracy={acc:.2f}")
        scores_map[lang_name] = acc
        avg_acc += acc

        # Optionally save each language’s predictions
        out_json_path = os.path.join(result_path_base, f"{lang_name}.json")
        with open(out_json_path, "w", encoding="utf-8") as f:
            json.dump(results_list, f, ensure_ascii=False, indent=2)

    # Summarize
    avg_acc /= len(test_sets)
    print("Final Scores:", scores_map)
    print("Average Accuracy:", round(avg_acc, 2))

    # Optionally save .tsv
    score_tsv_path = os.path.join(result_path_base, "scores.tsv")
    with open(score_tsv_path, "w", encoding="utf-8") as fout:
        for k, v in scores_map.items():
            fout.write(f"{k}\t{v}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Robust boolean parser to accept true/false/yes/no/1/0 (case-insensitive)
    def str2bool(v):
        if isinstance(v, bool):
            return v
        v = str(v).strip().lower()
        if v in ("yes", "true", "t", "y", "1"):
            return True
        if v in ("no", "false", "f", "n", "0"):
            return False
        raise argparse.ArgumentTypeError("Boolean value expected.")

    parser.add_argument("--llm_path", type=str, default="google/gemma-2-9b-it")
    parser.add_argument("--mt_path",  type=str, default="facebook/nllb-200-distilled-600M")
    parser.add_argument("--task",     type=str, default="math")

    parser.add_argument("--save_name", type=str, default="AfriMERLIN/Gemma2-NLLB")
    parser.add_argument("--mlp_type", type=str, default="base")
    parser.add_argument("--lora_type", type=str, default="dora")

    # Checkpoints
    parser.add_argument("--init_mapping_checkpoint", type=str,
                        default="outputs/AfriMERLIN/Gemma2-NLLB/math/reasoning/mapping.bin",
                        help="Path to the final mapping checkpoint from Stage 3.")
    parser.add_argument("--lora_path", type=str,
                        default="outputs/AfriMERLIN/Gemma2-NLLB/math/reasoning/lora_adapter",
                        help="Path to the LoRA adapter folder produced during Stage 3.")

    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--max_gen_len", type=int, default=512)
    parser.add_argument("--eval_batch_size", type=int, default=2)

    parser.add_argument("--train_batch_size", type=int, default=128)
    parser.add_argument("--train_micro_batch_size_per_gpu", type=int, default=1)

    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--local_rank", type=int, default=0)

    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_bias", type=str, default="none")
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        default='["q_proj","v_proj"]',
        help='例: \'["q_proj","k_proj","v_proj","o_proj"]\''
    )
    parser.add_argument("--lora_layers_pattern", type=str, default="layers")
    parser.add_argument(
        "--lora_layers_to_transform",
        type=str,
        default=None,
        help="例: '[12,13,14,15]' ― None で全層"
    )

    # Memory/quantization flags (align with training script)
    parser.add_argument("--torch_dtype", type=str, default="auto", help="one of: auto, float16, bfloat16, float32")
    parser.add_argument("--gradient_checkpointing", type=ast.literal_eval, default=True)
    parser.add_argument("--disable_cache", type=ast.literal_eval, default=True)
    parser.add_argument("--use_mxfp4", type=str2bool, default=False, help="Enable MXFP4 quantization if supported")
    parser.add_argument("--mxfp4_dequantize", type=str2bool, default=False, help="Dequantize to bf16 if MXFP4 not runnable")

    parser = deepspeed.add_config_arguments(parser)
    args = parser.parse_args()

    # GPU device
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # If your code uses any global variable like `langs_map`, define it here:
    langs_map_m2m = {
        'English': 'en', 'Swahili': 'sw', 'Chinese': 'zh', 'Bengali': 'bn',
        'German': 'de', 'Spanish': 'es', 'French': 'fr', 'Japanese': 'ja',
        'Russian': 'ru', 'Thai': 'th', 'Greek': 'el', 'Telugu': 'te',
        'Arabic': 'ar', 'Bulgarian': 'bg', 'Croatian': 'hr', 'Hungarian': 'hu',
        'Italian': 'it', 'Lithuanian': 'lt', 'Macedonian': 'mk', 'Polish': 'pl',
        'Portuguese': 'pt', 'Albanian': 'sq', 'Serbian': 'sr', 'Turkish': 'tr',
        'Vietnamese': 'vi', 'Hindi': 'hi', 'Flemish': 'nl', 'Urdu': 'ur',
        'Amharic': 'am', 'Ewe': 'ee', 'Hausa': 'ha', 'Igbo': 'ig',
        'Kinyarwanda': 'rw', 'Lingala': 'ln', 'Luganda': 'lg', 'Oromo': 'om',
        'Shona': 'sn', 'Sotho': 'st', 'Wolof': 'wo', 'Twi': 'tw',
        'Xhosa': 'xh', 'Yoruba': 'yo', 'Zulu': 'zu', "Korean": "ko", "Sinhala": "si"
    }
    langs_map_nllb = {
        # Core
        'English': 'eng_Latn','Chinese': 'zho_Hans','Russian': 'rus_Cyrl',
        'German': 'deu_Latn','Spanish': 'spa_Latn','French': 'fra_Latn','Italian': 'ita_Latn','Portuguese': 'por_Latn',
        'Greek': 'ell_Grek','Turkish': 'tur_Latn','Arabic': 'arb_Arab','Vietnamese': 'vie_Latn','Bulgarian': 'bul_Cyrl',
        # HumanEval-XL additions
        'Hungarian': 'hun_Latn','Dutch': 'nld_Latn','Finnish': 'fin_Latn','Indonesian': 'ind_Latn',
        'Persian': 'pes_Arab','Malay': 'zsm_Latn','Hebrew': 'heb_Hebr','Estonian': 'est_Latn',
        'Tagalog': 'tgl_Latn','Afrikaans': 'afr_Latn',
        # Others used elsewhere in pipeline
        'Swahili': 'swh_Latn','Bengali': 'ben_Beng','Japanese': 'jpn_Jpan','Telugu': 'tel_Telu',
        'Thai': 'tha_Thai','Amharic': 'amh_Ethi','Ewe': 'ewe_Latn','Hausa': 'hau_Latn','Igbo': 'ibo_Latn',
        'Kinyarwanda': 'kin_Latn','Lingala': 'lin_Latn','Luganda': 'lug_Latn','Oromo': 'orm_Latn',
        'Shona': 'sna_Latn','Sotho': 'sot_Latn','Twi': 'twi_Latn','Wolof': 'wol_Latn',
        'Xhosa': 'xho_Latn','Yoruba': 'yor_Latn','Zulu': 'zul_Latn', "Korean": "kor_Hang",
        'Polish': 'pol_Latn','Flemish': 'nld_Latn',
        'Urdu': 'urd_Arab','Hindi': 'hin_Deva', "Sinhala": "sin_Sinh"
    }
    if "nllb" in args.mt_path:
        langs_map = langs_map_nllb
    else:
        langs_map = langs_map_m2m

    # Expose `langs_map` globally if required by evaluate_* functions
    # e.g.: from __main__ import langs_map
    # Or pass it around as a parameter (already done above).
    globals()['langs_map'] = langs_map

    main(args)
