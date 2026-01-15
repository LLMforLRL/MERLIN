
from mindmerger_tools.input_features import *
from tqdm import tqdm
from mindmerger_tools.utils import extract_last_num
from mindmerger_tools.prompts import construct_prompt_code_reasoning_gemma2
import math
import torch

import os
import subprocess
import tempfile
import textwrap

import re
CHOICE_LETTERS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

def _postprocess(pred: str, gold: str) -> str:
    """
    If the gold label is a single uppercase letter (A-Z), pull the **last**
    A-Z letter from the prediction.  Otherwise fallback to the raw string.
    """
    gold_is_letter = len(gold) == 1 and gold in CHOICE_LETTERS
    if not gold_is_letter:
        return pred.strip()

    # 1) Greedy regex for a single capital letter (A-Z) near the end
    m = re.search(r"([A-Z])(?!.*[A-Z])", pred)
    if m:
        return m.group(1)

    # 2) Plan B: look for patterns like "Answer: X" or "(B)"
    m = re.search(r"([A-Z])\s*[\).:]", pred[::-1])   # reverse search
    if m:
        return m.group(1)[::-1]

    # 3) fallback – maybe the model printed just the letter with whitespace
    return pred.strip()

def evaluate_math(model, test_set, tokenizer_llm, tokenizer_mt, max_seq_len,
                  max_gen_len, use_prompt, langs_map):
    model.eval()
    results_list = []
    hit = 0
    step_trange = tqdm(test_set)
    preds, golds = [], []
    for test_step in step_trange:
        sources = test_step['source']
        prompts = test_step['prompt']
        targets = test_step['target']
        source_languages = test_step['source_language']
        input_ids_m2m, attention_mask_m2m = mt_input_features(sources, tokenizer_mt,
                                                              max_seq_len, source_languages, langs_map)
        input_ids_prompt, mask_prompt = None, None
        if use_prompt:
            add_bos_token = False
            add_eos_token = False
            input_ids_prompt, mask_prompt = llm_input_features(prompts, tokenizer_llm, max_gen_len, add_bos_token,
                                                           add_eos_token)
        generate_ids = model(input_ids_m2m, attention_mask_m2m,
                             input_ids_prompt=input_ids_prompt,
                             mask_prompt=mask_prompt)

        results = tokenizer_llm.batch_decode(generate_ids,
                                               skip_special_tokens=True,
                                               clean_up_tokenization_spaces=False)

        preds += results
        golds += targets
        results_p = [extract_last_num(text) for text in results]
        for result_p, result, prompt, question, target in zip(results_p, results, prompts, sources, targets):
            answer = extract_last_num(target)
            results_list.append({
                'question': question,
                'answer': answer,
                'prompt': prompt,
                'prediction': str(result_p),
                'output': result
            })
            if float(answer) == float(result_p):
                hit += 1
        acc = round(hit / len(results_list) * 100, 2)
        loss_show = 'Acc:' + str(acc)
        step_trange.set_postfix_str(loss_show)

    acc = round(hit / len(results_list) * 100, 2)
    return acc, results_list

# def evaluate_classification(model, test_set, tokenizer_llm, tokenizer_mt, max_seq_len,
#                   max_gen_len, use_prompt, langs_map):
#     model.eval()
#     results_list = []
#     hit = 0
#     step_trange = tqdm(test_set)
#     preds, golds = [], []
#     for test_step in step_trange:
#         prompts = test_step['prompt']
#         targets = test_step['target']
#         source_languages = test_step['source_language']
#         input_ids_m2m, attention_mask_m2m = mt_input_features(prompts, tokenizer_mt,
#                                                               max_seq_len, source_languages, langs_map)
#         input_ids_prompt, mask_prompt = None, None
#         if use_prompt:
#             add_bos_token = False
#             add_eos_token = False
#             input_ids_prompt, mask_prompt = llm_input_features(prompts, tokenizer_llm, max_gen_len, add_bos_token,
#                                                            add_eos_token)
#         generate_ids = model(input_ids_m2m, attention_mask_m2m,
#                              input_ids_prompt=input_ids_prompt,
#                              mask_prompt=mask_prompt)

#         results = tokenizer_llm.batch_decode(generate_ids,
#                                                skip_special_tokens=True,
#                                                clean_up_tokenization_spaces=False)

#         preds += results
#         golds += targets

#         for result, prompt, target in zip(results, prompts, targets):
#             pred_clean = _postprocess(result, target)
#             result = result.strip()
#             results_list.append({
#                 'prompt': prompt,
#                 "prediction":  pred_clean,
#                 'answer': target,
#                 "raw_output":  result
#             })
#             if target == result:
#                 hit += 1

#         acc = round(hit / len(results_list) * 100, 2)
#         loss_show = 'Acc:' + str(acc)
#         step_trange.set_postfix_str(loss_show)

#     acc = round(hit / len(results_list) * 100, 2)
#     return acc, results_list

import re
from tqdm import tqdm
import torch

CHOICE_LETTERS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

def _strip_prefix(text: str) -> str:
    """
    Remove a leading  'A)  ', 'B. ', '(C) ', etc.
    """
    return re.sub(r"^[A-Z]\s*[\).:\-]\s*", "", text).strip()


def _extract_letter(pred: str) -> str | None:
    """
    Return the last capital letter A-Z inside *pred*,
    or None if no such letter exists.
    """
    m = re.search(r"([A-Z])(?!.*[A-Z])", pred)
    return m.group(1) if m else None


def evaluate_classification(model,
                            test_set,
                            tokenizer_llm,
                            tokenizer_mt,
                            max_seq_len,
                            max_gen_len,
                            use_prompt,
                            langs_map):
    model.eval()
    results_list = []
    hit          = 0

    step_trange = tqdm(test_set)

    for test_step in step_trange:
        prompts          = test_step["prompt"]
        targets          = test_step["target"]
        source_languages = test_step["source_language"]
        # For MMLU-style tasks each sample also carries a list of choices
        # (option strings already in the correct order A, B, C, D, …)
        choices_list     = test_step.get("choices", None)

        # ---------- MT encoder input ----------
        input_ids_m2m, attention_mask_m2m = mt_input_features(
            prompts,
            tokenizer_mt,
            max_seq_len,
            source_languages,
            langs_map,
        )

        # ---------- (optional) prompt for LLM decoder ----------
        input_ids_prompt, mask_prompt = None, None
        if use_prompt:
            ids, msks = llm_input_features(
                prompts,
                tokenizer_llm,
                max_gen_len,
                add_bos_token=False,
                add_eos_token=False,
            )
            input_ids_prompt, mask_prompt = ids, msks

        # ---------- run the model ----------
        generate_ids = model(
            input_ids_m2m,
            attention_mask_m2m,
            input_ids_prompt=input_ids_prompt,
            mask_prompt=mask_prompt,
        )

        outputs = tokenizer_llm.batch_decode(
            generate_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        # ---------- score ----------
        for raw_out, prompt, gold, maybe_choices in zip(
            outputs, prompts, targets, choices_list or [{}] * len(outputs)
        ):
            raw_out = raw_out.strip()

            # Step 1: try to pull a single letter
            pred_letter = _extract_letter(raw_out)

            # Step 2: if no letter and we have the full option list,
            #         see if the model printed the option text
            if pred_letter is None and isinstance(maybe_choices, list):
                cleaned = _strip_prefix(raw_out).lower()
                for idx, opt in enumerate(maybe_choices):
                    if cleaned == opt.lower():
                        pred_letter = chr(65 + idx)        # 0 -> 'A'
                        break

            # Fallback: use stripped raw output
            if pred_letter is None:
                pred_letter = raw_out

            results_list.append({
                "prompt": prompt,
                "prediction": pred_letter,
                "answer": gold,
                "raw_output": raw_out,
            })

            if str(pred_letter).strip().upper() == str(gold).strip().upper():
                hit += 1

        acc = round(hit / len(results_list) * 100, 2)
        step_trange.set_postfix_str(f"Acc: {acc}")

    acc = round(hit / len(results_list) * 100, 2)
    return acc, results_list



def evaluate_ppl(model, test_set, tokenizer_llm, tokenizer_mt, max_seq_len, max_gen_len, langs_map, use_prompt):
    model.eval()
    step_trange = tqdm(test_set)
    loss_all = 0
    step_i = 0
    for test_step in step_trange:
        step_i += 1
        sources = test_step['source']
        prompts = test_step['prompt']
        targets = test_step['target']
        source_languages = test_step['source_language']
        input_ids_m2m, attention_mask_m2m = mt_input_features(sources, tokenizer_mt,
                                                              max_seq_len, source_languages, langs_map)
        add_bos_token = False
        add_eos_token = True
        labels, mask_label = llm_input_features(targets, tokenizer_llm,
                                                  max_gen_len, add_bos_token, add_eos_token)

        input_ids_prompt, mask_prompt = None, None
        if use_prompt:
            add_bos_token = False
            add_eos_token = False
            input_ids_prompt, mask_prompt = llm_input_features(prompts, tokenizer_llm,
                                                                 max_gen_len, add_bos_token,
                                                                 add_eos_token)
        loss = model(input_ids_m2m, attention_mask_m2m,
                     input_ids_prompt=input_ids_prompt, mask_prompt=mask_prompt,
                     labels=labels, mask_label=mask_label)
        loss_all += loss.mean().item()
        loss_show = 'loss:' + str(round(loss_all / (step_i), 4))
        step_trange.set_postfix_str(loss_show)

    loss = loss_all / step_i
    perplexity = math.exp(loss)
    model.train()
    torch.cuda.empty_cache()
    return perplexity



# ---- NEW: log-likelihood-based MC evaluation ----
from typing import List, Optional, Tuple
import torch
import torch.nn.functional as F
from tqdm import tqdm

def _format_choice_for_ll(choice_text: str,
                          tokenizer,
                          prefer_text: bool = True,
                          letter_fallback: Optional[str] = None) -> str:
    """
    Prefer scoring the full choice text (recommended; LM Harness style).
    If that's unavailable, fall back to scoring the option letter.
    We also prefix a space when scoring a bare letter to match typical BPE word-boundary behavior.
    """
    if prefer_text and choice_text is not None:
        # Score full text as-is (already includes any prefixes like "A) " inside the prompt)
        return choice_text.strip()
    # fallback: score the letter itself
    letter = (letter_fallback or "").strip()
    if not letter:
        return ""  # should not happen
    # Prefix a space if not present (helps with tokenizers that expect leading space for word-initial tokens)
    return letter if letter.startswith(" ") else f" {letter}"

def _repeat_for_choices(tensor: torch.Tensor, repeats: int) -> torch.Tensor:
    # Helper to tile encoder-side inputs across choices
    if tensor is None:
        return None
    # (B, L) -> (B*C, L)
    bsz = tensor.size(0)
    return tensor.unsqueeze(1).expand(bsz, repeats, *tensor.shape[1:]).reshape(bsz * repeats, *tensor.shape[1:])

def _gather_token_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    logits: (N, T, V)
    labels: (N, T)  -- with -100 for positions to ignore
    Returns per-example sum of log-probs over positions where labels != -100.
    """
    # Shift to next-token prediction if your model’s logits align that way.
    # If MindMerger already aligns logits with labels positions, keep as-is.
    # Assuming alignment with labels (since you already use 'labels' + 'mask_label' in training/eval):
    log_probs = F.log_softmax(logits, dim=-1)  # (N, T, V)

    # Build a mask: valid where labels != -100
    valid_mask = (labels != -100)  # (N, T)
    # Avoid index error by clamping labels
    safe_labels = labels.clone()
    safe_labels[~valid_mask] = 0

    # Gather log-probs for the ground-truth token at each position
    gathered = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)  # (N, T)
    gathered = gathered * valid_mask  # zero out ignored positions

    per_example_sum = gathered.sum(dim=-1)                      # (N,)
    per_example_len = valid_mask.sum(dim=-1).clamp_min(1)       # (N,)
    return per_example_sum, per_example_len

# def evaluate_classification_loglikelihood(model,
#                                           test_set,
#                                           tokenizer_llm,
#                                           tokenizer_mt,
#                                           max_seq_len,
#                                           max_gen_len,
#                                           use_prompt,
#                                           langs_map,
#                                           score_choice_text: bool = True,
#                                           length_normalize: bool = True):
#     """
#     For each example, compute the log-likelihood of each candidate choice given the prompt,
#     then pick the argmax. Saves detailed scores and returns accuracy + results list.

#     Expects each batch item to include:
#       - "prompt": str    (question + options already formatted)
#       - "target": str    (gold letter, e.g., "B")
#       - "source_language": str
#       - "choices": List[str]  (full option texts in order A,B,C,...)  <-- recommended
#         If choices are missing, we fall back to scoring just the letter (A/B/C/D).
#     """

#     # If using DeepSpeed Engine, call through the engine so it can handle partitioning.
#     ds_engine = model
#     results_list = []
#     hit = 0

#     step_trange = tqdm(test_set)

#     model.eval()
#     with torch.no_grad():
#         for batch in step_trange:
#             # Your DataLoader seems to produce list-like fields even for bsz=1, so keep them as lists.
#             prompts          = batch["prompt"]
#             golds            = batch["target"]
#             source_languages = batch["source_language"]
#             choices_list     = batch.get("choices", None)  # List[List[str]] or None

#             # ---------- Encoder (MT) features are shared across choices ----------
#             input_ids_m2m, attention_mask_m2m = mt_input_features(
#                 prompts, tokenizer_mt, max_seq_len, source_languages, langs_map
#             )

#             # ---------- Optional decoder prompt ----------
#             input_ids_prompt, mask_prompt = None, None
#             if use_prompt:
#                 ids, msks = llm_input_features(
#                     prompts, tokenizer_llm, max_gen_len,
#                     add_bos_token=False, add_eos_token=False
#                 )
#                 input_ids_prompt, mask_prompt = ids, msks

#             batch_size = len(prompts)

#             # We handle each example independently (simpler & robust), but still vectorize over its choices.
#             for i in range(batch_size):
#                 prompt_i   = [prompts[i]]
#                 gold_i     = str(golds[i]).strip()
#                 lang_i     = [source_languages[i]]
#                 choices_i  = choices_list[i] if (isinstance(choices_list, list) and len(choices_list) > i) else None

#                 # Rebuild single-item encoder/prompt features to keep shapes consistent
#                 enc_ids, enc_mask = mt_input_features(prompt_i, tokenizer_mt, max_seq_len, lang_i, langs_map)
#                 dec_prompt_ids, dec_prompt_mask = None, None
#                 if use_prompt:
#                     dec_prompt_ids, dec_prompt_mask = llm_input_features(
#                         prompt_i, tokenizer_llm, max_gen_len, add_bos_token=False, add_eos_token=False
#                     )

#                 # Prepare candidate label strings (text preferred; fallback to single letter)
#                 if choices_i and isinstance(choices_i, list) and len(choices_i) > 0:
#                     cand_texts = [
#                         _format_choice_for_ll(opt, tokenizer_llm, prefer_text=True) for opt in choices_i
#                     ]
#                     cand_letters = [chr(65 + j) for j in range(len(choices_i))]  # A, B, C, ...
#                 else:
#                     # Fallback: just the letters A-D (or however many your dataset uses).
#                     # If your dataset guarantees a fixed number of options, set it here:
#                     cand_letters = ["A", "B", "C", "D"]
#                     cand_texts   = [
#                         _format_choice_for_ll(None, tokenizer_llm, prefer_text=False, letter_fallback=let)
#                         for let in cand_letters
#                     ]

#                 num_choices = len(cand_texts)

#                 # Tokenize all candidate labels together
#                 # Note: we do NOT append EOS when scoring short spans (closer to LM Harness)
#                 labels_ids, labels_mask = llm_input_features(
#                     cand_texts, tokenizer_llm, max_gen_len,
#                     add_bos_token=False, add_eos_token=False
#                 )

#                 # Repeat encoder/prompt inputs across choices
#                 enc_ids_rep   = _repeat_for_choices(enc_ids, num_choices)
#                 enc_mask_rep  = _repeat_for_choices(enc_mask, num_choices)
#                 dec_ids_rep   = _repeat_for_choices(dec_prompt_ids, num_choices)   if dec_prompt_ids  is not None else None
#                 dec_mask_rep  = _repeat_for_choices(dec_prompt_mask, num_choices)  if dec_prompt_mask is not None else None

#                 # Forward pass: request logits for label positions
#                 # Try to call with return_logits=True; fall back to tuple behavior if your model already returns (loss, logits)
#                 backend = model.module if hasattr(model, "module") else model
#                 out = backend(
#                     enc_ids_rep, enc_mask_rep,
#                     input_ids_prompt=dec_ids_rep, mask_prompt=dec_mask_rep,
#                     labels=labels_ids, mask_label=labels_mask,
#                     return_logits=True
#                 )
#                 if isinstance(out, tuple) and len(out) >= 2:
#                     loss, logits = out[:2]
#                 elif isinstance(out, dict) and "logits" in out:
#                     logits = out["logits"]
#                     loss = out.get("loss", None)
#                 else:
#                     raise RuntimeError("Model did not return logits; check MindReasoner.forward.")

#                 # logits expected shape: (num_choices, T, V)
#                 ll_sum, ll_len = _gather_token_logprobs(logits, labels_ids)  # (num_choices,), (num_choices,)

#                 # Optionally length-normalize to avoid bias toward shorter choices
#                 scores = ll_sum / ll_len if length_normalize else ll_sum

#                 # Pick the best choice
#                 best_idx = int(torch.argmax(scores).item())
#                 pred_letter = cand_letters[best_idx]

#                 results_list.append({
#                     "prompt":        prompt_i[0],
#                     "answer":        gold_i,
#                     "prediction":    pred_letter,
#                     "scored_texts":  cand_texts,
#                     "scores":        [float(s) for s in scores.tolist()],
#                     "lengths":       [int(l) for l in ll_len.tolist()],
#                     "mode":          "loglikelihood_text" if choices_i else "loglikelihood_letter"
#                 })

#                 if pred_letter.strip().upper() == gold_i.strip().upper():
#                     hit += 1

#             acc = round(hit / len(results_list) * 100, 2)
#             step_trange.set_postfix_str(f"Acc: {acc}")

#     acc = round(hit / len(results_list) * 100, 2)
#     return acc, results_list


import re
import torch
import torch.nn.functional as F
from tqdm import tqdm

# --- helpers this func uses (keep or import yours) --------------------------------

_CHOICE_LINE = re.compile(r"^\s*([A-Z])\s*[\).:]\s*(.+?)\s*$")

def _parse_choices_from_prompt(p: str):
    """Return [('A', text), ('B', text), ...] extracted from the 'Choices:' block."""
    if "Choices:" not in p:
        return []
    after = p.split("Choices:", 1)[1]
    # keep everything up to 'Answer:' or the next tag if present
    a = after.find("Answer:")
    e = after.find("<end_of_turn>")
    cut = min([x for x in (a, e) if x != -1], default=-1)
    if cut != -1:
        after = after[:cut]
    letters_to_text = {}
    for line in after.splitlines():
        m = _CHOICE_LINE.match(line)
        if m:
            letters_to_text[m.group(1).upper()] = m.group(2).strip()
    return [(L, letters_to_text[L]) for L in sorted(letters_to_text.keys())]

def _repeat_for_choices(tensor: torch.Tensor, repeats: int):
    if tensor is None:
        return None
    bsz = tensor.size(0)
    return tensor.unsqueeze(1).expand(bsz, repeats, *tensor.shape[1:]).reshape(bsz * repeats, *tensor.shape[1:])

# --- the ONLY thing you need to replace -------------------------------------------

def evaluate_classification_loglikelihood(
    model,
    test_set,
    tokenizer_llm,
    tokenizer_mt,
    max_seq_len,
    max_gen_len,
    use_prompt,
    langs_map,
    length_normalize: bool = True,
):
    """
    Multiple-choice evaluation by log-likelihood of **letters** A–E.
    - Uses the **FULL prompt** (do not truncate before 'Answer:').
    - Scores each letter continuation with correct logit/label alignment.
    """
    results_list, hit = [], 0
    model.eval()
    step_trange = tqdm(test_set, desc="Evaluating")

    with torch.no_grad():
        for batch in step_trange:
            prompts          = batch["prompt"]              # list[str]
            golds            = batch["target"]              # list[str] (letters)
            source_languages = batch["source_language"]     # list[str]
            bsz = len(prompts)

            for i in range(bsz):
                raw_prompt = prompts[i]                           # FULL prompt (incl. Answer:)
                gold       = str(golds[i]).strip().upper()
                lang_i     = [source_languages[i]]

                # figure out which letters are actually listed; default to A–E
                parsed = _parse_choices_from_prompt(raw_prompt)
                present_letters = [L for (L, _) in parsed] if len(parsed) >= 2 else ["A","B","C","D","E"]
                wanted = ["A","B","C","D","E"]
                cand_letters = [L for L in wanted if L in present_letters] or present_letters

                # build the actual strings to score (space + letter if needed)
                needs_space = (len(raw_prompt) > 0 and not raw_prompt[-1].isspace())
                prefix = " " if needs_space else ""
                cand_texts = [prefix + L for L in cand_letters]

                # ---------- encoder/decoder inputs for the FULL prompt ----------
                enc_ids, enc_mask = mt_input_features([raw_prompt], tokenizer_mt, max_seq_len, lang_i, langs_map)

                dec_ids, dec_mask = (None, None)
                if use_prompt:
                    dec_ids, dec_mask = llm_input_features(
                        [raw_prompt], tokenizer_llm, max_gen_len,
                        add_bos_token=False, add_eos_token=False
                    )

                # ---------- tokenize the candidate letters as the label span ----------
                labels_ids, labels_mask = llm_input_features(
                    cand_texts, tokenizer_llm, max_gen_len,
                    add_bos_token=False, add_eos_token=False
                )
                num_choices, Tmax = labels_ids.size(0), labels_ids.size(1)

                # tile the context across choices
                enc_ids_rep  = _repeat_for_choices(enc_ids,  num_choices)
                enc_mask_rep = _repeat_for_choices(enc_mask, num_choices)
                dec_ids_rep  = _repeat_for_choices(dec_ids,  num_choices) if dec_ids is not None else None
                dec_mask_rep = _repeat_for_choices(dec_mask, num_choices) if dec_mask is not None else None

                # ---------- forward to get logits ----------
                backend = model.module if hasattr(model, "module") else model
                out = backend(
                    enc_ids_rep, enc_mask_rep,
                    input_ids_prompt=dec_ids_rep, mask_prompt=dec_mask_rep,
                    labels=labels_ids, mask_label=labels_mask,
                    return_logits=True
                )
                # handle (loss, logits) or dict
                if isinstance(out, tuple):
                    _, logits = out[:2]
                else:
                    logits = out["logits"]

                # logits shape: (num_choices, S, V). We need the T logits that PREDICT the T label tokens.
                # Use the final (T+1) time-steps and drop the very last one (correct causal alignment).
                if logits.size(1) < Tmax + 1:
                    raise RuntimeError(f"Not enough steps to score labels: logits_len={logits.size(1)} < Tmax+1={Tmax+1}")
                logits_for_labels = logits[:, -Tmax-1:-1, :]                            # (N, T, V)

                # compute log-prob of the actual label tokens; mask out padding from labels_mask
                log_probs = F.log_softmax(logits_for_labels, dim=-1)                   # (N, T, V)
                gathered = log_probs.gather(dim=-1, index=labels_ids.unsqueeze(-1)).squeeze(-1)  # (N, T)
                valid    = labels_mask.to(gathered.dtype)                              # (N, T) {0/1}
                gathered = gathered * valid

                ll_sum = gathered.sum(dim=-1)                                          # (N,)
                ll_len = valid.sum(dim=-1).clamp_min(1)                                # (N,)
                scores = ll_sum / ll_len if length_normalize else ll_sum               # (N,)

                # pick best letter
                best_idx = int(torch.argmax(scores).item())
                pred_letter = cand_letters[best_idx].upper()

                results_list.append({
                    "prompt":         raw_prompt,
                    "answer":         gold,
                    "prediction":     pred_letter,
                    "scored_letters": cand_letters,
                    "scores":         [float(s) for s in scores.tolist()],
                    "lengths":        [int(l) for l in ll_len.tolist()],
                    "mode":           "loglikelihood_letter_from_full_prompt"
                })

                if pred_letter == gold:
                    hit += 1

            acc = round(hit / max(1, len(results_list)) * 100, 2)
            step_trange.set_postfix_str(f"Acc: {acc}")

    acc = round(hit / max(1, len(results_list)) * 100, 2)
    return acc, results_list


def evaluate_code_reasoning(model, test_set, tokenizer_llm, tokenizer_mt, max_seq_len,
                           max_gen_len, use_prompt, langs_map):
    """
    Evaluate code reasoning tasks using HumanEval-XL format.
    
    Args:
        model: MERLIN model
        test_set: DataLoader with code reasoning test samples
        tokenizer_llm: LLM tokenizer
        tokenizer_mt: MT tokenizer
        max_seq_len: Maximum sequence length
        max_gen_len: Maximum generation length
        use_prompt: Whether to use prompts
        langs_map: Language mapping dictionary
    
    Returns:
        accuracy: Overall accuracy
        results_list: List of detailed results
    """
    model.eval()
    results_list = []
    hit = 0
    
    step_trange = tqdm(test_set)
    
    for test_step in step_trange:
        sources = test_step['source']  # The code prompts
        prompts = test_step['prompt']  # Formatted prompts
        targets = test_step['target']  # Canonical solutions
        source_languages = test_step['source_language']
        
        # Get additional code reasoning specific fields
        test_cases = test_step.get('test', [])
        entry_points = test_step.get('entry_point', [])
        task_ids = test_step.get('task_id', [])
        
        # MT encoder input
        input_ids_m2m, attention_mask_m2m = mt_input_features(
            sources, tokenizer_mt, max_seq_len, source_languages, langs_map
        )
        
        # LLM prompt input
        input_ids_prompt, mask_prompt = None, None
        if use_prompt:
            add_bos_token = False
            add_eos_token = False
            input_ids_prompt, mask_prompt = llm_input_features(
                prompts, tokenizer_llm, max_gen_len, add_bos_token, add_eos_token
            )
        
        # Generate code
        generate_ids = model(
            input_ids_m2m, 
            attention_mask_m2m,
            input_ids_prompt=input_ids_prompt,
            mask_prompt=mask_prompt
        )
        
        # Decode generated code
        generated_codes = tokenizer_llm.batch_decode(
            generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        
        # Process each generated code
        for i, (generated_code, target, test_case, entry_point, task_id, source) in enumerate(
            zip(generated_codes, targets, test_cases, entry_points, task_ids, sources)
        ):
            # Extract the function implementation from generated code
            # This is a simple extraction - you might need more sophisticated parsing
            extracted_code = extract_function_from_generated_code(generated_code, entry_point)
            
            # Test the generated code (pass original question so body-only code can be wrapped)
            is_correct = test_generated_code(extracted_code, test_case, entry_point, question=source)
            
            results_list.append({
                'task_id': task_id,
                'question': source,
                'target': target,
                'generated_code': generated_code,
                'extracted_code': extracted_code,
                'is_correct': is_correct,
                'entry_point': entry_point
            })
            
            if is_correct:
                hit += 1
        
        acc = round(hit / max(1, len(results_list)) * 100, 2)
        step_trange.set_postfix_str(f"Acc: {acc}")
    
    acc = round(hit / max(1, len(results_list)) * 100, 2)
    return acc, results_list


def _first_code_block(text: str) -> str:
    """
    Return the content of the first markdown code block if present.
    Supports ```python ...``` and ``` ...``` forms. Falls back to raw text.
    """
    m = re.search(r"```(?:python)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if m:
        return m.group(1)
    return text

def _extract_model_response(text: str) -> str:
    """
    Extract the model's response from a chat format.
    Looks for content after 'model' token and before any user continuation.
    """
    # Look for 'model' token and extract everything after it
    model_match = re.search(r'model\s*(.*?)(?=\nuser|$)', text, re.DOTALL | re.IGNORECASE)
    if model_match:
        return model_match.group(1).strip()
    
    # Fallback: if no 'model' token, return the whole text
    return text


def _ensure_typing_imports(code: str) -> str:
    """
    Ensure typing names are available if annotations use them.
    Adds 'from typing import Any, Dict, List, Optional, Set, Tuple, Union' if needed.
    """
    needed = ["List", "Dict", "Tuple", "Set", "Optional", "Union", "Any"]
    # quick check: if already imported typing, skip
    has_typing = any(
        l.strip().startswith("from typing ") or l.strip().startswith("import typing")
        for l in code.splitlines()
    )
    if has_typing:
        return code
    # add only if any token appears
    if not any(re.search(rf"\b{name}\b", code) for name in needed):
        return code
    return "from typing import Any, Dict, List, Optional, Set, Tuple, Union\n" + code


def extract_function_from_generated_code(generated_code, entry_point):
    """
    Extract only executable Python for the target function:
    - First extract the model's response from chat format
    - Prefer content inside the first markdown code fence
    - Keep import lines preceding the function
    - Return imports + the full function definition body
    - Add typing imports if type hints present but missing
    - If entry_point is empty, try to extract function name from the code
    - Handle cases where only function body is generated (no def statement)
    """
    # First extract the model's response from the chat format
    model_response = _extract_model_response(generated_code)
    
    # Then extract code from the model's response
    code_text = _first_code_block(model_response)
    # Normalize indentation from code fences or chat formatting
    code_text = textwrap.dedent(code_text).strip("\n")

    lines = code_text.split('\n')
    import_lines = []
    function_lines = []
    in_function = False
    indent_level = None

    # If entry_point is empty, try to find the first function definition
    if not entry_point:
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("def ") and "(" in stripped:
                # Extract function name
                func_name = stripped.split("def ")[1].split("(")[0].strip()
                entry_point = func_name
                break

    # Check if we have a function definition in the generated code
    has_function_def = any(line.strip().startswith("def ") for line in lines)
    
    if not has_function_def and not entry_point:
        # If no function definition and no entry point, this might be just function body
        # Try to extract function name from the question/prompt context
        code_text = code_text.strip()
        if code_text:
            # For body-only code, we'll let test_generated_code handle the reconstruction
            # Just return the body as-is (test_generated_code will wrap it with proper signature)
            return code_text
        return code_text

    for line in lines:
        if not in_function:
            stripped = line.strip()
            if stripped.startswith("import ") or stripped.startswith("from "):
                import_lines.append(line)
                continue
            if entry_point and f"def {entry_point}(" in line:
                in_function = True
                function_lines.append(line)
                indent_level = len(line) - len(line.lstrip())
                continue
            # If no entry_point found, look for any function definition
            elif not entry_point and stripped.startswith("def ") and "(" in stripped:
                in_function = True
                function_lines.append(line)
                indent_level = len(line) - len(line.lstrip())
                continue
            continue

        # inside the function: accumulate until dedent that starts a new top-level statement
        if line.strip() == "":
            function_lines.append(line)
            continue
        current_indent = len(line) - len(line.lstrip())
        if current_indent <= indent_level and line.strip() != "":
            break
        function_lines.append(line)

    extracted = "\n".join([*import_lines, "", *function_lines]).strip()
    extracted = _ensure_typing_imports(extracted)
    return extracted


def test_generated_code(generated_code, test_case, entry_point, question=""):
    """
    Execute the generated solution against the provided HumanEval-style tests.

    Robustness fixes:
    - Do not reference host variables inside the temp script (no 'generated_code' at runtime).
    - Normalize dedentation for body-only snippets and wrap with the signature from the prompt.
    - Resolve the function name on the host; pass that object to check(...).
    """
    try:
        # Ensure typing imports if annotations are present and missing
        generated_code = _ensure_typing_imports(generated_code)
        
        # Determine if we already have a full function definition and its name
        func_name_host = None
        m_gen = re.search(r"\bdef\s+(\w+)\s*\(", generated_code, flags=re.MULTILINE)
        if m_gen:
            func_name_host = m_gen.group(1)

        # If the snippet is only a body (no 'def'), try to reconstruct using the question signature
        full_code = generated_code
        if not m_gen:
            # Extract the full function signature from the question
            sig_match = re.search(r"def\s+(\w+)\s*\([^)]*\)\s*(?:->\s*[^:]+)?:", question)
            if sig_match:
                sig_text = sig_match.group(0)
                func_name_host = sig_match.group(1)
            elif entry_point:
                # fallback: minimal signature if only entry_point is known
                sig_text = f"def {entry_point}(*args, **kwargs):"
                func_name_host = entry_point
            else:
                # last resort
                sig_text = "def candidate(*args, **kwargs):"
                func_name_host = "candidate"

            # Dedent body then indent by 4 spaces
            body = textwrap.dedent(generated_code).strip("\n")
            body_indented = "\n".join("    " + ln if ln.strip() else ln for ln in body.splitlines())
            full_code = sig_text + "\n" + body_indented + "\n"
            # Ensure typing imports are present for annotations used in the signature
            full_code = _ensure_typing_imports(full_code)

        # Create a temporary script with the solution and the tests
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            # Write the solution code
            f.write(full_code)
            f.write("\n\n")
            # Write the provided tests (defines check(...))
            f.write(test_case)
            f.write("\n\n")
            # Write the runner. Embed the resolved function name as a literal symbol.
            runner = (
                "if __name__ == \"__main__\":\n"
                "    try:\n"
                "        # Call the check function with the resolved function object\n"
                f"        check({func_name_host})\n"
                "        print(\"PASS\")\n"
                "    except Exception as e:\n"
                "        print(f\"FAIL: {e}\")\n"
            )
            f.write(runner)
            temp_file = f.name
        
        # Execute the script
        result = subprocess.run(
            ["python", temp_file],
            capture_output=True, 
            text=True, 
            timeout=20,
        )
        
        # Clean up the temp file
        try:
            os.unlink(temp_file)
        except Exception:
            pass
        
        return "PASS" in result.stdout
        
    except Exception:
        return False


# ===================== LLM-only code reasoning evaluation =====================

def evaluate_code_reasoning_llm(model_llm,
                                test_data_list,
                                tokenizer_llm,
                                max_seq_len,
                                max_gen_len,
                                batch_size: int = 2,
                                use_prompt: bool = True):
    """
    Evaluate a base LLM (no MERLIN) on HumanEval-XL code reasoning tasks.

    Args:
        model_llm: AutoModelForCausalLM (or compatible) in eval mode
        test_data_list: list of dicts from read_code_reasoning_test()[lang]
        tokenizer_llm: tokenizer for the LLM
        max_seq_len: max input length (prompt)
        max_gen_len: max new tokens to generate
        batch_size: generation batch size
        use_prompt: kept for interface symmetry (always True here)

    Returns:
        (acc, results_list)
    """
    device = next(model_llm.parameters()).device
    model_llm.eval()

    results_list = []
    hit = 0

    # simple batching over raw list
    for start in tqdm(range(0, len(test_data_list), batch_size)):
        batch = test_data_list[start:start + batch_size]

        # build prompts
        prompts = []
        for item in batch:
            src = item.get("source") or item.get("question") or ""
            p = construct_prompt_code_reasoning_gemma2(src) if use_prompt else src
            prompts.append(p)

        # tokenize
        enc = tokenizer_llm(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_seq_len
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        with torch.no_grad():
            gen_ids = model_llm.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_gen_len,
                do_sample=False,
                temperature=0.0,
                top_p=1.0,
                eos_token_id=tokenizer_llm.eos_token_id,
                pad_token_id=tokenizer_llm.pad_token_id,
            )

        # decode only the generated continuation (exclude input tokens)
        input_lengths = input_ids.shape[1]
        generated_ids = gen_ids[:, input_lengths:]  # Only the newly generated tokens
        
        outputs = tokenizer_llm.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        for out_text, item in zip(outputs, batch):
            entry_point = item.get("entry_point", "")
            test_case   = item.get("test", "")
            target      = item.get("target", "")
            question    = item.get("source") or item.get("question") or ""

            extracted = extract_function_from_generated_code(out_text, entry_point)
            is_correct = test_generated_code(extracted, test_case, entry_point, question)

            results_list.append({
                "task_id": item.get("task_id", ""),
                "question": question,
                "target": target,
                "generated_code": out_text,
                "extracted_code": extracted,
                "is_correct": is_correct,
                "entry_point": entry_point
            })

            if is_correct:
                hit += 1

    acc = round(hit / max(1, len(results_list)) * 100, 2)
    return acc, results_list