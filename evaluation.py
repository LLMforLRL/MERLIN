
from mindmerger_tools.input_features import *
from tqdm import tqdm
from mindmerger_tools.utils import extract_last_num
import math
import torch

import os
import subprocess
import tempfile
import textwrap

import re
CHOICE_LETTERS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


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


