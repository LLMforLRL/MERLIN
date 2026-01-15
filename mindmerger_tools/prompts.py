def construct_prompt_math(query):
    # return query
    prompt_no_input = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        f"### Instruction:\n{query}\n\n### Response: Let's think step by step."
    )
    return prompt_no_input

def construct_prompt_math_gemma2(query):
    prompt_no_input = (
        "<bos><start_of_turn>user"
        f"Below is an instruction that describes a task. Write a response that appropriately completes the request. \n\n {query} \n\n Let's think step by step. <end_of_turn>"
        "<start_of_turn>model"
    )
    return prompt_no_input


def construct_prompt_mt_phi4(query, src_lang_name, trg_lang_name):
    prompt_no_input = (
        "<|im_start|>system<|im_sep|>You're a great translator.<|im_end|>"
        f"<|im_start|>user<|im_sep|>Translate the following sentences from {src_lang_name} to {trg_lang_name}. {query}<|im_end|>"
        "<|im_start|>assistant<|im_sep|>"
    )
    return prompt_no_input

def construct_prompt_math_phi4(query):
    prompt_no_input = (
        "<|im_start|>system<|im_sep|>You're a helpful assistanct.<|im_end|>"
        f"<|im_start|>user<|im_sep|>Below is an instruction that describes a task. Write a response that appropriately completes the request. \n\n {query} \n\n Let's think step by step. <|im_end|>"
        "<|im_start|>assistant<|im_sep|>"
    )
    return prompt_no_input

def construct_prompt_xnli(sample):
    sentence1 = sample['sentence1']
    sentence2 = sample['sentence2']
    source = f'Premise: {sentence1}\nHypothesis: {sentence2}\nLabel:'
    return source

def construct_prompt_xnli_base(sample):
    sentence1 = sample['sentence1']
    sentence2 = sample['sentence2']
    source = f'Determine the relationship between the premise and the hypothesis. Respond with **exactly one word**—entailment, neutral, or contradiction.\n\n Premise: {sentence1}\nHypothesis: {sentence2}\nLabel:'
    return source

def construct_prompt_xnli_gemma2(sample):
    """
    Gemma-2 chat-style prompt for XNLI / AmericasNLI.

    • Uses Gemma’s <bos><start_of_turn>… tokens
    • Ends with “Answer:” so the evaluator can still append its
      own `Answer:` if you keep that line, or you can drop it there.
    • Model must reply with ONE word: entailment / neutral / contradiction
      (no extra text).
    """
    premise    = sample["sentence1"]
    hypothesis = sample["sentence2"]

    return (
        "<bos><start_of_turn>user\n"
        "Determine the relationship between the premise and the hypothesis. "
        "Respond with **exactly one word**—entailment, neutral, or contradiction.\n\n"
        f"Premise: {premise}\n"
        f"Hypothesis: {hypothesis}\n"
        "Answer:"
        "<end_of_turn>\n"
        "<start_of_turn>model"
    )



import ast

def construct_prompt_mmlu(sample):
    question = sample['question']
    choices = sample['choices']

    # Ensure choices is a list (parse if it's a string)
    if isinstance(choices, str):
        try:
            choices = ast.literal_eval(choices)  # Safely parse the string to a list
        except (ValueError, SyntaxError):
            raise ValueError("Invalid format for choices. Ensure it is a list or a string representing a list.")
    
    # Define the index-to-letter mapping
    index_to_letter = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 
                       'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
    
    # Format the choices with letters (A, B, C, D, ...)
    formatted_choices = '\n'.join(
        f"{index_to_letter[i]}. {choice}" for i, choice in enumerate(choices)
    )

    subject = sample.get('subject', 'general knowledge')  # Default subject if missing

    # Construct the prompt
    prompt_no_input = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        f"### Instruction:\nYou are a highly knowledgeable and intelligent artificial intelligence model "
        f"that answers multiple-choice questions about {subject}.\n"
        f"Question: {question}\n"
        f"Choices:\n{formatted_choices}\n"
        "Answer: Provide the letter corresponding to the correct choice (e.g., A, B, C, or D).\n\n"
        "### Response: Let's think step by step."
    )
    return prompt_no_input



import ast

def construct_prompt_mmlu_gemma2(sample):
    question = sample['question']
    choices = sample['choices']

    # Ensure choices is a list (parse if it's a string)
    if isinstance(choices, str):
        try:
            choices = ast.literal_eval(choices)  # Safely parse the string to a list
        except (ValueError, SyntaxError):
            raise ValueError("Invalid format for choices. Ensure it is a list or a string representing a list.")
    
    # Define the index-to-letter mapping
    index_to_letter = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 
                       'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
    
    # Format the choices with letters (A, B, C, D, ...)
    formatted_choices = '\n'.join(
        f"{index_to_letter[i]}. {choice}" for i, choice in enumerate(choices)
    )

    subject = sample.get('subject', 'general knowledge')  # Default subject if missing

    prompt_no_input = (
        "<bos><start_of_turn>user "
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        f"You are a highly knowledgeable and intelligent artificial intelligence model that answers multiple-choice questions about {subject}.\n"
        f"Question: {question}\n"
        f"Choices:\n{formatted_choices}\n"
        "Answer: Provide the letter corresponding to the correct choice (e.g., A, B, C, D, ...).\n\n Let's think step by step.<end_of_turn>"
        "<start_of_turn>model"
    )
    return prompt_no_input


def construct_prompt_global_mmlu(sample):
    """
    Global-MMLU has the same question/option structure as canonical MMLU, but
    uses keys:
        question · option_a … option_d  · answer (letter) · subject
    We just map them into the generic construct_prompt_mmlu().
    """
    sample_std = {
        "question": sample["question"],
        "choices": [sample["option_a"],
                    sample["option_b"],
                    sample["option_c"],
                    sample["option_d"]],
        "subject": sample.get("subject", "general knowledge")
    }
    return construct_prompt_mmlu_gemma2(sample_std)


def construct_prompt_mmlu_prox(sample):
    """
    li-lab/MMLU-ProX exports      answer_index (int)  AND  answer (letter/str).
    We keep only the letter to remain consistent with the existing evaluator.
    """
    # Some splits keep only 'answer_index'. Create the missing 'answer'.
    if "answer" not in sample or sample["answer"] == "":
        idx = sample["answer_index"]
        sample["answer"] = chr(65 + idx)       # 0 → 'A', 1 → 'B', …

    choices = [sample[f"option_{i}"] for i in range(10)       # file always has 10 cols
               if f"option_{i}" in sample and sample[f"option_{i}"] != ""]
    sample_std = {
        "question": sample["question"],
        "choices": choices,
        "subject": sample.get("category", "general knowledge")
    }
    return construct_prompt_mmlu_gemma2(sample_std)


def construct_prompt_x_csqa(sample):
    question = sample['question']['stem']
    choices = sample['question']['choices']
    choice_text = [chr(ord('A') + i) + '. ' + choice['text'] for i, choice in enumerate(choices)]
    source = question + '\nOptions:' + '\t'.join(choice_text) + '\nAnswer:'
    return source

def construct_prompt_x_csqa_gemma2(sample):
    """
    Build a Gemma-2 prompt for an X-CSQA example.

    Expected sample format:
        {
            "question": {
                "stem": "…",
                "choices": [
                    {"text": "…"},
                    {"text": "…"},
                    …
                ]
            }
        }
    """
    # Extract the question stem
    question = sample["question"]["stem"]

    # Build the multiple-choice list (A, B, C…)
    choices = sample["question"]["choices"]
    choice_lines = [
        f"{chr(ord('A') + i)}. {choice['text']}"
        for i, choice in enumerate(choices)
    ]
    formatted_choices = "\n".join(choice_lines)

    # Compose the Gemma-2 prompt
    prompt_no_input = (
        "<bos><start_of_turn>user "
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        f"Question: {question}\n"
        f"Choices:\n{formatted_choices}\n"
        "Answer: Provide the letter corresponding to the correct choice "
        "(e.g., A, B, C, D, ...).\n\n<end_of_turn>"
        "<start_of_turn>model"
    )

    return prompt_no_input


def construct_prompt_mt(query, src_lang_name, trg_lang_name):
    instruction = f'Translate the following sentences from {src_lang_name} to {trg_lang_name}.'
    prompt_no_input = (
        'Below is an instruction that describes a task, paired with an input that provides further context. '
        'Write a response that appropriately completes the request.\n'
        f'### Instruction:\n{instruction}\n'
        f'### Input:\n{query}\n### Response:'
    )
    return prompt_no_input

def construct_prompt_mt_gemma2(query, src_lang_name, trg_lang_name):
    prompt_no_input = (
        "<bos><start_of_turn>user"
        f"Translate the following sentences from {src_lang_name} to {trg_lang_name}. {query}<end_of_turn>"
        "<start_of_turn>model"
    )
    return prompt_no_input


# --------------------------------------------------------------------------- #
# Code Reasoning Prompts                                                      #
# --------------------------------------------------------------------------- #

def construct_prompt_code_reasoning(query):
    """Basic code reasoning prompt for math-style models."""
    prompt_no_input = (
        "Below is a programming task.\n\n"
        f"### Task:\n{query}\n\n"
        "### Response: Output ONLY valid Python code that completes the task. "
        "Do NOT include explanations, comments, or markdown code fences. "
        "Do NOT restate the problem. Return just the code."
    )
    return prompt_no_input

def construct_prompt_code_reasoning_gemma2(query):
    """Gemma-2 style prompt for code reasoning."""
    prompt_no_input = (
        "<bos><start_of_turn>user "
        "You are a Python coding assistant. Complete the following task.\n\n"
        f"{query}\n\n"
        "Constraints:\n"
        "- Output ONLY valid Python code.\n"
        "- Do NOT include markdown fences, explanations, or extra text.\n"
        "- Do NOT restate or repeat the task.\n"
        "- Start directly with code so it can be executed as-is."
        "<end_of_turn>"
        "<start_of_turn>model"
    )
    return prompt_no_input

def construct_prompt_code_reasoning_phi4(query):
    """Phi-4 style prompt for code reasoning."""
    prompt_no_input = (
        "<|im_start|>system<|im_sep|>You are a helpful programming assistant. "
        "Return only executable Python code, with no markdown or explanations.<|im_end|>"
        f"<|im_start|>user<|im_sep|>{query}\n\n"
        "Output ONLY Python code. Do NOT include code fences or commentary.<|im_end|>"
        "<|im_start|>assistant<|im_sep|>"
    )
    return prompt_no_input


# --------------------------------------------------------------------------- #
# Qwen3-VL Prompts                                                            #
# --------------------------------------------------------------------------- #

def construct_prompt_math_qwen3(query):
    """Qwen3-VL style prompt for math reasoning (AfriMGSM)."""
    prompt_no_input = (
        "<|im_start|>system\n"
        "You are a helpful assistant that solves math problems step by step.<|im_end|>\n"
        "<|im_start|>user\n"
        f"{query}\n\n"
        "Let's think step by step.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    return prompt_no_input


def construct_prompt_mt_qwen3(query, src_lang_name, trg_lang_name):
    """Qwen3-VL style prompt for translation (mapping stage)."""
    prompt_no_input = (
        "<|im_start|>system\n"
        "You are a helpful translator.<|im_end|>\n"
        "<|im_start|>user\n"
        f"Translate the following from {src_lang_name} to {trg_lang_name}:\n{query}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    return prompt_no_input


def construct_prompt_xnli_qwen3(sample):
    """Qwen3-VL style prompt for XNLI / NLI tasks."""
    premise = sample["sentence1"]
    hypothesis = sample["sentence2"]
    
    prompt_no_input = (
        "<|im_start|>system\n"
        "You are a helpful assistant that determines textual entailment.<|im_end|>\n"
        "<|im_start|>user\n"
        "Determine the relationship between the premise and the hypothesis. "
        "Respond with exactly one word: entailment, neutral, or contradiction.\n\n"
        f"Premise: {premise}\n"
        f"Hypothesis: {hypothesis}\n"
        "Answer:<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    return prompt_no_input


def construct_prompt_mmlu_qwen3(sample):
    """Qwen3-VL style prompt for MMLU / AfriMMLU tasks."""
    question = sample['question']
    choices = sample['choices']

    if isinstance(choices, str):
        try:
            choices = ast.literal_eval(choices)
        except (ValueError, SyntaxError):
            raise ValueError("Invalid format for choices.")
    
    index_to_letter = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 
                       'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
    
    formatted_choices = '\n'.join(
        f"{index_to_letter[i]}. {choice}" for i, choice in enumerate(choices)
    )

    subject = sample.get('subject', 'general knowledge')

    prompt_no_input = (
        "<|im_start|>system\n"
        f"You are a knowledgeable assistant that answers multiple-choice questions about {subject}.<|im_end|>\n"
        "<|im_start|>user\n"
        f"Question: {question}\n"
        f"Choices:\n{formatted_choices}\n\n"
        "Answer with the letter corresponding to the correct choice (e.g., A, B, C, or D).<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    return prompt_no_input


def construct_prompt_x_csqa_qwen3(sample):
    """Qwen3-VL style prompt for X-CSQA tasks."""
    question = sample["question"]["stem"]
    choices = sample["question"]["choices"]
    choice_lines = [
        f"{chr(ord('A') + i)}. {choice['text']}"
        for i, choice in enumerate(choices)
    ]
    formatted_choices = "\n".join(choice_lines)

    prompt_no_input = (
        "<|im_start|>system\n"
        "You are a helpful assistant that answers commonsense questions.<|im_end|>\n"
        "<|im_start|>user\n"
        f"Question: {question}\n"
        f"Choices:\n{formatted_choices}\n\n"
        "Answer with the letter corresponding to the correct choice (e.g., A, B, C, D, ...).<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    return prompt_no_input


def construct_prompt_code_reasoning_qwen3(query):
    """Qwen3-VL style prompt for code reasoning."""
    prompt_no_input = (
        "<|im_start|>system\n"
        "You are a Python coding assistant. Return only executable Python code.<|im_end|>\n"
        "<|im_start|>user\n"
        f"{query}\n\n"
        "Output ONLY valid Python code. Do NOT include markdown fences, explanations, or extra text.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    return prompt_no_input