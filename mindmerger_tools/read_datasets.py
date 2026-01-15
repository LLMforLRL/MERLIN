import json
from torch.utils.data import Dataset
from .prompts import *
import random
from datasets import load_dataset
from collections import defaultdict

langs_map = {'English': 'en', 'Swahili': 'sw', 'Chinese': 'zh', 'Bengali': 'bn',
                     'German': 'de', 'Spanish': 'es', 'French': 'fr', 'Japanese': 'ja',
                     'Russian': 'ru', 'Thai': 'th', 'Greek': 'el', 'Telugu': 'te',
                     'Arabic': 'ar', 'Bulgarian': 'bg', 'Croatian': 'hr', 'Hungarian': 'hu',
                     'Italian': 'it', 'Lithuanian': 'lt', 'Macedonian': 'mk', 'Polish': 'pl',
                     'Portuguese': 'pt', 'Albanian': 'sq', 'Serbian': 'sr', 'Turkish': 'tr',
                     'Vietnamese': 'vi', 'Hindi': 'hi', 'Flemish': 'nl', 'Dutch': 'nl', 'Urdu': 'ur', 'Amharic': 'am',
                     'Ewe': 'ee', 'Hausa': 'ha', 'Igbo': 'ig',
                     'Kinyarwanda': 'rw','Lingala': 'ln', 'Luganda': 'lg', 'Oromo': 'om', 
                     'Shona': 'sn', 'Sotho': 'st', 'Wolof': 'wo',
                     'Twi': 'tw' , 'Xhosa': 'xh','Yoruba': 'yo', 'Zulu': 'zu', "Aymara": "ay", "Guarani": "gn", "Quechua": "qu",
                     'Finnish': 'fi', 'Indonesian': 'id', 'Persian': 'fa', 'Malay': 'ms', 
                     'Hebrew': 'he', 'Estonian': 'et', 'Tagalog': 'tl', 'Afrikaans': 'af', "Korean": "ko", "Sinhala": "si",
                     'Korean': 'ko', 'Sinhala': 'si', "Dutch": "nl", "Finnish": "fi", "Indonesian": "id", "Turkish": "tr", "Arabic": "ar", "Vietnamese": "vi", "Bulgarian": "bg", "Persian": "fa", "Malay": "ms", "Hebrew": "he", "Estonian": "et", "Tagalog": "tl", "Afrikaans": "af",
                     "Aymara": "ay", "Guarani": "gn", "Quechua": "qu", "Thai": 'th', "Turkish": 'tr', "Greek": "el", "Bulgarian": "bg", "Telugu": "te", "Sinhala": "si"}

class MathDataset(Dataset):
    def __init__(self, dataset, task) -> None:
        super().__init__()
        self.dataset = dataset
        self.task = task
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        sample = self.dataset[idx]
        if self.task == 'translation':
            sample['prompt'] = construct_prompt_mt(sample['source'],
                                                   sample['source_language'],
                                                   sample['target_language'])
        elif 'csqa' in self.task:
            sample['source'] = sample['prompt'] = construct_prompt_x_csqa(sample)
        elif 'nli' in self.task:
            sample['source'] = sample['prompt'] = construct_prompt_xnli(sample)
        elif "mlu" in self.task:
            sample['source'] = sample['prompt'] = construct_prompt_mmlu(sample)
        else:
            sample['prompt'] = construct_prompt_math(sample['source'])
        return sample

class Gemma2MathDataset(Dataset):
    def __init__(self, dataset, task) -> None:
        super().__init__()
        self.dataset = dataset
        self.task = task
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        sample = self.dataset[idx]
        if self.task == 'translation':
            sample['prompt'] = construct_prompt_mt_gemma2(sample['source'],
                                                          sample['source_language'],
                                                          sample['target_language'])
        elif 'csqa' in self.task:
            sample['source'] = sample['prompt'] = construct_prompt_x_csqa_gemma2(sample)
        elif 'nli' in self.task:
            sample['source'] = sample['prompt'] = construct_prompt_xnli(sample)
            # sample['source'] = sample['prompt'] = construct_prompt_xnli_gemma2(sample)
        elif 'global_mmlu' in self.task:
            sample['source'] = sample['prompt'] = construct_prompt_global_mmlu(sample)
        elif 'prox_mmlu' in self.task:
            sample['source'] = sample['prompt'] = construct_prompt_mmlu_prox(sample)
        elif 'mlu' in self.task:
            sample['source'] = sample['prompt'] = construct_prompt_mmlu_gemma2(sample)
        else:
            sample['prompt'] = construct_prompt_math_gemma2(sample['source'])
        return sample
    
class Phi4MathDataset(Dataset):
    def __init__(self, dataset, task) -> None:
        super().__init__()
        self.dataset = dataset
        self.task = task
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        sample = self.dataset[idx]
        if self.task == 'translation':
            sample['prompt'] = construct_prompt_mt_phi4(sample['source'],
                                                        sample['source_language'],
                                                        sample['target_language'])
        elif 'csqa' in self.task:
            sample['source'] = sample['prompt'] = construct_prompt_x_csqa(sample)
        elif 'nli' in self.task:
            sample['source'] = sample['prompt'] = construct_prompt_xnli(sample)
        elif 'mlu' in self.task:
            sample['source'] = sample['prompt'] = construct_prompt_mmlu(sample)
        else:
            sample['prompt'] = construct_prompt_math_phi4(sample['source'])
        return sample


class Qwen3MathDataset(Dataset):
    """Dataset class for Qwen3-VL based MindMerger training."""
    def __init__(self, dataset, task) -> None:
        super().__init__()
        self.dataset = dataset
        self.task = task
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        sample = self.dataset[idx]
        if self.task == 'translation':
            sample['prompt'] = construct_prompt_mt_qwen3(sample['source'],
                                                         sample['source_language'],
                                                         sample['target_language'])
        elif 'csqa' in self.task:
            sample['source'] = sample['prompt'] = construct_prompt_x_csqa_qwen3(sample)
        elif 'nli' in self.task:
            sample['source'] = sample['prompt'] = construct_prompt_xnli_qwen3(sample)
        elif 'global_mmlu' in self.task:
            # Remap global_mmlu to standard format for Qwen3
            sample_std = {
                "question": sample["question"],
                "choices": [sample["option_a"], sample["option_b"],
                            sample["option_c"], sample["option_d"]],
                "subject": sample.get("subject", "general knowledge")
            }
            sample['source'] = sample['prompt'] = construct_prompt_mmlu_qwen3(sample_std)
        elif 'mlu' in self.task:
            sample['source'] = sample['prompt'] = construct_prompt_mmlu_qwen3(sample)
        elif 'code' in self.task:
            sample['prompt'] = construct_prompt_code_reasoning_qwen3(sample['source'])
        else:
            # Default: math reasoning (AfriMGSM, MGSM, etc.)
            sample['prompt'] = construct_prompt_math_qwen3(sample['source'])
        return sample

class CodeReasoningDataset(Dataset):
    """Dataset class for code reasoning tasks."""
    def __init__(self, dataset, task) -> None:
        super().__init__()
        self.dataset = dataset
        self.task = task
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        raw = self.dataset[idx]

        # Guard against None fields in mandatory keys
        source = raw.get('source') or ""
        target = raw.get('target') or ""
        source_language = raw.get('source_language') or "English"
        target_language = raw.get('target_language') or "English"

        # Additional safety check - ensure source is not empty
        if not source or not str(source).strip():
            print(f"WARNING: Empty source at index {idx}, using fallback")
            source = "Empty question"

        # Build prompt according to task
        try:
            if self.task == 'translation':
                prompt = construct_prompt_mt_gemma2(source, source_language, target_language)
            elif 'code_reasoning' in self.task:
                if 'metamath' in str(raw.get('model_type', '')).lower():
                    prompt = construct_prompt_code_reasoning(source)
                else:
                    prompt = construct_prompt_code_reasoning_gemma2(source)
            else:
                prompt = construct_prompt_code_reasoning_gemma2(source)
        except Exception as e:
            print(f"ERROR: Failed to construct prompt for index {idx}: {e}")
            prompt = f"Error constructing prompt: {source}"

        # Return only necessary keys plus non-None optional metadata
        cleaned = {
            'source': source,
            'target': target,
            'source_language': source_language,
            'target_language': target_language,
            'prompt': prompt,
        }

        # Attach known optional fields with safe defaults
        optional_fields = {
            'dataset': '',
            'difficulty': '',
            'solutions': [],
            'input_output': {},
            'tags': [],
            'problem_id': '',
            'starter_code': '',
            'test': '',
            'entry_point': '',
            'task_id': '',
            'choices': []
        }
        
        for k, default_value in optional_fields.items():
            v = raw.get(k, None)
            if v is not None and (not isinstance(v, str) or v.strip()):
                # Fix large numbers that cause PyTorch overflow
                v = fix_large_numbers_recursive(v)
                cleaned[k] = v
            else:
                # Always provide safe defaults to avoid None values
                cleaned[k] = default_value

        # Final safety check: remove any remaining None values
        cleaned = remove_none_values_recursive(cleaned)
        
        return cleaned

def remove_none_values_recursive(obj):
    """Recursively remove None values from any data structure."""
    if obj is None:
        return ""
    elif isinstance(obj, dict):
        return {k: remove_none_values_recursive(v) for k, v in obj.items() if v is not None}
    elif isinstance(obj, list):
        return [remove_none_values_recursive(v) for v in obj if v is not None]
    else:
        return obj

def fix_large_numbers_recursive(obj, max_safe_int=2**31-1):
    """Recursively fix large numbers that cause PyTorch overflow."""
    if isinstance(obj, dict):
        return {k: fix_large_numbers_recursive(v, max_safe_int) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [fix_large_numbers_recursive(v, max_safe_int) for v in obj]
    elif isinstance(obj, (int, float)):
        if abs(obj) > max_safe_int:
            # Convert to string to avoid overflow
            return str(obj)
        return obj
    else:
        return obj

def read_afri_lego(train_num, languages):
    dataset_train = []
    for train_name in languages:
        train_name_map = langs_map[train_name]
        path_base = f'./datas/african_bilingual_pairs_100k/en-{train_name_map}'
        path_src = f'{path_base}/train_100k.{train_name_map}'
        path_trg = f'{path_base}/train_100k.en'
        sources = read_dataset(path_src)[:train_num]
        targets = read_dataset(path_trg)[:train_num]
        train_set = [(source, target) for source, target in zip(sources, targets)]
        for source, target in train_set:
            dataset_train.append({
                'source': source,
                'target': target,
                'source_language': train_name,
                'target_language': 'English'
            })
    random.shuffle(dataset_train)
    return dataset_train

def read_lego(train_num, languages):
    # languages = ['Swahili', 'Urdu', 'Hindi', 'Thai', 'Arabic', 'Turkish', 'Greek', 'Vietnamese',
    #              'Chinese', 'Russian', 'Bulgarian', 'German', 'French', 'Spanish', 'Japanese',
    #              'Polish', 'Flemish', 'Italian', 'Portuguese', 'Bengali']
    dataset_train = []
    for train_name in languages:
        train_name_map = langs_map[train_name]
        path_base = f'./datas/bilingual_pairs_100k/en-{train_name_map}'
        path_src = f'{path_base}/train_100k.{train_name_map}'
        path_trg = f'{path_base}/train_100k.en'
        sources = read_dataset(path_src)[:train_num]
        targets = read_dataset(path_trg)[:train_num]
        train_set = [(source, target) for source, target in zip(sources, targets)]
        for source, target in train_set:
            dataset_train.append({
                'source': source,
                'target': target,
                'source_language': train_name,
                'target_language': 'English'
            })
    random.shuffle(dataset_train)
    return dataset_train

def read_lego_xcsqa(train_num, languages):
    # languages = ['Swahili', 'Urdu', 'Hindi', 'Thai', 'Arabic', 'Turkish', 'Greek', 'Vietnamese',
    #              'Chinese', 'Russian', 'Bulgarian', 'German', 'French', 'Spanish', 'Japanese',
    #              'Polish', 'Flemish', 'Italian', 'Portuguese', 'Bengali']
    dataset_train = []
    for train_name in languages:
        train_name_map = langs_map[train_name]
        path_base = f'./datas/bilingual_pairs_10k_xcsqa/en-{train_name_map}'
        path_src = f'{path_base}/train_10k.{train_name_map}'
        path_trg = f'{path_base}/train_10k.en'
        sources = read_dataset(path_src)[:train_num]
        targets = read_dataset(path_trg)[:train_num]
        train_set = [(source, target) for source, target in zip(sources, targets)]
        for source, target in train_set:
            dataset_train.append({
                'source': source,
                'target': target,
                'source_language': train_name,
                'target_language': 'English'
            })
    random.shuffle(dataset_train)
    return dataset_train

def read_americas_lego(train_num, languages):
    dataset_train = []
    for train_name in languages:
        train_name_map = langs_map[train_name]
        path_base = f'./datas/americas_bilingual_pairs/en-{train_name_map}'
        path_src = f'{path_base}/train.{train_name_map}'
        path_trg = f'{path_base}/train.en'
        sources = read_dataset(path_src)[:train_num]
        targets = read_dataset(path_trg)[:train_num]
        train_set = [(source, target) for source, target in zip(sources, targets)]
        for source, target in train_set:
            dataset_train.append({
                'source': source,
                'target': target,
                'source_language': train_name,
                'target_language': 'English'
            })
    random.shuffle(dataset_train)
    return dataset_train





# ---------------------------------------------------------------------------
#  Question-Translation loader  (per-language sampling版)
# ---------------------------------------------------------------------------
_MGSM_QT_PATH      = "/home/mila/u/uemurak/projects/MindMerger/datas/metamathqa_full_mgsm.jsonl"
_AFRI_MGSM_QT_PATH = "/home/mila/u/uemurak/projects/MindMerger/datas/metamathqa_full_afrimgsm.jsonl"
_AFRI_MGSM_QT_PATH_QE = "/home/mila/u/uemurak/projects/MindMerger/datas/metamathqa_full_afrimgsm.filtered.jsonl"
_MGSM_QT_PATH_QE = "/home/mila/u/uemurak/projects/MindMerger/datas/metamathqa_full_mgsm.filtered.jsonl"

def _read_qt_generic(jsonl_path: str, train_num: int | None):
    """
    • train_num が None            → すべて読み込む
    • train_num が整数 N           → 各言語ごとに最大 N 行ずつサンプリングして返す
      （ファイル内の出現順に取り、足りなければある分だけ）

    返却形式は Gemma2MathDataset が期待する
        source / target / source_language / target_language
    に合わせてある。
    """
    import json, random, collections

    # ---------- 1) 言語別にバケット化 ----------
    buckets = collections.defaultdict(list)
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            itm = json.loads(line)
            buckets[itm["lang"]].append(itm)

    # ---------- 2) 各言語から最大 N 件取得 ----------
    data = []
    for lang, items in buckets.items():
        slice_items = items if train_num is None else items[:train_num]
        for itm in slice_items:
            data.append({
                "source"          : itm["query_en"],   # 英語版の質問
                "target"          : itm["query"],      # 多言語版の質問
                "source_language" : "English",
                "target_language" : lang,

                # 後段で使うメタ情報
                "response" : itm["response"],
                "lang"     : lang,
                "type"     : itm.get("type", "mgsm")
            })

    random.shuffle(data)
    return data

def read_qt_mgsm(train_num: int | None = None):
    """Question-Translation dataset loader for MGSM."""
    return _read_qt_generic(_MGSM_QT_PATH, train_num)

def read_qt_afrimgsm(train_num: int | None = None):
    """Question-Translation dataset loader for AfriMGSM."""
    return _read_qt_generic(_AFRI_MGSM_QT_PATH, train_num)

def read_qt_afrimgsm_qe(train_num: int | None = None):
    """Question-Translation dataset loader for AfriMGSM (filtered)."""
    return _read_qt_generic(_AFRI_MGSM_QT_PATH_QE, train_num)


def read_qt_mgsm_qe(train_num: int | None = None):
    """Question-Translation dataset loader for AfriMGSM (filtered)."""
    return _read_qt_generic(_MGSM_QT_PATH_QE, train_num)

# ---------------------------------------------------------------------------




# # ---------------------------------------------------------------------------
# #  Question-Translation loader for XNLI  (sentence-pair packed version)
# # ---------------------------------------------------------------------------
# _QT_XNLI_PATH = "/home/mila/u/uemurak/projects/MindMerger/datas/xnli_multilingual_train.jsonl"   # update if needed

# def read_qt_xnli(train_num: int | None = None,
#                  sep: str = " ||| ") -> list[dict]:
#     """
#     Build a question-translation set where *each data point contains the pair*:

#         source = sentence1_src  + sep + sentence2_src
#         target = sentence1      + sep + sentence2

#     Args
#     ----
#     train_num : keep at most this many *rows* per target language
#                 (None = no cap).  One row → one packed training item.
#     sep       : string that separates the two sentences.

#     Returns
#     -------
#     data : list of dicts with keys
#            • source
#            • target
#            • source_language
#            • target_language
#     """
#     import json, random, collections

#     # 1) bucket rows by target language
#     buckets = collections.defaultdict(list)
#     with open(_QT_XNLI_PATH, "r", encoding="utf-8") as f:
#         for line in f:
#             itm = json.loads(line)
#             lang = itm.get("lang") or itm.get("language")            # be forgiving
#             buckets[lang].append(itm)

#     # 2) take ≤ N rows per language and convert
#     data = []
#     for lang, rows in buckets.items():
#         rows = rows if train_num is None else rows[:train_num]

#         for row in rows:
#             packed_src = f"{row['sentence1_src']}{sep}{row['sentence2_src']}"
#             packed_tgt = f"{row['sentence1']}{sep}{row['sentence2']}"

#             data.append({
#                 "source"          : packed_src,
#                 "target"          : packed_tgt,
#                 "source_language" : "English",      # adjust if _src side isn’t always English
#                 "target_language" : lang,
#             })

#     random.shuffle(data)
#     return data

# ---------------------------------------------------------------------------
#  Question-Translation loader for XNLI  (sentence-pair packed version)
# ---------------------------------------------------------------------------
_QT_XNLI_PATH = "/home/mila/u/uemurak/projects/MindMerger/datas/xnli_multilingual_train.jsonl"   # update if needed

def read_qt_xnli(train_num: int | None = None,
                 sep: str = " ||| ") -> list[dict]:
    """
    Build a question-translation set where *each data point contains the pair*:

        source = sentence1_src  + sep + sentence2_src
        target = sentence1      + sep + sentence2

    Args
    ----
    train_num : keep at most this many *rows* per target language
                (None = no cap).  One row → one packed training item.
    sep       : string that separates the two sentences.

    Returns
    -------
    data : list of dicts with keys
           • source
           • target
           • source_language
           • target_language
    """
    import json, random, collections

    # 1) bucket rows by target language
    buckets = collections.defaultdict(list)
    with open(_QT_XNLI_PATH, "r", encoding="utf-8") as f:
        for line in f:
            itm = json.loads(line)
            lang = itm.get("lang") or itm.get("language")            # be forgiving
            buckets[lang].append(itm)

    # 2) take ≤ N rows per language and convert
    data = []
    for lang, rows in buckets.items():
        rows = rows if train_num is None else rows[:train_num]

        for row in rows:
            packed_src = f"{row['sentence1_src']}{sep}{row['sentence2_src']}"
            packed_tgt = f"{row['sentence1']}{sep}{row['sentence2']}"

            data.append({
                "source"          : packed_tgt,
                "target"          : packed_src,
                "source_language" : lang,      
                "target_language" : "English",
            })

    random.shuffle(data)
    return data


# ---------------------------------------------------------------------------
#  Question-Translation loader for XNLI  (sentence-pair packed version)
# ---------------------------------------------------------------------------
_QT_XNLI_PATH = "/home/mila/u/uemurak/projects/MindMerger/datas/afrixnli_full_20000.jsonl"   # update if needed
# incorrect
def read_qt_afrixnli(train_num: int | None = None,
                 sep: str = " ||| ") -> list[dict]:
    """
    Build a question-translation set where *each data point contains the pair*:

        source = sentence1_src  + sep + sentence2_src
        target = sentence1      + sep + sentence2

    Args
    ----
    train_num : keep at most this many *rows* per target language
                (None = no cap).  One row → one packed training item.
    sep       : string that separates the two sentences.

    Returns
    -------
    data : list of dicts with keys
           • source
           • target
           • source_language
           • target_language
    """
    import json, random, collections

    # 1) bucket rows by target language
    buckets = collections.defaultdict(list)
    with open(_QT_XNLI_PATH, "r", encoding="utf-8") as f:
        for line in f:
            itm = json.loads(line)
            lang = itm.get("lang") or itm.get("language")            # be forgiving
            buckets[lang].append(itm)

    # 2) take ≤ N rows per language and convert
    data = []
    for lang, rows in buckets.items():
        rows = rows if train_num is None else rows[:train_num]

        for row in rows:
            packed_src = f"{row['sentence1_src']}{sep}{row['sentence2_src']}"
            packed_tgt = f"{row['sentence1']}{sep}{row['sentence2']}"

            data.append({
                "source"          : packed_src,
                "target"          : packed_tgt,
                "source_language" : "English",      # adjust if _src side isn’t always English
                "target_language" : lang,
            })

    random.shuffle(data)
    return data


# ---------------------------------------------------------------------------
#  Question-Translation loader for XNLI  (sentence-pair packed version)
# ---------------------------------------------------------------------------
_QT_AMERICASNLI_PATH = "/home/mila/u/uemurak/projects/MindMerger/datas/americasnli_full_10000.jsonl"   # update if needed
# incorrect
def read_qt_americasnli(train_num: int | None = None,
                 sep: str = " ||| ") -> list[dict]:
    """
    Build a question-translation set where *each data point contains the pair*:

        source = sentence1_src  + sep + sentence2_src
        target = sentence1      + sep + sentence2

    Args
    ----
    train_num : keep at most this many *rows* per target language
                (None = no cap).  One row → one packed training item.
    sep       : string that separates the two sentences.

    Returns
    -------
    data : list of dicts with keys
           • source
           • target
           • source_language
           • target_language
    """
    import json, random, collections

    # 1) bucket rows by target language
    buckets = collections.defaultdict(list)
    with open(_QT_AMERICASNLI_PATH, "r", encoding="utf-8") as f:
        for line in f:
            itm = json.loads(line)
            lang = itm.get("lang") or itm.get("language")            # be forgiving
            buckets[lang].append(itm)

    # 2) take ≤ N rows per language and convert
    data = []
    for lang, rows in buckets.items():
        rows = rows if train_num is None else rows[:train_num]

        for row in rows:
            packed_src = f"{row['sentence1_src']}{sep}{row['sentence2_src']}"
            packed_tgt = f"{row['sentence1']}{sep}{row['sentence2']}"

            data.append({
                "source"          : packed_src,
                "target"          : packed_tgt,
                "source_language" : "English",      # adjust if _src side isn’t always English
                "target_language" : lang,
            })

    random.shuffle(data)
    return data




# ---------------------------------------------------------------------------
#  Question-Translation loader for x-CSQA (packed stem + 5 choices)
# ---------------------------------------------------------------------------

import os, json, random, collections

_X_CSQA_DIR = "/home/mila/u/uemurak/projects/MindMerger/datas/african_query_translation/x-csqa/with_english"

try:
    _CODE2NAME = {v: k for k, v in langs_map.items()}
except NameError:
    _CODE2NAME = {}

def _pack_csqa_stem_only(row: dict) -> tuple[str, str]:
    """
    Return just the stems:
      source = stem (target language)
      target = stem_src (English)
    """
    return row["question"]["stem"], row["question"]["stem_src"]

def read_qt_x_csqa(train_num: int | None = None) -> list[dict]:
    """
    Build a question-translation dataset for x-CSQA using only stems.
    Example:
        source = "小さな地域に住む人々はどこにいるのでしょうか。"
        target = "Where are the people who live in small areas?"
    """
    files = [
        os.path.join(_X_CSQA_DIR, f)
        for f in os.listdir(_X_CSQA_DIR)
        if f.startswith("train_") and f.endswith(".jsonl")
    ]

    buckets = collections.defaultdict(list)
    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                lang_code = row.get("lang") or "unk"
                buckets[lang_code].append(row)

    data = []
    for lang_code, rows in buckets.items():
        rows = rows if train_num is None else rows[:train_num]
        tgt_name = _CODE2NAME.get(lang_code, lang_code)

        # Skip English↔English pairs if desired
        # if lang_code == "en":
        #     continue

        for row in rows:
            src, tgt = _pack_csqa_stem_only(row)
            data.append({
                "source"          : src,
                "target"          : tgt,
                "source_language" : tgt_name,
                "target_language" : "English",
                "id"              : row.get("id"),
                "lang"            : lang_code,
                "answerKey"       : row.get("answerKey"),
                "type"            : "x_csqa_stem_only",
            })

    random.shuffle(data)
    return data






def read_x_csqa_train():
    dataset_names = ['Urdu', 'Swahili', 'Hindi', 'Arabic', 'Vietnamese', 'Japanese', 'Polish',
                     'Chinese', 'Flemish', 'Russian', 'Italian', 'German', 'Portuguese', 'French',
                     'Spanish']
    dataset_train, dataset_dev, dataset_test = [], [], []
    for dataset_name in dataset_names:
        name_abb = langs_map[dataset_name]
        train_set = read_dataset(f'./datas/african_query_translation/x-csqa/train_{name_abb}.jsonl')
        for sample in train_set:
            sample['source_language'] = dataset_name
            sample['target_language'] = 'English'
            sample['target'] = sample['answerKey']
            dataset_train.append(sample)
    random.shuffle(dataset_train)
    return dataset_train

def read_xnli_train():
    dataset = read_dataset(f'./datas/query_translation/xnli_dev.json')
    # dataset = read_dataset("/home/mila/u/uemurak/projects/MindMerger/datas/afrixnli_full.jsonl")
    train_set = []
    for sample in dataset:
        sample['target'] = sample['label']
        sample['source_language'] = sample['language']
        sample['target_language'] = 'English'
        train_set.append(sample)
    random.shuffle(train_set)
    return train_set

def read_afrixnli_train():
    # dataset = read_dataset(f'./datas/query_translation/xnli_dev.json')
    dataset = read_dataset("/home/mila/u/uemurak/projects/MindMerger/datas/afrixnli_full.jsonl")
    train_set = []
    for sample in dataset:
        sample['target'] = sample['label']
        sample['source_language'] = sample['language']
        sample['target_language'] = 'English'
        train_set.append(sample)
    random.shuffle(train_set)
    return train_set

# def read_americas_xnli_train():
#     # dataset = read_dataset(f'./datas/americas_query_translation/AmericasNLI.json')
#     dataset = read_dataset("/home/mila/u/uemurak/projects/MindMerger/datas/americasnli_full_10000.jsonl")
#     train_set = []
#     for sample in dataset:
#         # sample['sentence1'] = sample["premise"]
#         # sample['sentence2'] = sample["hypothesis"]
#         # sample['target'] = sample['response']
#         sample['sentence1'] = sample["sentence1"]
#         sample['sentence2'] = sample["sentence2"]
#         sample['target'] = sample['label']
#         sample['source_language'] = sample['language']
#         sample['target_language'] = 'English'
#         train_set.append(sample)
#     random.shuffle(train_set)
#     return train_set

import random

def read_americas_xnli_train(num_samples: int = None):
    """
    :param num_samples: 返したいサンプル数（None なら全件を返す）
    :return: シャッフルされたサンプルのリスト（先頭 num_samples 件）
    """
    # データ読み込み
    dataset = read_dataset("/home/mila/u/uemurak/projects/MindMerger/datas/americasnli_full_10000.jsonl")
    
    # 前処理
    train_set = []
    for sample in dataset:
        sample['sentence1'] = sample["sentence1"]
        sample['sentence2'] = sample["sentence2"]
        sample['target']    = sample['label']
        sample['source_language'] = sample['language']
        sample['target_language'] = 'English'
        train_set.append(sample)
    
    # シャッフル
    random.shuffle(train_set)
    
    # num_samples が指定されていればスライスして返す
    if num_samples is not None:
        return train_set[:num_samples]
    
    return train_set


def read_xnli_train_original():
    dataset = read_dataset(f'./datas/query_translation/xnli_dev.json')
    train_set = []
    for sample in dataset:
        sample['target'] = sample['label']
        sample['source_language'] = sample['language']
        sample['target_language'] = 'English'
        train_set.append(sample)
    random.shuffle(train_set)
    return train_set

def read_americas_xnli():
    dataset = read_dataset(f'./datas/evaluation/americasnli/test.json')
    test_sets = {}
    for sample in dataset:
        sample['sentence1'] = sample["premise"]
        sample['sentence2'] = sample["hypothesis"]
        sample['target'] = sample['response']
        language = sample['lang']
        sample['source_language'] = sample['lang']
        sample['target_language'] = 'English'
        
        if language not in test_sets:
            test_sets[language] = [sample]
        else:
            test_sets[language].append(sample)
    return test_sets


# --------------------------------------------------------------------------- #
# Code Reasoning Dataset Loaders                                              #
# --------------------------------------------------------------------------- #

def read_code_reasoning_translation(train_num: int | None = None) -> list[dict]:
    """
    Load translated code reasoning data for question translation training.
    
    Args:
        train_num: Maximum number of samples per language (None = all)
    
    Returns:
        List of training samples in format:
        {
            "source": translated_question,
            "target": english_question, 
            "source_language": target_lang,
            "target_language": "English",
            "dataset": "taco|codecontests|apps",
            "difficulty": "easy|medium|hard|...",
            "solutions": [...],
            "input_output": {...}
        }
    """
    import json, random, collections
    
    jsonl_path = "/home/mila/u/uemurak/scratch/merlin_data/code_reasoning_translated_3000_final.jsonl"
    
    # Group by language
    buckets = collections.defaultdict(list)
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
                buckets[item["lang"]].append(item)
            except json.JSONDecodeError:
                continue
    
    # Sample from each language
    data = []
    for lang, items in buckets.items():
        slice_items = items if train_num is None else items[:train_num]
        for item in slice_items:
            # Skip items missing critical fields
            src_q = item.get("question")
            tgt_q = item.get("question_en")
            if not src_q or not tgt_q:
                continue

            # Optional metadata: coerce None to safe defaults where reasonable
            data.append({
                "source": src_q,
                "target": tgt_q,
                "source_language": lang,
                "target_language": "English",

                "dataset": item.get("dataset", ""),
                "difficulty": item.get("difficulty", ""),
                "solutions": item.get("solutions") or [],
                "input_output": item.get("input_output") or {},
                "tags": item.get("tags") or [],
                "problem_id": item.get("problem_id", ""),
                "starter_code": item.get("starter_code", ""),
                "type": "code_reasoning_translation"
            })
    
    random.shuffle(data)
    return data


def read_code_reasoning_train(train_num: int | None = None) -> list[dict]:
    """
    Load code reasoning training data for the reasoning stage.
    
    Args:
        train_num: Maximum number of samples per language (None = all)
    
    Returns:
        List of training samples in format:
        {
            "source": translated_question,
            "target": solution_code,
            "source_language": target_lang,
            "target_language": "English",
            "dataset": "taco|codecontests|apps",
            "difficulty": "easy|medium|hard|...",
            "solutions": [...],
            "input_output": {...}
        }
    """
    import json, random, collections
    
    jsonl_path = "/home/mila/u/uemurak/scratch/merlin_data/code_reasoning_translated_3000_final.jsonl"
    
    # Group by language
    buckets = collections.defaultdict(list)
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
                buckets[item["lang"]].append(item)
            except json.JSONDecodeError:
                continue
    
    # Filter items with solutions first, then sample from each language
    data = []
    for lang, items in buckets.items():
        # Filter items that have at least one non-empty solution and a valid question
        items_with_solutions = []
        for it in items:
            sols = it.get("solutions") or []
            if len(sols) == 0:
                continue
            # take first non-empty solution string
            first_sol = next((s for s in sols if isinstance(s, str) and s.strip()), None)
            if not first_sol:
                continue
            if not it.get("question"):
                continue
            it["__first_solution__"] = first_sol
            items_with_solutions.append(it)

        # Sample from filtered items
        slice_items = items_with_solutions if train_num is None else items_with_solutions[:train_num]

        for item in slice_items:
            target_solution = item.pop("__first_solution__", None)
            if target_solution is None:
                continue

            data.append({
                "source": item["question"],
                "target": target_solution,
                "source_language": lang,
                "target_language": "English",

                # Additional metadata (defaults to safe types)
                "dataset": item.get("dataset", ""),
                "difficulty": item.get("difficulty", ""),
                "solutions": item.get("solutions") or [],
                "input_output": item.get("input_output") or {},
                "tags": item.get("tags") or [],
                "problem_id": item.get("problem_id", ""),
                "starter_code": item.get("starter_code", ""),
                "type": "code_reasoning"
            })
    
    random.shuffle(data)
    return data


def read_code_reasoning_test() -> dict[str, list[dict]]:
    """
    Load HumanEval-XL dataset for code reasoning evaluation.
    
    Returns:
        Dictionary mapping language to test samples:
        {
            "Russian": [...],
            "Chinese": [...],
            ...
        }
    """
    from datasets import load_dataset
    
    # Load HumanEval-XL Python dataset
    try:
        dataset = load_dataset("floatai/HumanEval-XL", "python", download_mode="force_redownload", trust_remote_code=True)
    except Exception as e:
        print(f"Error loading HumanEval-XL dataset: {e}")
        print("Trying without force_redownload...")
        dataset = load_dataset("floatai/HumanEval-XL", "python", trust_remote_code=True)
    
    # Language mapping from HumanEval-XL to your system
    # HumanEval-XL uses these 23 languages
    humaneval_languages = [
        "English", "Russian", "Chinese", "German", "Spanish", "French", 
        "Italian", "Portuguese", "Greek", "Hungarian", "Dutch", "Finnish", 
        "Indonesian", "Turkish", "Arabic", "Vietnamese", "Bulgarian", 
        "Persian", "Malay", "Hebrew", "Estonian", "Tagalog", "Afrikaans"
    ]
    
    test_sets = {}
    
    for lang in humaneval_languages:
        if lang in dataset:
            test_data = []
            for item in dataset[lang]:
                # Format for your evaluation pipeline
                test_sample = {
                    # Primary source fed to the model
                    "source": item["prompt"],
                    # Keep original fields for downstream logging/execution
                    "question": item["prompt"],           # alias for readability
                    "description": item["description"],   # Task description
                    "test": item["test"],                 # Test cases
                    "entry_point": item["entry_point"],   # Function name to test
                    "canonical_solution": item["canonical_solution"],  # Reference solution
                    "task_id": item["task_id"],           # Unique identifier
                    "language": item["language"],         # Programming language (python)
                    "natural_language": item["natural_language"],  # Natural language

                    # For compatibility with your evaluation system
                    "source_language": lang,
                    "target_language": "English",
                    "target": item["canonical_solution"],  # optional reference
                    "type": "code_reasoning"
                }
                test_data.append(test_sample)
            
            test_sets[lang] = test_data
            print(f"Loaded {len(test_data)} samples for {lang}")
        else:
            print(f"Warning: Language {lang} not found in HumanEval-XL dataset")
    
    print(f"Total languages loaded: {len(test_sets)}")
    return test_sets


def read_code_reasoning_expert_test() -> dict[str, list[dict]]:
    """
    Load HumanEval-Expert dataset for code reasoning evaluation.
    
    Returns:
        Dictionary mapping language to test samples:
        {
            "Arabic": [...],
            "Japanese": [...],
            ...
        }
    """
    import json
    import os
    
    # Path to the expert dataset
    expert_data_path = "/home/mila/u/uemurak/projects/MindMerger/datas/evaluation/mHuamnEval-Expert"
    
    # Language mapping from NLLB codes to readable names
    nllb_to_readable = {
        "arb_Arab": "Arabic",
        "ben_Beng": "Bengali", 
        "fra_Latn": "French",
        "hin_Deva": "Hindi",
        "ita_Latn": "Italian",
        "jpn_Jpan": "Japanese",
        "kor_Hang": "Korean",
        "por_Latn": "Portuguese",
        "sin_Sinh": "Sinhala",
        "spa_Latn": "Spanish",
        "swh_Latn": "Swahili",
        "tel_Telu": "Telugu",
        "zho_Hans": "Chinese",
        "zul_Latn": "Zulu"
    }
    
    test_sets = {}
    
    for nllb_code, readable_name in nllb_to_readable.items():
        json_file_path = os.path.join(expert_data_path, f"Human_Expert_{nllb_code}.json")
        
        if os.path.exists(json_file_path):
            test_data = []
            with open(json_file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            item = json.loads(line)
                            
                            # Format for your evaluation pipeline
                            test_sample = {
                                # Primary source fed to the model
                                "source": item["prompt"],
                                # Keep original fields for downstream logging/execution
                                "question": item["prompt"],           # alias for readability
                                "description": "",                    # Not available in expert format
                                "test": item["test"],                 # Test cases
                                "entry_point": "",                    # Not available in expert format
                                "canonical_solution": item["canonical_solution"],  # Reference solution
                                "task_id": "",                        # Not available in expert format
                                "language": item["pl"],               # Programming language (python)
                                "natural_language": item["nl"],       # Natural language code

                                # For compatibility with your evaluation system
                                "source_language": readable_name,
                                "target_language": "English",
                                "target": item["canonical_solution"],  # optional reference
                                "type": "code_reasoning_expert"
                            }
                            test_data.append(test_sample)
                        except json.JSONDecodeError as e:
                            print(f"Error parsing JSON line in {json_file_path}: {e}")
                            continue
            
            test_sets[readable_name] = test_data
            print(f"Loaded {len(test_data)} samples for {readable_name}")
        else:
            print(f"Warning: File {json_file_path} not found")
    
    print(f"Total languages loaded: {len(test_sets)}")
    return test_sets


def read_code_reasoning_expert_translation(train_num: int | None = None) -> list[dict]:
    """
    Load HumanEval-Expert data for question translation training.
    Uses the existing jsonl file and filters by expert languages.
    
    Args:
        train_num: Maximum number of samples per language (None = all)
    
    Returns:
        List of training samples in format:
        {
            "source": translated_question,
            "target": english_question, 
            "source_language": target_lang,
            "target_language": "English",
            "type": "code_reasoning_expert_translation"
        }
    """
    import json, random, collections
    
    # Expert languages to filter for
    expert_languages = [
        "Arabic", "Bengali", "French", "Hindi", "Italian", "Japanese", 
        "Korean", "Portuguese", "Sinhala", "Spanish", "Swahili", 
        "Telugu", "Chinese", "Zulu"
    ]
    
    jsonl_path = "/home/mila/u/uemurak/scratch/merlin_data/code_reasoning_translated_3000_expert.jsonl"
    
    # Group by language
    buckets = collections.defaultdict(list)
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
                # Only include expert languages
                if item["lang"] in expert_languages:
                    buckets[item["lang"]].append(item)
            except json.JSONDecodeError:
                continue
    
    # Sample from each expert language
    data = []
    for lang, items in buckets.items():
        slice_items = items if train_num is None else items[:train_num]
        for item in slice_items:
            # Skip items missing critical fields
            src_q = item.get("question")
            tgt_q = item.get("question_en")
            if not src_q or not tgt_q:
                continue

            # Optional metadata: coerce None to safe defaults where reasonable
            data.append({
                "source": src_q,
                "target": tgt_q,
                "source_language": lang,
                "target_language": "English",

                "dataset": item.get("dataset", ""),
                "difficulty": item.get("difficulty", ""),
                "solutions": item.get("solutions") or [],
                "input_output": item.get("input_output") or {},
                "tags": item.get("tags") or [],
                "problem_id": item.get("problem_id", ""),
                "starter_code": item.get("starter_code", ""),
                "type": "code_reasoning_expert_translation"
            })
    
    random.shuffle(data)
    return data


def read_code_reasoning_expert_train(train_num: int | None = None) -> list[dict]:
    """
    Load HumanEval-Expert data for the reasoning stage training.
    Uses the existing jsonl file and filters by expert languages.
    
    Args:
        train_num: Maximum number of samples per language (None = all)
    
    Returns:
        List of training samples in format:
        {
            "source": translated_question,
            "target": solution_code,
            "source_language": target_lang,
            "target_language": "English",
            "type": "code_reasoning_expert"
        }
    """
    import json, random, collections
    
    # Expert languages to filter for
    expert_languages = [
        "Arabic", "Bengali", "French", "Hindi", "Italian", "Japanese", 
        "Korean", "Portuguese", "Sinhala", "Spanish", "Swahili", 
        "Telugu", "Chinese", "Zulu"
    ]
    
    jsonl_path = "/home/mila/u/uemurak/scratch/merlin_data/code_reasoning_translated_3000_expert.jsonl"
    
    # Group by language
    buckets = collections.defaultdict(list)
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
                # Only include expert languages
                if item["lang"] in expert_languages:
                    buckets[item["lang"]].append(item)
            except json.JSONDecodeError:
                continue
    
    # Filter items with solutions first, then sample from each expert language
    data = []
    for lang, items in buckets.items():
        # Filter items that have at least one non-empty solution and a valid question
        items_with_solutions = []
        for it in items:
            sols = it.get("solutions") or []
            if len(sols) == 0:
                continue
            # take first non-empty solution string
            first_sol = next((s for s in sols if isinstance(s, str) and s.strip()), None)
            if not first_sol:
                continue
            if not it.get("question"):
                continue
            it["__first_solution__"] = first_sol
            items_with_solutions.append(it)

        # Sample from filtered items
        slice_items = items_with_solutions if train_num is None else items_with_solutions[:train_num]

        for item in slice_items:
            target_solution = item.pop("__first_solution__", None)
            if target_solution is None:
                continue

            data.append({
                "source": item["question"],
                "target": target_solution,
                "source_language": lang,
                "target_language": "English",

                # Additional metadata (defaults to safe types)
                "dataset": item.get("dataset", ""),
                "difficulty": item.get("difficulty", ""),
                "solutions": item.get("solutions") or [],
                "input_output": item.get("input_output") or {},
                "tags": item.get("tags") or [],
                "problem_id": item.get("problem_id", ""),
                "starter_code": item.get("starter_code", ""),
                "type": "code_reasoning_expert"
            })
    
    random.shuffle(data)
    return data


def read_afrimmlu_train():
    dataset = read_dataset('./datas/african_query_translation/afrimmlu.json')
    train_set = []
    
    # Define index-to-letter mapping
    index_to_letter = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L',
                       'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']

    for sample in dataset:
        # Convert numeric answer to alphabet
        correct_choice_alphabet = index_to_letter[sample['answer']]

        sample['target'] = correct_choice_alphabet
        sample['source_language'] = sample['language']
        sample['target_language'] = 'English'
        
        train_set.append(sample)

    random.shuffle(train_set)
    return train_set


# def read_afrixnli_train():
#     dataset = read_dataset(f'./datas/african_query_translation/xnli_dev.json')
#     train_set = []
#     for sample in dataset:
#         sample['target'] = sample['label']
#         sample['source_language'] = sample['language']
#         sample['target_language'] = 'English'
#         train_set.append(sample)
#     random.shuffle(train_set)
#     return train_set


def read_direct_train(dataset_path, train_num):
    train_set = load_dataset(dataset_path, split='train')
    dataset_train = []
    
    # Collect samples up to the number specified by train_num
    for i, sample in enumerate(train_set):
        if i >= train_num:
            break
        formatted_sample = {
            'source': sample['query'],
            'target': sample['response'],
        }
        dataset_train.append(formatted_sample)
    
    random.shuffle(dataset_train)
    return dataset_train

def read_metamath_train(dataset_path, train_num, sample_type):
    train_set = load_dataset(dataset_path, split='train')
    dataset_train = []
    
    # Collect samples up to the number specified by train_num and filter by type
    for i, sample in enumerate(train_set):
        if i >= train_num:
            break
        
        # Check if the sample's type matches the specified sample_type
        if sample['type'] == sample_type:
            formatted_sample = {
                'source': sample['query'],
                'target': sample['response'],
            }
            dataset_train.append(formatted_sample)
    
    # Shuffle the filtered dataset
    random.shuffle(dataset_train)
    return dataset_train




GLOBAL_MMLU_LANGS  = {"am", "en", "fr", "ig", "ha", "sn", "sw", "yo"}
MMLU_PROX_LANGS    = {"en", "fr", "sw", "wo", "yo", "zu"}

MMLU_PROX_CATEGORIES = {"math"}
from datasets import get_dataset_config_names   # add this import

def _pretty_lang_name(config_code: str, mapping: dict) -> str:
    """Convert dataset-specific language code to a human-readable name."""
    return next(k for k, v in mapping.items() if v == config_code)






from collections import defaultdict
from datasets import load_dataset, get_dataset_config_names

# Languages you actually want to keep
GLOBAL_MMLU_LANGS = {
    "am", "en", "fr", "ig", "ha", "sn", "sw", "yo"
}
# Maps the dataset-specific two-letter codes to readable names
LANG_CODE_TO_NAME = {
    "am": "Amharic",
    "en": "English",
    "fr": "French",
    "ig": "Igbo",
    "ha": "Hausa",
    "sn": "Shona",
    "sw": "Swahili",
    "yo": "Yoruba",
}

def read_global_mmlu(split: str = "test",
                     max_per_lang: int | None = None) -> dict[str, list[dict]]:
    """
    Returns a dictionary   {language_name: [records …]}.
    Each record contains:
        question, subject, subject_category,
        option_a … option_d, choices, answer,
        source_language, target_language, target
    Only STEM questions are kept (as in your earlier code).
    Set *max_per_lang* if you want to cap the number per language.
    """
    lang_sets   : dict[str, list[dict]] = defaultdict(list)
    per_lang_ctr: dict[str, int]        = defaultdict(int)

    # The HF dataset has 42 configs; we only keep the ones listed above
    for config in get_dataset_config_names("CohereLabs/Global-MMLU"):
        if config not in GLOBAL_MMLU_LANGS:
            continue

        ds = load_dataset("CohereLabs/Global-MMLU",
                          config,
                          split=split,
                          streaming=False)

        for row in ds:
            if row["subject_category"] != "STEM":
                continue

            lang_name = LANG_CODE_TO_NAME[config]

            # Honour the cap if requested
            if max_per_lang is not None and per_lang_ctr[lang_name] >= max_per_lang:
                continue

            rec = {
                # core fields
                "question"        : row["question"],
                "subject"         : row["subject"],
                "subject_category": row["subject_category"],

                # individual options
                "option_a": row["option_a"],
                "option_b": row["option_b"],
                "option_c": row["option_c"],
                "option_d": row["option_d"],

                # aggregated options list (helps with generic utilities)
                "choices" : [
                    row["option_a"],
                    row["option_b"],
                    row["option_c"],
                    row["option_d"],
                ],

                # evaluation targets
                "answer"  : row["answer"],      # still the letter
                "target"  : row["answer"],

                # bookkeeping for your translation / prompting code
                "source_language": lang_name,
                "target_language": "English",
            }

            lang_sets[lang_name].append(rec)
            per_lang_ctr[lang_name] += 1

    return lang_sets


# --------------------------------------------------------------------------- #
# MMLU-ProX                                                                   #
# --------------------------------------------------------------------------- #
def read_mmlu_prox(
    split: str = "test",
    *,
    max_per_lang: int = 250,
) -> dict[str, list[dict]]:
    """
    Load only the required language configs and categories, returning
    {pretty_lang_name: list_of_records}, capped at *max_per_lang* per language.
    """
    lang_sets: dict[str, list[dict]] = defaultdict(list)
    counts:    dict[str, int]        = defaultdict(int)

    for config in MMLU_PROX_LANGS:                      # en, fr, sw, wo, yo, zu
        ds = load_dataset("li-lab/MMLU-ProX", config, split=split, streaming=False)

        for row in ds:
            if row["category"].lower() not in MMLU_PROX_CATEGORIES:
                continue

            lang_name = _pretty_lang_name(config, langs_map)
            if counts[lang_name] >= max_per_lang:
                continue

            # Up to 10 options in ProX
            choices = [row.get(f"option_{i}", "") for i in range(10)]
            choices = [c for c in choices if c]

            answer_letter = row.get("answer") or chr(65 + row["answer_index"])

            lang_sets[lang_name].append(
                {
                    "question": row["question"],
                    "choices":  choices,
                    "answer":   answer_letter,
                    "category": row["category"],
                    "source_language": lang_name,
                    "target_language": "English",
                    "target":  answer_letter,
                }
            )
            counts[lang_name] += 1

    return lang_sets












# --------------------------------------------------------------------------- #
# "_m" language subset                                                        #
# --------------------------------------------------------------------------- #
GLOBAL_MMLU_M_LANGS = {
    "bn",  # Bengali
    "de",  # German
    "es",  # Spanish
    "en",  # English
    "fr",  # French
    "ja",  # Japanese
    "ru",  # Russian
    "sw",  # Swahili
    "te",  # Telugu
    "th",  # Thai
    "zh",  # Chinese
}

# Re-usable mapping for readable names
LANG_CODE_TO_NAME_M = {
    "bn": "Bengali",
    "de": "German",
    "en": "English",  
    "es": "Spanish",
    "fr": "French",
    "ja": "Japanese",
    "ru": "Russian",
    "sw": "Swahili",
    "te": "Telugu",
    "th": "Thai",
    "zh": "Chinese",
}


# --------------------------------------------------------------------------- #
# Global-MMLU (“_m” variant)                                                  #
# --------------------------------------------------------------------------- #
def read_global_mmlu_m(
    split: str = "test",
    max_per_lang: int | None = None,
) -> dict[str, list[dict]]:
    """
    Same contract as `read_global_mmlu`, but restricted to the ten “_m” languages.
    Only STEM questions are retained. Set *max_per_lang* to cap per-language count
    (use None for “no cap”).
    """
    lang_sets:    dict[str, list[dict]] = defaultdict(list)
    per_lang_ctr: dict[str, int]        = defaultdict(int)

    for config in get_dataset_config_names("CohereLabs/Global-MMLU"):
        if config not in GLOBAL_MMLU_M_LANGS:
            continue

        ds = load_dataset("CohereLabs/Global-MMLU",
                          config,
                          split=split,
                          streaming=False)

        for row in ds:
            if row["subject_category"] != "STEM":
                continue

            lang_name = LANG_CODE_TO_NAME_M[config]

            if max_per_lang is not None and per_lang_ctr[lang_name] >= max_per_lang:
                continue

            rec = {
                "question"        : row["question"],
                "subject"         : row["subject"],
                "subject_category": row["subject_category"],
                "option_a"        : row["option_a"],
                "option_b"        : row["option_b"],
                "option_c"        : row["option_c"],
                "option_d"        : row["option_d"],
                "choices"         : [
                    row["option_a"],
                    row["option_b"],
                    row["option_c"],
                    row["option_d"],
                ],
                "answer"          : row["answer"],     # still the letter
                "target"          : row["answer"],
                "source_language" : lang_name,
                "target_language" : "English",
            }

            lang_sets[lang_name].append(rec)
            per_lang_ctr[lang_name] += 1

    return lang_sets


# --------------------------------------------------------------------------- #
# MMLU-ProX (“_m” variant)                                                    #
# --------------------------------------------------------------------------- #
MMLU_PROX_M_LANGS = GLOBAL_MMLU_M_LANGS          # identical language list

def read_mmlu_prox_m(
    split: str = "test",
    *,
    max_per_lang: int = 250,
) -> dict[str, list[dict]]:
    """
    Same contract as `read_mmlu_prox`, but restricted to the ten “_m” languages.
    Only categories listed in *MMLU_PROX_CATEGORIES* are kept (default: {"math"}).
    """
    lang_sets: dict[str, list[dict]] = defaultdict(list)
    counts:    dict[str, int]        = defaultdict(int)

    for config in MMLU_PROX_M_LANGS:
        ds = load_dataset("li-lab/MMLU-ProX",
                          config,
                          split=split,
                          streaming=False)

        for row in ds:
            if row["category"].lower() not in MMLU_PROX_CATEGORIES:
                continue

            lang_name = LANG_CODE_TO_NAME_M[config]
            if counts[lang_name] >= max_per_lang:
                continue

            # Up to 10 answer options per item
            choices = [row.get(f"option_{i}", "") for i in range(10)]
            choices = [c for c in choices if c]

            answer_letter = row.get("answer") or chr(65 + row["answer_index"])

            lang_sets[lang_name].append(
                {
                    "question"       : row["question"],
                    "choices"        : choices,
                    "answer"         : answer_letter,
                    "category"       : row["category"],
                    "source_language": lang_name,
                    "target_language": "English",
                    "target"         : answer_letter,
                }
            )
            counts[lang_name] += 1

    return lang_sets








def read_mmlu_train():
    dataset = read_dataset('./datas/african_query_translation/afrimmlu.json')
    train_set = []
    
    # Define index-to-letter mapping
    index_to_letter = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L',
                       'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']

    for sample in dataset:
        # Convert numeric answer to alphabet
        correct_choice_alphabet = index_to_letter[sample['answer']]

        sample['target'] = correct_choice_alphabet
        sample['source_language'] = sample['language']
        sample['target_language'] = 'English'
        
        train_set.append(sample)

    random.shuffle(train_set)
    return train_set

def read_mmlu():
    dataset = read_dataset(f'./datas/evaluation/afrimmlu/test.json')
    test_sets = {}
    for sample in dataset:
        sample['target'] = sample['answer']
        language = sample['language']
        sample['source_language'] = sample['language']
        sample['target_language'] = 'English'
        if language not in test_sets:
            test_sets[language] = [sample]
        else:
            test_sets[language].append(sample)
    return test_sets





# def read_math_train(train_num):
#     train_set = read_dataset('./datas/query_translation/math.json')
#     train_sets = {}
#     for sample in train_set:
#         lang = sample['lang']
#         sample = {
#             'source': sample['query'],
#             'target': sample['response'],
#             'source_language': lang,
#             'target_language': 'English'
#         }
#         if lang not in train_sets:
#             train_sets[lang] = [sample]
#         else:
#             if len(train_sets[lang]) < train_num:
#                 train_sets[lang].append(sample)
#     dataset_train = []
#     for lang in train_sets:
#         dataset = train_sets[lang]
#         for sample in dataset:
#             dataset_train.append(sample)
#     random.shuffle(dataset_train)
#     return dataset_train



# def read_afri_math_train(train_num):
#     train_set = read_dataset('./datas/african_query_translation/math.json')
#     train_sets = {}
#     for sample in train_set:
#         lang = sample['lang']
#         sample = {
#             'source': sample['query'],
#             'target': sample['response'],
#             'source_language': lang,
#             'target_language': 'English'
#         }
#         if lang not in train_sets:
#             train_sets[lang] = [sample]
#         else:
#             if len(train_sets[lang]) < train_num:
#                 train_sets[lang].append(sample)
#     dataset_train = []
#     for lang in train_sets:
#         dataset = train_sets[lang]
#         for sample in dataset:
#             dataset_train.append(sample)
#     random.shuffle(dataset_train)
#     return dataset_train



def read_math_train(train_num: int):
    path = "./datas/metamathqa_full_mgsm.jsonl"
    train_set = read_dataset(path)              # すべて読み込み

    # ---------- 言語ごとにまとめる ----------
    buckets = defaultdict(list)
    for itm in train_set:
        buckets[itm["lang"]].append(itm)

    # ---------- 各言語からランダム抽出 ----------
    dataset_train = []
    for lang, items in buckets.items():
        picked = random.sample(items, k=min(train_num, len(items)))
        for s in picked:
            dataset_train.append({
                "source": s["query"],
                "target": s["response"],
                "source_language": lang,
                "target_language": "English"
            })

    random.shuffle(dataset_train)               # 全体をもう一度シャッフル
    return dataset_train



def read_math_train_qe(train_num: int):
    path = "./datas/metamathqa_full_mgsm.filtered.jsonl"
    train_set = read_dataset(path)              # すべて読み込み

    # ---------- 言語ごとにまとめる ----------
    buckets = defaultdict(list)
    for itm in train_set:
        buckets[itm["lang"]].append(itm)

    # ---------- 各言語からランダム抽出 ----------
    dataset_train = []
    for lang, items in buckets.items():
        picked = random.sample(items, k=min(train_num, len(items)))
        for s in picked:
            dataset_train.append({
                "source": s["query"],
                "target": s["response"],
                "source_language": lang,
                "target_language": "English"
            })

    random.shuffle(dataset_train)               # 全体をもう一度シャッフル
    return dataset_train

def read_afri_math_train_qe(train_num: int):
    path = "./datas/metamathqa_full_afrimgsm.filtered.jsonl"
    train_set = read_dataset(path)
    return train_set

def read_afri_math_train(train_num: int):
    path = "./datas/metamathqa_full_afrimgsm.jsonl"
    train_set = read_dataset(path)

    buckets = defaultdict(list)
    for itm in train_set:
        buckets[itm["lang"]].append(itm)

    dataset_train = []
    for lang, items in buckets.items():
        picked = random.sample(items, k=min(train_num, len(items)))
        for s in picked:
            dataset_train.append({
                "source": s["query"],
                "target": s["response"],
                "source_language": lang,
                "target_language": "English"
            })

    random.shuffle(dataset_train)
    return dataset_train

def read_afri_math_train_qe(train_num: int):
    path = "./datas/metamathqa_full_afrimgsm.filtered.jsonl"
    train_set = read_dataset(path)

    buckets = defaultdict(list)
    for itm in train_set:
        buckets[itm["lang"]].append(itm)

    dataset_train = []
    for lang, items in buckets.items():
        picked = random.sample(items, k=min(train_num, len(items)))
        for s in picked:
            dataset_train.append({
                "source": s["query"],
                "target": s["response"],
                "source_language": lang,
                "target_language": "English"
            })

    random.shuffle(dataset_train)
    return dataset_train


def read_afri_math_train_lmh2(train_num):
    """
    Reads a dataset (presumably from 'metamathqa_lrl_mrl.json') where each record looks like:
        {
            "english_query": ...,
            "lrl_query": ...,
            "mrl_query": ...,
            "lrl_language": ...,
            "mrl_language": ...,
            "response": ...,
            "type": ...
        }
    For each record, we produce:
       1) LRL -> English
       2) LRL -> MRL

    We then cap the number of samples per LRL to train_num * 2 (because each example yields 2 entries).
    Finally, we shuffle and return a combined list of these samples.
    """
    
    # 1) Load the data (adjust the path to your actual JSON file)
    with open('./datas/african_query_translation/metamathqa_lrl_mrl.json', 'r', encoding='utf-8') as f:
        train_set = json.load(f)
    
    # 2) Collect records by language (LRL) in a dict
    train_sets = {}
    
    for sample in train_set:
        lrl_lang = sample['lrl_language']  # e.g. "Amharic"
        
        # 2a) Construct LRL -> English
        sample_lrl_en = {
            'source': sample['lrl_query'],
            'target': sample['response'],
            'source_language': lrl_lang,
            'target_language': 'English'
        }
        
        # 2b) Construct LRL -> MRL
        sample_lrl_mrl = {
            'source': sample['lrl_query'],
            'target': sample['mrl_query'],
            'source_language': lrl_lang,
            'target_language': sample['mrl_language']
        }
        
        # 2c) Keep them in a list for each LRL
        if lrl_lang not in train_sets:
            train_sets[lrl_lang] = []
        
        # If you'd like to limit the number of items per LRL
        # so that we don't exceed (train_num * 2) total (L->E + L->M),
        # we check length before adding:
        
        if len(train_sets[lrl_lang]) < train_num * 2:
            train_sets[lrl_lang].append(sample_lrl_en)
            train_sets[lrl_lang].append(sample_lrl_mrl)
    
    # 3) Flatten and shuffle the final dataset
    dataset_train = []
    for lang, samples in train_sets.items():
        dataset_train.extend(samples)
    
    random.shuffle(dataset_train)
    return dataset_train


def read_afri_math_train_lmh(train_num):
    """
    Reads a JSON dataset (produced by your translation code) and builds
    a translation training set. Each item in the returned list has:
      {
        'source': <text in low-resource language or intermediate language>,
        'target': <text in English or middle language>,
        'source_language': <name of source lang>,
        'target_language': <name of target lang>
      } 
    :param dataset_path: Path to the combined_data_list JSON, e.g. "metamathqa_additional.json"
    :param train_num: Max number of items per language(-pair).
    :return: A shuffled list of training samples.
    """
    full_data = read_dataset('./datas/african_query_translation/metamathqa_additional.json')

    # 2) Organize data by unique "lang" field
    train_sets = {}

    for sample in full_data:
        lang_field = sample["lang"]  # Could be e.g. "Amharic" or "Amharic->Oromo"

        # ----------------------------
        # Case A: Single language => L→English
        # ----------------------------
        if "->" not in lang_field:
            # For single-lang data, your code stored "query" in L
            # and "response" is (usually) in English.
            source_lang = lang_field
            target_lang = "English"

            new_sample = {
                "source": sample["query"],       # L text
                "target": sample["response"],    # English answer (you could also do sample["query_en"] if you want the English question)
                "source_language": source_lang,
                "target_language": target_lang
            }

        # ----------------------------
        # Case B: Dual language => L→M
        # ----------------------------
        else:
            # The pattern is "Amharic->Oromo" etc.
            source_lang, target_lang = lang_field.split("->")
            source_lang = source_lang.strip()
            target_lang = target_lang.strip()

            # In your L->M logic, the final "query" is M,
            # and "intermediate_L_text" is the original L text.
            # So for a true L→M training pair:
            #   source = sample["intermediate_L_text"]
            #   target = sample["query"]
            # Make sure "intermediate_L_text" is present (it should be for L->M).
            if "intermediate_L_text" not in sample:
                # If it's missing, skip or handle differently
                continue

            new_sample = {
                "source": sample["intermediate_L_text"],
                "target": sample["query"],                
                "source_language": source_lang,
                "target_language": target_lang
            }
        
        # 3) Collect them, respecting the max items (train_num) per language(-pair)
        if lang_field not in train_sets:
            train_sets[lang_field] = [new_sample]
        else:
            if len(train_sets[lang_field]) < train_num:
                train_sets[lang_field].append(new_sample)

    # 4) Flatten and shuffle
    dataset_train = []
    for lang_key, samples in train_sets.items():
        dataset_train.extend(samples)

    random.shuffle(dataset_train)
    return dataset_train



def read_metamath(train_num):
    train_set = read_dataset('./datas/query_translation/math.json')
    train_sets = {}
    for sample in train_set:
        sample = {
            'source': sample['query'],
        }
        if lang not in train_sets:
            train_sets[lang] = [sample]
        else:
            if len(train_sets[lang]) < train_num:
                train_sets[lang].append(sample)
    dataset_train = []
    for lang in train_sets:
        dataset = train_sets[lang]
        for sample in dataset:
            dataset_train.append(sample)
    random.shuffle(dataset_train)
    return dataset_train

def read_msvamp():
    datasets_test = {}
    test_list = ['Bengali', 'Thai', 'Swahili', 'Japanese', 'Chinese', 'German', 'French', 'Russian',
                 'Spanish', 'English']
    for test_name in test_list:
        test_path = f'./datas/evaluation/msvamp/test_{test_name}.jsonl'
        dataset = read_dataset(test_path)
        dataset_test = []
        for sample in dataset:
            dataset_test.append({
                'source': sample['m_query'],
                'target': sample['response'],
                'source_language': test_name,
                'target_language': test_name
            })
        datasets_test[test_name] = dataset_test
    return datasets_test

def read_afrisvamp():
    datasets_test = {}
    # test_list = ["amh", "ewe", "hau", "ibo", "kin", "lin", "lug", "gaz", "sna", "sot", "swh", "twi", "wol", "xho", "yor", "zul"]
    test_list = ['Amharic', 'Ewe','Hausa', 'Igbo', 'Kinyarwanda', 'Lingala', 'Luganda', 'Oromo', 'Shona', 'Sotho', 'Swahili', 'Twi', 'Wolof', 'Xhosa', 'Yoruba', 'Zulu']

    for test_name in test_list:
        test_path = f'./datas/evaluation/afrisvamp/{test_name}_test.jsonl'
        dataset = read_dataset(test_path)
        dataset_test = []
        for sample in dataset:
            dataset_test.append({
                'source': sample['query'],
                'target': sample['response'],
                'source_language': test_name,
                'target_language': test_name
            })
        datasets_test[test_name] = dataset_test
    return datasets_test


def read_docs(path):
    with open(path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines


def read_dataset(path):
    if 'jsonl' in path:
        dataset = []
        with open(path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            for line in lines:
                dataset.append(json.loads(line))
    elif 'json' in path:
        with open(path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        if isinstance(dataset, dict):
            if 'data' in dataset:
                dataset = dataset['data']
    else:
        with open(path, 'r', encoding='utf-8') as f:
            dataset = f.readlines()
    return dataset


def read_mgsms():
    datasets_test = {}
    test_list = ['Telugu', 'Bengali', 'Thai', 'Swahili', 'Japanese', 'Chinese', 'German', 'French', 'Russian',
                 'Spanish', 'English']
    for test_name in test_list:
        test_name_abb = langs_map[test_name]
        test_path = f'./datas/evaluation/mgsm/mgsm_{test_name_abb}.tsv'
        dataset = read_mgsm(test_path, test_name)
        dataset_test = []
        for sample in dataset:
            dataset_test.append({
                'source': sample['question'],
                'target': sample['answer'],
                'source_language': test_name,
                'target_language': test_name
            })
        datasets_test[test_name] = dataset_test
    return datasets_test

def read_mgsm(path, language):
    dataset = read_docs(path)
    dataset_new = []
    for i, sample in enumerate(dataset):
        sp = sample.split("\t")
        question = sp[0]
        answer = sp[1].replace(",", '').strip()
        explanation = ""
        dataset_new.append({
            'id': i,
            'question': question,
            'explanation': explanation,
            'answer': answer,
            'language': language,
            'source_language': language,
            'target_language': language
        })
    return dataset_new

def read_afrimgsms():
    datasets_test = {}
    # test_list = ['amh', 'eng', 'ewe', 'fra','hau', 'ibo', 'kin','lin', 'lug', 'orm', 'sna', 'sot', 'swa', 'twi', 'wol','xho', 'yor', 'zul']
    test_list = ['Amharic', 'English', 'Ewe', 'French','Hausa', 'Igbo', 'Kinyarwanda', 'Lingala', 'Luganda', 'Oromo', 'Shona', 'Sotho', 'Swahili', 'Twi', 'Wolof', 'Xhosa', 'Yoruba', 'Zulu']
    # test_list = ['English']

    for test_name in test_list:
        test_name_abb = langs_map[test_name]
        test_path = f'./datas/evaluation/afrimgsm/data_{test_name_abb}_test.tsv'
        dataset = read_afrimgsm(test_path, test_name)
        dataset_test = []
        for sample in dataset:
            dataset_test.append({
                'source': sample['question'],
                'target': sample['answer'],
                'source_language': test_name,
                'target_language': test_name
            })
        datasets_test[test_name] = dataset_test
    return datasets_test

def read_afrimgsm(path, language):
    dataset = read_docs(path)
    dataset_new = []
    for i, sample in enumerate(dataset):
        sp = sample.split("\t")
        # print("sp", sp)
        question = sp[0]
        # print("question", question)
        # answer = sp[1].replace(",", '').strip()
        answer = sp[2].replace(",", '').strip()
        # print("answer", answer)
        explanation = ""
        dataset_new.append({
            'id': i,
            'question': question,
            'explanation': explanation,
            'answer': answer,
            'language': language,
            'source_language': language,
            'target_language': language
        })
    return dataset_new

def read_x_csqa():
    dataset_names = ['Urdu', 'Swahili', 'Hindi', 'Arabic', 'Vietnamese', 'Japanese', 'Polish',
                     'Chinese', 'Flemish', 'Russian', 'Italian', 'German', 'Portuguese', 'French',
                     'Spanish', 'English']
    dataset_tests = {}
    for dataset_name in dataset_names:
        name_abb = langs_map[dataset_name]
        dataset = read_dataset(f'./datas/evaluation/x-csqa/{name_abb}/dev.jsonl')
        dataset_test = []
        for sample in dataset:
            sample['source_language'] = dataset_name
            sample['target_language'] = 'English'
            sample['target'] = sample['answerKey']
            dataset_test.append(sample)
        dataset_tests[dataset_name] = dataset_test
    return dataset_tests



def read_xnli():
    dataset = read_dataset(f'./datas/evaluation/xnli/test.json')
    test_sets = {}
    for sample in dataset:
        sample['target'] = sample['label']
        language = sample['language']
        sample['source_language'] = sample['language']
        sample['target_language'] = 'English'
        if language not in test_sets:
            test_sets[language] = [sample]
        else:
            test_sets[language].append(sample)
    return test_sets




def read_afrixnli():
    dataset = read_dataset(f'./datas/evaluation/afrixnli/test.json')
    test_sets = {}
    for sample in dataset:
        sample['target'] = sample['label']
        language = sample['language']
        sample['source_language'] = sample['language']
        sample['target_language'] = 'English'
        if language not in test_sets:
            test_sets[language] = [sample]
        else:
            test_sets[language].append(sample)
    return test_sets


# ---------------------------------------------------------------------------
#  Stage 3 Dataset Loader for HERMES (Mixed-Mode Training)
# ---------------------------------------------------------------------------
_AFRIMGSM_TRANSLATED_FULL_PATH = "/home/mila/u/uemurak/projects/MindMerger/datas/afrimgsm_translated_full_10000.jsonl"
_MGSM_TRANSLATED_FULL_PATH = "/home/mila/u/uemurak/projects/MindMerger/datas/mgsm_translated_full_10000.jsonl"


def read_hermes_stage3_mixed(
    train_num_per_mode: int = 3000,
    jsonl_path: str = _AFRIMGSM_TRANSLATED_FULL_PATH,
) -> list[dict]:
    """
    Load mixed-mode training data for HERMES Stage 3.
    
    Creates two types of training samples:
        Mode 1 (output_mode='english'): 
            Input: target language question (query)
            Output: English response (response_en)
            Uses LLM decoder
            
        Mode 2 (output_mode='target_language'):
            Input: target language question (query)
            Output: target language response (response)
            Uses NLLB decoder
    
    Args:
        train_num_per_mode: Number of samples per mode per language
        jsonl_path: Path to the translated JSONL file
    
    Returns:
        List of training samples with 'output_mode' field indicating which
        forward pass to use ('english' or 'target_language')
    
    Dataset format expected:
        {
            "query": "translated question (target lang)",
            "query_en": "original English question",
            "response": "translated response (target lang)",
            "response_en": "original English response",
            "lang": "language name",
            "type": "question type"
        }
    """
    import json, random, collections
    
    # Group by language
    buckets = collections.defaultdict(list)
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
                buckets[item["lang"]].append(item)
            except json.JSONDecodeError:
                continue
    
    data = []
    
    for lang, items in buckets.items():
        # Shuffle items for this language
        random.shuffle(items)
        
        # Split items for two modes
        mode1_items = items[:train_num_per_mode]
        mode2_items = items[train_num_per_mode:train_num_per_mode * 2]
        
        # Mode 1: Target language input → English output (LLM)
        for item in mode1_items:
            query = item.get("query")
            response_en = item.get("response_en")
            if not query or not response_en:
                continue
            
            data.append({
                "source": query,                    # Target language question
                "target": response_en,              # English response
                "target_en": "",                    # Not used for english mode, but needed for batch collation
                "source_language": lang,
                "target_language": "English",
                "output_mode": "english",           # Use forward_stage1 (LLM output)
                "lang": lang,
                "type": item.get("type", "metamath"),
            })
        
        # Mode 2: Target language input → Target language output (NLLB Decoder)
        # LaMaTE-style: Also include English response for LLM teacher forcing
        for item in mode2_items:
            query = item.get("query")
            response = item.get("response")
            response_en = item.get("response_en")  # English response for LLM
            if not query or not response:
                continue
            
            data.append({
                "source": query,                    # Target language question
                "target": response,                 # Target language response (for NLLB decoder)
                "target_en": response_en,           # English response (for LLM teacher forcing)
                "source_language": lang,
                "target_language": lang,            # Same as source (target lang output)
                "output_mode": "target_language",   # Use forward_stage2 (NLLB decoder)
                "lang": lang,
                "type": item.get("type", "metamath"),
            })
    
    random.shuffle(data)
    return data


def read_hermes_stage3_english_only(
    train_num: int = 3000,
    jsonl_path: str = _AFRIMGSM_TRANSLATED_FULL_PATH,
) -> list[dict]:
    """
    Load English-output-only training data for HERMES Stage 3.
    Input: target language, Output: English (via LLM)
    """
    import json, random, collections
    
    buckets = collections.defaultdict(list)
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
                buckets[item["lang"]].append(item)
            except json.JSONDecodeError:
                continue
    
    data = []
    for lang, items in buckets.items():
        slice_items = items[:train_num]
        for item in slice_items:
            query = item.get("query")
            response_en = item.get("response_en")
            if not query or not response_en:
                continue
            
            data.append({
                "source": query,
                "target": response_en,
                "source_language": lang,
                "target_language": "English",
                "output_mode": "english",
                "lang": lang,
                "type": item.get("type", "metamath"),
            })
    
    random.shuffle(data)
    return data


def read_hermes_stage3_target_lang_only(
    train_num: int = 3000,
    jsonl_path: str = _AFRIMGSM_TRANSLATED_FULL_PATH,
) -> list[dict]:
    """
    Load target-language-output-only training data for HERMES Stage 3.
    Input: target language, Output: target language (via NLLB decoder)
    
    LaMaTE-style: Includes English response for LLM teacher forcing.
    The LLM learns to generate English reasoning, NLLB decoder translates to target language.
    """
    import json, random, collections
    
    buckets = collections.defaultdict(list)
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
                buckets[item["lang"]].append(item)
            except json.JSONDecodeError:
                continue
    
    data = []
    for lang, items in buckets.items():
        slice_items = items[:train_num]
        for item in slice_items:
            query = item.get("query")
            response = item.get("response")
            response_en = item.get("response_en")  # English for LLM teacher forcing
            if not query or not response:
                continue
            
            data.append({
                "source": query,                    # Target language question
                "target": response,                 # Target language response (for NLLB decoder)
                "target_en": response_en or "",     # English response (for LLM teacher forcing)
                "source_language": lang,
                "target_language": lang,
                "output_mode": "target_language",
                "lang": lang,
                "type": item.get("type", "metamath"),
            })
    
    random.shuffle(data)
    return data



def read_xnli_original():
    dataset = read_dataset(f'./datas/evaluation/xnli/test.json')
    test_sets = {}
    for sample in dataset:
        sample['target'] = sample['label']
        language = sample['language']
        sample['source_language'] = sample['language']
        sample['target_language'] = 'English'
        if language not in test_sets:
            test_sets[language] = [sample]
        else:
            test_sets[language].append(sample)
    return test_sets



def read_afrimmlu():
    dataset = read_dataset(f'./datas/evaluation/afrimmlu/test.json')
    test_sets = {}
    for sample in dataset:
        sample['target'] = sample['answer']
        language = sample['language']
        sample['source_language'] = sample['language']
        sample['target_language'] = 'English'
        if language not in test_sets:
            test_sets[language] = [sample]
        else:
            test_sets[language].append(sample)
    return test_sets

