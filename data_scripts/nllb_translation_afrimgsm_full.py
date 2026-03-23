"""
Translate MetaMathQA questions AND answers into AfriMGSM target languages.

Produces Stage I.c (Augmentation) and Stage II (Task Specialization) data.
Fault-tolerant NDJSON output; safe to interrupt and resume.
"""

from __future__ import annotations

import json, random, torch
from pathlib import Path
from typing import Dict, List, Tuple, Set

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tqdm import tqdm

MODEL_NAME = "facebook/nllb-200-3.3B"
OUTPUT_FILE = Path("afrimgsm_translated_full_10000.jsonl")

BATCH_SIZE = 32
NUM_SAMPLES_PER_LANGUAGE = 10_000
SEED = 42

LANGUAGES: Dict[str, str] = {
    "French":      "fra_Latn",
    "Amharic":     "amh_Ethi",
    "Ewe":         "ewe_Latn",
    "Hausa":       "hau_Latn",
    "Igbo":        "ibo_Latn",
    "Kinyarwanda": "kin_Latn",
    "Lingala":     "lin_Latn",
    "Luganda":     "lug_Latn",
    "Oromo":       "gaz_Latn",
    "Shona":       "sna_Latn",
    "Sotho":       "sot_Latn",
    "Swahili":     "swh_Latn",
    "Twi":         "twi_Latn",
    "Wolof":       "wol_Latn",
    "Xhosa":       "xho_Latn",
    "Yoruba":      "yor_Latn",
    "Zulu":        "zul_Latn",
}

random.seed(SEED)
torch.manual_seed(SEED)

tok = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu")).eval()


def translate_batch(texts: List[str], tgt: str) -> List[str]:
    tok.src_lang = "eng_Latn"
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True).to(model.device)
    bos = tok.convert_tokens_to_ids(tgt)
    with torch.no_grad():
        out = model.generate(**enc, forced_bos_token_id=bos, max_length=512)
    return tok.batch_decode(out, skip_special_tokens=True)


done: Set[Tuple[str, str]] = set()
count: Dict[str, int] = {l: 0 for l in LANGUAGES}

if OUTPUT_FILE.exists():
    with OUTPUT_FILE.open() as fh:
        for line in fh:
            try:
                j = json.loads(line)
                done.add((j["lang"], j["query_en"]))
                count[j["lang"]] += 1
            except json.JSONDecodeError:
                continue

ds = load_dataset("meta-math/MetaMathQA", split="train")


def do_lang(lang: str, code: str):
    need = NUM_SAMPLES_PER_LANGUAGE - count[lang]
    if need <= 0:
        print(f"{lang}: already complete.")
        return

    bar = tqdm(total=need, desc=f"{lang}", unit="ex")

    rng = list(range(len(ds)))
    random.shuffle(rng)
    buf: List[str] = []

    for idx in rng:
        if need == 0:
            break
        rec = ds[idx]
        key = (lang, rec["query"])
        if key in done:
            continue

        bucket = [rec]
        while len(bucket) < BATCH_SIZE and rng:
            sub = ds[rng.pop()]
            k2 = (lang, sub["query"])
            if k2 in done:
                continue
            bucket.append(sub)

        src = [b["query"] for b in bucket]
        tgt_txt = translate_batch(src, code)

        src_responses = [b["response"] for b in bucket]
        responses_tgt = translate_batch(src_responses, code)

        for txt, r_tgt, itm in zip(tgt_txt, responses_tgt, bucket):
            out_line = json.dumps({
                "query": txt,
                "query_en": itm["query"],
                "response": r_tgt,
                "response_en": itm["response"],
                "lang": lang,
                "type": itm["type"],
            }, ensure_ascii=False)
            buf.append(out_line)
            done.add((lang, itm["query"]))
            need -= 1
            count[lang] += 1
            bar.update(1)
            if need == 0:
                break

        if len(buf) >= 200:
            OUTPUT_FILE.open("a").writelines(l + "\n" for l in buf)
            buf.clear()

    if buf:
        OUTPUT_FILE.open("a").writelines(l + "\n" for l in buf)
    bar.close()
    print(f"{lang}: {count[lang]} / {NUM_SAMPLES_PER_LANGUAGE}")


for ln, lc in LANGUAGES.items():
    do_lang(ln, lc)

print("All done ->", OUTPUT_FILE.resolve())
