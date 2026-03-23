"""
Extract bilingual sentence pairs from the allenai/nllb parallel corpus.

For each language in NLLB_MAP, streams up to MAX_SAMPLES English-target pairs
and writes them to bilingual_pairs_100k/en-{xx}/ as plain-text files.
Used to produce Stage I.a (Mapping) training data.
"""

import os
from datasets import load_dataset
from tqdm import tqdm

NLLB_MAP = {
    "Arabic":     "arb_Arab",
    "Bengali":    "ben_Beng",
    "French":     "fra_Latn",
    "Hindi":      "hin_Deva",
    "Italian":    "ita_Latn",
    "Japanese":   "jpn_Jpan",
    "Korean":     "kor_Hang",
    "Portuguese": "por_Latn",
    "Sinhala":    "sin_Sinh",
    "Spanish":    "spa_Latn",
    "Swahili":    "swh_Latn",
    "Telugu":     "tel_Telu",
    "Chinese":    "zho_Hans",
    "Zulu":       "zul_Latn",
}

LANGS_MAP = {
    "English": "en", "Swahili": "sw", "Chinese": "zh", "Bengali": "bn",
    "German": "de", "Spanish": "es", "French": "fr", "Japanese": "ja",
    "Russian": "ru", "Thai": "th", "Greek": "el", "Telugu": "te",
    "Arabic": "ar", "Bulgarian": "bg", "Croatian": "hr", "Hungarian": "hu",
    "Italian": "it", "Lithuanian": "lt", "Macedonian": "mk", "Polish": "pl",
    "Portuguese": "pt", "Albanian": "sq", "Serbian": "sr", "Turkish": "tr",
    "Vietnamese": "vi", "Hindi": "hi", "Flemish": "nl", "Dutch": "nl",
    "Urdu": "ur", "Amharic": "am", "Ewe": "ee", "Hausa": "ha", "Igbo": "ig",
    "Kinyarwanda": "rw", "Lingala": "ln", "Luganda": "lg", "Oromo": "om",
    "Shona": "sn", "Sotho": "st", "Wolof": "wo", "Twi": "tw", "Xhosa": "xh",
    "Yoruba": "yo", "Zulu": "zu", "Aymara": "ay", "Guarani": "gn",
    "Quechua": "qu", "Finnish": "fi", "Indonesian": "id", "Persian": "fa",
    "Malay": "ms", "Hebrew": "he", "Estonian": "et", "Tagalog": "tl",
    "Afrikaans": "af", "Korean": "ko", "Sinhala": "si",
}

SRC_CODE = "eng_Latn"
MAX_SAMPLES = 100_000
BASE_OUT_DIR = "bilingual_pairs_100k"


def main():
    for lang_name, nllb_code in NLLB_MAP.items():
        two_letter_code = LANGS_MAP[lang_name]

        tried_pairs = [f"{nllb_code}-{SRC_CODE}", f"{SRC_CODE}-{nllb_code}"]
        dataset = None
        for pair_code in tried_pairs:
            try:
                dataset = load_dataset(
                    "allenai/nllb",
                    pair_code,
                    split="train",
                    streaming=True,
                )
                print(f"Using dataset {pair_code}")
                break
            except ValueError:
                print(f"Dataset {pair_code} not found, trying reverse...")

        if dataset is None:
            print(f"No dataset for {lang_name} <-> English")
            continue

        src_sents, tgt_sents = [], []
        for i, item in enumerate(tqdm(dataset, desc=f"Extracting {lang_name}")):
            if i >= MAX_SAMPLES:
                break
            src_sents.append(item["translation"][SRC_CODE])
            tgt_sents.append(item["translation"][nllb_code])

        out_dir = os.path.join(BASE_OUT_DIR, f"en-{two_letter_code}")
        os.makedirs(out_dir, exist_ok=True)

        with open(os.path.join(out_dir, "train_100k.en"), "w", encoding="utf-8") as f_src, \
             open(os.path.join(out_dir, f"train_100k.{two_letter_code}"), "w", encoding="utf-8") as f_tgt:
            for s, t in zip(src_sents, tgt_sents):
                f_src.write(s.strip() + "\n")
                f_tgt.write(t.strip() + "\n")

        print(f"Saved {len(src_sents):,} sentence pairs to {out_dir}\n")


if __name__ == "__main__":
    main()
