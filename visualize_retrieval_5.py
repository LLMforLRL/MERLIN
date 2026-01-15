#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
multi_model_retrieval5_layers.py
────────────────────────────────────────────────────────────────────────────
• FLORES-200（African-15）で英語↔各言語の Retrieval@5 を
  全 Transformer レイヤについて測定
• モデルごとに “15 言語 × L 層” の折れ線プロットを 1 枚ずつ出力
• CSV も同時出力（layer × lang）

使い方例
--------
python multi_model_retrieval5_layers.py \
  --model mindmerger llm=google/gemma-2-9b-it \
         mt=facebook/nllb-200-distilled-600M \
         map=/path/mm_mapping.bin label=MindMerger \
  --model merlin llm=google/gemma-2-9b-it \
         mt=facebook/nllb-200-distilled-600M \
         map=/path/merlin_mapping.bin lora=/path/lora label=MERLIN \
  --model llm llm=google/gemma-2-9b-it label=Gemma2 \
  --samples 200 --outdir results_ret5 --show
"""
import argparse, csv, gc, os, random, sys, warnings
from functools import lru_cache
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

# optional deps
try:
    from modeling_mindmerger import MindMerger
    from modeling_merlin     import MERLIN
    from peft import PeftModel
    PEFT_OK = True
except ImportError:
    PEFT_OK = False
    warnings.warn("⚠ MindMerger / MERLIN / PEFT が見つからない → plain LLM のみ実行")

torch.set_grad_enabled(False)

# 汎用 util
def num_transformer_layers(llm) -> int:
    cfg = llm.config
    for key in ("num_hidden_layers","n_layer","num_layers","n_layers"):
        if hasattr(cfg, key):
            return int(getattr(cfg, key)) + 1
    if hasattr(llm, "model") and hasattr(llm.model, "layers"):
        return len(llm.model.layers) + 1
    raise ValueError("Unable to determine #layers")

# FLORES-200 タグ
TAG = {
    "English":"eng_Latn","Amharic":"amh_Ethi","Ewe":"ewe_Latn","Hausa":"hau_Latn",
    "Igbo":"ibo_Latn","Kinyarwanda":"kin_Latn","Lingala":"lin_Latn","Luganda":"lug_Latn",
    "Oromo":"gaz_Latn","Shona":"sna_Latn","Sotho":"sot_Latn","Twi":"twi_Latn",
    "Wolof":"wol_Latn","Xhosa":"xho_Latn","Yoruba":"yor_Latn","Zulu":"zul_Latn"
}
TAG_M2M = {k:v.split('_')[0] for k,v in TAG.items()}
LANGS   = [l for l in TAG if l!="English"]

def enc_tag(lang: str, mt_path: str) -> str:
    return TAG[lang] if "nllb" in mt_path.lower() else TAG_M2M[lang]

# FLORES 並列文取得
@lru_cache(maxsize=None)
def flores_pairs(lang: str, n: int) -> Tuple[List[str], List[str]]:
    en = load_dataset("Muennighoff/flores200", TAG["English"], split="dev", trust_remote_code=True)
    tg = load_dataset("Muennighoff/flores200", TAG[lang],    split="dev", trust_remote_code=True)
    idx = list(range(n))
    return ([en[i]["sentence"] for i in idx],
            [tg[i]["sentence"] for i in idx])

# 埋め込み抽出
@torch.no_grad()
def vec_layers_mm(model, tok_mt, sent, lang_code, dev, max_len):
    if hasattr(tok_mt,"src_lang"): tok_mt.src_lang = lang_code
    ids = tok_mt(sent, return_tensors="pt", truncation=True, max_length=max_len).to(dev)
    h  = model.encoder_mt(**ids).last_hidden_state
    m  = model.mapping(h)
    bos = model.llm_embedding_layer.weight[model.llm_bos_token_id]\
          .unsqueeze(0).unsqueeze(0).to(dev)
    seq = torch.cat([bos, m], 1)
    mask = torch.ones(seq.size()[:2], device=dev, dtype=torch.long)
    outs = model.model_llm(inputs_embeds=seq, attention_mask=mask, output_hidden_states=True)
    return [h.mean(1).squeeze(0).cpu() for h in outs.hidden_states]

@torch.no_grad()
def vec_layers_llm(model, tok, sent, dev, max_len):
    ids  = tok(sent, return_tensors="pt", truncation=True, max_length=max_len).to(dev)
    outs = model(**ids, output_hidden_states=True)
    return [h.mean(1).squeeze(0).cpu() for h in outs.hidden_states]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", dest="mods", action="append", nargs='+', required=True)
    p.add_argument("--samples", type=int, default=200)
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--outdir", default="results_ret5")
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0); random.seed(0); np.random.seed(0)

    cmap = plt.cm.get_cmap("tab20", len(LANGS))

    for i, blk in enumerate(args.mods):
        mtype, cfg = blk[0].lower(), dict(x.split("=",1) for x in blk[1:])
        label = cfg.get("label", f"{mtype}_{i}")
        llm_pt = cfg["llm"]

        # モデル構築
        if mtype=="mindmerger":
            if not PEFT_OK: sys.exit("MindMerger not available")
            mt, ck = cfg["mt"], cfg["map"]
            mm = MindMerger(mt, llm_pt,1,1,0).to(dev).eval()
            mm.mapping.load_state_dict(torch.load(ck, map_location="cpu")["model_state_dict"], strict=False)
            tok_mt = AutoTokenizer.from_pretrained(mt)
            embed = lambda s,lang: vec_layers_mm(mm, tok_mt, s, enc_tag(lang,mt), dev, args.max_len)
            n_layers = num_transformer_layers(mm.model_llm)

        elif mtype=="merlin":
            if not PEFT_OK: sys.exit("MERLIN not available")
            mt, ck = cfg["mt"], cfg["map"]
            mm = MERLIN(mt, llm_pt,1,1,0,use_lora=False).to(dev).eval()
            mm.mapping.load_state_dict(torch.load(ck, map_location="cpu")["model_state_dict"], strict=False)
            if "lora" in cfg:
                mm.model_llm = PeftModel.from_pretrained(mm.model_llm, cfg["lora"], is_trainable=False)
            tok_mt = AutoTokenizer.from_pretrained(mt)
            embed = lambda s,lang: vec_layers_mm(mm, tok_mt, s, enc_tag(lang,mt), dev, args.max_len)
            n_layers = num_transformer_layers(mm.model_llm)

        elif mtype=="llm":
            lm = AutoModelForCausalLM.from_pretrained(llm_pt,
                  torch_dtype=torch.float16 if torch.cuda.is_available() else None).to(dev).eval()
            tok=AutoTokenizer.from_pretrained(llm_pt)
            embed = lambda s,lang: vec_layers_llm(lm, tok, s, dev, args.max_len)
            n_layers = num_transformer_layers(lm)

        else:
            sys.exit(f"Unknown model type: {mtype}")

        # 表示ベクトル収集
        reps = {lang: [ [] for _ in range(n_layers) ] for lang in ["English"]+LANGS}
        for lang in ["English"]+LANGS:
            en_s, tgt_s = flores_pairs(lang, args.samples)
            seq = en_s if lang=="English" else tgt_s
            for sent in tqdm(seq, desc=f"{label}:{lang}"):
                vs = embed(sent, lang)
                for L, v in enumerate(vs):
                    reps[lang][L].append(v)
        for lang in reps:
            for L in range(n_layers):
                reps[lang][L] = torch.stack(reps[lang][L])

        # Retrieval@5 計算
        ret5 = np.zeros((n_layers, len(LANGS)))
        for L in range(n_layers):
            X = reps["English"][L]           # (N,D)
            gold = np.arange(len(X))
            for j,lang in enumerate(LANGS):
                Y = reps[lang][L]
                sim = (X @ Y.T).cpu().numpy()    # (N,N)
                rank = np.argsort(-sim, axis=1)  # 降順
                top5 = rank[:, :5]               # 上位5
                ret5[L,j] = np.mean([g in top5[i] for i,g in enumerate(gold)])
        # CSV 保存
        csvp = os.path.join(args.outdir, f"ret5_layers_{label}.csv")
        with open(csvp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Layer"]+LANGS)
            for L in range(n_layers):
                w.writerow([L] + ret5[L].tolist())
        print(f"↳ CSV saved → {csvp}")

        # プロット
        plt.figure(figsize=(11,4))
        for j,lang in enumerate(LANGS):
            plt.plot(ret5[:,j], label=lang, color=cmap(j), linewidth=1.5)
        plt.xlabel("Layer")
        plt.ylabel("Retrieval@5 ↑")
        plt.title(f"Cross-lingual Retrieval@5 – {label}")
        plt.ylim(0,1)
        plt.legend(ncol=3, fontsize=8, frameon=False)
        plt.tight_layout()
        imgp = os.path.join(args.outdir, f"ret5_{label}.png")
        plt.savefig(imgp, dpi=300)
        print(f"↳ Figure saved → {imgp}")
        if args.show: plt.show()
        plt.close()

        # 後片付け
        del reps, ret5
        gc.collect(); torch.cuda.empty_cache()

    print("✅ 完了 →", args.outdir)

if __name__=="__main__":
    main()
