import torch
import os
import re
import random
import numpy as np
import json

def extract_last_num(text: str) -> float:
    text = re.sub(r"(\d),(\d)", "\g<1>\g<2>", text)
    res = re.findall(r"(\d+(\.\d+)?)", text)
    if len(res) > 0:
        num_str = res[-1][0]
        return float(num_str)
    else:
        return 0.0

# def save_model(output_model_file, model, model_name='pytorch_model.bin'):
#     os.makedirs(output_model_file, exist_ok=True)
#     output_model_file += model_name
#     torch.save({
#         'model_state_dict': model.state_dict(),
#     }, output_model_file, _use_new_zipfile_serialization=False)


def save_aligner_model(
    output_dir: str,
    mapping_layer,
    is_encoder_adapter: bool = True,
    adapter_model=None,
    model_name: str = "mapping.bin"
):
    """
    Save the mapping layer + the LoRA adapter weights (encoder or LLM) to disk.
    - output_dir: path to directory where we save things
    - mapping_layer: the nn.Module for the mapping
    - is_encoder_adapter: True => we're saving the encoder adapter, 
                         False => LLM adapter
    - adapter_model: a PEFT model (PeftModel) that has the LoRA weights
    - model_name: filename for the mapping e.g. "mapping.bin"

    The directory structure:
        output_dir/
          mapping.bin
          encoder_adapter/   (if is_encoder_adapter=True)
            adapter_config.json
            adapter_model.bin
          OR
          llm_adapter/  (if is_encoder_adapter=False)
            ...
    """
    os.makedirs(output_dir, exist_ok=True)

    # 1) Save mapping
    mapping_path = os.path.join(output_dir, model_name)
    torch.save(
        {"model_state_dict": mapping_layer.state_dict()},
        mapping_path,
        _use_new_zipfile_serialization=False
    )
    print(f"[INFO] Mapping layer saved to {mapping_path}")

    # 2) Save LoRA adapter
    if adapter_model is not None:
        adapter_subdir = "encoder_adapter" if is_encoder_adapter else "llm_adapter"
        adapter_dir = os.path.join(output_dir, adapter_subdir)
        adapter_model.save_pretrained(adapter_dir)
        print(f"[INFO] LoRA adapter saved to {adapter_dir}")
    else:
        print("[INFO] No LoRA adapter to save.")


def save_reasoner_model(output_model_file, model, model_name='mapping.bin', is_lora=False, lora_model=None):
    """
    Save the model to the specified directory.
    
    Parameters:
    - output_model_file (str): Path to the directory where the model will be saved.
    - model (torch.nn.Module): The mapping layer to save.
    - model_name (str): The filename for the saved mapping layer.
    - is_lora (bool): Whether to save LoRA-adapted model parameters.
    - lora_model (torch.nn.Module): The LoRA-adapted model (a PeftModel if applicable).
    """
    import os
    import torch

    os.makedirs(output_model_file, exist_ok=True)

    # Save mapping layer
    mapping_path = os.path.join(output_model_file, model_name)
    torch.save({
        'model_state_dict': model.state_dict(),
    }, mapping_path, _use_new_zipfile_serialization=False)
    print(f"[INFO] Saved Mapping model to {mapping_path}")

    # Save LoRA adapter separately if applicable
    if is_lora and lora_model is not None:
        # Save LoRA adapter in PEFT format
        lora_adapter_dir = os.path.join(output_model_file, 'lora_adapter')
        lora_model.save_pretrained(lora_adapter_dir)
        print(f"[INFO] Saved LoRA adapter to {lora_adapter_dir}")
    else:
        print("[INFO] No LoRA adapter to save.")

import os
import torch

def save_trained_components(output_dir, mapping_state_dict=None, model_name='mapping.bin',
                            save_lora_adapter=False, peft_model=None, lora_adapter_name='lora_adapter'):
    """
    Saves the mapping layer state_dict and/or the LoRA adapter.

    Parameters:
    - output_dir (str): Directory to save the components.
    - mapping_state_dict (dict, optional): State dictionary of the mapping layer.
    - model_name (str): Filename for the saved mapping layer state_dict.
    - save_lora_adapter (bool): Whether to save the LoRA adapter.
    - peft_model (PeftModel, optional): The PEFT model from which to save the LoRA adapter.
                                        Required if save_lora_adapter is True.
    - lora_adapter_name (str): Subdirectory name for the LoRA adapter.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Save mapping layer state_dict if provided
    if mapping_state_dict is not None:
        mapping_path = os.path.join(output_dir, model_name)
        save_obj = {'model_state_dict': mapping_state_dict}
        torch.save(save_obj, mapping_path, _use_new_zipfile_serialization=False)
        print(f"[INFO] Saved Mapping layer state_dict to {mapping_path}")
    else:
        print("[INFO] No mapping layer state_dict provided to save.")

    # Save LoRA adapter separately if applicable
    if save_lora_adapter:
        if peft_model is not None and hasattr(peft_model, 'save_pretrained'):
            lora_adapter_dir = os.path.join(output_dir, lora_adapter_name)
            try:
                peft_model.save_pretrained(lora_adapter_dir)
                print(f"[INFO] Saved LoRA adapter to {lora_adapter_dir}")
            except Exception as e:
                print(f"[ERROR] Failed to save LoRA adapter: {e}")
                print(f"       Ensure 'peft_model' is a valid PeftModel instance.")
        elif peft_model is None:
            print(f"[WARNING] 'save_lora_adapter' is True, but 'peft_model' is None. LoRA adapter not saved.")
        else:
            print(f"[WARNING] 'peft_model' does not have 'save_pretrained' method. LoRA adapter not saved. Type: {type(peft_model)}")
    else:
        if peft_model is not None:
             print("[INFO] LoRA adapter saving not requested (save_lora_adapter=False), though peft_model was provided.")
        else:
             print("[INFO] LoRA adapter saving not requested and no peft_model provided.")


# Original save_model, can be kept for other purposes if needed, or deprecated.
def save_model(output_model_file, model, model_name='mapping.bin'):
    os.makedirs(output_model_file, exist_ok=True)
    output_model_file_path = os.path.join(output_model_file, model_name) # Ensure it's a path
    torch.save({
        'model_state_dict': model.state_dict(),
    }, output_model_file_path, _use_new_zipfile_serialization=False)
    print(f"[INFO] Saved generic model to {output_model_file_path}")



def save_minddualmerger_model(output_model_dir, model, model_name='mapping.bin', is_lora=False, lora_model=None):
    """
    Save the MindDualMerger model checkpoint.
    
    This function saves:
      - The mapping layer’s state dictionary.
      - The LLM’s embedding layer state dictionary (which is being trained).
    Optionally, if LoRA is used, it also saves the LoRA adapter in PEFT format.
    
    Args:
      output_model_dir (str): Directory where the checkpoint will be saved.
      model (torch.nn.Module): The MindDualMerger model.
      model_name (str): Filename for the checkpoint (default 'minddualmerger.bin').
      is_lora (bool): Whether a LoRA adapter is being used.
      lora_model (torch.nn.Module): The LoRA adapter model (if applicable).
    """
    import os
    import torch
    os.makedirs(output_model_dir, exist_ok=True)
    checkpoint_path = os.path.join(output_model_dir, model_name)
    
    # Save both mapping and llm_embedding state dictionaries
    torch.save({
        'mapping_state_dict': model.mapping.state_dict(),
        'llm_embedding_state_dict': model.llm_embedding_layer.state_dict(),
    }, checkpoint_path, _use_new_zipfile_serialization=False)
    
    print(f"[INFO] Saved MindDualMerger model checkpoint to {checkpoint_path}")
    
    # Save LoRA adapter if applicable.
    if is_lora and lora_model is not None:
        lora_adapter_dir = os.path.join(output_model_dir, 'lora_adapter')
        lora_model.save_pretrained(lora_adapter_dir)
        print(f"[INFO] Saved LoRA adapter to {lora_adapter_dir}")
    else:
        print("[INFO] No LoRA adapter to save.")



def save_dataset(path, name, dataset):
    os.makedirs(path, exist_ok=True)
    path = path + '/' + name
    if path.endswith('txt'):
        with open(path, 'w', encoding='utf-8') as f:
            for line in dataset:
                line = line.strip()
                f.write(line + '\n')
    else:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)

def set_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)  # cpu
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # gpu
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True  # consistent results on the cpu and gpu

def save_hf_format(model, tokenizer, output_dir):
    # used to save huggingface format, so we can use it for hf.from_pretrained
    # model_to_save = model.module if hasattr(model, 'module') else model
    # CONFIG_NAME = "config.json"
    # WEIGHTS_NAME = "pytorch_model.bin"
    # os.makedirs(output_dir, exist_ok=True)
    # output_model_file = os.path.join(output_dir, WEIGHTS_NAME)
    # output_config_file = os.path.join(output_dir, CONFIG_NAME)
    # save_dict = model_to_save.state_dict()
    # for key in list(save_dict.keys()):
    #     if "lora" in key:
    #         del save_dict[key]
    # torch.save(save_dict, output_model_file)
    # model_to_save.config.to_json_file(output_config_file)
    # tokenizer.save_vocabulary(output_dir)
    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)