from transformers import AutoModelForCausalLM, AutoModel
try:
    # Available in recent Transformers
    from transformers import Mxfp4Config  # type: ignore
except Exception:
    Mxfp4Config = None  # type: ignore
try:
    from transformers import AutoConfig
except Exception:
    AutoConfig = None

# Try to import Qwen3VLForConditionalGeneration for Qwen3-VL models
try:
    from transformers import Qwen3VLForConditionalGeneration
    QWEN3_VL_AVAILABLE = True
except ImportError:
    Qwen3VLForConditionalGeneration = None
    QWEN3_VL_AVAILABLE = False

# MXFP4 quantization is handled automatically - no bitsandbytes needed
import torch
from torch import nn
import ast
import os
# >>> Add these imports if using Hugging Face PEFT <<<
try:
    from peft import LoraConfig, get_peft_model
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False


def _resolve_llm_class(llm_path: str):
    """
    Resolve the appropriate Transformers class for the target decoder.
    
    For Qwen3-VL models, we use Qwen3VLForConditionalGeneration.
    For other models, we use AutoModelForCausalLM.
    """
    # Check if this is a Qwen3-VL model
    if "qwen3-vl" in llm_path.lower() or "qwen-3-vl" in llm_path.lower():
        if QWEN3_VL_AVAILABLE and Qwen3VLForConditionalGeneration is not None:
            return Qwen3VLForConditionalGeneration.from_pretrained
        else:
            raise ImportError(
                "Qwen3VLForConditionalGeneration not available. "
                "Please upgrade transformers: pip install -U transformers"
            )
    
    # For all other models (including text-only Qwen3)
    return AutoModelForCausalLM.from_pretrained

def _embedding_dim(cfg):
    if hasattr(cfg, "hidden_size"):
        return cfg.hidden_size
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
        return cfg.text_config.hidden_size
    raise AttributeError("Cannot locate `hidden_size` in the LLM config.")


class BaseMLP(nn.Module):
    def __init__(self, mt_dim, llm_dim):
        super(BaseMLP, self).__init__()
        self.linear1 = nn.Linear(mt_dim, mt_dim * 2)
        self.linear2 = nn.Linear(mt_dim * 2, llm_dim)
        self.relu = nn.ReLU()

    def forward(self, mt_hidden_state):
        output = self.linear1(mt_hidden_state)
        output = self.relu(output)
        output = self.linear2(output)
        return output

class BaseMapping(nn.Module):
    def __init__(self, mt_dim, llm_dim):
        super(BaseMapping, self).__init__()
        self.mlp = BaseMLP(mt_dim, llm_dim)
        self.end_boundary = nn.Parameter(
            torch.zeros(1, 1, llm_dim), requires_grad=True
        )

    def forward(self, hidden_states):
        hidden_states = self.mlp(hidden_states)
        return hidden_states

    def get_embed(self):
        return self.end_boundary


class LinearMLP(nn.Module):
    """
    Single linear layer projection.
    Projects MT-encoder dimensionality → LLM dimensionality.
    """
    def __init__(self, mt_dim, llm_dim):
        super(LinearMLP, self).__init__()
        self.linear = nn.Linear(mt_dim, llm_dim)

    def forward(self, mt_hidden_state):
        return self.linear(mt_hidden_state)


class SingleLayerMLP(nn.Module):
    """
    Single-layer MLP with activation.
    Projects MT-encoder dimensionality → LLM dimensionality.
    """
    def __init__(self, mt_dim, llm_dim):
        super(SingleLayerMLP, self).__init__()
        self.linear = nn.Linear(mt_dim, llm_dim)
        self.relu = nn.ReLU()

    def forward(self, mt_hidden_state):
        output = self.linear(mt_hidden_state)
        output = self.relu(output)
        return output


class ThreeLayerMLP(nn.Module):
    """
    Three-layer MLP with ReLU activations.
    Projects MT-encoder dimensionality → LLM dimensionality.
    """
    def __init__(self, mt_dim, llm_dim):
        super(ThreeLayerMLP, self).__init__()
        hidden_dim = mt_dim * 2
        self.linear1 = nn.Linear(mt_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.linear3 = nn.Linear(hidden_dim, llm_dim)
        self.relu = nn.ReLU()

    def forward(self, mt_hidden_state):
        output = self.linear1(mt_hidden_state)
        output = self.relu(output)
        output = self.linear2(output)
        output = self.relu(output)
        output = self.linear3(output)
        return output



import torch
from torch import nn


class RegularizedMLP(nn.Module):
    """
    Two-layer feed-forward network with LayerNorm, GELU and Dropout.
    Projects MT-encoder dimensionality → LLM dimensionality.
    """
    def __init__(self,
                 mt_dim: int,
                 llm_dim: int,
                 dropout_p: float = 0.1):
        super().__init__()
        self.lin1   = nn.Linear(mt_dim, mt_dim * 2)
        self.ln_mid = nn.LayerNorm(mt_dim * 2)      # LayerNorm
        self.act    = nn.GELU()
        self.drop   = nn.Dropout(dropout_p)         # Dropout
        self.lin2   = nn.Linear(mt_dim * 2, llm_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.lin1(x)
        h = self.act(self.ln_mid(h))
        h = self.drop(h)
        return self.lin2(h)                         # (B,T,llm_dim)


class LinearMapping(nn.Module):
    def __init__(self, mt_dim, llm_dim):
        super(LinearMapping, self).__init__()
        self.mlp = LinearMLP(mt_dim, llm_dim)
        self.end_boundary = nn.Parameter(
            torch.zeros(1, 1, llm_dim), requires_grad=True
        )

    def forward(self, hidden_states):
        hidden_states = self.mlp(hidden_states)
        return hidden_states

    def get_embed(self):
        return self.end_boundary


class SingleLayerMapping(nn.Module):
    def __init__(self, mt_dim, llm_dim):
        super(SingleLayerMapping, self).__init__()
        self.mlp = SingleLayerMLP(mt_dim, llm_dim)
        self.end_boundary = nn.Parameter(
            torch.zeros(1, 1, llm_dim), requires_grad=True
        )

    def forward(self, hidden_states):
        hidden_states = self.mlp(hidden_states)
        return hidden_states

    def get_embed(self):
        return self.end_boundary


class ThreeLayerMapping(nn.Module):
    def __init__(self, mt_dim, llm_dim):
        super(ThreeLayerMapping, self).__init__()
        self.mlp = ThreeLayerMLP(mt_dim, llm_dim)
        self.end_boundary = nn.Parameter(
            torch.zeros(1, 1, llm_dim), requires_grad=True
        )

    def forward(self, hidden_states):
        hidden_states = self.mlp(hidden_states)
        return hidden_states

    def get_embed(self):
        return self.end_boundary


class ResidualMapping(nn.Module):
    """
    Wrapper around RegularizedMLP with a learn-able residual skip.
    Keeps the original `get_embed()` API for the boundary token.
    """
    def __init__(self,
                 mt_dim: int,
                 llm_dim: int,
                 dropout_p: float = 0.1):
        super().__init__()

        self.mlp = RegularizedMLP(mt_dim, llm_dim, dropout_p)

        # Skip-connection gain; starts at 0 ⇒ behaviour identical to plain MLP.
        self.skip_gain = nn.Parameter(torch.zeros(1))

        # If dims differ, add a frozen projection for the residual path.
        if mt_dim != llm_dim:
            self.res_proj = nn.Linear(mt_dim, llm_dim, bias=False)
            for p in self.res_proj.parameters():
                p.requires_grad = False
        else:
            self.res_proj = nn.Identity()

        # Trainable boundary embedding (unchanged from original code).
        self.end_boundary = nn.Parameter(torch.zeros(1, 1, llm_dim),
                                         requires_grad=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        mlp_out  = self.mlp(hidden_states)
        residual = self.res_proj(hidden_states)
        return mlp_out + self.skip_gain * residual  # gated residual

    def get_embed(self) -> torch.Tensor:
        return self.end_boundary



class MERLIN(nn.Module):
    def __init__(
        self,
        mt_path,
        llm_path,
        max_gen_len,
        llm_bos_token_id,
        llm_pad_token_id,
        mlp_type="base",  # "base", "residual", "linear", "single_layer", or "three_layer"
        use_lora=False,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        lora_bias="none",
        target_modules=("q_proj", "v_proj"),
        lora_layers_pattern="layers",
        lora_layers_to_transform=None,
        lora_type="dora",
        # Memory-saving (MXFP4 quantization handled automatically)
        torch_dtype="auto",
        gradient_checkpointing=True,
        disable_cache=True,
        use_mxfp4=False,
        mxfp4_dequantize=False,
    ):
        super(MERLIN, self).__init__()
        self.max_gen_len = max_gen_len

        # ============= 1) Initialize Multilingual Model =============
        model_mt = AutoModel.from_pretrained(mt_path)
        print('MT model size:', sum(param.numel() for param in model_mt.parameters()) / 1e6)
        self.model_mt = model_mt
        for name, parameter in self.model_mt.named_parameters():
            parameter.requires_grad = False
        if 'bert' in mt_path or 'GPT' in mt_path:
            self.encoder_mt = self.model_mt
        else:
            self.encoder_mt = self.model_mt.get_encoder()

        # ============= 2) Initialize LLM =============
        quantization_config = None
        dtype_map = {
            "auto": None,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        resolved_torch_dtype = dtype_map.get(torch_dtype, None)
        # Detect if the target model repo is already quantized with MxFP4
        has_mxfp4 = False
        quantization_info = "No quantization detected"
        if AutoConfig is not None:
            try:
                _cfg_llm = AutoConfig.from_pretrained(llm_path, trust_remote_code=True)
                _qc = getattr(_cfg_llm, "quantization_config", None)
                if _qc is not None:
                    # Handle both object and dict-style quantization configs
                    if isinstance(_qc, dict):
                        _method = _qc.get("quant_method") or _qc.get("quantization_method") or _qc.get("method")
                        _cls_name = "dict"
                    else:
                        _method = getattr(_qc, "quant_method", None)
                        _cls_name = _qc.__class__.__name__.lower()
                    _method_str = str(_method).lower() if _method is not None else None
                    quantization_info = f"Quantization config found: method={_method}, class={_cls_name}"
                    if (_method_str is not None and "mxfp4" in _method_str) or "mxfp4" in _cls_name:
                        has_mxfp4 = True
                        quantization_info = f"MXFP4 quantization detected: {quantization_info}"
                else:
                    quantization_info = "No quantization_config in model config"
            except Exception as e:
                quantization_info = f"Error checking quantization: {e}"
        
        print(f"=== QUANTIZATION VERIFICATION ===")
        print(f"Model: {llm_path}")
        print(f"Quantization info: {quantization_info}")
        print(f"Has MXFP4: {has_mxfp4}")
        print(f"=================================")

        # Optional explicit MXFP4 request
        force_mxfp4 = bool(use_mxfp4)
        if force_mxfp4 and Mxfp4Config is None:
            print("Warning: Mxfp4Config not available in installed Transformers; ignoring --use_mxfp4.")
            force_mxfp4 = False

        # Hardware capability check (Hopper/B100+ is compute capability >= 9.0)
        supports_mxfp4 = False
        if torch.cuda.is_available():
            try:
                major_cc, minor_cc = torch.cuda.get_device_capability(0)
                supports_mxfp4 = (major_cc >= 9)
            except Exception:
                supports_mxfp4 = False

        # Build quantization_config if needed
        if force_mxfp4:
            # If hardware cannot run mxfp4 and user didn't allow dequantize, force dequantize=True
            if not supports_mxfp4 and not mxfp4_dequantize:
                print("Warning: GPU does not support MXFP4 natively; enabling dequantize=True to run in bf16.")
                mxfp4_dequantize = True
            if Mxfp4Config is not None:
                quantization_config = Mxfp4Config(dequantize=bool(mxfp4_dequantize))  # type: ignore

        # Resolve the correct model class (handles Qwen3-VL vs standard causal LM)
        llm_loader = _resolve_llm_class(llm_path)
        
        # Final loading logic
        try:
            if force_mxfp4 or has_mxfp4:
                print("Loading model with MXFP4 quantization path...")
                load_kwargs = dict(
                    trust_remote_code=True,
                    device_map="auto",
                    low_cpu_mem_usage=True,
                    quantization_config=quantization_config,
                )
                # If we are dequantizing MXFP4 on a non-Hopper GPU, cap GPU memory and offload remainder
                if quantization_config is not None and getattr(quantization_config, 'dequantize', False) and not supports_mxfp4:
                    # Conservative caps to avoid CUDA OOM during dequantization
                    load_kwargs["max_memory"] = {"cuda:0": "60GiB", "cpu": "120GiB"}
                    load_kwargs["offload_folder"] = os.environ.get("HF_OFFLOAD_DIR", "./hf_offload")
                    load_kwargs["offload_state_dict"] = True
                    # Use bf16 when dequantizing
                    load_kwargs["torch_dtype"] = torch.bfloat16
                else:
                    load_kwargs["torch_dtype"] = resolved_torch_dtype
                model_llm = llm_loader(
                    llm_path,
                    **load_kwargs,
                )
            else:
                print("Loading model without quantization...")
                model_llm = llm_loader(
                    llm_path,
                    trust_remote_code=True,
                    torch_dtype=resolved_torch_dtype,
                )
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Attempting fallback loading without device_map...")
            model_llm = AutoModelForCausalLM.from_pretrained(
                llm_path,
                trust_remote_code=True,
                torch_dtype=resolved_torch_dtype,
                low_cpu_mem_usage=True,
                quantization_config=quantization_config,
            )
        self.model_llm = model_llm
        
        # Verify the actual model loading result
        print(f"=== MODEL LOADING VERIFICATION ===")
        print(f"LLM model loaded successfully")
        print(f"Model dtype: {next(model_llm.parameters()).dtype}")
        print(f"Model device: {next(model_llm.parameters()).device}")
        print(f"Model size: {sum(param.numel() for param in model_llm.parameters()) / 1e9:.2f}B parameters")
        if hasattr(model_llm, 'quantization_config'):
            print(f"Loaded model quantization config: {model_llm.quantization_config}")
        else:
            print("No quantization config on loaded model")
        print(f"===================================")
        self.llm_embedding_layer = self.model_llm.get_input_embeddings()
        for name, parameter in self.model_llm.named_parameters():
            parameter.requires_grad = False  # default frozen

        # Optional memory-savers
        if disable_cache:
            try:
                self.model_llm.config.use_cache = False
            except Exception:
                pass
        if gradient_checkpointing and hasattr(self.model_llm, "gradient_checkpointing_enable"):
            try:
                self.model_llm.gradient_checkpointing_enable()
            except Exception:
                pass

        # ============= 3) Initialize Mapping Layer =============
        if 'bert' in mt_path:
            d_model = model_mt.config.hidden_size
        elif 'GPT' in mt_path:
            d_model = model_mt.config.n_embd
        else:
            d_model = model_mt.config.d_model
        # self.mapping = Mapping(d_model, model_llm.config.hidden_size)
        llm_dim = _embedding_dim(model_llm.config)
        if mlp_type == "residual":
            self.mapping = ResidualMapping(d_model, llm_dim)
        elif mlp_type == "base":
            self.mapping = BaseMapping(d_model, llm_dim)
        elif mlp_type == "linear":
            self.mapping = LinearMapping(d_model, llm_dim)
        elif mlp_type == "single_layer":
            self.mapping = SingleLayerMapping(d_model, llm_dim)
        elif mlp_type == "three_layer":
            self.mapping = ThreeLayerMapping(d_model, llm_dim)
        else:
            raise ValueError(f"Unknown MLP type: {mlp_type}. Use 'base', 'residual', 'linear', 'single_layer', or 'three_layer'.")
        # self.mapping = BaseMapping(d_model, llm_dim)

        self.llm_pad_token_id = llm_pad_token_id
        
        # Handle None bos_token_id (common for Qwen3-VL and some other models)
        # Fall back to pad_token_id or eos_token_id if bos is None
        if llm_bos_token_id is not None:
            self.llm_bos_token_id = llm_bos_token_id
        elif llm_pad_token_id is not None:
            self.llm_bos_token_id = llm_pad_token_id
            print(f"Warning: bos_token_id is None, using pad_token_id ({llm_pad_token_id}) as fallback")
        elif hasattr(model_llm.config, 'eos_token_id') and model_llm.config.eos_token_id is not None:
            self.llm_bos_token_id = model_llm.config.eos_token_id
            print(f"Warning: bos_token_id is None, using eos_token_id ({model_llm.config.eos_token_id}) as fallback")
        else:
            # Last resort: use 0
            self.llm_bos_token_id = 0
            print("Warning: bos_token_id is None and no fallback found, using 0")

        print('Mapping layer size:', sum(param.numel() for param in self.mapping.parameters()) / 1e6)

        # ============= 4) Optionally Inject LoRA Into LLM =============
        # We'll do so only if "use_lora=True" or in stage3 scenario
        self.use_lora = use_lora
        if self.use_lora and PEFT_AVAILABLE:
            if isinstance(target_modules, str):
                target_modules = ast.literal_eval(target_modules)
            # Select LoRA config type
            use_dora = lora_type == "dora"
            use_rslora = lora_type == "rslora"
            # LoraConfig supports use_dora and use_rslora flags
            if lora_layers_to_transform is None:
                lora_cfg = LoraConfig(
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                    bias=lora_bias,
                    task_type="CAUSAL_LM",
                    target_modules=target_modules,
                    use_dora=use_dora,
                    use_rslora=use_rslora
                )
                print(f"LoRA type: {lora_type} is used")
            elif isinstance(lora_layers_to_transform, str):
                lora_layers_to_transform = ast.literal_eval(lora_layers_to_transform)
                lora_cfg = LoraConfig(
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                    bias=lora_bias,
                    task_type="CAUSAL_LM",
                    target_modules=target_modules,
                    layers_pattern=lora_layers_pattern,
                    layers_to_transform=lora_layers_to_transform,
                    use_dora=use_dora,
                    use_rslora=use_rslora
                )
                print(f"LoRA type: {lora_type} is used with layers_to_transform")
            self.model_llm = get_peft_model(self.model_llm, lora_cfg)
            print(
                f"LoRA injected → r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout}, "
                f"bias={lora_bias}, target_modules={target_modules}, "
                f"layers_pattern={lora_layers_pattern}, "
                f"layers_to_transform={lora_layers_to_transform}, "
                f"lora_type={lora_type}"
            )
        elif self.use_lora and not PEFT_AVAILABLE:
            raise ImportError("peft is not installed. Please install via `pip install peft`.")

    def squeeze_pad(self, hidden_states, masks):
        # same as your original code ...
        x_01 = (masks != 0).long()
        seq_num_len = x_01.size(1)
        offset = torch.tensor([(i + 1) for i in range(seq_num_len)], dtype=torch.long).to(x_01.device)
        offset = offset.unsqueeze(dim=0).expand_as(x_01)
        x_01 *= offset
        _, idx = x_01.sort(1, descending=False)
        masks = masks.gather(1, idx)
        idx = idx.unsqueeze(dim=-1).expand_as(hidden_states)
        hidden_states = hidden_states.gather(1, idx)
        bs, seq_len, dim = hidden_states.size()
        masks_sum = torch.sum(masks, dim=0)
        idx = masks_sum > 0
        idx = idx.unsqueeze(dim=0).expand_as(masks)
        masks = masks[idx]
        idx_ex = idx.unsqueeze(dim=-1).expand_as(hidden_states)
        hidden_states = hidden_states[idx_ex]
        hidden_states = hidden_states.view(bs, -1, dim)
        masks = masks.view(bs, -1)
        return hidden_states, masks, idx

    def forward(self, input_ids_mt, attention_mask_mt,
                labels=None, mask_label=None, input_ids_prompt=None, mask_prompt=None):
        """
        If self.use_lora==True, the LoRA modules inside self.model_llm will be trainable.
        The rest remains the same pipeline (mapping + encoder).
        """
        # 1) Soft "Boundary" token
        end_boundary = self.mapping.get_embed()
        bs = input_ids_mt.size(0)
        end_boundary = end_boundary.expand([bs, 1, end_boundary.size(-1)])

        # 2) BOS token
        bos = torch.tensor([self.llm_bos_token_id for i in range(bs)], dtype=torch.long).cuda()
        bos_embedding = self.llm_embedding_layer(bos)
        bos_embedding = bos_embedding.view(bs, 1, -1)
        mask = torch.ones([bs, 1], dtype=torch.long).cuda()
        llm_input_embedding = bos_embedding
        llm_input_mask = mask

        # 3) Multilingual encoder
        with torch.no_grad():
            mt_encoder_outputs = self.encoder_mt(input_ids=input_ids_mt,
                                                 attention_mask=attention_mask_mt,
                                                 output_hidden_states=True)
            encoder_last_hidden_state = mt_encoder_outputs[0]
        # 4) Mapping layer (either trainable or frozen, depending on your logic/stage)
        mt_hidden_state = self.mapping(encoder_last_hidden_state)

        # 5) Combine into LLM input
        llm_input_embedding = torch.cat([llm_input_embedding, mt_hidden_state, end_boundary], dim=1)
        llm_input_mask = torch.cat([llm_input_mask, attention_mask_mt, mask], dim=1)

        # 6) If we have an additional prompt
        if input_ids_prompt is not None:
            hidden_states_prompt = self.llm_embedding_layer(input_ids_prompt)
            llm_input_embedding = torch.cat([llm_input_embedding, hidden_states_prompt], dim=1)
            llm_input_mask = torch.cat([llm_input_mask, mask_prompt], dim=1)

        # 7) If we are training with labels
        if labels is not None:
            pad_labels = llm_input_mask * -100 + (1 - llm_input_mask) * -100
            label_embedding = self.llm_embedding_layer(labels)
            llm_input_embedding = torch.cat([llm_input_embedding, label_embedding], dim=1)
            llm_input_mask = torch.cat([llm_input_mask, mask_label], dim=1)
            labels = labels * mask_label - 100 * (1 - mask_label)
            labels = torch.cat([pad_labels, labels], dim=1)

        # 8) Remove extra padding
        llm_input_embedding, llm_input_mask, cut_pad_idx = \
            self.squeeze_pad(llm_input_embedding, llm_input_mask)

        # 9) Inference or training
        if labels is None:
            # generation mode
            generate_ids = self.model_llm.generate(
                inputs_embeds=llm_input_embedding,
                attention_mask=llm_input_mask,
                max_new_tokens=self.max_gen_len,
                pad_token_id=self.llm_pad_token_id,
                do_sample=False
            )
            return generate_ids
        else:
            # training mode
            bs, seq_len = labels.size()
            labels = labels[cut_pad_idx]
            labels = labels.view(bs, -1)
            output = self.model_llm(
                inputs_embeds=llm_input_embedding,
                attention_mask=llm_input_mask,
                labels=labels
            )
            return output.loss
