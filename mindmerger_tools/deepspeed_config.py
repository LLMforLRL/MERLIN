# def get_train_ds_config(train_batch_size=1,
#                         train_micro_batch_size_per_gpu=1,
#                         lr=2e-5,
#                         gradient_accumulation_steps=1,
#                         offload=True,
#                         stage=2,
#                         enable_hybrid_engine=False,
#                         inference_tp_size=1,
#                         release_inference_cache=False,
#                         pin_parameters=True,
#                         tp_gather_partition_size=8,
#                         max_out_tokens=512):

#     device = "cpu" if offload else "none"
#     zero_opt_dict = {
#         "stage": stage,
#         "offload_param": {
#             "device": device
#         },
#         "offload_optimizer": {
#             "device": device
#         },
#         "stage3_param_persistence_threshold": 1e4,
#         "stage3_max_live_parameters": 3e7,
#         "stage3_prefetch_bucket_size": 3e7,
#         "memory_efficient_linear": False
#     }
#     return {
#         "train_batch_size": train_batch_size,
#         "train_micro_batch_size_per_gpu": train_micro_batch_size_per_gpu,
#         "steps_per_print": 2000,
#         "zero_optimization": zero_opt_dict,
#         "bf16": {
#             "enabled": True,
#             "loss_scale_window": 50,
#             "min_loss_scale": 1e-10,
#         },
#         "gradient_clipping": 1.0,
#         "gradient_accumulation_steps": gradient_accumulation_steps,
#         "prescale_gradients": False,
#         "wall_clock_breakdown": False,
#         "hybrid_engine": {
#             "enabled": enable_hybrid_engine,
#             "max_out_tokens": max_out_tokens,
#             "inference_tp_size": inference_tp_size,
#             "release_inference_cache": release_inference_cache,
#             "pin_parameters": pin_parameters,
#             "tp_gather_partition_size": tp_gather_partition_size,
#         },
#         "optimizer": {
#             "type": "AdamW",
#             "params": {
#                 "lr": lr,
#                 "betas": [
#                     0.8,
#                     0.999
#                 ],
#                 "eps": 1e-8,
#                 "weight_decay": 3e-7
#             }
#         },
#     }






# def get_train_ds_config(
#         train_batch_size              = 1,
#         train_micro_batch_size_per_gpu= 1,
#         lr                            = 2e-5,
#         gradient_accumulation_steps   = 1,
#         # ───── memory / ZeRO options ─────
#         stage                         = 1,     # <- 1 = full grads, sharded optim-state
#         offload                       = False, # usually not needed for LoRA-only
#         # ───── hybrid-engine (inference) ─────
#         enable_hybrid_engine          = False,
#         inference_tp_size             = 1,
#         release_inference_cache       = False,
#         pin_parameters                = True,
#         tp_gather_partition_size      = 8,
#         max_out_tokens                = 512,
# ):
#     """
#     Build a DeepSpeed config dict.

#     * **stage 1 (default)** – keeps gradients on each rank so AdaLoRA works.
#     * If you *really* need stage 2/3, call with `stage=2` or `3`
#       **after** you have patched PEFT or guarded `p.grad is None`.
#     """

#     zero_opt_dict = {
#         "stage": stage,
#         # These two keys matter only for stage ≥2; we keep them for completeness
#         "offload_param":    {"device": "cpu" if offload else "none"},
#         "offload_optimizer":{"device": "cpu" if offload else "none"},
#         # Stage-3 fine-tuning knobs (ignored by stage 1/2)
#         "stage3_param_persistence_threshold": 1e4,
#         "stage3_max_live_parameters":         3e7,
#         "stage3_prefetch_bucket_size":        3e7,
#         # General ZeRO QoL
#         "overlap_comm":       True,
#         "contiguous_gradients": True,
#         "reduce_scatter":     True,
#         "memory_efficient_linear": False,
#     }

#     # Optional: strip keys that are meaningless for lower stages
#     if stage < 2:
#         zero_opt_dict.pop("offload_param", None)
#         zero_opt_dict.pop("offload_optimizer", None)

#     return {
#         "train_batch_size":                 train_batch_size,
#         "train_micro_batch_size_per_gpu":   train_micro_batch_size_per_gpu,
#         "gradient_accumulation_steps":      gradient_accumulation_steps,
#         "steps_per_print":                  2000,
#         "gradient_clipping":                1.0,
#         "prescale_gradients":               False,
#         "wall_clock_breakdown":             False,
#         "bf16": {
#             "enabled": True,
#             "loss_scale_window": 50,
#             "min_loss_scale": 1e-10,
#         },
#         "zero_optimization": zero_opt_dict,
#         # Hybrid-engine (optional, for inference-time)
#         "hybrid_engine": {
#             "enabled":                    enable_hybrid_engine,
#             "max_out_tokens":             max_out_tokens,
#             "inference_tp_size":          inference_tp_size,
#             "release_inference_cache":    release_inference_cache,
#             "pin_parameters":             pin_parameters,
#             "tp_gather_partition_size":   tp_gather_partition_size,
#         },
#         "optimizer": {
#             "type": "AdamW",
#             "params": {
#                 "lr":            lr,
#                 "betas":         [0.8, 0.999],
#                 "eps":           1e-8,
#                 "weight_decay":  3e-7,
#             },
#         },
#     }



def get_train_ds_config(
        train_batch_size: int                 = 1,
        train_micro_batch_size_per_gpu: int   = 1,
        lr: float                             = 2e-5,
        gradient_accumulation_steps: int      = 1,
        # ───── ZeRO / memory ─────
        stage: int                            = 1,     # 1 = grads kept, optim sharded
        offload: bool                         = False, # rarely needed for LoRA
        # ───── hybrid-engine for inference ─────
        enable_hybrid_engine: bool            = False,
        inference_tp_size: int                = 1,
        release_inference_cache: bool         = False,
        pin_parameters: bool                  = True,
        tp_gather_partition_size: int         = 8,
        max_out_tokens: int                   = 512,
):
    """
    Build a DeepSpeed config dictionary that is valid for 0.14.x and later.

    • BF16 block now contains **only** `"enabled": True`.
    • If you ever need dynamic loss-scale parameters, enable fp16 instead.
    """
    # ---------------- ZeRO parameters ----------------
    zero_opt_dict = {
        "stage": stage,
        # These two apply only for stage ≥ 2
        "offload_param":     {"device": "cpu" if offload else "none"},
        "offload_optimizer": {"device": "cpu" if offload else "none"},
        # Stage-3 extras (ignored for stage 1/2)
        "stage3_param_persistence_threshold": 1e4,
        "stage3_max_live_parameters":         3e7,
        "stage3_prefetch_bucket_size":        3e7,
        # QoL
        "overlap_comm":         True,
        "contiguous_gradients": True,
        "reduce_scatter":       True,
        "memory_efficient_linear": False,
    }
    if stage < 2:                 # prune irrelevant keys for clarity
        zero_opt_dict.pop("offload_param", None)
        zero_opt_dict.pop("offload_optimizer", None)

    # ---------------- DeepSpeed config dict ----------------
    ds_config = {
        "train_batch_size":               train_batch_size,
        "train_micro_batch_size_per_gpu": train_micro_batch_size_per_gpu,
        "gradient_accumulation_steps":    gradient_accumulation_steps,
        "steps_per_print":                2000,
        "gradient_clipping":              1.0,
        "prescale_gradients":             False,
        "wall_clock_breakdown":           False,

        # ---- BF16 precision (no extra fields allowed) ----
        "bf16": {
            "enabled": True
        },

        # ---- If you prefer FP16, flip `enabled` and keep the scale knobs here ----
        "fp16": {
            "enabled": False,          # set True to use FP16 instead of BF16
            "loss_scale_window": 50,
            "min_loss_scale":    1,
        },

        "zero_optimization": zero_opt_dict,

        # ---- Hybrid-engine (optional, inference-time only) ----
        "hybrid_engine": {
            "enabled":                  enable_hybrid_engine,
            "max_out_tokens":           max_out_tokens,
            "inference_tp_size":        inference_tp_size,
            "release_inference_cache":  release_inference_cache,
            "pin_parameters":           pin_parameters,
            "tp_gather_partition_size": tp_gather_partition_size,
        },

        # ---- AdamW optimizer ----
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr":           lr,
                "betas":        [0.8, 0.999],
                "eps":          1e-8,
                "weight_decay": 3e-7,
            },
        },
    }

    return ds_config
