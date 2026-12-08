"""Original Qwen3.5 text states with a separately trained decision readout."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn


def original_head_rows(base_dir, token_ids):
    """Read the selected rows from the original, unquantized safetensors shard."""
    base_dir = Path(base_dir)
    config = json.loads((base_dir / "config.json").read_text())
    text = config.get("text_config", config)
    weight_map = json.loads((base_dir / "model.safetensors.index.json").read_text())["weight_map"]
    key = "lm_head.weight"
    tied_fallback = False
    if key not in weight_map:
        if not text.get("tie_word_embeddings", config.get("tie_word_embeddings", False)):
            raise ValueError("untied original model is missing lm_head.weight")
        embeddings = [name for name in ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight")
                      if name in weight_map]
        if len(embeddings) != 1:
            raise ValueError("could not identify the tied original text embedding")
        key = embeddings[0]
        tied_fallback = True
    shape = [text["vocab_size"], text["hidden_size"]]
    if not token_ids or len(set(token_ids)) != len(token_ids) or any(
        type(index) is not int or not 0 <= index < shape[0] for index in token_ids
    ):
        raise ValueError("decision token IDs must be distinct original vocabulary rows")
    shard_name = weight_map[key]
    if Path(shard_name).name != shard_name:
        raise ValueError("unexpected original shard name")
    with safe_open(base_dir / shard_name, framework="pt", device="cpu") as shard:
        tensor = shard.get_slice(key)
        dtype = tensor.get_dtype()
        if tensor.get_shape() != shape or dtype not in {"BF16", "F16", "F32"}:
            raise ValueError(f"unexpected original head shape or dtype: {tensor.get_shape()}, {dtype}")
        rows = torch.cat([tensor[index:index + 1, :] for index in token_ids]).float()
    if not torch.isfinite(rows).all():
        raise ValueError("original decision rows contain nonfinite values")
    return rows, {"key": key, "shard": shard_name, "shape": shape, "dtype": dtype, "tied_fallback": tied_fallback}


class DecisionHead(nn.Module):
    def __init__(self, rows):
        super().__init__()
        self.proj = nn.Linear(rows.shape[1], rows.shape[0], dtype=torch.float32, device=rows.device)
        with torch.no_grad():
            self.proj.weight.copy_(rows)
            self.proj.bias.zero_()

    def forward(self, hidden):
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            return self.proj(hidden.float())


class DecisionModel(nn.Module):
    def __init__(self, language_model, head):
        super().__init__()
        self.language_model = language_model
        self.head = head

    def forward(self, input_ids, attention_mask, decision_positions, candidate_slots):
        # PEFT injects modules in place. This path does not call the causal LM head.
        text = self.language_model.get_base_model().model.language_model
        position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp_min(0)
        states = text(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                      use_cache=False).last_hidden_state
        rows = torch.arange(states.shape[0], device=states.device)
        logits = self.head(states[rows, decision_positions])
        return logits.gather(1, candidate_slots)

    @torch.no_grad()
    def generate_base(self, **generation_inputs):
        """Use the original generation path of the loaded base with LoRA disabled."""
        was_training = self.training
        self.eval()
        try:
            with self.language_model.disable_adapter():
                return self.language_model.generate(**generation_inputs)
        finally:
            self.train(was_training)

    def trainable_groups(self):
        adapter = []
        for name, parameter in self.language_model.named_parameters():
            if parameter.requires_grad:
                if ".lora_A." not in name and ".lora_B." not in name:
                    raise ValueError(f"unexpected unfrozen backbone weight: {name}")
                adapter.append(parameter)
        head = list(self.head.parameters())
        if not adapter or any(p.dtype != torch.float32 or not p.requires_grad for p in head):
            raise ValueError("expected trainable LoRA and FP32 decision head")
        return adapter, head


def attach_lora(base, rows, options, *, expected_matches=None, linear_type=nn.Linear):
    from peft import LoraConfig, TaskType, get_peft_model

    base.requires_grad_(False)
    targets = set(options["target_modules"])
    prefix = "model.language_model.layers."
    names = [name for name, module in base.named_modules()
             if name.startswith(prefix) and name.rsplit(".", 1)[-1] in targets
             and isinstance(module, linear_type)]
    if {name.rsplit(".", 1)[-1] for name in names} != targets:
        raise ValueError("some configured LoRA targets do not match text projection modules")
    if expected_matches is not None and set(names) != set(expected_matches):
        raise ValueError("quantized LoRA targets differ from the original text projection index")
    config = LoraConfig(
        r=options["r"], lora_alpha=options["lora_alpha"], lora_dropout=options["lora_dropout"],
        bias=options["bias"], target_modules=names, task_type=TaskType.CAUSAL_LM,
    )
    adapted = get_peft_model(base, config)
    injected = [name for name, module in adapted.get_base_model().named_modules() if hasattr(module, "lora_A")]
    if set(injected) != set(names):
        raise ValueError("PEFT did not inject exactly the validated text projection modules")
    device = base.get_input_embeddings().weight.device
    model = DecisionModel(adapted, DecisionHead(rows.to(device)))
    model.trainable_groups()
    return model, names


def load_qlora(base_dir, configuration, device, *, training=True):
    import bitsandbytes as bnb
    from transformers import BitsAndBytesConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

    if device.type != "cuda" or device.index != 0 or torch.cuda.device_count() != 1:
        raise ValueError("production model requires exactly one visible CUDA GPU")
    head_config = configuration["decision_head"]
    rows, source = original_head_rows(base_dir, head_config["verbalizer_ids"])
    if list(rows.shape) != [head_config["num_slots"], head_config["hidden_size"]]:
        raise ValueError("original LM rows disagree with the pinned decision contract")
    quantization = dict(configuration["quantization"])
    if quantization != {
        "load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True, "bnb_4bit_compute_dtype": "bfloat16",
    }:
        raise ValueError("expected the project NF4, double-quantized BF16 configuration")
    quantization["bnb_4bit_compute_dtype"] = torch.bfloat16
    base, loading_info = Qwen3_5ForConditionalGeneration.from_pretrained(
        base_dir, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": device.index},
        quantization_config=BitsAndBytesConfig(llm_int8_skip_modules=["lm_head", "model.visual"], **quantization),
        output_loading_info=True, local_files_only=True, use_safetensors=True,
    )
    missing = [key for key in loading_info["missing_keys"] if key.startswith("model.language_model.")
               or (key == "lm_head.weight" and not source["tied_fallback"])]
    if missing or loading_info["mismatched_keys"]:
        raise ValueError(f"incomplete original model load: missing={missing}, mismatched={loading_info['mismatched_keys']}")
    if not base.is_loaded_in_4bit or isinstance(base.lm_head, bnb.nn.Linear4bit):
        raise ValueError("runtime quantization or original LM generation head differs from the contract")
    if base.config.text_config.hidden_size != rows.shape[1]:
        raise ValueError("loaded text model width disagrees with original head")
    base.config.use_cache = False
    base.config.text_config.use_cache = False
    if training:
        # Keep embedding activations and Gated DeltaNet convolution in BF16.
        # Upcasting all nonquantized tensors changes the inputs to the FLA kernels.
        base.requires_grad_(False)
        for name, parameter in base.model.language_model.named_parameters():
            if "norm" in name:
                parameter.data = parameter.detach().float()
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if not base.model.language_model.gradient_checkpointing:
            raise ValueError("gradient checkpointing did not reach the text backbone")
    weight_map = json.loads((Path(base_dir) / "model.safetensors.index.json").read_text())["weight_map"]
    target_kinds = set(configuration["lora"]["target_modules"])
    expected = [key.removesuffix(".weight") for key in weight_map if key.startswith("model.language_model.layers.")
                and key.endswith(".weight") and key.rsplit(".", 2)[-2] in target_kinds]
    for name in expected:
        layer = base.get_submodule(name)
        state = getattr(layer.weight, "quant_state", None)
        if (not isinstance(layer, bnb.nn.Linear4bit) or layer.compute_dtype != torch.bfloat16
                or state is None or state.quant_type != "nf4" or not state.nested):
            raise ValueError(f"expected initialized double-quantized NF4 projection: {name}")
    model, names = attach_lora(base, rows, configuration["lora"], expected_matches=expected,
                               linear_type=bnb.nn.Linear4bit)
    if not torch.equal(model.head.proj.weight.detach().cpu(), rows) or torch.count_nonzero(model.head.proj.bias):
        raise ValueError("decision head differs from the original LM rows or zero bias")
    if not training:
        model.requires_grad_(False)
        model.eval()
    kernels = sorted({layer.linear_attn.chunk_gated_delta_rule.__module__
                      for layer in base.model.language_model.layers if hasattr(layer, "linear_attn")})
    return model, {"head_source": source, "init_rows_equal": True, "lora_modules": names,
                   "quantization": configuration["quantization"], "gated_delta_kernel_modules": kernels,
                   "loader_unexpected_keys": sorted(loading_info["unexpected_keys"])}
