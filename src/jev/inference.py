"""Reload decision weights without optimizer or trainer state."""

import os
from pathlib import Path

import torch

from .batching import DecisionCollator
from .checkpoint import load_components, read_json
from .data import probability_vector
from .losses import masked_distribution, model_scores
from .model import load_qlora
from .preflight import verify_base


def load_for_inference(base_dir, checkpoint):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("9B model loading requires a Slurm allocation")
    checkpoint = Path(checkpoint)
    contract = read_json(checkpoint / "contract.json")
    if contract["format"] != "jev-checkpoint-v1":
        raise ValueError("unsupported checkpoint contract")
    configuration = contract["model"]
    base = verify_base(base_dir, configuration["backbone"])
    device = torch.device("cuda:0")
    model, _ = load_qlora(base_dir, configuration, device, training=False)
    load_components(model, checkpoint)
    # Use the same normalization precision as training validation.
    text = model.language_model.get_base_model().model.language_model
    for name, parameter in text.named_parameters():
        if "norm" in name:
            parameter.data = parameter.detach().float()
    model.eval()
    collator = DecisionCollator(Path(base_dir) / "tokenizer.json", configuration["decision_head"],
                               base["pad_token"], contract["profile"]["max_length"], "predict")
    return model, collator


def prepare_inputs(model, batch):
    device = model.head.proj.weight.device
    return {name: batch[name].to(device) for name in (
        "input_ids", "attention_mask", "decision_positions", "candidate_slots", "candidate_mask",
    )}


def candidate_logits(model, inputs):
    device = inputs["input_ids"].device
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model_scores(model, inputs)


@torch.inference_mode()
def predict(model, collator, records):
    batch = prepare_inputs(model, collator(records))
    return format_predictions(candidate_logits(model, batch), batch["candidate_mask"], records)


def format_predictions(logits, mask, records):
    _, probs = masked_distribution(logits, mask)
    results = []
    for record, row in zip(records, probs.cpu(), strict=True):
        options = record["options"]
        values = row[:len(options)].tolist()
        probability_vector(values, len(options))
        index = max(range(len(values)), key=values.__getitem__)
        results.append({"id": record.get("id"), "kind": record["kind"], "options": options,
                        "probabilities": values, "prediction": options[index],
                        "prediction_index": index, "max_probability": values[index]})
    return results
