#!/usr/bin/env python3
"""Train or resume the project decision model inside a single-GPU Slurm job."""

import argparse
import math
import os
from pathlib import Path


def validate_profile(profile):
    mode = profile["profile"]
    if mode not in {"smoke", "train"}:
        raise ValueError("profile must be smoke or train")
    for key in ("epochs", "micro_batch_size", "gradient_accumulation_steps", "eval_micro_batch_size",
                "max_length", "save_every_steps"):
        if type(profile[key]) is not int or profile[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("lora_lr", "head_lr", "max_grad_norm"):
        if not math.isfinite(profile[key]) or profile[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    if not 0 <= profile["warmup_ratio"] < 1 or not 0 <= profile["weight_decay"] < math.inf:
        raise ValueError("invalid warmup or weight decay")
    for key in ("max_steps", "train_per_kind", "validation_per_kind"):
        if profile[key] is not None and (type(profile[key]) is not int or profile[key] < 1):
            raise ValueError(f"{key} must be null or a positive integer")


def smoke_roundtrip(trainer, checkpoint, data_path):
    import torch
    from jev.batching import DecisionDataset
    from jev.checkpoint import restore_checkpoint
    from jev.losses import masked_distribution, model_scores
    from jev.trainer import device_batch

    rows = DecisionDataset(data_path, "validation", per_kind=1)
    batch = device_batch(trainer.collate([rows[index] for index in range(len(rows))]), trainer.device)
    trainer.model.eval()
    with torch.no_grad(), trainer.amp():
        before = model_scores(trainer.model, batch)
        # Perturb both components to check that the checkpoint restores each.
        adapter = next(parameter for name, parameter in trainer.model.language_model.named_parameters()
                       if ".lora_B." in name)
        adapter_before = adapter.detach().clone()
        adapter.add_(0.125)
        trainer.model.head.proj.bias.add_(1)
    state = restore_checkpoint(checkpoint, trainer.model, trainer.optimizer, trainer.scheduler, trainer.contract,
                               cuda=True)
    with torch.no_grad(), trainer.amp():
        after = model_scores(trainer.model, batch)
        _, probs = masked_distribution(after, batch["candidate_mask"])
    torch.testing.assert_close(after, before, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(adapter, adapter_before, rtol=0, atol=0)
    torch.testing.assert_close(probs.sum(-1), torch.ones_like(probs[:, 0]), rtol=1e-6, atol=1e-6)
    assert torch.count_nonzero(probs.masked_select(~batch["candidate_mask"])).item() == 0
    if state.step != trainer.state.step:
        raise ValueError("smoke optimizer checkpoint did not restore to the saved step")
    return {"weights_reloaded": True, "optimizer_scheduler_restored_at_step": state.step,
            "decision_logits_close": True, "masked_probabilities_valid": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--base-model", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("training requires a Slurm allocation")

    from jev.preflight import staged_training_data
    with staged_training_data(args.data_dir) as staged_data:
        train_job(args, staged_data)


def train_job(args, staged_data):
    import torch
    from jev.batching import DecisionCollator, DecisionDataset
    from jev.checkpoint import verify_resume_contract, read_json, write_json
    from jev.model import load_qlora
    from jev.preflight import inspect
    from jev.trainer import Trainer, seed_all

    configuration, profile = read_json(args.config), read_json(args.profile)
    validate_profile(profile)
    objective = configuration["objective"]
    if objective["mode"] not in {"hard", "soft"} or not 0 <= objective["rps_weight"] < math.inf:
        raise ValueError("invalid loss mode or RPS weight")
    for path in (args.output_dir, args.results_dir):
        if any(path.resolve().is_relative_to(source.resolve()) for source in (args.base_model, args.data_dir)):
            raise ValueError("output paths must be outside the original model and input data")
    args.results_dir.mkdir(parents=True, exist_ok=False)
    report = inspect(args.base_model, staged_data, configuration, gpu=True)
    report["data"]["staged_path"] = report["data"]["path"]
    report["data"]["path"] = str(args.data_dir.resolve())
    write_json(args.results_dir / "environment.json", report)
    if report["version_mismatches"]:
        raise RuntimeError(f"historical dependency check failed: {report['version_mismatches']}")

    collator = DecisionCollator(args.base_model / "tokenizer.json", configuration["decision_head"],
                               report["base"]["pad_token"], profile["max_length"], objective["mode"])
    train = DecisionDataset(staged_data / "train.jsonl", "train", profile["train_per_kind"])
    validation = DecisionDataset(staged_data / "validation.jsonl", "validation", profile["validation_per_kind"])
    if objective["mode"] == "soft":
        # Fail before loading 9B if the requested soft dataset lacks a teacher distribution.
        for dataset in (train, validation):
            for index in range(len(dataset)):
                collator.validate_record(dataset[index])
    contract = {
        "format": "jev-checkpoint-v1", "model": configuration, "profile": profile, "objective": objective,
        "data": {key: report["data"][key] for key in ("audit_sha256", "source_revision", "files")},
        "environment_packages": report["packages"], "train_rows": len(train), "validation_rows": len(validation),
        "release": report["release"],
    }
    if args.resume is not None:
        verify_resume_contract(args.resume, contract)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.results_dir / "run.json", {"contract": contract, "resume": str(args.resume) if args.resume else None,
                                              "job_id": os.environ["SLURM_JOB_ID"]})
    seed_all(profile["seed"], cuda=True)
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)
    model, loading = load_qlora(args.base_model, configuration, device)
    adapter, head = model.trainable_groups()
    loading["trainable_elements"] = {"adapter": sum(p.numel() for p in adapter), "head": sum(p.numel() for p in head)}
    write_json(args.results_dir / "model_load.json", loading)
    trainer = Trainer(model, train, validation, collator, device, profile, contract, args.output_dir)
    checkpoint, summary = trainer.fit(args.resume)
    if profile["profile"] == "smoke":
        if any(count == 0 for count in summary["training_kinds_this_run"].values()):
            raise RuntimeError("smoke did not exercise all three task kinds")
        if set(summary["updated_parameter_groups_smoke_probe"]) != {"adapter", "head"}:
            raise RuntimeError("smoke did not update both the adapter and head")
        summary["checkpoint_roundtrip"] = smoke_roundtrip(trainer, checkpoint, staged_data / "validation.jsonl")
        summary["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        summary["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    write_json(args.results_dir / "summary.json", summary)
    print(f"Completed {summary['steps_this_run']} optimizer steps. Checkpoint: {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
