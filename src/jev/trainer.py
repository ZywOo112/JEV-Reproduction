"""Single-device AdamW trainer with deterministic optimizer-boundary resume."""

import json
import math
import random
from pathlib import Path
from time import monotonic

import torch

from .batching import KINDS
from .checkpoint import TrainingState, restore_checkpoint, save_checkpoint, write_json
from .losses import loss_terms, model_scores


def seed_all(seed, *, cuda):
    random.seed(seed)
    # Seed CPU explicitly without enumerating visible accelerators on CPU test runs.
    torch.random.default_generator.manual_seed(seed)
    if cuda:
        torch.cuda.manual_seed(seed)


class Metrics:
    def __init__(self, mode):
        self.mode = mode
        self.sums = torch.zeros((len(KINDS), 9), dtype=torch.float64)

    def add(self, output, batch):
        weights = batch["weights"]
        top = output["probs"].argmax(dim=-1)
        hard = batch["hard_labels"]
        teacher_top = batch["teacher_probs"].argmax(dim=-1)
        values = torch.stack((
            weights, output["total"].detach() * weights, output["primary"].detach() * weights,
            output["rps"].detach() * weights,
            (top == hard) * weights, (hard >= 0) * weights,
            (top == teacher_top) * weights, torch.ones_like(weights),
            torch.ones_like(weights) * (self.mode == "soft") * weights,
        ), dim=-1).cpu().double()
        self.sums.index_add_(0, batch["kind_ids"].cpu(), values)

    def result(self):
        def summarize(row):
            weight, total, primary, rps, correct, labeled, agrees, count, teacher_weight = row.tolist()
            return {
                "count": int(count), "weight": weight,
                "loss": total / weight if weight else None,
                "ce" if self.mode == "hard" else "kl": primary / weight if weight else None,
                "accuracy": correct / labeled if labeled else None,
                "teacher_top1_agreement": agrees / teacher_weight if teacher_weight else None,
                "rps": rps / weight if weight else None,
            }
        by_kind = {kind: summarize(self.sums[i]) for i, kind in enumerate(KINDS)}
        by_kind["noul"].pop("rps")
        by_kind["choice"].pop("rps")
        overall = summarize(self.sums.sum(0))
        overall["rps"] = by_kind["score"]["rps"]
        return {"overall": overall, "by_kind": by_kind}


def device_batch(batch, device):
    return {name: tensor.to(device) for name, tensor in batch.items()}


def trained_parameters(groups):
    """Smoke probes capture the first parameter with a nonzero gradient per group."""
    picked = {}
    for name, parameters in groups.items():
        for parameter in parameters:
            if parameter.grad is not None and torch.count_nonzero(parameter.grad).item():
                picked[name] = (parameter, parameter.detach().clone())
                break
    return picked


class Trainer:
    def __init__(self, model, train, validation, collator, device, config, contract, output_dir):
        self.model = model
        self.train = train
        self.validation = validation
        self.collate = collator
        self.device = device
        self.cuda = device.type == "cuda"
        self.config = config
        self.contract = contract
        self.output_dir = Path(output_dir)
        self.mode = contract["objective"]["mode"]
        self.rps_weight = contract["objective"]["rps_weight"]
        self.micro_batch = config["micro_batch_size"]
        self.step_examples = self.micro_batch * config["gradient_accumulation_steps"]
        max_epoch_steps = math.ceil(len(train) / self.step_examples) * config["epochs"]
        self.total_steps = min(config["max_steps"] or max_epoch_steps, max_epoch_steps)
        if config["max_steps"] and config["max_steps"] > max_epoch_steps:
            raise ValueError("maximum optimizer steps exceed the available epochs")
        self.state = TrainingState()
        adapter, head = model.trainable_groups()
        self.groups = {"adapter": adapter, "head": head}
        self.optimizer = torch.optim.AdamW([
            {"params": adapter, "lr": config["lora_lr"]},
            {"params": head, "lr": config["head_lr"]},
        ], weight_decay=config["weight_decay"])
        warmup = min(self.total_steps - 1, math.ceil(config["warmup_ratio"] * self.total_steps))
        def lr_scale(step):
            if step < warmup:
                return (step + 1) / warmup
            progress = min(1, (step - warmup) / (self.total_steps - warmup))
            return 0.5 * (1 + math.cos(math.pi * progress))
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_scale)
        self.updated = set()
        self.train_kind_counts = torch.zeros(len(KINDS), dtype=torch.long)

    def order(self, epoch):
        generator = torch.Generator().manual_seed(self.config["seed"] + epoch)
        return torch.randperm(len(self.train), generator=generator).tolist()

    def amp(self):
        return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.cuda)

    def loss(self, batch):
        with self.amp():
            logits = model_scores(self.model, batch)
        return loss_terms(logits, batch, self.mode, self.rps_weight)

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        size = self.config["eval_micro_batch_size"]
        metrics = Metrics(self.mode)
        for first in range(0, len(self.validation), size):
            records = [self.validation[i] for i in range(first, min(first + size, len(self.validation)))]
            batch = device_batch(self.collate(records), self.device)
            metrics.add(self.loss(batch), batch)
        result = metrics.result()
        if not math.isfinite(result["overall"]["loss"]):
            raise FloatingPointError("nonfinite validation loss")
        return result

    def log(self, data):
        record = json.dumps(data, sort_keys=True, allow_nan=False)
        with (self.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(record + "\n")
        print(record, flush=True)

    def train_step(self, indices):
        self.model.train()
        cpu_batches = []
        for start in range(0, len(indices), self.micro_batch):
            rows = [self.train[i] for i in indices[start:start + self.micro_batch]]
            cpu_batches.append(self.collate(rows))
        denominator = math.fsum(b["weights"].double().sum().item() for b in cpu_batches)
        tokens = sum(b["attention_mask"].sum().item() for b in cpu_batches)
        self.optimizer.zero_grad(set_to_none=True)
        weighted_loss = torch.zeros((), device=self.device)
        for cpu in cpu_batches:
            self.train_kind_counts += torch.bincount(cpu["kind_ids"], minlength=len(KINDS))
            batch = device_batch(cpu, self.device)
            output = self.loss(batch)
            numerator = (output["total"] * batch["weights"]).sum()
            (numerator / denominator).backward()
            weighted_loss += numerator.detach()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [parameter for group in self.groups.values() for parameter in group],
            self.config["max_grad_norm"], error_if_nonfinite=True,
        )
        probe = {}
        if self.config["profile"] == "smoke":
            probe = trained_parameters({name: p for name, p in self.groups.items() if name not in self.updated})
        lr = [group["lr"] for group in self.optimizer.param_groups]
        self.optimizer.step()
        self.scheduler.step()
        self.updated.update(name for name, (parameter, before) in probe.items() if not torch.equal(parameter, before))
        return {"loss": (weighted_loss / denominator).item(), "gradient_norm": grad_norm.item(),
                "lora_lr": lr[0], "head_lr": lr[1], "tokens": tokens}

    def record_validation(self, metrics):
        self.state.validation_pending = False
        value = metrics["overall"]["loss"]
        if self.state.best_loss is None or value < self.state.best_loss:
            self.state.best_loss = value
            self.state.best_checkpoint = str((self.output_dir / f"step-{self.state.step:06d}").resolve())
        self.log({"event": "validation", "step": self.state.step, **metrics})

    def publish_checkpoint(self, validation):
        path = save_checkpoint(self.output_dir, self.model, self.optimizer, self.scheduler,
                               self.state, self.contract, validation, cuda=self.cuda)
        if validation is not None:
            write_json(self.output_dir / "best.json",
                       {"checkpoint": self.state.best_checkpoint, "validation_loss": self.state.best_loss})
        self.log({"event": "checkpoint", "step": self.state.step, "path": str(path),
                  "validated": validation is not None})
        return path

    def fit(self, resume=None, *, stop_after=None):
        if resume is not None:
            self.state = restore_checkpoint(resume, self.model, self.optimizer, self.scheduler, self.contract,
                                            cuda=self.cuda)
        target_steps = self.total_steps if stop_after is None else min(stop_after, self.total_steps)
        if self.state.step > target_steps or (self.state.step == target_steps and not self.state.validation_pending):
            raise ValueError("checkpoint has already reached the requested optimizer step limit")
        if (not 0 <= self.state.cursor < len(self.train) or not 0 <= self.state.epoch <= self.config["epochs"]
                or (self.state.epoch == self.config["epochs"] and self.state.cursor != 0)):
            raise ValueError("invalid checkpoint epoch or dataset cursor")
        if self.state.cursor % self.step_examples:
            raise ValueError("dataset cursor is not at an optimizer boundary")
        steps_per_epoch = math.ceil(len(self.train) / self.step_examples)
        if self.state.step != self.state.epoch * steps_per_epoch + self.state.cursor // self.step_examples:
            raise ValueError("checkpoint optimizer step does not match its data cursor")
        initial_step = self.state.step
        initial_examples, initial_tokens = self.state.examples, self.state.tokens
        previous_elapsed = self.state.elapsed_seconds
        start_time = monotonic()
        last_path = None
        if self.state.validation_pending:
            last_metrics = self.validate()
            self.record_validation(last_metrics)
            self.state.elapsed_seconds = previous_elapsed + monotonic() - start_time
            last_path = self.publish_checkpoint(last_metrics)
        early_checkpoints = set(self.config.get("early_checkpoint_steps", ()))
        order = self.order(self.state.epoch)
        while self.state.step < target_steps:
            old_cursor = self.state.cursor
            indices = order[old_cursor:old_cursor + self.step_examples]
            step_start = monotonic()
            step = self.train_step(indices)
            self.state.step += 1
            self.state.cursor += len(indices)
            self.state.examples += len(indices)
            self.state.tokens += step["tokens"]
            self.state.elapsed_seconds = previous_elapsed + monotonic() - start_time
            epoch_done = self.state.cursor == len(self.train)
            if epoch_done:
                self.state.epoch += 1
                self.state.cursor = 0
                if self.state.step < target_steps:
                    order = self.order(self.state.epoch)
            seconds = max(monotonic() - step_start, 1e-9)
            self.log({"event": "train", "step": self.state.step, "epoch": self.state.epoch,
                      **step, "examples": len(indices), "seconds": seconds, "tokens_per_second": step["tokens"] / seconds})
            should_validate = epoch_done or self.state.step % self.config["save_every_steps"] == 0 or self.state.step == target_steps
            validation = None
            if should_validate:
                try:
                    last_metrics = self.validate()
                except OSError as error:
                    self.state.validation_pending = True
                    self.state.elapsed_seconds = previous_elapsed + monotonic() - start_time
                    try:
                        recovery = self.publish_checkpoint(None)
                    except (OSError, RuntimeError) as save_error:
                        error.add_note(f"Also could not publish a pre-validation checkpoint: {save_error}")
                    else:
                        error.add_note(f"Published {recovery}; resume will retry its pending validation")
                    raise
                validation = last_metrics
                self.record_validation(last_metrics)
            if should_validate or self.state.step in early_checkpoints:
                self.state.elapsed_seconds = previous_elapsed + monotonic() - start_time
                last_path = self.publish_checkpoint(validation)
        session_seconds = monotonic() - start_time
        summary = {
            "step": self.state.step, "steps_this_run": self.state.step - initial_step,
            "examples": self.state.examples, "tokens": self.state.tokens,
            "elapsed_seconds": previous_elapsed + session_seconds, "session_seconds": session_seconds,
            "session_examples_per_second": (self.state.examples - initial_examples) / session_seconds,
            "session_tokens_per_second": (self.state.tokens - initial_tokens) / session_seconds,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(self.device) if self.cuda else None,
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(self.device) if self.cuda else None,
            "training_kinds_this_run": dict(zip(KINDS, self.train_kind_counts.tolist(), strict=True)),
            "updated_parameter_groups_smoke_probe": sorted(self.updated),
            "latest_checkpoint": last_path.name, "best_checkpoint": self.state.best_checkpoint,
            "validation": last_metrics,
        }
        return last_path, summary
