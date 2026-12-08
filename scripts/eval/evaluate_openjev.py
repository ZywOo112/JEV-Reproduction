#!/usr/bin/env python3
"""Score the frozen Open-Jev splits and optionally fit a scalar temperature."""

import argparse
import errno
import json
import math
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import torch

from jev import __file__ as jev_init_file
from jev.checkpoint import read_json, write_json
from jev.inference import load_for_inference
from jev.losses import model_scores
from jev.preflight import gpu_details, package_versions, sha256_file, verify_base, verify_release
from jev.trainer import device_batch

SPLITS = ("calibration", "test", "ood")
COMPONENT_FILES = ("contract.json", "decision_head.safetensors", "adapter/adapter_model.safetensors")
BINS = 15


def distribution(logits, beta):
    scaled = [beta * value for value in logits]
    peak = max(scaled)
    exp = [math.exp(value - peak) for value in scaled]
    normalizer = math.fsum(exp)
    log_normalizer = math.log(normalizer)
    return [value / normalizer for value in exp], [value - peak - log_normalizer for value in scaled]


def fit_temperature(rows):
    """Minimize calibration NLL in inverse temperature on the CPU."""
    width = max(len(row["logits"]) for row in rows)
    values = torch.full((len(rows), width), -torch.inf, dtype=torch.float64)
    for index, row in enumerate(rows):
        values[index, :len(row["logits"])] = torch.tensor(row["logits"], dtype=torch.float64)
    labels = torch.tensor([row["gold"] for row in rows])
    gold = values.gather(1, labels[:, None]).squeeze(1)
    finite = values.masked_fill(~torch.isfinite(values), 0)

    def derivative(beta):
        return float(((torch.softmax(values * beta, dim=1) * finite).sum(1) - gold).mean())

    low, high = 0.05, 20.0
    left, right = derivative(low), derivative(high)
    if abs(left) < 1e-14 and abs(right) < 1e-14:
        return 1.0, "flat"
    if left >= 0:
        return 1 / low, "upper_temperature_bound"
    if right <= 0:
        return 1 / high, "lower_temperature_bound"
    for _ in range(56):
        middle = (low + high) / 2
        if derivative(middle) < 0:
            low = middle
        else:
            high = middle
    return 2 / (low + high), "interior"


class Totals:
    def __init__(self):
        self.count = self.correct = self.score_count = self.rps = self.nll = self.brier = 0
        self.bins = [[0, 0.0, 0] for _ in range(BINS)]

    def add(self, row, probs, log_probs, predicted):
        gold = row["gold"]
        hit = predicted == gold
        confidence = probs[predicted]
        bucket = self.bins[min(int(confidence * BINS), BINS - 1)]
        bucket[0] += 1
        bucket[1] += confidence
        bucket[2] += hit
        self.count += 1
        self.correct += hit
        self.nll -= log_probs[gold]
        self.brier += sum((prob - (index == gold)) ** 2 for index, prob in enumerate(probs))
        if row["kind"] == "score":
            cumulative = 0
            squared = 0
            for index, prob in enumerate(probs[:-1]):
                cumulative += prob
                squared += (cumulative - (index >= gold)) ** 2
            self.rps += squared / (len(probs) - 1)
            self.score_count += 1

    def result(self):
        return {
            "count": self.count, "correct": self.correct, "accuracy": self.correct / self.count,
            "nll": self.nll / self.count, "brier": self.brier / self.count,
            "ece_top_label_15": sum(abs(conf - hit) for _, conf, hit in self.bins) / self.count,
            "score_count": self.score_count,
            "score_rps": self.rps / self.score_count if self.score_count else None,
        }


def score(rows, temperature, prediction_path):
    modes = [("raw", 1.0)]
    if temperature is not None:
        modes.append(("calibrated", 1 / temperature))
    groups = {label: {} for label, _ in modes}
    with prediction_path.open("x", encoding="utf-8") as sink:
        for row in rows:
            predicted = max(range(len(row["logits"])), key=row["logits"].__getitem__)
            output = {**row, "predicted": predicted}
            for label, beta in modes:
                probs, log_probs = distribution(row["logits"], beta)
                output[f"{label}_probabilities"] = probs
                for key in ("overall", f"kind/{row['kind']}", f"source/{row['source']}"):
                    if key not in groups[label]:
                        groups[label][key] = Totals()
                    groups[label][key].add(row, probs, log_probs, predicted)
            sink.write(json.dumps(output, ensure_ascii=False, allow_nan=False) + "\n")
    return {label: {key: value.result() for key, value in totals.items()} for label, totals in groups.items()}


def copy_with_retry(source, target):
    for delay in (1, 3, None):
        try:
            shutil.copyfile(source, target)
            return
        except OSError as error:
            if delay is None or error.errno not in {errno.EIO, errno.ESTALE, errno.ETIMEDOUT, errno.EAGAIN}:
                raise
            print(f"Retrying transfer {source} -> {target}: {error}", flush=True)
            sleep(delay)


def stage_split(source, staged, split, audit):
    name = f"{split}.jsonl"
    target = staged / name
    copy_with_retry(source / name, target)
    expected = audit["output_files"][name]
    if target.stat().st_size != expected["bytes"] or sha256_file(target) != expected["sha256"]:
        raise ValueError(f"staged data fingerprint differs for {split}")
    return target


def inputs(path, split, batch_size):
    seen = set()
    batch = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            label = row["hard_label"]
            if (row["split"] != split or row["id"] in seen or type(label) is not int
                    or not 0 <= label < len(row["options"])):
                raise ValueError(f"invalid split, duplicated ID, or invalid label: {row.get('id')}")
            seen.add(row["id"])
            batch.append(row)
            if len(batch) == batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


@torch.no_grad()
def infer(model, collator, staged_file, split, batch_size):
    results = []
    device = model.head.proj.weight.device
    for records in inputs(staged_file, split, batch_size):
        batch = device_batch(collator(records), device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model_scores(model, batch).float().cpu().tolist()
        for row, padded in zip(records, logits, strict=True):
            values = padded[:len(row["options"])]
            if not all(math.isfinite(value) for value in values):
                raise FloatingPointError(f"nonfinite logits for {row['id']}")
            results.append({
                "id": row["id"], "kind": row["kind"], "source": row["source"], "options": row["options"],
                "gold": row["hard_label"], "logits": values,
            })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("base-model", "checkpoint", "data-dir", "output-dir"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--fit-temperature", action="store_true", help="also fit and report scalar temperature")
    parser.add_argument("--check-only", action="store_true", help="check files and environment without loading the model")
    args = parser.parse_args()
    if args.batch_size < 1 or (not args.check_only and not os.environ.get("SLURM_JOB_ID")):
        parser.error("an allocated Slurm job and a positive batch size are required")
    checkpoint = args.checkpoint.resolve()
    state = read_json(checkpoint / "trainer_state.json")
    validation = read_json(checkpoint / "validation.json")["overall"]
    if (checkpoint.name != f"step-{state['step']:06d}" or state["validation_pending"]
            or Path(state["best_checkpoint"] or "").name != checkpoint.name
            or state["best_loss"] != validation["loss"]):
        raise ValueError("expected the completed validation-selected checkpoint")
    contract = read_json(checkpoint / "contract.json")
    versions, mismatches = package_versions()
    release = verify_release(Path(jev_init_file).resolve().parents[2])
    if mismatches or versions != contract["environment_packages"] or release != contract["release"]:
        raise ValueError("inference release or environment differs from the training contract")
    audit_path = args.data_dir / "audit.json"
    if sha256_file(audit_path) != contract["data"]["audit_sha256"]:
        raise ValueError("evaluation data audit differs from the training contract")
    audit = read_json(audit_path)
    if args.check_only:
        verify_base(args.base_model, contract["model"]["backbone"])
        for name in COMPONENT_FILES:
            path = checkpoint / name
            if not path.is_file() or not os.access(path, os.R_OK) or path.stat().st_size <= 0:
                raise ValueError(f"missing or unreadable checkpoint component: {path}")
        for split in SPLITS:
            name = f"{split}.jsonl"
            path = args.data_dir / name
            if path.stat().st_size != audit["output_files"][name]["bytes"] or not os.access(path, os.R_OK):
                raise ValueError(f"unreadable or incorrectly sized evaluation split: {path}")
        print("OK: checkpoint, package versions, base metadata and evaluation inputs")
        return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    device = gpu_details()
    torch.cuda.reset_peak_memory_stats(0)
    scratch = os.environ.get("SLURM_TMPDIR") or "/tmp"
    with TemporaryDirectory(prefix="jev-eval-", dir=scratch) as tmp:
        work = Path(tmp)
        files = {split: stage_split(args.data_dir, work, split, audit) for split in SPLITS}
        weights = work / "checkpoint"
        (weights / "adapter").mkdir(parents=True)
        for name in COMPONENT_FILES:
            copy_with_retry(checkpoint / name, weights / name)
        model, collator = load_for_inference(args.base_model, weights)
        write_json(args.output_dir / "run.json", {
            "checkpoint": str(checkpoint), "step": state["step"], "validation_loss": validation["loss"],
            "release": release, "packages": versions, "gpu": device, "batch_size": args.batch_size,
            "source_revision": audit["source_revision"], "training_format": contract["format"],
            "input_files": {files[s].name: audit["output_files"][files[s].name] for s in SPLITS},
        })
        summaries = {}
        temperature, fit_status = None, None
        start = monotonic()
        for split in SPLITS:
            records = infer(model, collator, files[split], split, args.batch_size)
            if len(records) != audit["tokens"][split]["count"]:
                raise ValueError(f"unexpected evaluated row count for {split}")
            if split == "calibration" and args.fit_temperature:
                temperature, fit_status = fit_temperature(records)
                write_json(args.output_dir / "temperature.json", {
                    "temperature": temperature, "fit_split": split, "rows": len(records),
                    "objective": "mean categorical NLL", "fit_status": fit_status, "bounds": [0.05, 20.0],
                })
            name = f"predictions-{split}.jsonl"
            local_predictions = Path(tmp) / name
            summaries[split] = score(records, temperature, local_predictions)
            partial = args.output_dir / f".{name}.partial"
            copy_with_retry(local_predictions, partial)
            partial.rename(args.output_dir / name)
            write_json(args.output_dir / f"metrics-{split}.json", summaries[split])
            print(f"Completed {split}: {len(records)} rows", flush=True)
        write_json(args.output_dir / "summary.json", {
            "temperature": temperature, "fit_status": fit_status, "splits": summaries,
            "elapsed_seconds": monotonic() - start,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(0),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(0),
        })
    print(f"Evaluation complete: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
